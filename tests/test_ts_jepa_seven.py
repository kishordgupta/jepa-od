# -*- coding: utf-8 -*-
"""Unit tests for the seven versions of TSJEPAOD added in 0.7.0."""
import math
import os
import pickle
import sys
import unittest

import numpy as np
import torch
from sklearn.base import clone

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pyod.utils.data import generate_ts_data
from jepa_od import TSJEPAOD
from jepa_od._recipes import RECIPES
from jepa_od._recipes3 import MADJEPA
from jepa_od._regs import (log_cosh, sliced_variance_floor, slowness,
                           squared_variance_hinge, correlation_loss,
                           excitation, transmission, sadl_supply)
from jepa_od._variant_nets3 import (LiNDCore, GatedResidualCore, SADLCore,
                                    HITSCore, ReJEPACore, MADJEPACore,
                                    pseudo_anomalies)
from jepa_od.ts_jepa import _VARIANTS

SEVEN = ('logcosh', 'lindjepa', 'svreg', 'sadl', 'hitsjepa', 'rejepa',
         'madjepa')
MASK_FREE = ('logcosh', 'lindjepa', 'svreg', 'sadl')
EMA = ('hitsjepa', 'rejepa', 'madjepa')
CAUSAL = dict(d_model=16, n_heads=2, n_layers=1)


class TestSevenVersions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X_train, cls.X_test, cls.y_train, cls.y_test = generate_ts_data(
            n_train=1500, n_test=600, n_channels=3, contamination=0.05,
            anomaly_type='both', random_state=1)
        cls.kw = dict(window_size=40, patch_len=5, epochs=3,
                      random_state=3, verbose=0)
        cls.fitted = {v: TSJEPAOD(variant=v, **cls.kw).fit(cls.X_train)
                      for v in SEVEN}

    def test_registry(self):
        self.assertEqual(_VARIANTS[27:34], SEVEN)
        self.assertEqual(len(set(_VARIANTS)), len(_VARIANTS))
        for v in SEVEN:
            recipe = RECIPES[v]
            self.assertIn('arXiv:2611.', recipe.__doc__, v)
            self.assertEqual(recipe.masked, v not in MASK_FREE)
            self.assertEqual(recipe.ema_schedule is not None, v in EMA)
        # constants taken from the papers
        self.assertEqual(RECIPES['logcosh'].params, dict(sigreg_weight=0.1))
        self.assertEqual(RECIPES['lindjepa'].params, dict(
            lin_share=0.25, var_weight=0.10, corr_weight=0.01,
            sigreg_weight=0.09))
        self.assertEqual(RECIPES['sadl'].params, dict(
            sigreg_weight=0.03, supply_weight=0.01, alpha=0.5, gamma=9.0,
            rho=1e-3, eps=1e-6))
        self.assertEqual(RECIPES['svreg'].params['gate_init'], 0.1)
        self.assertEqual(RECIPES['svreg'].params['slow_share'], 0.125)
        self.assertEqual(RECIPES['hitsjepa'].ema_momentum, 0.99)
        self.assertEqual((RECIPES['rejepa'].params['var_weight'],
                          RECIPES['rejepa'].params['cov_weight']),
                         (1e-3, 1e-4))
        self.assertEqual(RECIPES['madjepa'].params['weights'],
                         (0.45, 0.45, 0.10))

    def test_scores(self):
        for v, clf in self.fitted.items():
            self.assertEqual(clf.decision_scores_.shape, (len(self.X_train),))
            self.assertTrue(np.isfinite(clf.decision_scores_).all(), v)
            for score in ('pred', 'embed', 'combined'):
                clf.score = score
                s = clf.decision_function(self.X_test)
                self.assertEqual(s.shape, (len(self.X_test),))
                self.assertTrue(np.isfinite(s).all(), (v, score))
            clf.score = 'pred'

    def test_deterministic_clone_pickle(self):
        for v in SEVEN:
            again = TSJEPAOD(variant=v, **self.kw).fit(self.X_train)
            np.testing.assert_array_equal(again.decision_scores_,
                                          self.fitted[v].decision_scores_, v)
            self.assertEqual(clone(self.fitted[v]).get_params()['variant'], v)
            loaded = pickle.loads(pickle.dumps(self.fitted[v]))
            np.testing.assert_array_equal(
                loaded.decision_function(self.X_test),
                self.fitted[v].decision_function(self.X_test), v)

    def test_untrained_univariate_two_patches(self):
        for v in SEVEN:
            raw = TSJEPAOD(variant=v, **dict(self.kw, epochs=0)).fit(
                self.X_train)
            self.assertTrue(np.isfinite(raw.decision_scores_).all(), v)
            self.assertFalse(np.allclose(raw.decision_scores_,
                                         self.fitted[v].decision_scores_), v)
            uni = TSJEPAOD(variant=v, **dict(self.kw, epochs=1)).fit(
                self.X_train[:, 0])
            self.assertTrue(np.isfinite(uni.decision_scores_).all(), v)
            small = TSJEPAOD(variant=v, window_size=10, patch_len=5,
                             epochs=1, random_state=0).fit(self.X_train[:400])
            self.assertTrue(np.isfinite(small.decision_scores_).all(), v)

    def test_logcosh_shares_the_untrained_lewm(self):
        kw = dict(self.kw, epochs=0)
        a = TSJEPAOD(variant='logcosh', **kw).fit(self.X_train)
        b = TSJEPAOD(variant='lewm', **kw).fit(self.X_train)
        np.testing.assert_array_equal(a.decision_scores_, b.decision_scores_)
        # and no other of the seven does
        for v in ('lindjepa', 'svreg', 'sadl'):
            c = TSJEPAOD(variant=v, **kw).fit(self.X_train)
            self.assertFalse(np.allclose(c.decision_scores_,
                                         b.decision_scores_), v)

    def test_mask_free_versions_ignore_the_mask(self):
        for v in MASK_FREE:
            other = TSJEPAOD(variant=v, **dict(self.kw, mask_mode='forecast',
                                               mask_ratio=0.6)).fit(
                self.X_train)
            np.testing.assert_array_equal(other.decision_scores_,
                                          self.fitted[v].decision_scores_, v)

    def test_variant_params(self):
        clf = TSJEPAOD(variant='svreg', variant_params=dict(slow_weight=0.0),
                       **self.kw).fit(self.X_train)
        self.assertEqual(clf.variant_params_['slow_weight'], 0.0)
        self.assertEqual(clf.variant_params_['reg_weight'], 10.0)
        self.assertFalse(np.allclose(clf.decision_scores_,
                                     self.fitted['svreg'].decision_scores_))
        with self.assertRaises(ValueError):
            TSJEPAOD(variant='sadl', variant_params=dict(beta=1.0),
                     **self.kw).fit(self.X_train)

    # ------------------------------------------------------------------
    def test_log_cosh(self):
        u = torch.linspace(-6, 6, 25, dtype=torch.float64)
        self.assertTrue(torch.allclose(log_cosh(u), torch.log(torch.cosh(u)),
                                       atol=1e-10))
        small = torch.tensor([1e-3], dtype=torch.float64)
        self.assertAlmostEqual(log_cosh(small).item(), 0.5e-6, delta=1e-9)
        big = torch.tensor([800.0])          # cosh overflows here
        self.assertAlmostEqual(log_cosh(big).item(), 800.0 - math.log(2.0),
                               places=3)
        # the loss of 'logcosh' and that of 'lewm' differ only in this
        self.assertFalse(np.allclose(
            self.fitted['logcosh'].decision_scores_,
            TSJEPAOD(variant='lewm', **self.kw).fit(
                self.X_train).decision_scores_))

    def test_sliced_variance_floor_and_slowness(self):
        gen = torch.Generator().manual_seed(0)
        z = torch.randn(4000, 16, generator=gen)
        self.assertLess(sliced_variance_floor(2.0 * z, generator=gen).item(),
                        1e-6)
        self.assertAlmostEqual(
            sliced_variance_floor(0.5 * z, generator=gen).item(), 0.25,
            delta=0.02)
        # half of the coordinates dead: a random direction sees a standard
        # deviation of about sqrt(1/2), below the floor
        half = torch.cat([z[:, :8], torch.zeros(4000, 8)], dim=1)
        self.assertAlmostEqual(
            sliced_variance_floor(half, generator=gen).item(),
            (1.0 - math.sqrt(0.5)) ** 2, delta=0.03)
        # all coordinates equal: unit spread on every axis, yet directions
        # across the line see none (what an element-wise floor misses)
        line = z[:, :1] * torch.ones(1, 16)
        self.assertGreater(sliced_variance_floor(line, generator=gen).item(),
                           0.05)
        self.assertEqual(sliced_variance_floor(z[:1]).item(), 0.0)
        # white noise: E|b' - b|^2 = 2 tr Var(b); a constant path: 0
        b = torch.randn(64, 50, 4, generator=gen)
        self.assertAlmostEqual(slowness(b).item(), 1.0, delta=0.05)
        self.assertAlmostEqual(slowness(5.0 * b).item(), slowness(b).item(),
                               places=5)
        walk = torch.cumsum(0.05 * b, dim=1)
        self.assertLess(slowness(walk).item(), 0.1)
        self.assertEqual(slowness(b[:, :1]).item(), 0.0)

    def test_lind_terms(self):
        gen = torch.Generator().manual_seed(0)
        z = torch.randn(3000, 8, generator=gen)
        self.assertLess(squared_variance_hinge(z).item(), 1e-3)
        self.assertAlmostEqual(squared_variance_hinge(0.5 * z).item(), 0.25,
                               delta=0.02)
        self.assertLess(correlation_loss(z).item(), 1e-2)
        dup = z[:, :1].expand(-1, 8)
        self.assertAlmostEqual(correlation_loss(dup).item(), 1.0, places=4)
        # invariant to the scale of a coordinate, unlike a covariance
        self.assertAlmostEqual(correlation_loss(7.0 * z).item(),
                               correlation_loss(z).item(), places=5)
        self.assertEqual(correlation_loss(z[:, :1]).item(), 0.0)

    def test_sadl_terms(self):
        gen = torch.Generator().manual_seed(0)
        h = torch.randn(4000, 12, generator=gen)
        self.assertAlmostEqual(excitation(h).item(), 1.0, delta=0.02)
        line = h[:, :1] * torch.ones(1, 12)
        self.assertLess(excitation(line).item(), 0.25)
        mix = torch.randn(12, 12, generator=gen)
        self.assertAlmostEqual(transmission(h, h @ mix).item(), 1.0,
                               delta=0.02)
        other = torch.randn(4000, 12, generator=gen)
        self.assertLess(transmission(h, other).item(), 0.05)
        # supply meets demand: no penalty; a collapsed encoder: a penalty
        self.assertEqual(sadl_supply(h, h @ mix, 0.0).item(), 0.0)
        hc = line.clone().requires_grad_(True)
        z = (h @ mix).requires_grad_(True)
        s = sadl_supply(hc, z, 0.0)
        self.assertGreater(s.item(), 0.5)
        s.backward()
        self.assertIsNone(z.grad)                 # the endpoint is detached
        self.assertGreater(hc.grad.abs().sum().item(), 0.0)
        # no demand (the regulariser as bad as on a zero input): no penalty
        self.assertEqual(sadl_supply(line, h @ mix, 1.0).item(), 0.0)

    # ------------------------------------------------------------------
    def test_lind_network(self):
        torch.manual_seed(0)
        net = LiNDCore(n_tokens=6, in_dim=10, lin_share=0.25, **CAUSAL).eval()
        self.assertEqual(net.d_lin, 4)
        x = torch.randn(3, 6, 10)
        pred, target, reg, _ = net(x)
        z = reg[0]
        self.assertEqual(tuple(pred.shape), (3, 5, 16))
        self.assertTrue(torch.equal(target, z[:, 1:]))
        # at initialisation the linear branch copies its input
        self.assertTrue(torch.allclose(pred[..., :4], z[:, :-1, :4]))
        # the other coordinates change by what the Transformer adds
        self.assertFalse(torch.allclose(pred[..., 4:], z[:, :-1, 4:]))
        # causal: a later patch does not change an earlier prediction
        x2 = x.clone()
        x2[:, 4:] += 1.0
        self.assertTrue(torch.allclose(net(x2)[0][:, :3], pred[:, :3],
                                       atol=1e-6))
        self.assertEqual(LiNDCore(6, 10, lin_share=1.0, **CAUSAL).d_lin, 15)
        self.assertEqual(LiNDCore(6, 10, lin_share=0.0, **CAUSAL).d_lin, 1)

    def test_gated_residual_and_sadl_networks(self):
        torch.manual_seed(0)
        net = GatedResidualCore(n_tokens=6, in_dim=10, gate_init=0.1,
                                **CAUSAL).eval()
        self.assertTrue(torch.allclose(net.gate, torch.full((16,), 0.1)))
        x = torch.randn(3, 6, 10)
        pred, target, reg, y = net(x)
        z = reg[0]
        self.assertTrue(torch.allclose(
            pred, z[:, :-1] + 0.1 * net.head(y)[:, :-1], atol=1e-6))
        with torch.no_grad():
            net.gate.zero_()          # a closed gate: the model copies
        self.assertTrue(torch.allclose(net(x)[0], z[:, :-1]))

        sadl = SADLCore(n_tokens=6, in_dim=10, **CAUSAL).eval()
        pred, target, reg, _ = sadl(x)
        z, h = reg
        self.assertEqual(tuple(h.shape), (3, 6, 16))
        self.assertTrue(torch.equal(h, sadl.tokenizer(x)))
        self.assertTrue(torch.equal(target, z[:, 1:]))
        self.assertTrue(torch.allclose(sadl.token_embeddings(x), z))
        self.assertFalse(torch.allclose(z, h))

    def test_hits_predictions_are_normalised(self):
        torch.manual_seed(0)
        net = HITSCore(n_tokens=8, in_dim=10, d_model=16, n_heads=2,
                       n_layers=1).eval()
        x = torch.randn(4, 8, 10)
        ctx = torch.arange(0, 5).repeat(4, 1)
        tgt = torch.arange(5, 8).repeat(4, 1)
        pred, h_tgt, h_all, h_ctx = net.forward_context(x, ctx, tgt)
        self.assertEqual(tuple(h_ctx.shape), (4, 5, 16))
        for u in (pred, h_tgt):
            self.assertTrue(torch.allclose(u.mean(-1), torch.zeros(4, 3),
                                           atol=1e-5))
            self.assertTrue(torch.allclose(u.var(-1, unbiased=False),
                                           torch.ones(4, 3), atol=1e-3))
        self.assertTrue(h_ctx.requires_grad)
        self.assertFalse(h_tgt.requires_grad)

    def test_rejepa_spectrum(self):
        net = ReJEPACore(n_tokens=4, in_dim=32, patch_len=16, n_channels=2,
                         d_model=16, n_heads=2, n_layers=2).eval()
        self.assertEqual(net.n_bins, 8)
        self.assertEqual(net.levels, [1, 2])
        self.assertEqual(net.kappa.tolist(), [2.0] * 7 + [1.0])
        n = torch.arange(16, dtype=torch.float32)
        wave = 1.5 * torch.cos(2 * math.pi * 3 * n / 16 + 0.7)
        patch = torch.stack([wave + 4.0, torch.zeros(16)], dim=1)  # (P, C)
        log_amp, unit, amp = net.spectrum(patch.reshape(1, 1, 32))
        self.assertEqual(tuple(amp.shape), (1, 1, 2, 8))
        # bin 3 of channel 0 holds the amplitude, whatever the level
        self.assertAlmostEqual(amp[0, 0, 0, 2].item(), 1.5, places=4)
        self.assertEqual(amp[0, 0, 0].argmax().item(), 2)
        self.assertAlmostEqual(
            math.atan2(unit[0, 0, 0, 2, 1].item(), unit[0, 0, 0, 2, 0].item()),
            0.7, places=4)
        self.assertAlmostEqual(unit[0, 0, 0, 2].norm().item(), 1.0, places=5)
        # a silent channel: zero targets, not undefined ones
        self.assertEqual(amp[0, 0, 1].abs().max().item(), 0.0)
        self.assertEqual(unit[0, 0, 1].abs().max().item(), 0.0)
        self.assertTrue(torch.isfinite(log_amp).all())
        # the losses of the two decoders
        x = torch.randn(3, 4, 32)
        ctx = torch.tensor([[0, 1]]).repeat(3, 1)
        tgt = torch.tensor([[2, 3]]).repeat(3, 1)
        preds, _ = net(x, ctx, tgt)
        l_amp, l_phase = net.reconstruction_losses(x, preds, tgt, 2)
        self.assertGreater(l_amp.item(), 0.0)
        self.assertTrue(0.0 <= l_phase.item() <= 2.0)
        # one sample per patch: nothing to reconstruct
        tiny = ReJEPACore(n_tokens=4, in_dim=2, patch_len=1, n_channels=2,
                          d_model=16, n_heads=2, n_layers=2)
        self.assertEqual(tiny.n_bins, 0)
        preds, _ = tiny(torch.randn(3, 4, 2), ctx, tgt)
        self.assertEqual(tiny.reconstruction_losses(
            torch.randn(3, 4, 2), preds, tgt, 2)[0].item(), 0.0)

    def test_madjepa_stages(self):
        class Det(object):
            epochs = 10
        stages = MADJEPA.stage_epochs
        hp = RECIPES['madjepa'].params
        self.assertEqual(stages(Det, hp), (4, 5, 1))
        Det.epochs = 0
        self.assertEqual(stages(Det, hp), (0, 0, 0))
        Det.epochs = 1
        self.assertEqual(stages(Det, hp), (1, 1, 1))
        Det.epochs = 100
        self.assertEqual(stages(Det, hp), (40, 50, 10))

        clf = self.fitted['madjepa']
        net = clf.model_
        self.assertEqual(len(net.student.body.layers.layers), 1)
        self.assertAlmostEqual(net.weights.sum().item(), 1.0, places=6)
        self.assertFalse(torch.allclose(net.comp_std, torch.ones(3)))
        # the score is the weighted sum of the three standardised parts
        x = torch.from_numpy(clf._to_patches(clf._windows(
            (self.X_test - clf.X_mean_) / clf.X_std_, 40, 5))[:6])
        ctx, tgt = clf._eval_mask_set()
        parts, h_all = net.components(x, ctx, tgt)
        self.assertEqual(len(parts), 3)
        want = sum(net.weights[i] * (p - net.comp_mean[i]) / net.comp_std[i]
                   for i, p in enumerate(parts))
        got, h_again = net.multi_mask_errors(x, ctx, tgt)
        self.assertTrue(torch.allclose(got, want, atol=1e-6))
        self.assertTrue(torch.equal(h_all, h_again))
        self.assertTrue(((parts[2] > 0) & (parts[2] < 1)).all())
        # stage 2 moved the student towards the target encoder
        raw = TSJEPAOD(variant='madjepa', **dict(self.kw, epochs=0)).fit(
            self.X_train).model_
        self.assertLess(net.distillation_loss(x).item(),
                        raw.distillation_loss(x).item())

    def test_pseudo_anomalies(self):
        gen = torch.Generator().manual_seed(0)
        x = torch.randn(32, 8, 15)           # 8 patches of 5 steps, 3 channels
        fake = pseudo_anomalies(x, 5, gen)
        self.assertEqual(fake.shape, x.shape)
        changed = (fake != x).reshape(32, 40, 3).any(-1)        # (B, L)
        n = changed.sum(1)
        self.assertTrue((n >= 5).all())       # at least one patch length
        self.assertTrue((n <= 30).all())      # at most three quarters
        self.assertTrue(torch.equal(fake.reshape(32, 40, 3)[~changed],
                                    x.reshape(32, 40, 3)[~changed]))
        again = pseudo_anomalies(x, 5, torch.Generator().manual_seed(0))
        self.assertTrue(torch.equal(fake, again))


if __name__ == '__main__':
    unittest.main()
