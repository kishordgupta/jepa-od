"""Unit tests for the four versions of TSJEPAOD added after 0.13.1:
'pireg', 'atlas', 'l2wm' and 'ananke'."""

import math
import pickle
import unittest

import numpy as np
import torch
import torch.nn.functional as F
from pyod.utils.data import generate_ts_data
from sklearn.base import clone

from jepa_od import EXPERIMENTAL_VARIANTS, TSJEPAOD
from jepa_od._nets import sample_masks
from jepa_od._recipes import RECIPES
from jepa_od._regs import (
    axes_and_random_directions,
    gaussian_cell_means,
    predictive_isotropy,
    relational_loss,
    wem_reg,
)
from jepa_od._sigreg import sigreg_loss
from jepa_od._variant_nets9 import (
    AnchoredLatentCore,
    LorentzCore,
    LowRankOperatorCore,
    PredictiveIsotropyCore,
    bounded,
    chordal,
    default_rank,
    largest_divisor,
    lorentz_step,
    tangent_coordinates,
)
from jepa_od.ts_jepa import _VARIANTS

FOUR = ('pireg', 'atlas', 'l2wm', 'ananke')
UNMASKED = ('atlas', 'l2wm', 'ananke')
SCORES = ('pred', 'embed', 'combined', 'window', 'multiscale')
STATE = dict(frac=1.0, epoch=0, n_epochs=1)


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


class TestEndOfDecemberVersions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X_train, cls.X_test, cls.y_train, cls.y_test = generate_ts_data(
            n_train=1500, n_test=600, n_channels=3, contamination=0.05, anomaly_type='both', random_state=1
        )
        cls.kw = dict(window_size=40, patch_len=5, epochs=3, score='pred', random_state=3, verbose=0)
        cls.fitted = {v: TSJEPAOD(variant=v, **cls.kw).fit(cls.X_train) for v in FOUR}

    def batch(self, det, n=32):
        W = det._windows((self.X_train - det.X_mean_) / det.X_std_, det.window_size, 5)
        return torch.from_numpy(det._to_patches(W)[:n])

    def masks(self, det, xb, seed=0):
        return sample_masks(xb.size(0), det.n_tokens_, det.n_mask_, det.mask_mode, gen(seed))

    def loss(self, name, det, xb, hp=None, seed=0):
        hp = det.variant_params_ if hp is None else hp
        ctx, tgt = self.masks(det, xb) if RECIPES[name].masked else (None, None)
        return RECIPES[name].loss(det, det.model_, xb, ctx, tgt, gen(seed), STATE, hp)

    # ------------------------------------------------------------------ all four
    def test_registry(self):
        self.assertEqual(_VARIANTS[47:51], FOUR)
        self.assertEqual(len(set(_VARIANTS)), len(_VARIANTS))
        for v in FOUR:
            recipe = RECIPES[v]
            self.assertIn('arXiv:26', recipe.__doc__, v)
            self.assertIn('Ours:', recipe.__doc__, v)
            self.assertEqual(recipe.masked, v == 'pireg', v)
            self.assertIsNone(recipe.ema_schedule, v)
            self.assertIsNone(recipe.ema_momentum, v)
            self.assertEqual(recipe.ema_pairs(self.fitted[v].model_), [], v)
            self.assertIn(v, EXPERIMENTAL_VARIANTS)
        # constants taken from the papers
        self.assertEqual(RECIPES['pireg'].params, dict(reg_weight=2.4, cov_weight=1.0))
        self.assertEqual(RECIPES['atlas'].params, dict(reg_weight=3.0, relational_weight=0.1))
        self.assertEqual(RECIPES['l2wm'].params, dict(reg_weight=3.0, rank=None, n_op_heads=4, history=3, rollout=5))
        self.assertEqual(RECIPES['ananke'].params, dict(reg_weight=0.09, ref_batch=128, radial_weight=0.25, rollout=4))

    def test_scores(self):
        for v in FOUR:
            for score in SCORES:
                clf = TSJEPAOD(variant=v, **dict(self.kw, score=score)).fit(self.X_train)
                self.assertEqual(clf.decision_scores_.shape, (len(self.X_train),))
                self.assertTrue(np.isfinite(clf.decision_scores_).all(), (v, score))
                s = clf.decision_function(self.X_test)
                self.assertEqual(s.shape, (len(self.X_test),))
                self.assertTrue(np.isfinite(s).all(), (v, score))

    def test_deterministic_clone_pickle(self):
        for v in FOUR:
            clf = self.fitted[v]
            again = TSJEPAOD(variant=v, **self.kw).fit(self.X_train)
            np.testing.assert_array_equal(again.decision_scores_, clf.decision_scores_, err_msg=v)
            self.assertEqual(clone(clf).get_params()['variant'], v)
            first = clf.decision_function(self.X_test)
            np.testing.assert_array_equal(clf.decision_function(self.X_test), first)
            loaded = pickle.loads(pickle.dumps(clf))
            np.testing.assert_array_equal(loaded.decision_function(self.X_test), first, err_msg=v)

    def test_untrained_univariate_small_windows(self):
        for v in FOUR:
            kw = dict(self.kw, variant=v)
            untrained = TSJEPAOD(**dict(kw, epochs=0)).fit(self.X_train)
            self.assertTrue(np.isfinite(untrained.decision_scores_).all(), v)
            self.assertFalse(np.allclose(untrained.decision_scores_, self.fitted[v].decision_scores_), v)
            uni = TSJEPAOD(**dict(kw, epochs=1)).fit(self.X_train[:, 0])
            self.assertTrue(np.isfinite(uni.decision_scores_).all(), v)
            for patch_len in (1, 5):  # two and three patches; one timestamp per patch
                for n in (2, 3):
                    small = TSJEPAOD(
                        variant=v, window_size=n * patch_len, patch_len=patch_len, epochs=1, random_state=0
                    ).fit(self.X_train[:400])
                    self.assertTrue(np.isfinite(small.decision_scores_).all(), (v, patch_len, n))

    def test_untrained_is_the_version_it_starts_from(self):
        kw = dict(self.kw, epochs=0)
        for v, base in (('pireg', 'lejepa'), ('atlas', 'lewm')):
            start = TSJEPAOD(**dict(kw, variant=base)).fit(self.X_train).decision_scores_
            np.testing.assert_array_equal(TSJEPAOD(**dict(kw, variant=v)).fit(self.X_train).decision_scores_, start, v)

    def test_masks(self):
        other = dict(self.kw, mask_mode='forecast', mask_ratio=0.6)
        for v in UNMASKED:
            np.testing.assert_array_equal(
                TSJEPAOD(variant=v, **other).fit(self.X_train).decision_scores_, self.fitted[v].decision_scores_, v
            )
        # 'pireg' hides patches, as 'lejepa' does
        changed = TSJEPAOD(variant='pireg', **other).fit(self.X_train).decision_scores_
        self.assertFalse(np.allclose(changed, self.fitted['pireg'].decision_scores_))

    def test_variant_params(self):
        changes = dict(
            pireg=[dict(reg_weight=0.0), dict(cov_weight=0.0)],
            atlas=[dict(reg_weight=0.3), dict(relational_weight=0.0)],
            l2wm=[dict(reg_weight=0.3), dict(rank=4), dict(n_op_heads=2), dict(history=1), dict(rollout=1)],
            ananke=[dict(reg_weight=0.9), dict(ref_batch=16), dict(radial_weight=0.0), dict(rollout=1)],
        )
        for v, options in changes.items():
            base = self.fitted[v].decision_scores_
            for change in options:
                clf = TSJEPAOD(variant=v, variant_params=change, **self.kw).fit(self.X_train)
                self.assertTrue(np.isfinite(clf.decision_scores_).all(), (v, change))
                self.assertFalse(np.allclose(clf.decision_scores_, base), (v, change))
                self.assertEqual(clf.variant_params_, dict(RECIPES[v].params, **change))
            with self.assertRaises(ValueError):
                TSJEPAOD(variant=v, variant_params=dict(no_such_constant=1.0), **self.kw).fit(self.X_train)
        for v, bad in (
            ('l2wm', dict(rank=6)),  # not a multiple of the four heads
            ('l2wm', dict(rank=0)),
            ('l2wm', dict(history=0)),
            ('l2wm', dict(rollout=0)),
            ('l2wm', dict(n_op_heads=0)),
            ('ananke', dict(rollout=0)),
        ):
            with self.assertRaises(ValueError, msg=(v, bad)):
                TSJEPAOD(variant=v, variant_params=bad, **self.kw).fit(self.X_train)
        with self.assertRaises(ValueError):  # blocks of four
            TSJEPAOD(variant='ananke', d_model=30, n_heads=2, **self.kw).fit(self.X_train)

    def test_training_lowers_the_loss(self):
        for v in FOUR:
            trained = TSJEPAOD(variant=v, **dict(self.kw, epochs=8)).fit(self.X_train)
            untrained = TSJEPAOD(variant=v, **dict(self.kw, epochs=0)).fit(self.X_train)
            xb = self.batch(trained, 256)
            with torch.no_grad():
                after, before = self.loss(v, trained, xb)[0], self.loss(v, untrained, xb)[0]
            self.assertLess(after.item(), before.item(), v)

    def test_inputs_far_outside_the_training_data(self):
        X = np.c_[self.X_train, np.full(len(self.X_train), 3.0)]  # the last channel is constant
        T = np.c_[self.X_test, np.full(len(self.X_test), 3.0)]
        T[300:310, 3] = 4.0
        T[100:105, 0] = 1e6
        for v in FOUR:
            for score in ('pred', 'combined', 'multiscale'):
                clf = TSJEPAOD(variant=v, **dict(self.kw, score=score, epochs=1)).fit(X)
                self.assertTrue(np.isfinite(clf.decision_function(T)).all(), (v, score))

    # ------------------------------------------------------------------ WEMReg
    def test_gaussian_cell_means(self):
        for n in (1, 2, 5, 64):
            m = gaussian_cell_means(n)
            self.assertEqual((tuple(m.shape), m.dtype), ((n,), torch.float64))
            self.assertAlmostEqual(m.sum().item(), 0.0, places=12)
            torch.testing.assert_close(m, -m.flip(0))
            self.assertTrue(bool((m[1:] > m[:-1]).all()))
            self.assertLess(m.pow(2).mean().item(), 1.0)
            self.assertIs(gaussian_cell_means(n), m)  # built once
        # the mean of the Gaussian quantile function over each cell, by quadrature
        p = (torch.arange(400000, dtype=torch.float64) + 0.5) / 400000
        q = math.sqrt(2.0) * torch.erfinv(2.0 * p - 1.0)
        torch.testing.assert_close(gaussian_cell_means(8), q.view(8, -1).mean(1), atol=1e-4, rtol=0)
        self.assertGreater(gaussian_cell_means(4096).pow(2).mean().item(), 0.99)

    def test_wem_reg(self):
        z = torch.randn(4000, 8, generator=gen(1))
        low = wem_reg(z, generator=gen(0)).item()
        self.assertLess(low, 0.01)
        # for a Gaussian of another scale or place the distance is known: (1 - s)^2, and the squared shift
        self.assertAlmostEqual(wem_reg(0.2 * z, generator=gen(0)).item(), 0.64, delta=0.02)
        self.assertAlmostEqual(wem_reg(3.0 * z, generator=gen(0)).item(), 4.0, delta=0.15)
        shift = torch.zeros(8)
        shift[0] = 2.0
        self.assertAlmostEqual(wem_reg(z + shift, num_slices=4000, generator=gen(0)).item(), 4.0 / 8, delta=0.05)
        self.assertGreater(wem_reg(z.abs(), generator=gen(0)).item(), 20 * low)
        # one direction: the closed form is the squared Wasserstein-2 distance, here by quadrature
        x = torch.randn(7, 1, generator=gen(2), dtype=torch.float64) * 1.7 + 0.3
        p = (torch.arange(700000, dtype=torch.float64) + 0.5) / 700000
        quant = math.sqrt(2.0) * torch.erfinv(2.0 * p - 1.0)
        exact = (x.sort(0).values.repeat_interleave(100000, dim=0).squeeze(1) - quant).pow(2).mean()
        torch.testing.assert_close(wem_reg(x, num_slices=3, generator=gen(0)), exact, atol=1e-3, rtol=0)
        # groups are averaged, the directions are shared and follow the generator
        g = torch.randn(3, 50, 8, generator=gen(3))
        each = torch.stack([wem_reg(g[i], generator=gen(5)) for i in range(3)])
        torch.testing.assert_close(wem_reg(g, generator=gen(5)), each.mean())
        self.assertNotEqual(wem_reg(g, generator=gen(5)).item(), wem_reg(g, generator=gen(6)).item())
        self.assertAlmostEqual(wem_reg(torch.zeros(1, 4), generator=gen(0)).item(), 1.0, places=6)
        g.requires_grad_(True)
        wem_reg(g, generator=gen(0)).backward()
        self.assertTrue(bool(torch.isfinite(g.grad).all()))
        self.assertGreater(g.grad.abs().sum().item(), 0.0)

    def test_relational_loss(self):
        a = torch.randn(3, 40, 6, generator=gen(1))
        b = torch.randn(3, 40, 9, generator=gen(2))
        self.assertEqual(relational_loss(a, a).item(), 0.0)
        self.assertGreater(relational_loss(a, b).item(), 0.01)
        # neither the scale of a coordinate nor that of a representation matters, nor a rotation of the anchor's
        # standardised coordinates' labels
        scales = torch.rand(6, generator=gen(3)) + 0.5
        self.assertLess(relational_loss(7.0 * a * scales, a).item(), 1e-8)
        self.assertLess(relational_loss(a, a[..., torch.randperm(6, generator=gen(4))]).item(), 1e-8)
        torch.testing.assert_close(
            relational_loss(a, b), torch.stack([relational_loss(a[i], b[i]) for i in range(3)]).mean()
        )
        # by hand, for one group
        x, y = a[0].double(), b[0].double()

        def scaled(u):
            u = u / u.std(0, unbiased=False)
            d = torch.cdist(u, u)
            return d / d.mean()

        torch.testing.assert_close(relational_loss(x, y), (scaled(x) - scaled(y)).pow(2).mean(), atol=1e-6, rtol=1e-6)
        # the anchor is a fixed target, and rows that coincide leave the gradient finite
        z = a.clone()
        z[0, 1] = z[0, 0]
        z.requires_grad_(True)
        anchor = b.clone().requires_grad_(True)
        relational_loss(z, anchor).backward()
        self.assertIsNone(anchor.grad)
        self.assertTrue(bool(torch.isfinite(z.grad).all()))
        self.assertGreater(z.grad.abs().sum().item(), 0.0)
        self.assertEqual(relational_loss(a[:, :1], b[:, :1]).item(), 0.0)

    # ------------------------------------------------------------------ pireg
    def test_predictive_isotropy(self):
        d = axes_and_random_directions(6, 20, seed=4)
        self.assertEqual(tuple(d.shape), (26, 6))
        torch.testing.assert_close(d[:6], torch.eye(6))
        torch.testing.assert_close(d.norm(dim=1), torch.ones(26))
        torch.testing.assert_close(d, axes_and_random_directions(6, 20, seed=4))
        self.assertFalse(torch.allclose(d[6:], axes_and_random_directions(6, 20, seed=5)[6:]))
        self.assertEqual(tuple(axes_and_random_directions(6, 0).shape), (6, 6))
        p = torch.randn(5000, 6, generator=gen(1))
        low = predictive_isotropy(p, d).item()
        self.assertLess(low, 0.005)
        for other in (0.2 * p, p + 1.0, p.abs(), p @ torch.diag(torch.tensor([3.0, 1, 1, 1, 1, 1]))):
            self.assertGreater(predictive_isotropy(other, d).item(), 20 * low)
        # the two terms, by hand
        q = (0.5 * p[:300] + 0.2).double()
        centred = q - q.mean(0)
        proj = centred @ d.double().T
        gap = 0.0
        for t in (0.5, 1.0, 1.5, 2.0):
            ecf = torch.exp(1j * t * proj).mean(0)
            gap = gap + (ecf - math.exp(-0.5 * t * t)).abs().pow(2).mean() / 4
        cov = torch.cov(q.T)
        moments = q.mean(0).pow(2).mean() + (cov - torch.eye(6, dtype=torch.float64)).pow(2).mean()
        torch.testing.assert_close(predictive_isotropy(q, d, cov_weight=0.0), gap)
        torch.testing.assert_close(predictive_isotropy(q, d, cov_weight=2.0), gap + 2.0 * moments)
        self.assertEqual(predictive_isotropy(p[:1], d).item(), 0.0)

    def test_pireg_network_and_loss(self):
        clf = self.fitted['pireg']
        model, xb = clf.model_, self.batch(clf)
        self.assertIsInstance(model, PredictiveIsotropyCore)
        D = model.d_model
        self.assertEqual(tuple(model.directions.shape), (D + clf.sigreg_slices, D))
        self.assertNotIn('directions', dict(model.named_parameters()))
        self.assertIn('directions', model.state_dict())
        torch.testing.assert_close(model.directions, axes_and_random_directions(D, clf.sigreg_slices, clf.random_state))
        few = TSJEPAOD(variant='pireg', sigreg_slices=7, **self.kw).fit(self.X_train)
        self.assertEqual(few.model_.directions.shape[0], D + 7)
        with self.assertRaises(ValueError):
            PredictiveIsotropyCore(8, 15, n_directions=-1, d_model=16, n_heads=2)
        ctx, tgt = self.masks(clf, xb)
        with torch.no_grad():
            loss, l_pred = self.loss('pireg', clf, xb)
            pred, h_tgt, _ = model(xb, ctx, tgt)
            mse = F.mse_loss(pred, h_tgt)
            reg = predictive_isotropy(pred.reshape(-1, D), model.directions, 1.0)
            plain = self.loss('pireg', clf, xb, dict(reg_weight=0.0, cov_weight=1.0))
        torch.testing.assert_close(loss, mse + 2.4 * reg)
        self.assertEqual(l_pred.item(), mse.item())
        self.assertEqual(plain[0].item(), mse.item())
        # the test runs on the predictions: the regulariser passes no gradient to the targets
        pred, h_tgt, h_all = model(xb, ctx, tgt)
        h_all.retain_grad()
        predictive_isotropy(pred.reshape(-1, D), model.directions).backward()
        self.assertIsNone(h_all.grad)

    # ------------------------------------------------------------------ atlas
    def test_atlas_network_and_loss(self):
        clf = self.fitted['atlas']
        model, xb = clf.model_, self.batch(clf)
        self.assertIsInstance(model, AnchoredLatentCore)
        with torch.no_grad():
            pred, target, z, anchor = model.forward_anchored(xb)
            as_lewm = model(xb)
            torch.testing.assert_close(pred, as_lewm[0])
            torch.testing.assert_close(z, as_lewm[2][0])
            # the anchor is the hidden layer of the per-patch encoder
            torch.testing.assert_close(anchor, F.gelu(model.tokenizer[0](xb)))
            torch.testing.assert_close(z, model.tokenizer[2](anchor))
            loss, l_pred = self.loss('atlas', clf, xb)
            mse = F.mse_loss(pred, target)
            wem = wem_reg(z.transpose(0, 1), clf.sigreg_slices, gen())
            rel = relational_loss(z.transpose(0, 1), anchor.transpose(0, 1))
            alone = self.loss('atlas', clf, xb, dict(reg_weight=3.0, relational_weight=0.0))
        torch.testing.assert_close(loss, mse + 3.0 * wem + 0.1 * rel)
        torch.testing.assert_close(alone[0], mse + 3.0 * wem)
        self.assertEqual(l_pred.item(), mse.item())
        self.assertGreater(rel.item(), 0.0)

    # ------------------------------------------------------------------ l2wm
    def test_l2wm_sizes(self):
        self.assertEqual([default_rank(d, 4) for d in (192, 64, 32, 16, 8)], [32, 12, 4, 4, 4])
        self.assertEqual([largest_divisor(n, 4) for n in (64, 30, 9, 7, 2)], [4, 3, 3, 1, 2])
        model = self.fitted['l2wm'].model_
        self.assertIsInstance(model, LowRankOperatorCore)
        self.assertEqual((model.rank, model.heads, model.history, model.steps), (12, 4, 3, 5))
        self.assertAlmostEqual(model.mix_scale, 4.0 / (12 * 8.0))
        self.assertEqual(model.read[0].in_features, 3 * 64)
        self.assertEqual(model.read[2].out_features, 64 * 12 // 4)
        odd = LowRankOperatorCore(3, 15, d_model=30, rollout=5)  # four heads do not divide 30
        self.assertEqual((odd.heads, odd.rank, odd.steps), (3, 6, 2))

    def test_l2wm_step_is_the_low_rank_update(self):
        model = LowRankOperatorCore(6, 15, d_model=16, rank=8, n_op_heads=4, history=2, rollout=3)
        with torch.no_grad():
            model.mix.bias.copy_(torch.randn(64, generator=gen(1)))
            hist = torch.randn(5, 32, generator=gen(2))
            z = hist[:, :16]
            # the same update with dense matrices: U and V are block diagonal over the four heads
            v = model.read(hist).view(5, 4, 2, 4)
            u = model.write(hist).view(5, 4, 4, 2)
            dense_v = torch.stack([torch.block_diag(*v[i]) for i in range(5)])  # (5, 8, 16)
            dense_u = torch.stack([torch.block_diag(*u[i]) for i in range(5)])  # (5, 16, 8)
            mixer = model.mixer()
            self.assertEqual(tuple(mixer.shape), (8, 8))
            torch.testing.assert_close(mixer, model.mix_scale * model.mix.bias.view(8, 8))
            expected = z + torch.einsum('bij,jk,bkl,bl->bi', dense_u, mixer, dense_v, z)
            torch.testing.assert_close(model.step(hist), expected, atol=1e-5, rtol=1e-5)
            # the update has at most the rank of the operator
            self.assertEqual(torch.linalg.matrix_rank(dense_u[0] @ mixer @ dense_v[0]).item(), 8)
            # a state that cannot be computed stays finite
            far = model.step(torch.full((1, 32), 1e30))
            self.assertTrue(bool(torch.isfinite(far).all()))
            self.assertLessEqual(far.abs().max().item(), 1e15)

    def test_l2wm_rollouts(self):
        clf = self.fitted['l2wm']
        model, xb = clf.model_, self.batch(clf, 6)
        T = model.n_tokens
        with torch.no_grad():
            z, pairs = model(xb)
            self.assertEqual(len(pairs), 5)
            for k, (pred, target) in enumerate(pairs, start=1):
                self.assertEqual(tuple(pred.shape), (6, T - k, model.d_model))
                torch.testing.assert_close(target, z[:, k:])
            # a rollout starts with its state repeated, and a predicted state enters the next history
            first = model.step(torch.cat([z[:, : T - 1]] * 3, dim=-1))
            torch.testing.assert_close(pairs[0][0], first)
            second = model.step(torch.cat([first[:, : T - 2], z[:, : T - 2], z[:, : T - 2]], dim=-1))
            torch.testing.assert_close(pairs[1][0], second)
            third = model.step(torch.cat([second[:, : T - 3], first[:, : T - 3], z[:, : T - 3]], dim=-1))
            torch.testing.assert_close(pairs[2][0], third)
            # the score of a patch: the mean over the rollouts that reach it
            err, emb = model.multi_mask_errors(xb, None, torch.arange(1, T).unsqueeze(0))
            torch.testing.assert_close(emb, z)
            for t in (1, 3, T - 1):
                mean = torch.stack(
                    [(pairs[k - 1][0][:, t - k] - z[:, t]).pow(2).mean(-1) for k in range(1, min(5, t) + 1)]
                ).mean(0)
                torch.testing.assert_close(err[:, 0, t - 1], mean, atol=1e-6, rtol=1e-5)
            # the recipe: the mean squared error over all steps of all rollouts, and WEMReg at weight 3
            loss, l_pred = self.loss('l2wm', clf, xb)
            every = torch.cat([(p - t).pow(2).flatten() for p, t in pairs]).mean()
            torch.testing.assert_close(l_pred, every)
            torch.testing.assert_close(loss, every + 3.0 * wem_reg(z.transpose(0, 1), clf.sigreg_slices, gen()))
        # the untrained operator is the identity: a rollout stays at the state it started from
        new = LowRankOperatorCore(T, xb.size(-1))
        self.assertEqual(new.mixer().abs().sum().item(), 0.0)
        with torch.no_grad():
            z, pairs = new(xb)
            for k, (pred, _) in enumerate(pairs, start=1):
                torch.testing.assert_close(pred, z[:, : T - k])

    # ------------------------------------------------------------------ ananke
    def test_lorentz_geometry(self):
        X = torch.randn(40, 5, 3, generator=gen(1), dtype=torch.float64)
        V = torch.randn(40, 5, 3, generator=gen(2), dtype=torch.float64)
        raw = torch.randn(40, 5, 6, generator=gen(3), dtype=torch.float64)

        def point(Y):  # the point on the hyperboloid with spatial coordinates Y
            return torch.cat([torch.sqrt(1.0 + Y.pow(2).sum(-1, keepdim=True)), Y], dim=-1)

        def form(a, b):
            return -a[..., 0] * b[..., 0] + (a[..., 1:] * b[..., 1:]).sum(-1)

        # the chordal dissimilarity is -2 <u, v> - 2, symmetric, zero for equal points
        torch.testing.assert_close(chordal(X, V), -2.0 * form(point(X), point(V)) - 2.0)
        torch.testing.assert_close(chordal(X, V), chordal(V, X))
        self.assertEqual(chordal(X, X).abs().max().item(), 0.0)
        # a step with the same rotation and boost is an isometry (the paper's Proposition 1)
        torch.testing.assert_close(chordal(lorentz_step(X, raw), lorentz_step(V, raw)), chordal(X, V))
        # no update: the point stays; a rotation alone keeps the time coordinate; a boost can be undone
        zero = torch.zeros_like(raw)
        torch.testing.assert_close(lorentz_step(X, zero), X)
        turn = torch.cat([zero[..., :3], raw[..., 3:]], dim=-1)
        torch.testing.assert_close(lorentz_step(X, turn).norm(dim=-1), X.norm(dim=-1))
        self.assertFalse(torch.allclose(lorentz_step(X, turn), X))
        boost = torch.cat([raw[..., :3], zero[..., 3:]], dim=-1)
        torch.testing.assert_close(lorentz_step(lorentz_step(X, boost), -boost), X)
        # a rotation by an angle about an axis, against the matrix
        angle, axis = 0.7, torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)
        length = math.pi * math.atanh(angle / math.pi)  # the length that is bounded to the angle
        about_z = torch.cat([torch.zeros(3, dtype=torch.float64), length * axis]).expand(40, 5, 6)
        c, s = math.cos(angle), math.sin(angle)
        matrix = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64)
        torch.testing.assert_close(lorentz_step(X, about_z), X @ matrix.T)
        # near zero the series take over without a jump, and the gradient at zero is finite
        tiny = torch.full((1, 1, 6), 0.0999 / math.sqrt(3.0), dtype=torch.float64)
        just = torch.full((1, 1, 6), 0.1001 / math.sqrt(3.0), dtype=torch.float64)
        torch.testing.assert_close(lorentz_step(X[:1, :1], tiny), lorentz_step(X[:1, :1], just), atol=1e-3, rtol=0)
        z = zero.clone().requires_grad_(True)
        lorentz_step(X, z).sum().backward()
        self.assertTrue(bool(torch.isfinite(z.grad).all()))
        self.assertGreater(z.grad.abs().sum().item(), 0.0)
        # the coordinates of a predicted point are clipped
        far = lorentz_step(1e6 * X, raw)
        self.assertLessEqual(far.abs().max().item(), 20.0)

    def test_bounded_and_tangent_coordinates(self):
        x = torch.randn(200, 3, generator=gen(1), dtype=torch.float64) * 3
        for limit in (0.9, math.pi):
            b = bounded(x, limit)
            self.assertLess(b.norm(dim=-1).max().item(), limit)
            torch.testing.assert_close(b.norm(dim=-1), limit * torch.tanh(x.norm(dim=-1) / limit))
            torch.testing.assert_close(F.normalize(b, dim=-1), F.normalize(x, dim=-1))
            torch.testing.assert_close(bounded(1e-4 * x, limit), 1e-4 * x, atol=0, rtol=1e-5)
        self.assertEqual(bounded(torch.zeros(2, 3), 0.9).abs().sum().item(), 0.0)
        X = torch.randn(10, 4, 3, generator=gen(2), dtype=torch.float64) * 2
        y = tangent_coordinates(X)
        self.assertEqual(tuple(y.shape), (10, 12))
        r = X.norm(dim=-1)
        torch.testing.assert_close(y.view(10, 4, 3).norm(dim=-1), math.sqrt(3.0) * torch.asinh(r))
        torch.testing.assert_close(F.normalize(y.view(10, 4, 3), dim=-1), F.normalize(X, dim=-1))
        small = 1e-3 * X  # the series near zero
        torch.testing.assert_close(tangent_coordinates(small), math.sqrt(3.0) * small.flatten(-2), atol=0, rtol=1e-4)

    def test_ananke_network(self):
        clf = self.fitted['ananke']
        model, xb = clf.model_, self.batch(clf, 6)
        self.assertIsInstance(model, LorentzCore)
        T, K = model.n_tokens, model.d_model // 4
        self.assertEqual((model.n_blocks, model.steps, model.radial_weight), (K, 4, 0.25))
        self.assertEqual((model.inp.in_features, model.head.out_features), (3 * K, 6 * K))
        self.assertTrue(bool((model.rates() >= 0.05).all()))
        new = LorentzCore(T, xb.size(-1))
        self.assertEqual(new.head.weight.abs().sum().item() + new.head.bias.abs().sum().item(), 0.0)
        torch.testing.assert_close(new.rates(), torch.full((2, 16), F.softplus(torch.tensor(0.5)).item() + 0.05))
        with torch.no_grad():
            X, z, y = model.encode(xb)
            self.assertEqual((tuple(X.shape), tuple(z.shape), tuple(y.shape)), ((6, T, K, 3), (6, T, K), (6, T, 3 * K)))
            # the lift of the paper's Eq. 4 to 6
            v = model.tokenizer(xb).view(6, T, K, 4)
            r0 = torch.sqrt(F.softplus(v[..., 0]).pow(2) + 1e-4)
            torch.testing.assert_close(X, 6.0 * torch.tanh(v[..., 1:] / 6.0) / r0.unsqueeze(-1))
            torch.testing.assert_close(z, torch.exp(-model.rates()[0]) * torch.log(r0))
            torch.testing.assert_close(y, tangent_coordinates(X))
            X_pred, z_pred = model.one_step(X, z, y)
            self.assertEqual((tuple(X_pred.shape), tuple(z_pred.shape)), ((6, T - 1, K, 3), (6, T - 1, K)))
            torch.testing.assert_close(z_pred, torch.exp(-model.rates()[1]) * z[:, :-1])
            # the untrained predictor leaves every point where it is
            X0, z0, y0 = new.encode(xb)
            torch.testing.assert_close(new.one_step(X0, z0, y0)[0], X0[:, :-1])
            # the prediction of a patch reads only the patches before it
            changed = xb.clone()
            changed[:, 4:] += 1.0
            Xc, zc, yc = model.encode(changed)
            torch.testing.assert_close(model.one_step(Xc, zc, yc)[0][:, :3], X_pred[:, :3])
            self.assertFalse(torch.allclose(model.one_step(Xc, zc, yc)[0][:, 4:], X_pred[:, 4:]))
            # the score is the loss of the one-step prediction, and the embedding has d_model numbers
            err, emb = model.multi_mask_errors(xb, None, torch.arange(1, T).unsqueeze(0))
            step = chordal(X_pred, X[:, 1:]).mean(-1) + 0.25 * (z_pred - z[:, 1:]).pow(2).mean(-1)
            torch.testing.assert_close(err[:, 0], step)
            torch.testing.assert_close(emb, torch.cat([y, z], dim=-1))
            self.assertEqual(emb.shape[-1], model.d_model)
            torch.testing.assert_close(model.token_embeddings(xb), emb)

    def test_ananke_rollout_and_loss(self):
        clf = self.fitted['ananke']
        model, xb = clf.model_, self.batch(clf, 6)
        T = model.n_tokens
        with torch.no_grad():
            X, z, y = model.encode(xb)
            X_pred, z_pred = model.one_step(X, z, y)
            step = model.state_loss(X_pred, z_pred, X[:, 1:], z[:, 1:])  # (6, T-1)
            # by hand: the last four patches, each predicted state replacing the observed one
            first = T - 5
            X_cur, z_cur, seen, total = X[:, first], z[:, first], y.clone(), 0.0
            for h in range(4):
                i = first + h
                X_cur = lorentz_step(X_cur, model.updates(seen)[:, i])
                z_cur = torch.exp(-model.rates()[1]) * z_cur
                total = total + model.state_loss(X_cur, z_cur, X[:, i + 1], z[:, i + 1]).mean() / 4
                if h == 0:  # the first step of the rollout is the one-step prediction
                    torch.testing.assert_close(X_cur, X_pred[:, i])
                seen[:, i + 1] = tangent_coordinates(X_cur)
            roll = model.rollout_loss(X, z, y)
            torch.testing.assert_close(roll, total)
            self.assertGreater(roll.item(), step[:, first:].mean().item())  # errors add up along a rollout
            # the recipe: half the one-step loss, half the rollout, the regulariser at 0.09 * 128 / B
            loss, l_step = self.loss('ananke', clf, xb)
            reg = sigreg_loss(y.transpose(0, 1), num_slices=clf.sigreg_slices, generator=gen()) + 0.5 * z.pow(2).mean()
            torch.testing.assert_close(loss, 0.5 * step.mean() + 0.5 * roll + 0.09 * 128 / 6 * reg)
            self.assertEqual(l_step.item(), step.mean().item())
        # with one step the rollout is the one-step prediction of the last patch
        short = LorentzCore(T, xb.size(-1), rollout=1)
        with torch.no_grad():
            short.head.weight.copy_(0.05 * torch.randn(short.head.weight.shape, generator=gen(1)))
            X, z, y = short.encode(xb)
            X_pred, z_pred = short.one_step(X, z, y)
            last = short.state_loss(X_pred[:, -1], z_pred[:, -1], X[:, -1], z[:, -1]).mean()
            torch.testing.assert_close(short.rollout_loss(X, z, y), last)


if __name__ == '__main__':
    unittest.main()
