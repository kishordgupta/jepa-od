"""Unit tests for the four versions of TSJEPAOD added after 0.11.0:
'rewm', 'migreg', 'apjepa' and 'phasejepa'."""

import math
import pickle
import unittest

import numpy as np
import torch
import torch.nn.functional as F
from pyod.utils.data import generate_ts_data
from sklearn.base import clone

from jepa_od import EXPERIMENTAL_VARIANTS, TSJEPAOD
from jepa_od._recipes import RECIPES
from jepa_od._regs import (
    anisotropic_loss,
    cross_quartic,
    epps_pulley,
    haar_rotations,
    migreg_loss,
    pair_sigreg,
    rotated_orthogonal_frame,
)
from jepa_od._sigreg import sigreg_loss
from jepa_od._variant_nets8 import (
    AnisotropicCore,
    BidirectionalCore,
    MIGRegCore,
    PhaseJEPACore,
    _StridedConv,
    default_subspace_dim,
)
from jepa_od.ts_jepa import _VARIANTS

FOUR = ('rewm', 'migreg', 'apjepa', 'phasejepa')
LEWM_NETS = ('rewm', 'migreg')  # the untrained network is that of 'lewm'
PAPER = dict(pred_score='paper')
STATE = dict(frac=1.0, epoch=0, n_epochs=1)


def gen(seed=0):
    return torch.Generator().manual_seed(seed)


class TestLateDecemberVersions(unittest.TestCase):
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

    def loss(self, name, det, xb, hp=None, seed=0, state=STATE):
        hp = det.variant_params_ if hp is None else hp
        return RECIPES[name].loss(det, det.model_, xb, None, None, gen(seed), state, hp)

    # ------------------------------------------------------------------
    def test_registry(self):
        self.assertEqual(_VARIANTS[43:47], FOUR)
        self.assertEqual(len(set(_VARIANTS)), len(_VARIANTS))
        for v in FOUR:
            recipe = RECIPES[v]
            self.assertIn('arXiv:2612.', recipe.__doc__, v)
            self.assertIn('Ours:', recipe.__doc__, v)
            self.assertFalse(recipe.masked, v)
            self.assertIsNone(recipe.ema_schedule, v)
            self.assertIsNone(recipe.ema_momentum, v)
            self.assertEqual(recipe.ema_pairs(self.fitted[v].model_), [], v)
            self.assertIn(v, EXPERIMENTAL_VARIANTS)
        # constants taken from the papers
        self.assertEqual(RECIPES['rewm'].params, dict(sigreg_weight=0.18, backward_weight=1.0))
        self.assertEqual(RECIPES['migreg'].params, dict(reg_weight=0.09, subspace_dim=None, n_bases=4))
        self.assertEqual(RECIPES['apjepa'].params, dict(reg_weight=0.01, pair_weight=1.0))
        p = RECIPES['phasejepa'].params
        self.assertEqual((p['pred_weight'], p['sigreg_weight']), (0.1, 0.9))
        self.assertEqual((p['freq_min'], p['freq_max'], p['max_gap']), (0.005, 0.2, 32))
        self.assertEqual((p['n_pairs'], p['curriculum'], p['pred_score']), (4, 0.5, 'error'))

    def test_scores(self):
        for v, params in [(v, None) for v in FOUR] + [('phasejepa', PAPER)]:
            for score in ('pred', 'embed', 'combined', 'window', 'multiscale'):
                clf = TSJEPAOD(variant=v, variant_params=params, **dict(self.kw, score=score)).fit(self.X_train)
                self.assertEqual(clf.decision_scores_.shape, (len(self.X_train),))
                self.assertTrue(np.isfinite(clf.decision_scores_).all(), (v, params, score))
                s = clf.decision_function(self.X_test)
                self.assertEqual(s.shape, (len(self.X_test),))
                self.assertTrue(np.isfinite(s).all(), (v, params, score))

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

    def test_untrained_is_lewm(self):
        kw = dict(self.kw, epochs=0)
        lewm = TSJEPAOD(**dict(kw, variant='lewm')).fit(self.X_train).decision_scores_
        for v in LEWM_NETS:
            np.testing.assert_array_equal(TSJEPAOD(**dict(kw, variant=v)).fit(self.X_train).decision_scores_, lewm, v)

    def test_masks_are_ignored(self):
        for v in FOUR:
            other = TSJEPAOD(variant=v, **dict(self.kw, mask_mode='forecast', mask_ratio=0.6)).fit(self.X_train)
            np.testing.assert_array_equal(other.decision_scores_, self.fitted[v].decision_scores_, err_msg=v)

    def test_variant_params(self):
        changes = dict(
            rewm=[dict(backward_weight=0.0), dict(sigreg_weight=0.09)],
            migreg=[dict(reg_weight=0.5), dict(subspace_dim=4), dict(n_bases=2)],
            apjepa=[dict(reg_weight=0.1), dict(pair_weight=0.0)],
            phasejepa=[dict(pred_weight=1.0), dict(max_gap=10), dict(n_pairs=1), dict(curriculum=0.0), PAPER],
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
            ('migreg', dict(subspace_dim=5)),  # does not divide the embedding
            ('migreg', dict(n_bases=0)),
            ('phasejepa', dict(pred_score='norm')),
            ('phasejepa', dict(freq_min=0.0)),
            ('phasejepa', dict(max_gap=0)),
            ('phasejepa', dict(n_pairs=0)),
        ):
            with self.assertRaises(ValueError, msg=(v, bad)):
                TSJEPAOD(variant=v, variant_params=bad, **self.kw).fit(self.X_train)

    def test_training_lowers_the_loss(self):
        for v in FOUR:
            trained = TSJEPAOD(variant=v, **dict(self.kw, epochs=8)).fit(self.X_train)
            untrained = TSJEPAOD(variant=v, **dict(self.kw, epochs=0)).fit(self.X_train)
            xb = self.batch(trained, 256)
            with torch.no_grad():
                after, before = self.loss(v, trained, xb)[0], self.loss(v, untrained, xb)[0]
            self.assertLess(after.item(), before.item(), v)

    # ------------------------------------------------------------------ rewm
    def test_rewm_loss_and_directions(self):
        clf, xb = self.fitted['rewm'], self.batch(self.fitted['rewm'])
        lewm = RECIPES['lewm']
        with torch.no_grad():
            forward_only = self.loss('rewm', clf, xb, dict(sigreg_weight=0.1, backward_weight=0.0))
            as_lewm = lewm.loss(clf, clf.model_, xb, None, None, gen(), STATE, lewm.params)
            full = self.loss('rewm', clf, xb)
        self.assertEqual([u.item() for u in forward_only], [u.item() for u in as_lewm])
        self.assertEqual(full[1].item(), as_lewm[1].item())  # the second value is the forward loss alone
        # each direction embedding is trained by its own task only
        model = clf.model_
        self.assertEqual(tuple(model.direction.shape), (2, model.d_model))
        self.assertFalse(torch.equal(model.direction[0], model.direction[1]))
        pred, target, reg, _ = model(xb)
        (grad,) = torch.autograd.grad(F.mse_loss(pred, target), model.direction, retain_graph=True)
        self.assertGreater(grad[0].abs().sum().item(), 0.0)
        self.assertEqual(grad[1].abs().sum().item(), 0.0)
        back, earlier = model.predict_previous(reg[0])
        (grad,) = torch.autograd.grad(F.mse_loss(back, earlier), model.direction)
        self.assertEqual(grad[0].abs().sum().item(), 0.0)
        self.assertGreater(grad[1].abs().sum().item(), 0.0)
        # a new network starts as that of 'lewm'
        self.assertEqual(BidirectionalCore(8, 15, d_model=16, n_heads=2, n_layers=1).direction.abs().sum().item(), 0.0)

    def test_rewm_backward_order(self):
        model, xb = self.fitted['rewm'].model_, self.batch(self.fitted['rewm'], 4)
        T = model.n_tokens
        with torch.no_grad():
            z = model.tokenizer(xb)
            back, earlier = model.predict_previous(z)
            self.assertEqual(tuple(back.shape), (4, T - 1, model.d_model))
            # the targets are the patches T-2 .. 0
            torch.testing.assert_close(earlier, z.flip(1)[:, 1:])
            # the prediction of patch t reads only the patches after it
            for t in range(T - 1):
                changed = z.clone()
                changed[:, : t + 1] += 1.0
                other, _ = model.predict_previous(changed)
                torch.testing.assert_close(other[:, : T - 1 - t], back[:, : T - 1 - t])
                if t > 0:
                    self.assertFalse(torch.allclose(other[:, T - 1 - t :], back[:, T - 1 - t :]))
            # the forward task reads only the patches before
            pred = model(xb)[0]
            changed = xb.clone()
            changed[:, 4:] += 1.0
            torch.testing.assert_close(model(changed)[0][:, :3], pred[:, :3])

    # ------------------------------------------------------------------ migreg
    def test_epps_pulley_is_the_statistic_of_sigreg(self):
        z = torch.randn(3, 50, 6, generator=gen(1))
        a = torch.randn(6, 9, generator=gen(2))
        a = a / a.norm(dim=0, keepdim=True)
        torch.testing.assert_close(epps_pulley(z @ a), sigreg_loss(z, num_slices=9, generator=gen(2)))

    def test_haar_rotations(self):
        for d in (1, 2, 5):
            h = haar_rotations(200, d, gen(d))
            self.assertEqual(tuple(h.shape), (200, d, d))
            torch.testing.assert_close(h @ h.transpose(1, 2), torch.eye(d).expand(200, d, d), atol=1e-5, rtol=0)
            torch.testing.assert_close(torch.linalg.det(h), torch.ones(200), atol=1e-4, rtol=0)
        h = haar_rotations(4000, 3, gen(0))
        self.assertLess(h.mean(0).abs().max().item(), 0.05)  # no preferred direction
        torch.testing.assert_close(haar_rotations(5, 4, gen(7)), haar_rotations(5, 4, gen(7)))

    def test_rotated_orthogonal_frame(self):
        for d in (1, 2, 6, 8):
            frame = rotated_orthogonal_frame(d)
            self.assertEqual((tuple(frame.shape), frame.dtype), ((d, 4 * d), torch.float64))
            bases = torch.stack(frame.split(d, dim=1))
            eye = torch.eye(d, dtype=torch.float64)
            torch.testing.assert_close(bases[0], eye)
            for b in bases:  # every basis is orthonormal, so the frame is tight
                torch.testing.assert_close(b.T @ b, eye, atol=1e-9, rtol=0)
            torch.testing.assert_close(frame @ frame.T, 4 * eye, atol=1e-9, rtol=0)
            start = torch.stack(rotated_orthogonal_frame(d, max_iter=0).split(d, dim=1))
            self.assertLessEqual(cross_quartic(bases).item(), cross_quartic(start).item() + 1e-12)
            self.assertIs(rotated_orthogonal_frame(d), frame)  # built once
        # the second stage lowers the alignment of the bases that the first one chose
        greedy = torch.stack(rotated_orthogonal_frame(8, max_iter=0).split(8, dim=1))
        final = torch.stack(rotated_orthogonal_frame(8).split(8, dim=1))
        self.assertLess(cross_quartic(final).item(), 0.9 * cross_quartic(greedy).item())
        # bases that coincide are aligned most, d per pair
        same = torch.eye(5, dtype=torch.float64).expand(3, 5, 5)
        self.assertAlmostEqual(cross_quartic(same).item(), 5.0)
        self.assertEqual(tuple(rotated_orthogonal_frame(6, n_bases=2).shape), (6, 12))

    def test_migreg_subspaces(self):
        self.assertEqual([default_subspace_dim(d) for d in (64, 16, 48, 30, 100, 7, 4)], [8, 8, 8, 6, 5, 7, 4])
        model = self.fitted['migreg'].model_
        D = model.d_model
        self.assertEqual(tuple(model.subspaces.shape), (D // 8, 8, D))
        self.assertEqual(tuple(model.frame.shape), (8, 32))
        rows = model.subspaces.reshape(D, D)  # the blocks do not overlap and fill the space
        torch.testing.assert_close(rows @ rows.T, torch.eye(D), atol=1e-5, rtol=0)
        torch.testing.assert_close(rows.T @ rows, torch.eye(D), atol=1e-5, rtol=0)
        self.assertNotIn('subspaces', dict(model.named_parameters()))
        self.assertNotIn('frame', dict(model.named_parameters()))
        other = MIGRegCore(8, 15, subspace_dim=4, n_bases=2, seed=5, d_model=16, n_heads=2, n_layers=1)
        self.assertEqual((tuple(other.subspaces.shape), tuple(other.frame.shape)), ((4, 4, 16), (4, 8)))
        again = MIGRegCore(8, 15, subspace_dim=4, n_bases=2, seed=5, d_model=16, n_heads=2, n_layers=1)
        torch.testing.assert_close(again.subspaces, other.subspaces)
        self.assertFalse(
            torch.allclose(
                MIGRegCore(8, 15, subspace_dim=4, seed=6, d_model=16).subspaces[0, 0, :4], other.subspaces[0, 0, :4]
            )
        )

    def test_migreg_loss(self):
        model = self.fitted['migreg'].model_
        D = model.d_model
        normal = torch.randn(2, 400, D, generator=gen(3))
        low = migreg_loss(normal, model.subspaces, model.frame, gen(0)).item()
        self.assertLess(low, 2.0)
        self.assertGreater(migreg_loss(0.05 * normal, model.subspaces, model.frame, gen(0)).item(), 20 * low)
        self.assertGreater(migreg_loss(normal.abs(), model.subspaces, model.frame, gen(0)).item(), 5 * low)
        # one number, the same for the same generator, and it follows the draw of the rotations
        a = migreg_loss(normal, model.subspaces, model.frame, gen(1))
        self.assertEqual(a.dim(), 0)
        self.assertEqual(a.item(), migreg_loss(normal, model.subspaces, model.frame, gen(1)).item())
        self.assertNotEqual(a.item(), low)
        # it is the Epps-Pulley statistic along the frame, turned in every subspace
        k, d, _ = model.subspaces.shape
        turned = haar_rotations(k, d, gen(1)) @ model.frame
        directions = torch.cat([model.subspaces[i].T @ turned[i] for i in range(k)], dim=1)
        self.assertEqual(directions.shape[1], 4 * D)
        torch.testing.assert_close(directions.norm(dim=0), torch.ones(4 * D), atol=1e-5, rtol=0)
        torch.testing.assert_close(a, epps_pulley(normal @ directions))
        # the recipe uses it at the paper's weight, per patch position
        clf, xb = self.fitted['migreg'], self.batch(self.fitted['migreg'])
        with torch.no_grad():
            loss, l_pred = self.loss('migreg', clf, xb)
            pred, target, reg, _ = clf.model_(xb)
            expected = F.mse_loss(pred, target) + 0.09 * migreg_loss(
                reg[0].transpose(0, 1), clf.model_.subspaces, clf.model_.frame, gen()
            )
        torch.testing.assert_close(loss, expected)
        self.assertEqual(l_pred.item(), F.mse_loss(pred, target).item())

    # ------------------------------------------------------------------ apjepa
    def test_anisotropic_loss(self):
        y = torch.randn(20000, 6, generator=gen(1))
        rho = torch.tensor([0.9, 0.5, 0.0, -0.4, 0.99, 0.2])
        y_next = rho * y + (1 - rho**2).sqrt() * torch.randn(20000, 6, generator=gen(2))
        loss, r = anisotropic_loss(y, y_next)
        torch.testing.assert_close(r, (y * y_next).mean(0) / y.pow(2).mean(0))
        torch.testing.assert_close(r, rho, atol=0.03, rtol=0)
        # it is the squared error that the diagonal predictor leaves, and no other coefficients leave less
        torch.testing.assert_close(loss, (y_next - r * y).pow(2).mean(0).sum())
        for shift in (0.05, -0.05):
            self.assertGreater((y_next - (r + shift) * y).pow(2).mean(0).sum().item(), loss.item())
        self.assertTrue(torch.isfinite(anisotropic_loss(torch.zeros(4, 3), torch.ones(4, 3))[0]))

    def test_pair_sigreg(self):
        n, d = 4000, 4
        y = torch.randn(n, d, generator=gen(1))
        noise = torch.randn(n, d, generator=gen(2))
        joint = 0.6 * y + 0.8 * noise  # jointly Gaussian with y, unit variance
        sign = torch.where(torch.rand(n, 1, generator=gen(3)) < 0.5, -1.0, 1.0)
        mixed = sign * y  # Gaussian at each time, but the pair is not jointly Gaussian
        both = [pair_sigreg(y, other, generator=gen(0)).item() for other in (joint, mixed)]
        moments = [pair_sigreg(y, other, pair_weight=0.0, generator=gen(0)).item() for other in (joint, mixed)]
        self.assertLess(both[0], 0.1)
        self.assertLess(abs(moments[0] - moments[1]), 0.05)  # the moments do not tell the two apart
        self.assertGreater(both[1] - moments[1], 10 * (both[0] - moments[0]))  # the joint test does
        # the moment terms: a mean and a wrong scale are both counted
        self.assertGreater(pair_sigreg(y + 1.0, joint, pair_weight=0.0).item(), moments[0] + 0.9 * d)
        collapsed = pair_sigreg(1e-3 * y, 1e-3 * joint, generator=gen(0)).item()
        self.assertAlmostEqual(collapsed, 2 * d, delta=0.05)
        self.assertEqual(pair_sigreg(y[:1], joint[:1]).item(), 0.0)

    def test_apjepa_network_and_score(self):
        clf = self.fitted['apjepa']
        model, xb = clf.model_, self.batch(clf)
        self.assertIsInstance(model, AnisotropicCore)
        self.assertEqual(
            sorted(n for n, _ in model.named_parameters()),
            ['tokenizer.0.bias', 'tokenizer.0.weight', 'tokenizer.2.bias', 'tokenizer.2.weight'],
        )
        with torch.no_grad():
            y, y_next, z = model(xb)
            torch.testing.assert_close(y, z[:, :-1])
            torch.testing.assert_close(y_next, z[:, 1:])
            torch.testing.assert_close(model.token_embeddings(xb), z)
            ctx, tgt = model.eval_mask_set()
            self.assertEqual(tgt.tolist(), [list(range(1, model.n_tokens))])
            err, h = model.multi_mask_errors(xb, ctx, tgt)
            torch.testing.assert_close(err[:, 0], (z[:, 1:] - model.coef * z[:, :-1]).pow(2).mean(-1))
            torch.testing.assert_close(h, z)
            # the loss: the mean over the coordinates of Eq. 7, plus PairSIGReg at the paper's weight
            loss, l_pred = self.loss('apjepa', clf, xb)
            a, b = y.reshape(-1, y.size(-1)), y_next.reshape(-1, y.size(-1))
            torch.testing.assert_close(l_pred, anisotropic_loss(a, b)[0] / y.size(-1))
            torch.testing.assert_close(loss, l_pred + 0.01 * pair_sigreg(a, b, 1.0, clf.sigreg_slices, generator=gen()))
        # the coefficients of the scores are the closed form on the training windows (the loader leaves out
        # the last, incomplete batch)
        W = clf._windows((self.X_train - clf.X_mean_) / clf.X_std_, clf.window_size, 2)
        with torch.no_grad():
            y, y_next, _ = model(torch.from_numpy(clf._to_patches(W)))
        a, b = y.reshape(-1, y.size(-1)).double(), y_next.reshape(-1, y.size(-1)).double()
        torch.testing.assert_close(model.coef.double(), (a * b).sum(0) / a.pow(2).sum(0), atol=0.03, rtol=0)
        self.assertGreater(model.coef.abs().max().item(), 0.0)
        # the sizes of the Transformer are not used
        other = TSJEPAOD(variant='apjepa', **dict(self.kw, n_layers=1, n_heads=2, dropout=0.1)).fit(self.X_train)
        np.testing.assert_array_equal(other.decision_scores_, clf.decision_scores_)

    # ------------------------------------------------------------------ phasejepa
    def test_strided_convolution(self):
        conv = _StridedConv(3, 5)
        for length in (1, 2, 5, 10):
            x = torch.randn(4, length, 3, generator=gen(length))
            weight = conv.linear.weight.view(5, 3, 3)  # (out, in, kernel)
            expected = F.conv1d(x.transpose(1, 2), weight, conv.linear.bias, stride=2, padding=1).transpose(1, 2)
            self.assertEqual(expected.shape[1], -(-length // 2))
            torch.testing.assert_close(conv(x), expected, atol=1e-5, rtol=0)

    def test_phase_network(self):
        net = PhaseJEPACore(8, 5, 3)
        self.assertEqual((net.n_modes, net.d_model), (32, 64))  # the paper's 32 modes and 64 hidden units
        freq = net.omega.detach() / (2 * math.pi)
        self.assertAlmostEqual(freq[0].item(), 0.005, places=6)
        self.assertAlmostEqual(freq[-1].item(), 0.2, places=6)
        step = torch.full((31,), (0.2 / 0.005) ** (1 / 31))  # log-spaced
        torch.testing.assert_close(freq[1:] / freq[:-1], step, atol=0, rtol=1e-4)
        self.assertEqual(net.score_gaps, (1, 2, 3, 4, 5, 6))  # up to 32 timestamps
        self.assertEqual(PhaseJEPACore(10, 10, 1).score_gaps, (1, 2, 3))
        self.assertEqual(PhaseJEPACore(4, 50, 1).score_gaps, (1,))  # at least the patch before
        self.assertEqual(PhaseJEPACore(2, 5, 1).max_gap, 5)
        self.assertEqual(PhaseJEPACore(8, 5, 1, d_model=16).n_modes, 8)
        with torch.no_grad():
            # the predictor is a rotation: it keeps the modulus, composes, and has no weights but the frequencies
            z = torch.randn(2, 3, 32, 2, generator=gen(1))
            a, b = torch.tensor(3.0), torch.tensor(11.0)
            torch.testing.assert_close(net.rotate(z, a).pow(2).sum(-1), z.pow(2).sum(-1), atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(net.rotate(net.rotate(z, a), b), net.rotate(z, a + b), atol=1e-4, rtol=0)
            torch.testing.assert_close(net.rotate(z, torch.tensor(0.0)), z)
            angle = net.omega * 3.0
            torch.testing.assert_close(net.rotate(z, a)[..., 0], z[..., 0] * angle.cos() - z[..., 1] * angle.sin())
            # one encoder for all channels: the latents of a channel do not depend on the others
            x = torch.randn(4, 8, 15, generator=gen(2))
            lat = net.latents(x)
            self.assertEqual(tuple(lat.shape), (4, 8, 3, 32, 2))
            window = x.view(4, 40, 3)
            torch.testing.assert_close(lat[:, 2, 1], net.encode(window[:, 10:15, 1]), atol=1e-6, rtol=0)
            changed = window.clone()
            changed[:, :, 0] += 1.0
            other = net.latents(changed.reshape(4, 8, 15))
            torch.testing.assert_close(other[:, :, 1:], lat[:, :, 1:])
            self.assertFalse(torch.allclose(other[:, :, 0], lat[:, :, 0]))
            # the embedding of a patch: the moduli, averaged over the channels
            torch.testing.assert_close(net.token_embeddings(x), lat.pow(2).sum(-1).sqrt().mean(2))

    def test_phase_pairs(self):
        net = PhaseJEPACore(8, 5, 2)
        # a series that counts the timestamps, and an encoder that returns the first value of a stretch
        ramp = torch.arange(40.0).view(1, 40, 1).expand(6, 40, 2).reshape(6, 8, 10)
        net.encode = lambda w: w[..., :1, None].expand(*w.shape[:-1], net.n_modes, 2)
        for limit, top in ((1, 1), (7, 7), (100, 32)):
            with torch.no_grad():
                pred, later, earlier = net.training_pairs(ramp, 50, limit, gen(limit))
            self.assertEqual(tuple(later.shape), (50, 6, 2, 32, 2))
            tau = (later - earlier)[..., 0, 0]
            torch.testing.assert_close(tau[:, :, 0], tau[:, :, 1])  # the channels of a pair share the gap
            self.assertEqual((tau.min().item(), tau.max().item()), (1.0, float(top)))
            start = earlier[..., 0, 0]
            self.assertGreaterEqual(start.min().item(), 0.0)
            self.assertLessEqual((start + tau).max().item(), 35.0)  # the later stretch ends inside the window
            if top > 1:
                self.assertGreater(len(tau.unique()), min(top, 5) - 1)
            with torch.no_grad():
                torch.testing.assert_close(pred, net.rotate(earlier, tau[:, :, :1]))
        picked = PhaseJEPACore.one_channel(later, gen(0))
        self.assertEqual(tuple(picked.shape), (300, 64))
        flat = later.reshape(300, 2, 64)
        self.assertTrue(all((row == flat[i, 0]).all() or (row == flat[i, 1]).all() for i, row in enumerate(picked)))

    def test_phase_scores(self):
        net = PhaseJEPACore(8, 5, 2)
        with torch.no_grad():
            # latents that turn exactly as the predictor says are predicted without error
            t = 5.0 * torch.arange(8.0)
            angle = net.omega * t.view(1, 8, 1, 1)
            z = torch.stack([angle.cos(), angle.sin()], dim=-1).expand(3, 8, 2, 32, 2).contiguous()
            torch.testing.assert_close(net.gap_errors(z), torch.zeros(3, 7), atol=1e-6, rtol=0)
            # a patch that breaks the turn raises its own error and that of the patches predicted from it
            broken = z.clone()
            broken[:, 4] = -broken[:, 4]
            err = net.gap_errors(broken)
            self.assertEqual(tuple(err.shape), (3, 7))
            self.assertGreater(err[:, 3].min().item(), 1.0)  # patch 4
            torch.testing.assert_close(err[:, :3], torch.zeros(3, 3), atol=1e-6, rtol=0)
            # patch 1 has one gap, patch 2 two: the error is the mean over the gaps there are
            z = torch.randn(3, 8, 2, 32, 2, generator=gen(4))
            err = net.gap_errors(z)
            one = (net.rotate(z[:, 0], torch.tensor(5.0)) - z[:, 1]).pow(2).sum(-1).mean(dim=(-2, -1))
            two = (net.rotate(z[:, 0], torch.tensor(10.0)) - z[:, 2]).pow(2).sum(-1).mean(dim=(-2, -1))
            near = (net.rotate(z[:, 1], torch.tensor(5.0)) - z[:, 2]).pow(2).sum(-1).mean(dim=(-2, -1))
            torch.testing.assert_close(err[:, 0], one)
            torch.testing.assert_close(err[:, 1], 0.5 * (two + near))
            torch.testing.assert_close(net.squared_norms(z), z.pow(2).sum(dim=(2, 3, 4)))
        # the score of the detector
        clf, paper = self.fitted['phasejepa'], TSJEPAOD(variant='phasejepa', variant_params=PAPER, **self.kw)
        paper.fit(self.X_train)
        xb = self.batch(clf)
        ctx, tgt = clf.model_.eval_mask_set()
        with torch.no_grad():
            lat = clf.model_.latents(xb)
            err, h = clf.model_.multi_mask_errors(xb, ctx, tgt)
            torch.testing.assert_close(err[:, 0], clf.model_.gap_errors(lat))
            torch.testing.assert_close(h, clf.model_.moduli(lat))
            self.assertEqual(clf.model_.score_stats.tolist(), [0.0, 1.0, 0.0, 1.0])  # not needed for 'error'
            # the same training, and both terms of the paper's score, each standardised
            for (name, p), (_, q) in zip(clf.model_.named_parameters(), paper.model_.named_parameters()):
                torch.testing.assert_close(p, q, msg=name)
            e_mean, e_std, n_mean, n_std = paper.model_.score_stats.tolist()
            self.assertGreater(min(e_mean, e_std, n_mean, n_std), 0.0)
            both, _ = paper.model_.multi_mask_errors(xb, ctx, tgt)
            expected = (clf.model_.gap_errors(lat) - e_mean) / e_std
            expected = expected + (clf.model_.squared_norms(lat)[:, 1:] - n_mean) / n_std
            torch.testing.assert_close(both[:, 0], expected, atol=1e-4, rtol=1e-4)
        self.assertFalse(np.allclose(paper.decision_scores_, clf.decision_scores_))
        # windows are scored a few at a time: the same numbers whatever the size of a pass
        for model in (clf.model_, paper.model_):
            whole = model.multi_mask_errors(xb, ctx, tgt)
            self.assertEqual(tuple(whole[0].shape), (len(xb), 1, model.n_tokens - 1))
            size, model.max_sequences = model.max_sequences, 5 * model.n_tokens * model.n_channels
            try:
                parts = model.multi_mask_errors(xb, ctx, tgt)
                torch.testing.assert_close(model.token_embeddings(xb), whole[1], atol=1e-6, rtol=0)
            finally:
                model.max_sequences = size
            torch.testing.assert_close(parts[0], whole[0], atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(parts[1], whole[1], atol=1e-6, rtol=0)
        # the moments of the norm: its mean over the training windows, and sqrt(2 tr(M^2)) of its matched law
        W = clf._windows((self.X_train - clf.X_mean_) / clf.X_std_, clf.window_size, 2)
        with torch.no_grad():
            flat = paper.model_.latents(torch.from_numpy(clf._to_patches(W))).flatten(2).reshape(-1, 3 * 64).double()
        self.assertAlmostEqual(n_mean, flat.pow(2).sum(-1).mean().item(), delta=0.02 * n_mean)
        second = flat.T @ flat / len(flat)
        self.assertAlmostEqual(n_std, math.sqrt(2.0 * second.pow(2).sum().item()), delta=0.1 * n_std)

    def test_phase_loss(self):
        clf, xb = self.fitted['phasejepa'], self.batch(self.fitted['phasejepa'])
        model = clf.model_
        with torch.no_grad():
            loss, l_pred = self.loss('phasejepa', clf, xb)
            g = gen()
            pred, later, earlier = model.training_pairs(xb, 4, model.max_gap, g)
            sample = torch.cat([model.one_channel(earlier, g), model.one_channel(later, g)])
            self.assertEqual(tuple(sample.shape), (2 * 4 * len(xb), 64))
            reg = sigreg_loss(sample, num_slices=clf.sigreg_slices, generator=g) / len(sample)
            torch.testing.assert_close(l_pred, (pred - later).pow(2).sum(-1).mean())
            torch.testing.assert_close(loss, 0.1 * l_pred + 0.9 * reg)
            # the curriculum: at the start of training only the smallest gap is drawn
            first = self.loss('phasejepa', clf, xb, state=dict(frac=0.0, epoch=0, n_epochs=1))[1]
            g = gen()
            pred, later, _ = model.training_pairs(xb, 4, 1, g)
            torch.testing.assert_close(first, (pred - later).pow(2).sum(-1).mean())
            # without a curriculum the largest gap is there from the first step
            off = dict(clf.variant_params_, curriculum=0.0)
            torch.testing.assert_close(
                self.loss('phasejepa', clf, xb, off, state=dict(frac=0.0, epoch=0, n_epochs=1))[1], l_pred
            )

    def test_phase_learns_a_tone(self):
        t = np.arange(4000)
        rng = np.random.RandomState(0)
        X = np.cos(2 * np.pi * 0.031 * t)[:, None] + 0.05 * rng.randn(4000, 1)
        errors = []
        for epochs in (0, 60):
            clf = TSJEPAOD(variant='phasejepa', epochs=epochs, random_state=0).fit(X)
            model = clf.model_
            W = clf._windows((X - clf.X_mean_) / clf.X_std_, clf.window_size, 7)
            with torch.no_grad():
                z = model.latents(torch.from_numpy(clf._to_patches(W)[:200]))
                err = (model.rotate(z[:, :-1], torch.tensor(10.0)) - z[:, 1:]).pow(2).sum(-1).mean(dim=(0, 1, 2))
                errors.append((err / (2 * z.pow(2).sum(-1).mean(dim=(0, 1, 2)))).median().item())
        # relative to predicting a latent by an unrelated one, the error of most modes falls far below the start
        self.assertGreater(errors[0], 0.5)
        self.assertLess(errors[1], 0.3)
        self.assertLess(errors[1], 0.5 * errors[0])


if __name__ == '__main__':
    unittest.main()
