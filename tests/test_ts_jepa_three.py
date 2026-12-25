"""Unit tests for the three versions of TSJEPAOD added after 0.8.0:
'midjepa', 'dpc' and 'scorejepa'."""

import pickle
import unittest

import numpy as np
import torch
import torch.nn.functional as F
from pyod.utils.data import generate_ts_data
from sklearn.base import clone

from jepa_od import EXPERIMENTAL_VARIANTS, TSJEPAOD
from jepa_od._recipes import RECIPES
from jepa_od._recipes4 import mixed_levels, shifted_logit_normal, velocity_loss
from jepa_od._variant_nets4 import DPCCore, MidJEPACore, ScoreJEPACore, scalar_embedding
from jepa_od.ts_jepa import _VARIANTS

THREE = ('midjepa', 'dpc', 'scorejepa')
CAUSAL = dict(d_model=16, n_heads=2, n_layers=1)


def latent_loss(det, xb, draws=8):
    """Mean latent loss of a batch over ``draws`` calls with fixed random draws."""
    recipe = RECIPES[det.variant]
    gen = torch.Generator().manual_seed(0)
    state = dict(frac=1.0, epoch=0, n_epochs=1)
    det.model_.eval()
    with torch.no_grad():
        values = [
            recipe.loss(det, det.model_, xb, None, None, gen, state, det.variant_params_)[1].item()
            for _ in range(draws)
        ]
    return float(np.mean(values))


def algorithm_s1(net, z):
    """The midpoints of the whole window by the recursion of the paper's
    Algorithm S1, node by node: {patch index: predicted embedding}."""
    out = {}

    def visit(left, right, u, v):
        if right - left == 1:
            return
        m = left + (right - left) // 2
        w = net.mid(u, v)
        out[m] = w
        visit(left, m, u, w)
        visit(m, right, w, v)

    visit(0, net.n_tokens - 1, z[:, 0], z[:, -1])
    return out


class TestThreeVersions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X_train, cls.X_test, cls.y_train, cls.y_test = generate_ts_data(
            n_train=1500, n_test=600, n_channels=3, contamination=0.05, anomaly_type='both', random_state=1
        )
        cls.kw = dict(window_size=40, patch_len=5, epochs=3, score='pred', random_state=3, verbose=0)
        cls.fitted = {v: TSJEPAOD(variant=v, **cls.kw).fit(cls.X_train) for v in THREE}

    def test_registry(self):
        self.assertEqual(_VARIANTS[34:37], THREE)
        self.assertEqual(len(set(_VARIANTS)), len(_VARIANTS))
        for v in THREE:
            recipe = RECIPES[v]
            self.assertIn('arXiv:261', recipe.__doc__, v)
            self.assertIn('Ours:', recipe.__doc__, v)
            self.assertFalse(recipe.masked, v)
            self.assertEqual(recipe.ema_schedule is not None, v == 'scorejepa')
            self.assertIn(v, EXPERIMENTAL_VARIANTS)
        # constants taken from the papers
        self.assertEqual(RECIPES['midjepa'].params['sigreg_weight'], 0.09)
        self.assertEqual(RECIPES['dpc'].params['noise_shift'], 13.0)
        self.assertEqual((RECIPES['dpc'].params['latent_weight'], RECIPES['dpc'].params['skip_weight']), (1.0, 1.0))
        sj = RECIPES['scorejepa']
        self.assertEqual((sj.ema_momentum, sj.ema_schedule), (0.999, 'fixed'))
        self.assertEqual((sj.params['n_levels'], sj.params['beta']), (1000, (1e-4, 0.02)))
        self.assertEqual((sj.params['max_context'], sj.params['max_horizon']), (3, 5))
        self.assertEqual((sj.params['high_from'], sj.params['high_share']), (0.7, 0.5))
        self.assertEqual(sj.params['score_levels'], (500, 800))

    def test_scores(self):
        for v, clf in self.fitted.items():
            self.assertEqual(clf.decision_scores_.shape, (len(self.X_train),))
            self.assertTrue(np.isfinite(clf.decision_scores_).all(), v)
            for score in ('pred', 'embed', 'combined', 'window', 'multiscale'):
                other = TSJEPAOD(variant=v, **dict(self.kw, score=score)).fit(self.X_train)
                s = other.decision_function(self.X_test)
                self.assertEqual(s.shape, (len(self.X_test),))
                self.assertTrue(np.isfinite(s).all(), (v, score))

    def test_deterministic_clone_pickle(self):
        for v in THREE:
            again = TSJEPAOD(variant=v, **self.kw).fit(self.X_train)
            np.testing.assert_array_equal(again.decision_scores_, self.fitted[v].decision_scores_, v)
            self.assertEqual(clone(self.fitted[v]).get_params()['variant'], v)
            first = self.fitted[v].decision_function(self.X_test)
            np.testing.assert_array_equal(self.fitted[v].decision_function(self.X_test), first, v)
            loaded = pickle.loads(pickle.dumps(self.fitted[v]))
            np.testing.assert_array_equal(loaded.decision_function(self.X_test), first, v)

    def test_untrained_univariate_small_windows(self):
        for v in THREE:
            raw = TSJEPAOD(variant=v, **dict(self.kw, epochs=0)).fit(self.X_train)
            self.assertTrue(np.isfinite(raw.decision_scores_).all(), v)
            self.assertFalse(np.allclose(raw.decision_scores_, self.fitted[v].decision_scores_), v)
            uni = TSJEPAOD(variant=v, **dict(self.kw, epochs=1)).fit(self.X_train[:, 0])
            self.assertTrue(np.isfinite(uni.decision_scores_).all(), v)
            small = TSJEPAOD(variant=v, window_size=15, patch_len=5, epochs=1, random_state=0).fit(self.X_train[:400])
            self.assertTrue(np.isfinite(small.decision_scores_).all(), v)
        # two patches: the two versions that predict the next patch run,
        # a window without a middle patch is refused
        for v in ('dpc', 'scorejepa'):
            two = TSJEPAOD(variant=v, window_size=10, patch_len=5, epochs=1, random_state=0).fit(self.X_train[:400])
            self.assertTrue(np.isfinite(two.decision_scores_).all(), v)
        with self.assertRaises(ValueError):
            TSJEPAOD(variant='midjepa', window_size=10, patch_len=5, epochs=1).fit(self.X_train[:400])

    def test_no_shared_untrained_network(self):
        kw = dict(self.kw, epochs=0)
        lewm = TSJEPAOD(variant='lewm', **kw).fit(self.X_train).decision_scores_
        raw = [TSJEPAOD(variant=v, **kw).fit(self.X_train).decision_scores_ for v in THREE]
        for v, s in zip(THREE, raw):
            self.assertFalse(np.allclose(s, lewm), v)
        self.assertFalse(np.allclose(raw[0], raw[1]))
        self.assertFalse(np.allclose(raw[1], raw[2]))

    def test_the_mask_is_ignored(self):
        for v in THREE:
            other = TSJEPAOD(variant=v, **dict(self.kw, mask_mode='forecast', mask_ratio=0.6)).fit(self.X_train)
            np.testing.assert_array_equal(other.decision_scores_, self.fitted[v].decision_scores_, v)

    def test_variant_params(self):
        clf = TSJEPAOD(variant='dpc', variant_params=dict(skip_weight=0.0), **self.kw).fit(self.X_train)
        self.assertEqual(clf.variant_params_['skip_weight'], 0.0)
        self.assertEqual(clf.variant_params_['noise_shift'], 13.0)
        self.assertFalse(np.allclose(clf.decision_scores_, self.fitted['dpc'].decision_scores_))
        one = TSJEPAOD(variant='scorejepa', variant_params=dict(score_levels=(800,)), **self.kw).fit(self.X_train)
        self.assertEqual(one.model_.score_levels.tolist(), [800])
        self.assertFalse(np.allclose(one.decision_scores_, self.fitted['scorejepa'].decision_scores_))
        with self.assertRaises(ValueError):
            TSJEPAOD(variant='midjepa', variant_params=dict(action_weight=1.0), **self.kw).fit(self.X_train)

    def test_training_lowers_the_loss(self):
        """The latent loss of a batch of training windows, with the same
        random draws, before and after training."""
        for v in THREE:
            clf = self.fitted[v]
            raw = TSJEPAOD(variant=v, **dict(self.kw, epochs=0)).fit(self.X_train)
            W = clf._windows((self.X_train - clf.X_mean_) / clf.X_std_, 40, 5)
            xb = torch.from_numpy(clf._to_patches(W)[:128])
            losses = [latent_loss(det, xb) for det in (raw, clf)]
            if v == 'midjepa':
                # SIGReg spreads the embeddings out, and the squared error
                # grows with their scale: compare it with their variance
                for i, det in enumerate((raw, clf)):
                    z = det.model_.token_embeddings(xb)
                    losses[i] /= z.reshape(-1, z.size(-1)).var(0).mean().item()
            self.assertLess(losses[1], losses[0], v)

    # ------------------------------------------------------------------
    def test_midpoint_tree(self):
        torch.manual_seed(0)
        for T in (3, 4, 7, 8, 10):
            net = MidJEPACore(n_tokens=T, in_dim=6, d_model=8).eval()
            x = torch.randn(2, T, 6)
            levels, z = net(x)
            # every patch between the two ends is a midpoint exactly once
            idx = torch.cat([i for i, _ in levels]).tolist()
            self.assertEqual(sorted(idx), list(range(1, T - 1)))
            self.assertEqual(net.eval_mask_set()[1].tolist(), [list(range(1, T - 1))])

            want = algorithm_s1(net, z)
            for i, w in levels:
                for j, m in enumerate(i.tolist()):
                    self.assertTrue(torch.allclose(w[:, j], want[m], atol=1e-6), (T, m))
            err, h_all = net.multi_mask_errors(x, None, torch.arange(1, T - 1).unsqueeze(0))
            self.assertEqual(tuple(err.shape), (2, 1, T - 2))
            self.assertTrue(torch.equal(h_all, z))
            for m, w in want.items():
                self.assertTrue(torch.allclose(err[:, 0, m - 1], (w - z[:, m]).pow(2).mean(-1), atol=1e-6))
        with self.assertRaises(ValueError):
            MidJEPACore(n_tokens=2, in_dim=6)

    def test_midpoint_predictor_and_gradients(self):
        torch.manual_seed(0)
        net = MidJEPACore(n_tokens=9, in_dim=6, d_model=8, hidden_mult=4)
        self.assertEqual(net.midpoint[0].out_features, 32)
        u, v = torch.randn(5, 8), torch.randn(5, 8)
        with torch.no_grad():
            net.midpoint[-1].weight.zero_()
            net.midpoint[-1].bias.zero_()
        # without the residual MLP the prediction is the mean of the ends
        self.assertTrue(torch.allclose(net.mid(u, v), 0.5 * (u + v)))
        # a sub-interval: only its own patches are predicted
        z = torch.randn(4, 9, 8, requires_grad=True)
        levels = net.tree(z, 2, 7)
        self.assertEqual(sorted(torch.cat([i for i, _ in levels]).tolist()), [3, 4, 5, 6])
        # the targets carry no gradient: the loss reaches the embeddings
        # through the two ends only
        torch.nn.init.normal_(net.midpoint[-1].weight, std=0.1)
        levels = net.tree(z, 2, 7)
        loss = sum(F.mse_loss(w, z[:, i].detach()) for i, w in levels)
        loss.backward()
        moved = z.grad.abs().sum((0, 2)) > 0
        self.assertEqual(moved.tolist(), [False, False, True, False, False, False, False, True, False])

    # ------------------------------------------------------------------
    def test_noise_levels_and_velocity_loss(self):
        gen = torch.Generator().manual_seed(0)
        plain = shifted_logit_normal((20000,), 1.0, gen)
        shifted = shifted_logit_normal((20000,), 13.0, gen)
        for tau in (plain, shifted):
            self.assertTrue(((tau > 0) & (tau < 1)).all())
        self.assertAlmostEqual(plain.median().item(), 0.5, delta=0.02)
        # the shift moves the median s = 1/2 to 13 s / (1 + 12 s)
        self.assertAlmostEqual(shifted.median().item(), 6.5 / 7.0, delta=0.01)

        z, eps = torch.randn(4, 6, 8, generator=gen), torch.randn(4, 6, 8, generator=gen)
        tau = torch.full((4, 6), 0.8)
        z_noisy = 0.2 * z + 0.8 * eps
        self.assertLess(velocity_loss(z, z_noisy, z, eps, tau).item(), 1e-10)
        # above tau_min the loss is the squared error of the estimate over tau^2
        est = z + 0.3
        self.assertAlmostEqual(velocity_loss(est, z_noisy, z, eps, tau).item(), 0.09 / 0.64, places=5)
        # below tau_min the divisor stops falling
        low = torch.full((4, 6), 0.01)
        near = 0.99 * z + 0.01 * eps
        self.assertLess(velocity_loss(z, near, z, eps, low, tau_min=0.05).item(), 2.0)

        emb = scalar_embedding(torch.tensor([0.0, 0.5, 1.0]), 7, scale=1000.0)
        self.assertEqual(tuple(emb.shape), (3, 7))
        self.assertTrue(torch.isfinite(emb).all())
        self.assertFalse(torch.allclose(emb[1], emb[2]))

    def test_dpc_streams(self):
        torch.manual_seed(0)
        T = 6
        net = DPCCore(n_tokens=T, in_dim=10, **CAUSAL).eval()
        allowed = net.mask == 0
        for b in range(T):
            # a clean patch sees the clean patches up to itself, no noisy one
            self.assertEqual(allowed[b, :T].tolist(), [i <= b for i in range(T)])
            self.assertFalse(allowed[b, T:].any())
            # a noisy patch sees the clean patches before it and itself
            self.assertEqual(allowed[T + b, :T].tolist(), [i < b for i in range(T)])
            self.assertEqual(allowed[T + b, T:].tolist(), [i == b for i in range(T)])

        x = torch.randn(3, T, 10)
        z = net.tokenizer(x)
        # the latents are layer-normalised
        self.assertTrue(torch.allclose(z.mean(-1), torch.zeros(3, T), atol=1e-5))
        tau = torch.full((3, T), 0.7)
        eps = torch.randn(3, T, 16)
        z_noisy = 0.3 * z + 0.7 * eps
        est, h = net.denoise(z, z_noisy, tau)
        self.assertEqual(tuple(est.shape), (3, T, 16))
        # the estimate of patch b does not depend on the clean patches from b on
        z2 = z.clone()
        z2[:, 3:] += 1.0
        est2, _ = net.denoise(z2, z_noisy, tau)
        self.assertTrue(torch.allclose(est2[:, :4], est[:, :4], atol=1e-5))
        self.assertFalse(torch.allclose(est2[:, 4:], est[:, 4:], atol=1e-5))
        # nor on the noisy copy of another patch
        n2 = z_noisy.clone()
        n2[:, 2] += 1.0
        est3, _ = net.denoise(z, n2, tau)
        keep = [0, 1, 3, 4, 5]
        self.assertTrue(torch.allclose(est3[:, keep], est[:, keep], atol=1e-5))
        self.assertFalse(torch.allclose(est3[:, 2], est[:, 2], atol=1e-5))
        # the skip head: one estimate per anchor that has a patch k ahead
        out = net.skip(h[:, : T - 2], z_noisy[:, 2:], tau[:, 2:], 2)
        self.assertEqual(tuple(out.shape), (3, T - 2, 16))
        self.assertFalse(torch.allclose(out, net.skip(h[:, : T - 2], z_noisy[:, 2:], tau[:, 2:], 3)))

    def test_dpc_context_only_gradient(self):
        clf = self.fitted['dpc']
        net = clf.model_
        net.train()
        W = clf._windows((self.X_train - clf.X_mean_) / clf.X_std_, 40, 5)
        xb = torch.from_numpy(clf._to_patches(W)[:16])
        T = net.n_tokens
        kept = {}

        def keep(module, inputs, out):
            out.retain_grad()
            kept['z'] = out

        handle = net.tokenizer.register_forward_hook(keep)
        try:
            hp = dict(clf.variant_params_, skip_weight=0.0)
            gen = torch.Generator().manual_seed(0)
            loss, l_z = RECIPES['dpc'].loss(clf, net, xb, None, None, gen, dict(frac=0.0, epoch=0, n_epochs=1), hp)
            self.assertEqual(loss.item(), l_z.item())
            loss.backward()
        finally:
            handle.remove()
            net.zero_grad()
            net.eval()
        moved = kept['z'].grad.abs().sum((0, 2)) > 0
        # the loss reaches a latent only as context of a later patch: the
        # last patch is context of none, and no latent is its own target
        self.assertEqual(moved.tolist(), [True] * (T - 1) + [False])

    def test_dpc_score(self):
        clf = self.fitted['dpc']
        net = clf.model_
        self.assertEqual(net.score_tau, 1.0)
        W = clf._windows((self.X_test - clf.X_mean_) / clf.X_std_, 40, 5)
        x = torch.from_numpy(clf._to_patches(W)[:6])
        ctx, tgt = clf._eval_mask_set()
        self.assertEqual(tgt.tolist(), [list(range(1, 8))])
        err, h_all = net.multi_mask_errors(x, ctx, tgt)
        z = net.tokenizer(x)
        self.assertTrue(torch.equal(h_all, z))
        self.assertTrue(torch.equal(net.token_embeddings(x), z))
        with torch.no_grad():
            est, _ = net.denoise(z, net.score_eps.expand_as(z), torch.ones(6, 8))
        self.assertTrue(torch.allclose(err[:, 0], (est - z).pow(2).mean(-1)[:, 1:], atol=1e-6))
        # from pure noise the estimate of a patch does not depend on that patch
        x2 = x.clone()
        x2[:, 5] += 3.0
        with torch.no_grad():
            z2 = net.tokenizer(x2)
            est2, _ = net.denoise(z2, net.score_eps.expand_as(z2), torch.ones(6, 8))
        self.assertTrue(torch.allclose(est2[:, :6], est[:, :6], atol=1e-5))

    # ------------------------------------------------------------------
    def test_score_schedule_and_levels(self):
        net = ScoreJEPACore(n_tokens=8, in_dim=10, **CAUSAL)
        ab = net.alpha_bar
        self.assertEqual(tuple(ab.shape), (1000,))
        self.assertAlmostEqual(ab[0].item(), 1.0 - 1e-4, places=6)
        self.assertTrue((ab[1:] < ab[:-1]).all())
        self.assertLess(ab[-1].item(), 1e-4)
        # the two levels of the score, highest noise first, with half the
        # width of their intervals of the signal-to-noise ratio as weights
        self.assertEqual(net.score_levels.tolist(), [800, 500])
        snr = (ab / (1.0 - ab)).double()
        self.assertAlmostEqual(net.score_weights[0].item(), 0.5 * snr[800].item(), places=6)
        self.assertAlmostEqual(net.score_weights[1].item(), 0.5 * (snr[500] - snr[800]).item(), places=6)
        self.assertAlmostEqual(net.score_weights.sum().item(), 0.5 * snr[500].item(), places=6)
        # the noised target keeps unit variance
        gen = torch.Generator().manual_seed(0)
        x, eps = torch.randn(20000, 16, generator=gen), torch.randn(20000, 16, generator=gen)
        for level in (0, 500, 999):
            noised = net.noised(x, torch.full((20000,), level), eps)
            self.assertAlmostEqual(noised.var().item(), 1.0, delta=0.03)
        self.assertTrue(torch.allclose(net.noised(x, torch.zeros(20000, dtype=torch.long), eps), x, atol=0.05))

        level = mixed_levels(1000, 1000, 0.7, 0.5, gen)
        self.assertTrue(((level >= 0) & (level < 1000)).all())
        # half from the upper 30 %, and 30 % of the other half fall there too
        self.assertAlmostEqual((level >= 700).float().mean().item(), 0.65, delta=0.04)
        self.assertEqual((mixed_levels(1000, 1000, 0.7, 1.0, gen) >= 700).sum().item(), 1000)
        # short windows: context and horizon are cut to what fits
        tiny = ScoreJEPACore(n_tokens=2, in_dim=10, **CAUSAL)
        self.assertEqual((tiny.max_context, tiny.max_horizon), (1, 1))

    def test_score_predictor_and_energy(self):
        clf = self.fitted['scorejepa']
        net = clf.model_
        # the target encoder is an EMA copy without gradient, and it has moved
        self.assertFalse(any(p.requires_grad for p in net.target_encoder.parameters()))
        raw = TSJEPAOD(variant='scorejepa', **dict(self.kw, epochs=0)).fit(self.X_train).model_
        for p, q in zip(raw.target_encoder.parameters(), raw.encoder.parameters()):
            self.assertTrue(torch.equal(p, q))
        self.assertFalse(torch.equal(net.target_encoder[0].weight, raw.target_encoder[0].weight))
        self.assertFalse(torch.equal(net.target_encoder[0].weight, net.encoder[0].weight))
        # after 3 epochs at rate 0.999 it is still closer to its start than the online encoder is
        d_target = (net.target_encoder[0].weight - raw.encoder[0].weight).norm()
        d_online = (net.encoder[0].weight - raw.encoder[0].weight).norm()
        self.assertLess(d_target.item(), d_online.item())

        W = clf._windows((self.X_test - clf.X_mean_) / clf.X_std_, 40, 5)
        x = torch.from_numpy(clf._to_patches(W)[:5])
        g = net.targets(x)
        self.assertFalse(g.requires_grad)
        self.assertEqual(tuple(g.shape), (5, 8, 64))
        ctx, tgt = clf._eval_mask_set()
        err, h_all = net.multi_mask_errors(x, ctx, tgt)
        self.assertEqual(tuple(err.shape), (5, 1, 7))
        with torch.no_grad():
            z = net.encoder(x)
        self.assertTrue(torch.equal(h_all, z))
        self.assertTrue(torch.equal(net.token_embeddings(x), z))
        # the energy of patch t, written out: up to three patches before it as context
        for t in (1, 2, 3, 7):
            context = z[:, max(0, t - 3) : t]
            energy = torch.zeros(5)
            for level, weight, eps in zip(net.score_levels, net.score_weights, net.score_eps):
                lev = level.expand(5)
                with torch.no_grad():
                    est = net.predict(context, net.noised(g[:, t], lev, eps), lev, 1)
                energy += weight * (est - g[:, t]).pow(2).mean(-1)
            self.assertTrue(torch.allclose(err[:, 0, t - 1], energy, atol=1e-5), t)
        # the estimate depends on the context, the level and the horizon
        lev = torch.full((5,), 800)
        noisy = net.noised(g[:, 4], lev, net.score_eps[0])
        with torch.no_grad():
            a = net.predict(z[:, 1:4], noisy, lev, 1)
            self.assertFalse(torch.allclose(a, net.predict(z[:, 0:3], noisy, lev, 1), atol=1e-5))
            self.assertFalse(torch.allclose(a, net.predict(z[:, 1:4], noisy, lev - 300, 1), atol=1e-5))
            self.assertFalse(torch.allclose(a, net.predict(z[:, 1:4], noisy, lev, 2), atol=1e-5))


if __name__ == '__main__':
    unittest.main()
