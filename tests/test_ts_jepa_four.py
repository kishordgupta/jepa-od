"""Unit tests for the four versions of TSJEPAOD added after 0.9.0:
'glimpse', 'decjepa', 'strokejepa' and 'tdcare'."""

import pickle
import unittest

import numpy as np
import torch
import torch.nn.functional as F
from pyod.utils.data import generate_ts_data
from sklearn.base import clone

from jepa_od import EXPERIMENTAL_VARIANTS, TSJEPAOD
from jepa_od._nets import eval_masks, sample_masks
from jepa_od._recipes import RECIPES
from jepa_od._recipes5 import TDCare, distant_partners
from jepa_od._variant_nets5 import DecJEPACore, GlimpseCore, StrokeJEPACore, TDCareCore, stop_bands
from jepa_od.ts_jepa import _VARIANTS

FOUR = ('glimpse', 'decjepa', 'strokejepa', 'tdcare')
MASKED = ('glimpse', 'decjepa')
SMALL = dict(d_model=16, n_heads=2, n_layers=1)
STATE = dict(frac=0.0, epoch=0, n_epochs=1)


class TestFourVersions(unittest.TestCase):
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

    def test_registry(self):
        self.assertEqual(_VARIANTS[37:41], FOUR)
        self.assertEqual(len(set(_VARIANTS)), len(_VARIANTS))
        for v in FOUR:
            recipe = RECIPES[v]
            self.assertIn('arXiv:2612.', recipe.__doc__, v)
            self.assertIn('Ours:', recipe.__doc__, v)
            self.assertEqual(recipe.masked, v in MASKED)
            self.assertIn(v, EXPERIMENTAL_VARIANTS)
        # constants taken from the papers
        g = RECIPES['glimpse']
        self.assertEqual((g.ema_momentum, g.ema_end, g.params['signal_weight']), (0.996, 0.9999, 1.0))
        d = RECIPES['decjepa']
        self.assertEqual((d.ema_momentum, d.ema_end), (0.99925, 1.0))
        self.assertEqual(d.params, dict(recon_weight=1.0, p_corrupt=0.5, cutoff=(0.15, 0.4), dec_layers=2))
        s = RECIPES['strokejepa']
        self.assertEqual((s.ema_momentum, s.ema_end, s.params), (0.996, 1.0, dict(var_weight=0.1, gamma=0.5)))
        t = RECIPES['tdcare']
        self.assertIsNone(t.ema_schedule)
        self.assertEqual((t.params['temp_weight'], t.params['care_weight'], t.params['hard_share']), (8.0, 1.0, 0.3))
        self.assertEqual(t.params['sigreg_weight'], RECIPES['lewm'].params['sigreg_weight'])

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
        for v in FOUR:
            again = TSJEPAOD(variant=v, **self.kw).fit(self.X_train)
            np.testing.assert_array_equal(again.decision_scores_, self.fitted[v].decision_scores_, v)
            self.assertEqual(clone(self.fitted[v]).get_params()['variant'], v)
            first = self.fitted[v].decision_function(self.X_test)
            np.testing.assert_array_equal(self.fitted[v].decision_function(self.X_test), first, v)
            loaded = pickle.loads(pickle.dumps(self.fitted[v]))
            np.testing.assert_array_equal(loaded.decision_function(self.X_test), first, v)

    def test_untrained_univariate_small_windows(self):
        for v in FOUR:
            raw = TSJEPAOD(variant=v, **dict(self.kw, epochs=0)).fit(self.X_train)
            self.assertTrue(np.isfinite(raw.decision_scores_).all(), v)
            self.assertFalse(np.allclose(raw.decision_scores_, self.fitted[v].decision_scores_), v)
            uni = TSJEPAOD(variant=v, **dict(self.kw, epochs=1)).fit(self.X_train[:, 0])
            self.assertTrue(np.isfinite(uni.decision_scores_).all(), v)
            for patch_len in (1, 5):  # two and three patches; one timestamp per patch
                for n in (2, 3):
                    small = TSJEPAOD(
                        variant=v, window_size=n * patch_len, patch_len=patch_len, epochs=1, random_state=0
                    ).fit(self.X_train[:400])
                    self.assertTrue(np.isfinite(small.decision_scores_).all(), (v, patch_len, n))

    def test_masks(self):
        other = dict(self.kw, mask_mode='forecast', mask_ratio=0.6)
        for v in FOUR:
            s = TSJEPAOD(variant=v, **other).fit(self.X_train).decision_scores_
            same = np.array_equal(s, self.fitted[v].decision_scores_)
            self.assertEqual(same, v not in MASKED, v)

    def test_variant_params(self):
        for v, change in (
            ('glimpse', dict(signal_weight=0.0)),
            ('decjepa', dict(p_corrupt=0.0)),
            ('decjepa', dict(dec_layers=1)),
            ('strokejepa', dict(var_weight=10.0, gamma=3.0)),
            ('tdcare', dict(care_weight=0.0)),
            ('tdcare', dict(gap=2)),
        ):
            clf = TSJEPAOD(variant=v, variant_params=change, **self.kw).fit(self.X_train)
            for key, value in change.items():
                self.assertEqual(clf.variant_params_[key], value)
            self.assertFalse(np.allclose(clf.decision_scores_, self.fitted[v].decision_scores_), (v, change))
        with self.assertRaises(ValueError):
            TSJEPAOD(variant='glimpse', variant_params=dict(valid_weight=0.01), **self.kw).fit(self.X_train)

    def test_training_lowers_the_loss(self):
        """The latent loss of a batch of training windows, with the same
        random draws, before and after training."""
        for v in FOUR:
            recipe, losses = RECIPES[v], []
            for det in (TSJEPAOD(variant=v, **dict(self.kw, epochs=0)).fit(self.X_train), self.fitted[v]):
                xb = self.batch(det, 128)
                gen = torch.Generator().manual_seed(0)
                ctx, tgt = sample_masks(len(xb), det.n_tokens_, det.n_mask_, 'block', gen)
                with torch.no_grad():
                    value = recipe.loss(det, det.model_, xb, ctx, tgt, gen, STATE, det.variant_params_)[1].item()
                    if v == 'tdcare':  # SIGReg spreads the embeddings out: compare with their variance
                        z = det.model_.token_embeddings(xb)
                        value /= z.reshape(-1, z.size(-1)).var(0).mean().item()
                losses.append(value)
            self.assertLess(losses[1], losses[0], v)

    def test_target_networks(self):
        for v, online, target in (
            ('glimpse', 'student', 'teacher'),
            ('decjepa', 'encoder', 'target_encoder'),
            ('strokejepa', 'encoder', 'target_encoder'),
        ):
            raw = TSJEPAOD(variant=v, **dict(self.kw, epochs=0)).fit(self.X_train).model_
            net = self.fitted[v].model_
            for p, q in zip(getattr(raw, target).parameters(), getattr(raw, online).parameters()):
                self.assertTrue(torch.equal(p, q), v)
                self.assertFalse(p.requires_grad, v)
            start = torch.cat([p.flatten() for p in getattr(raw, online).parameters()])
            moved = [torch.cat([p.flatten() for p in getattr(net, name).parameters()]) for name in (target, online)]
            # the copy has moved, and less far than the network it follows
            self.assertGreater((moved[0] - start).norm().item(), 0.0, v)
            self.assertLess((moved[0] - start).norm().item(), (moved[1] - start).norm().item(), v)

    # ------------------------------------------------------------------
    def test_glimpse_mask_and_targets(self):
        torch.manual_seed(0)
        net = GlimpseCore(n_tokens=6, in_dim=8, patch_len=4, n_channels=2, **SMALL).eval()
        x = torch.randn(3, 6, 8)
        tgt = torch.tensor([[1, 2], [0, 5], [3, 4]])
        with torch.no_grad():
            masked = net.mask_input(x, tgt)
            for b in range(3):
                for t in range(6):
                    if t in tgt[b].tolist():
                        # the value of each channel at each of the four timestamps
                        want = net.mask_value.expand(4, 2)
                        self.assertTrue(torch.equal(masked[b, t].view(4, 2), want))
                    else:
                        self.assertTrue(torch.equal(masked[b, t], x[b, t]))
            pred, target, signal = net(x, tgt)
            self.assertEqual((pred.shape, target.shape, signal.shape), ((3, 2, 16), (3, 2, 16), (3, 2, 8)))
            self.assertTrue(torch.allclose(target.mean(-1), torch.zeros(3, 2), atol=1e-5))
            # neither prediction nor reconstruction sees the hidden samples
            x2 = x.clone()
            x2.scatter_add_(1, tgt.unsqueeze(-1).expand(-1, -1, 8), torch.full((3, 2, 8), 5.0))
            pred2, target2, signal2 = net(x2, tgt)
            self.assertTrue(torch.equal(pred, pred2) and torch.equal(signal, signal2))
            self.assertFalse(torch.allclose(target, target2))
            # the token embeddings are the teacher's outputs, not normalised
            h = net.token_embeddings(x)
            self.assertTrue(torch.equal(h, net.teacher(x)))
            self.assertTrue(torch.allclose(F.layer_norm(h, (16,)), net.targets(x)))

    def test_glimpse_reads_every_timestamp(self):
        torch.manual_seed(0)
        for patch_len in (1, 2, 3, 4, 10):
            net = GlimpseCore(n_tokens=3, in_dim=2 * patch_len, patch_len=patch_len, n_channels=2, **SMALL).eval()
            x = torch.randn(1, 3, 2 * patch_len)
            h = net.token_embeddings(x)
            for i in range(2 * patch_len):
                x2 = x.clone()
                x2[0, 1, i] += 1.0
                self.assertFalse(torch.allclose(net.token_embeddings(x2)[0, 1], h[0, 1], atol=1e-4), (patch_len, i))

    def test_glimpse_score(self):
        torch.manual_seed(0)
        net = GlimpseCore(n_tokens=6, in_dim=8, patch_len=4, n_channels=2, **SMALL).eval()
        x = torch.randn(3, 6, 8)
        ctx, tgt = eval_masks(6, 2, 'block', None)
        err, h_all = net.multi_mask_errors(x, ctx, tgt)
        self.assertEqual((err.shape, h_all.shape), ((3, 5, 2), (3, 6, 16)))
        with torch.no_grad():
            for k in range(5):
                pred, target, _ = net(x, tgt[k].expand(3, 2))
                self.assertTrue(torch.allclose(err[:, k], (pred - target).pow(2).mean(-1), atol=1e-5))

    # ------------------------------------------------------------------
    def test_stop_bands(self):
        bands = stop_bands(51)  # a window of 100 timestamps
        self.assertEqual(bands[0], (3.0, 4.0))
        self.assertEqual([hi for _, hi in bands], [4.0, 6.0, 9.0, 13.5, 20.25, 30.375, 45.5625, 50.0])
        for n_bins in (2, 4, 5, 8, 51, 300):
            # every bin above the centre is in exactly one band
            inside = [sum(lo < k <= hi for lo, hi in stop_bands(n_bins)) for k in range(n_bins)]
            self.assertEqual(inside, [int(k > 3) for k in range(n_bins)])
        wide = stop_bands(300)
        self.assertEqual(max(hi - lo for lo, hi in wide), 16.0)

    def test_spectral_corruption(self):
        torch.manual_seed(0)
        net = DecJEPACore(n_tokens=10, in_dim=20, n_channels=2, **SMALL)
        gen = torch.Generator().manual_seed(0)
        mask = net.spectral_mask(4000, 100, gen, p=0.5)
        self.assertEqual(tuple(mask.shape), (4000, 51))
        self.assertEqual(sorted(mask.unique().tolist()), [0.0, 1.0])
        self.assertAlmostEqual((mask.min(1).values == 1).float().mean().item(), 0.5, delta=0.03)
        # the constant and the lowest frequencies are always kept
        self.assertTrue((mask[:, :4] == 1).all())
        low = (mask[:, 4:].diff(dim=1) <= 0).all(1) & (mask[:, -1] == 0) & (mask[:, 4:16] == 1).all(1)
        widths = mask[low].sum(1) - 1  # the highest bin a low-pass keeps
        self.assertGreaterEqual(widths.min().item(), 15 - 1)
        self.assertTrue((net.spectral_mask(50, 100, gen, p=0.0) == 1).all())

        x = torch.randn(6, 10, 20)
        self.assertTrue(torch.allclose(net.corrupt(x, gen, p=0.0), x, atol=1e-5))
        # a filtered window has the spectrum of the window times the filter
        out = net.corrupt(x, torch.Generator().manual_seed(5), p=1.0)
        want = net.spectral_mask(6, 100, torch.Generator().manual_seed(5), p=1.0)
        a = torch.fft.rfft(out.reshape(6, 100, 2), dim=1)
        b = torch.fft.rfft(x.reshape(6, 100, 2), dim=1) * want.unsqueeze(-1)
        self.assertTrue(torch.allclose(a, b, atol=1e-3))
        self.assertFalse(torch.allclose(out, x, atol=1e-2))
        # an odd number of timestamps, and a window too short for a band
        for P, L in ((3, 5), (3, 1), (2, 1)):
            tiny = DecJEPACore(n_tokens=P, in_dim=L, **SMALL)
            y = tiny.corrupt(torch.randn(8, P, L), gen, p=1.0)
            self.assertEqual(tuple(y.shape), (8, P, L))
            self.assertTrue(torch.isfinite(y).all())

    def test_decjepa_decoder_and_score(self):
        torch.manual_seed(0)
        net = DecJEPACore(n_tokens=6, in_dim=8, n_channels=2, **SMALL).eval()
        self.assertEqual(len(net.decoder.layers.layers), 2)
        x = torch.randn(3, 6, 8)
        ctx, tgt = eval_masks(6, 2, 'block', None)
        err, h_all = net.multi_mask_errors(x, ctx, tgt)
        self.assertEqual((err.shape, h_all.shape), ((3, 5, 2), (3, 6, 16)))
        self.assertTrue(((err >= -1e-6) & (err <= 2 + 1e-6)).all())
        with torch.no_grad():
            for k in range(5):
                c, t = ctx[k].expand(3, 4), tgt[k].expand(3, 2)
                pred, h_tgt, _ = net(x, c, t)
                self.assertTrue(torch.allclose(err[:, k], 1 - F.cosine_similarity(pred, h_tgt, dim=-1), atol=1e-5))
            # the decoder gives the whole window and puts every context
            # embedding at the place of its patch
            c = ctx[1].expand(3, 4)
            h = torch.randn(3, 4, 16)
            out = net.decode(h, c)
            self.assertEqual(tuple(out.shape), (3, 6, 8))
            perm = torch.tensor([2, 0, 3, 1])
            self.assertTrue(torch.allclose(net.decode(h[:, perm], c[:, perm]), out, atol=1e-5))

    # ------------------------------------------------------------------
    def test_stroke_order(self):
        torch.manual_seed(0)
        net = StrokeJEPACore(n_tokens=6, in_dim=8, **SMALL).eval()
        x = torch.randn(3, 6, 8)
        with torch.no_grad():
            pred, target = net(x)
            x2 = x.clone()
            x2[:, 3] += 2.0
            pred2, target2 = net(x2)
        # the prediction of a patch reads the patches before it only
        self.assertTrue(torch.allclose(pred2[:, :4], pred[:, :4], atol=1e-5))
        for t in (4, 5):
            self.assertFalse(torch.allclose(pred2[:, t], pred[:, t], atol=1e-4))
        # the targets read the whole window
        for t in range(6):
            self.assertFalse(torch.allclose(target2[:, t], target[:, t], atol=1e-4))
        # the first patch is predicted without any patch: the same for all windows
        self.assertTrue(torch.allclose(pred[0, 0], pred[1, 0], atol=1e-6))
        self.assertTrue(torch.allclose(target.mean(-1), torch.zeros(3, 6), atol=1e-5))

    def test_stroke_targets_follow_the_place(self):
        """The paper's order-free targets: moving the patches together with
        their places moves the targets and changes none."""
        torch.manual_seed(0)
        net = StrokeJEPACore(n_tokens=6, in_dim=8, **SMALL).eval()
        x = torch.randn(3, 6, 8)
        perm = torch.tensor([4, 2, 0, 5, 1, 3])
        target = net.token_embeddings(x)
        with torch.no_grad():
            net.target_encoder.place.copy_(net.target_encoder.place[perm].clone())
        self.assertTrue(torch.allclose(net.token_embeddings(x[:, perm]), target[:, perm], atol=1e-5))

    def test_stroke_score_and_floor(self):
        clf = self.fitted['strokejepa']
        net, x = clf.model_, self.batch(clf, 6)
        ctx, tgt = clf._eval_mask_set()
        self.assertEqual(tgt.tolist(), [list(range(8))])  # the first patch as well
        err, h_all = net.multi_mask_errors(x, ctx, tgt)
        with torch.no_grad():
            pred, target = net(x)
        self.assertTrue(torch.equal(h_all, target))
        self.assertTrue(torch.allclose(err[:, 0], (pred - target).pow(2).mean(-1)))
        # without the floor the loss is the latent loss alone
        hp = dict(clf.variant_params_, var_weight=0.0)
        loss, l_pred = RECIPES['strokejepa'].loss(clf, net, x, None, None, None, STATE, hp)
        self.assertEqual(loss.item(), l_pred.item())

    # ------------------------------------------------------------------
    def test_tdcare_untrained_is_lewm(self):
        kw = dict(self.kw, epochs=0)
        a = TSJEPAOD(variant='tdcare', **kw).fit(self.X_train).decision_scores_
        np.testing.assert_array_equal(a, TSJEPAOD(variant='lewm', **kw).fit(self.X_train).decision_scores_)
        # with both tasks off the loss of a batch is that of 'lewm'
        clf, xb = self.fitted['tdcare'], self.batch(self.fitted['tdcare'])
        off = dict(clf.variant_params_, temp_weight=0.0, care_weight=0.0)
        with torch.no_grad():
            mine = RECIPES['tdcare'].loss(clf, clf.model_, xb, None, None, torch.Generator().manual_seed(0), STATE, off)
            lewm = RECIPES['lewm'].loss(
                clf, clf.model_, xb, None, None, torch.Generator().manual_seed(0), STATE, RECIPES['lewm'].params
            )
        self.assertEqual([v.item() for v in mine], [v.item() for v in lewm])

    def test_distant_partners(self):
        gen = torch.Generator().manual_seed(0)
        partner, valid = distant_partners(4000, 10, 5, gen)
        self.assertTrue(valid.all())  # half the window: everyone has a partner
        self.assertTrue(((partner - torch.arange(10)).abs() >= 5).all())
        # uniform among the partners there are: patch 0 has 5, ..., 9
        counts = torch.bincount(partner[:, 0], minlength=10)
        self.assertEqual(counts[:5].sum().item(), 0)
        self.assertTrue(((counts[5:] - 800).abs() < 130).all(), counts)
        _, valid = distant_partners(2, 10, 8, gen)
        self.assertEqual(valid[0].tolist(), [True, True] + [False] * 6 + [True, True])
        self.assertFalse(distant_partners(2, 2, 2, gen)[1].any())

    def test_temporal_discrimination_and_care(self):
        torch.manual_seed(0)
        net = TDCareCore(n_tokens=10, in_dim=8, **SMALL)
        gen = torch.Generator().manual_seed(0)
        z = torch.randn(4, 10, 16, requires_grad=True)
        TDCare.temporal_loss(net, z, 5, gen).backward()
        self.assertTrue((z.grad.abs().sum(-1) > 0).all())  # it trains the encoder
        self.assertEqual(TDCare.temporal_loss(net, z[:, :2], 2, gen).item(), 0.0)
        # a classifier that knows nothing has the loss log 2 in both tasks
        for head in (net.pair_classifier, net.error_classifier):
            torch.nn.init.zeros_(head[-1].weight)
            torch.nn.init.zeros_(head[-1].bias)
        self.assertAlmostEqual(TDCare.temporal_loss(net, z, 5, gen).item(), np.log(2), places=5)
        pred, target = torch.randn(40, 9, 16, requires_grad=True), torch.randn(40, 9, 16)
        self.assertAlmostEqual(TDCare.care_loss(net, pred, target, 0.3).item(), np.log(2), places=5)
        # the labels of CARE: the 30 % of the patches with the largest errors
        seen = {}

        def keep(module, inputs, out):
            seen['logit'] = out
            out.retain_grad()

        torch.nn.init.normal_(net.error_classifier[-1].weight, std=1e-3)
        handle = net.error_classifier.register_forward_hook(keep)
        TDCare.care_loss(net, pred, target, 0.3).backward()
        handle.remove()
        hard = seen['logit'].grad.squeeze(-1) < 0  # the logit of a hard patch is pushed up
        err = (pred - target).detach().pow(2).mean(-1)
        self.assertAlmostEqual(hard.float().mean().item(), 0.3, delta=0.01)
        self.assertGreaterEqual(err[hard].min().item(), err[~hard].max().item())
        self.assertGreater(pred.grad.abs().sum().item(), 0.0)


if __name__ == '__main__':
    unittest.main()
