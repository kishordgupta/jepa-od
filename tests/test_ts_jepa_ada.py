"""Unit tests for the version of TSJEPAOD that adapts while it scores:
'adajepa'."""

import pickle
import unittest

import numpy as np
import torch
import torch.nn.functional as F
from pyod.utils.data import generate_ts_data
from sklearn.base import clone

from jepa_od import EXPERIMENTAL_VARIANTS, TSJEPAOD
from jepa_od._recipes import RECIPES
from jepa_od._recipes2 import Straightening
from jepa_od._variant_nets7 import AdaJEPACore
from jepa_od.ts_jepa import _VARIANTS

NAME = 'adajepa'
SMALL = dict(d_model=16, n_heads=2, n_layers=2)


def weights(model):
    return {k: v.clone() for k, v in model.state_dict().items()}


def same_weights(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


class TestAdaJEPA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X_train, cls.X_test, cls.y_train, cls.y_test = generate_ts_data(
            n_train=1500, n_test=600, n_channels=3, contamination=0.05, anomaly_type='both', random_state=1
        )
        cls.kw = dict(window_size=40, patch_len=5, epochs=3, score='pred', random_state=3, verbose=0)
        cls.fitted = TSJEPAOD(variant=NAME, **cls.kw).fit(cls.X_train)
        cls.straight = TSJEPAOD(variant='straight', **cls.kw).fit(cls.X_train)

    def windows(self, n=40, seed=0):
        """Consecutive windows of a series, (n, 6, 8): six patches of 8 values, one new patch per window."""
        series = torch.from_numpy(np.random.RandomState(seed).randn(n + 5, 8).astype(np.float32)).cumsum(0) * 0.1
        return torch.stack([series[i : i + 6] for i in range(n)])

    def test_registry(self):
        self.assertEqual(_VARIANTS[42:43], (NAME,))
        self.assertEqual(len(set(_VARIANTS)), len(_VARIANTS))
        self.assertIn(NAME, EXPERIMENTAL_VARIANTS)
        recipe = RECIPES[NAME]
        self.assertIsInstance(recipe, Straightening)  # trained like 'straight'
        self.assertIn('arXiv:2606.32026', recipe.__doc__)
        self.assertIn('Ours:', recipe.__doc__)
        self.assertFalse(recipe.masked)
        self.assertIsNone(recipe.ema_momentum)
        # the constants of the paper: both rates, one step, a buffer of five, an update at every step
        self.assertEqual(
            recipe.params,
            dict(curv_weight=0.1, adapt_lr=5e-4, adapt_encoder_lr=1e-5, adapt_steps=1, buffer=5, adapt_every=1),
        )
        self.assertEqual(recipe.params['curv_weight'], RECIPES['straight'].params['curv_weight'])

    def test_fit_is_that_of_straight(self):
        """The version changes the scoring, not the training."""
        self.assertTrue(same_weights(weights(self.fitted.model_), weights(self.straight.model_)))
        # the statistics that standardise the scores are those of the fitted, unadapted network
        for name in ('err_mean_', 'err_std_'):
            self.assertEqual(getattr(self.fitted, name), getattr(self.straight, name))
        np.testing.assert_array_equal(self.fitted.emb_mean_, self.straight.emb_mean_)
        np.testing.assert_array_equal(self.fitted.emb_prec_, self.straight.emb_prec_)
        self.assertFalse(np.allclose(self.fitted.decision_scores_, self.straight.decision_scores_))
        # without updates the scores are those of 'straight'
        for score in ('pred', 'embed', 'combined'):
            off = TSJEPAOD(variant=NAME, variant_params=dict(adapt_steps=0), **dict(self.kw, score=score)).fit(
                self.X_train
            )
            ref = TSJEPAOD(variant='straight', **dict(self.kw, score=score)).fit(self.X_train)
            np.testing.assert_array_equal(off.decision_scores_, ref.decision_scores_)
            np.testing.assert_array_equal(off.decision_function(self.X_test), ref.decision_function(self.X_test))
        # rates of zero: the windows are still scored a few at a time, so the last digit can differ
        still = TSJEPAOD(variant=NAME, variant_params=dict(adapt_lr=0.0, adapt_encoder_lr=0.0), **self.kw).fit(
            self.X_train
        )
        np.testing.assert_allclose(still.decision_scores_, self.straight.decision_scores_, rtol=1e-5, atol=1e-6)

    def test_scores(self):
        for score in ('pred', 'embed', 'combined', 'window', 'multiscale'):
            clf = TSJEPAOD(variant=NAME, **dict(self.kw, score=score)).fit(self.X_train)
            self.assertEqual(clf.decision_scores_.shape, (len(self.X_train),))
            self.assertTrue(np.isfinite(clf.decision_scores_).all(), score)
            s = clf.decision_function(self.X_test)
            self.assertEqual(s.shape, (len(self.X_test),))
            self.assertTrue(np.isfinite(s).all(), score)

    def test_every_series_starts_from_the_fit(self):
        before = weights(self.fitted.model_)
        first = self.fitted.decision_function(self.X_test)
        self.assertTrue(same_weights(weights(self.fitted.model_), before))  # the fitted weights are back
        other = self.fitted.decision_function(self.X_test[::-1].copy())  # another series in between
        self.assertFalse(np.allclose(other, first))
        np.testing.assert_array_equal(self.fitted.decision_function(self.X_test), first)
        again = TSJEPAOD(variant=NAME, **self.kw).fit(self.X_train)
        np.testing.assert_array_equal(again.decision_scores_, self.fitted.decision_scores_)
        self.assertEqual(clone(self.fitted).get_params()['variant'], NAME)
        loaded = pickle.loads(pickle.dumps(self.fitted))
        np.testing.assert_array_equal(loaded.decision_function(self.X_test), first)

    def test_the_scoring_batch_does_not_matter(self):
        """Updates are counted in windows, not in batches."""
        first = self.fitted.decision_function(self.X_test)
        size = self.fitted.batch_size
        try:
            for batch_size in (8, 37, 1000):
                self.fitted.batch_size = batch_size
                np.testing.assert_allclose(self.fitted.decision_function(self.X_test), first, rtol=1e-4, atol=1e-5)
        finally:
            self.fitted.batch_size = size

    def test_what_is_adapted(self):
        torch.manual_seed(0)
        net = AdaJEPACore(n_tokens=6, in_dim=8, **SMALL).eval()
        x = self.windows(1)
        before = weights(net)
        predictor, encoder = net.adapted_parameters()
        names = {id(p): n for n, p in net.named_parameters()}
        self.assertEqual(
            sorted({names[id(p)].rsplit('.', 1)[0] for p in encoder}), ['tokenizer.0', 'tokenizer.2']
        )  # the per-patch encoder: linear, GELU, linear
        adapted = {names[id(p)] for p in predictor + encoder}
        self.assertTrue(all(n.startswith(('backbone.layers.layers.1.', 'head.')) for n in adapted if n[0] != 't'))
        net.begin_pass()
        net.adapt(x)
        after = weights(net)
        for name in before:
            if name not in adapted:
                self.assertTrue(
                    torch.equal(after[name], before[name]), name
                )  # the first layer, the positions, the mask
                continue
            moved = (after[name] - before[name]).abs()
            # the first step of Adam: every weight with a gradient moves by its rate
            rate = 1e-5 if name.startswith('tokenizer') else 5e-4
            # (the difference of two float32 weights is exact to about 1e-8 only)
            self.assertLessEqual(moved.max().item(), rate * 1.01 + 1e-7, name)
            self.assertGreater((moved > 0.9 * rate).float().mean().item(), 0.5, name)
        net.end_pass()
        self.assertTrue(same_weights(weights(net), before))

    def test_the_update_is_adam_on_the_recent_transitions(self):
        """Two steps of the update against torch's Adam on the same loss: the squared error of the last
        ``buffer`` predictions of the window, without gradient to the targets."""
        torch.manual_seed(0)
        x = self.windows(1)
        for buffer in (5, 2):
            net = AdaJEPACore(n_tokens=6, in_dim=8, adapt_steps=2, buffer=buffer, **SMALL).eval()
            ref = AdaJEPACore(n_tokens=6, in_dim=8, **SMALL).eval()
            ref.load_state_dict(net.state_dict())
            predictor, encoder = ref.adapted_parameters()
            opt = torch.optim.Adam([dict(params=predictor, lr=5e-4), dict(params=encoder, lr=1e-5)])
            for _ in range(2):
                opt.zero_grad()
                pred, target, _, _ = ref(x)
                F.mse_loss(pred[:, -buffer:], target[:, -buffer:].detach()).backward()
                opt.step()
            net.begin_pass()
            net.adapt(x)
            d = net.d_model
            for (name, a), b in zip(net.state_dict().items(), ref.state_dict().values()):
                if name.endswith('self_attn.in_proj_bias'):
                    # the bias of the keys does not change the output of an attention layer: its gradient is
                    # rounding noise, and a step of Adam on noise differs between two computations
                    a, b = torch.cat([a[:d], a[2 * d :]]), torch.cat([b[:d], b[2 * d :]])
                torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-7, msg=name)
            net.end_pass()

    def test_when_it_adapts(self):
        torch.manual_seed(0)
        x = self.windows(40)
        idx = torch.arange(1, 6).unsqueeze(0)
        net = AdaJEPACore(n_tokens=6, in_dim=8, **SMALL).eval()
        frozen = net.multi_mask_errors(x, None, idx)[0]  # outside a pass nothing changes
        calls = []
        update = net.adapt
        net.adapt = lambda window: calls.append(window.clone()) or update(window)
        net.begin_pass(3)  # three windows bring one new patch
        adapted = torch.cat([net.multi_mask_errors(x[:7], None, idx)[0], net.multi_mask_errors(x[7:], None, idx)[0]])
        net.end_pass()
        self.assertEqual(len(calls), 40 // 3)
        for k, window in enumerate(calls):  # each update reads the newest window of its moment
            torch.testing.assert_close(window, x[3 * k + 2 : 3 * k + 3])
        # a window is scored before the update that it gives
        torch.testing.assert_close(adapted[:3], frozen[:3])
        self.assertFalse(torch.allclose(adapted[3:6], frozen[3:6]))
        torch.testing.assert_close(net.multi_mask_errors(x, None, idx)[0], frozen)  # and the weights are back
        # every second patch
        slow = AdaJEPACore(n_tokens=6, in_dim=8, adapt_every=2, **SMALL).eval()
        calls.clear()
        update_slow = slow.adapt
        slow.adapt = lambda window: calls.append(1) or update_slow(window)
        slow.begin_pass(3)
        slow.multi_mask_errors(x, None, idx)
        slow.end_pass()
        self.assertEqual(len(calls), 40 // 6)
        for bad in (dict(adapt_steps=-1), dict(buffer=0), dict(adapt_every=0), dict(adapt_lr=-1.0)):
            with self.assertRaises(ValueError):
                AdaJEPACore(n_tokens=6, in_dim=8, **bad, **SMALL)

    def test_it_learns_a_change_of_the_series(self):
        """After a lasting change of the series the adapting network predicts the new regime better than the
        fitted one, so its scores there are lower."""
        changed = self.X_test.copy()
        changed[200:] = changed[200:] * 2.5 + 1.0
        late = np.s_[450:]
        with_updates = self.fitted.decision_function(changed)[late].mean()
        without = self.straight.decision_function(changed)[late].mean()
        self.assertLess(with_updates, without)

    def test_univariate_small_windows(self):
        uni = TSJEPAOD(variant=NAME, **dict(self.kw, epochs=1)).fit(self.X_train[:, 0])
        self.assertTrue(np.isfinite(uni.decision_scores_).all())
        for patch_len in (1, 5):  # two and three patches; one timestamp per patch
            for n in (2, 3):
                small = TSJEPAOD(
                    variant=NAME, window_size=n * patch_len, patch_len=patch_len, epochs=1, random_state=0
                ).fit(self.X_train[:400])
                self.assertTrue(np.isfinite(small.decision_scores_).all(), (patch_len, n))
        wide = TSJEPAOD(variant=NAME, step=7, **self.kw).fit(self.X_train)  # a step longer than a patch
        self.assertTrue(np.isfinite(wide.decision_function(self.X_test)).all())

    def test_masks_are_ignored(self):
        other = TSJEPAOD(variant=NAME, **dict(self.kw, mask_mode='forecast', mask_ratio=0.6)).fit(self.X_train)
        np.testing.assert_array_equal(other.decision_scores_, self.fitted.decision_scores_)

    def test_variant_params(self):
        for change in (
            dict(adapt_lr=5e-3),
            dict(adapt_encoder_lr=1e-3),
            dict(adapt_steps=2),
            dict(buffer=1),
            dict(adapt_every=3),
            dict(curv_weight=0.0),
        ):
            clf = TSJEPAOD(variant=NAME, variant_params=change, **self.kw).fit(self.X_train)
            for key, value in change.items():
                self.assertEqual(clf.variant_params_[key], value)
            self.assertFalse(np.allclose(clf.decision_scores_, self.fitted.decision_scores_), change)
        with self.assertRaises(ValueError):
            TSJEPAOD(variant=NAME, variant_params=dict(adapt_rate=1e-3), **self.kw).fit(self.X_train)
        with self.assertRaises(ValueError):
            TSJEPAOD(variant=NAME, variant_params=dict(buffer=0), **self.kw).fit(self.X_train)


if __name__ == '__main__':
    unittest.main()
