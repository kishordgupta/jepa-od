"""Unit tests for the version of TSJEPAOD added after 0.10.0:
'intact-4od-jepa'."""

import math
import pickle
import unittest

import numpy as np
import torch
from pyod.utils.data import generate_ts_data
from sklearn.base import clone

from jepa_od import EXPERIMENTAL_VARIANTS, TSJEPAOD
from jepa_od._recipes import RECIPES
from jepa_od._recipes6 import Intact4OD
from jepa_od._variant_nets6 import OVERFLOW_SCORE, Intact4ODCore
from jepa_od.ts_jepa import _VARIANTS

NAME = 'intact-4od-jepa'
ACTION = dict(pred_score='action')
SMALL = dict(d_model=16, n_heads=2, n_layers=1)
STATE = dict(frac=0.0, epoch=0, n_epochs=1)


class TestIntact4OD(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X_train, cls.X_test, cls.y_train, cls.y_test = generate_ts_data(
            n_train=1500, n_test=600, n_channels=3, contamination=0.05, anomaly_type='both', random_state=1
        )
        cls.kw = dict(variant=NAME, window_size=40, patch_len=5, epochs=3, score='pred', random_state=3, verbose=0)
        cls.fitted = TSJEPAOD(**cls.kw).fit(cls.X_train)
        cls.fitted_action = TSJEPAOD(variant_params=ACTION, **cls.kw).fit(cls.X_train)

    def batch(self, det, n=32):
        W = det._windows((self.X_train - det.X_mean_) / det.X_std_, det.window_size, 5)
        return torch.from_numpy(det._to_patches(W)[:n])

    def test_registry(self):
        self.assertEqual(_VARIANTS[41:42], (NAME,))
        self.assertEqual(len(set(_VARIANTS)), len(_VARIANTS))
        self.assertIn(NAME, EXPERIMENTAL_VARIANTS)
        recipe = RECIPES[NAME]
        self.assertIn('arXiv:2607.26056', recipe.__doc__)
        self.assertIn('Ours:', recipe.__doc__)
        self.assertFalse(recipe.masked)
        self.assertIsNone(recipe.ema_schedule)
        self.assertIsNone(recipe.ema_momentum)
        # the weights of the paper; the width and the score are the library's
        self.assertEqual(
            recipe.params,
            dict(sigreg_weight=0.02, inv_weight=0.1, goal_weight=0.05, head_width=None, pred_score='latent'),
        )

    def test_scores(self):
        for params in (None, ACTION):
            for score in ('pred', 'embed', 'combined', 'window', 'multiscale'):
                clf = TSJEPAOD(variant_params=params, **dict(self.kw, score=score)).fit(self.X_train)
                self.assertEqual(clf.decision_scores_.shape, (len(self.X_train),))
                self.assertTrue(np.isfinite(clf.decision_scores_).all(), (params, score))
                s = clf.decision_function(self.X_test)
                self.assertEqual(s.shape, (len(self.X_test),))
                self.assertTrue(np.isfinite(s).all(), (params, score))

    def test_deterministic_clone_pickle(self):
        for clf, params in ((self.fitted, None), (self.fitted_action, ACTION)):
            again = TSJEPAOD(variant_params=params, **self.kw).fit(self.X_train)
            np.testing.assert_array_equal(again.decision_scores_, clf.decision_scores_)
            self.assertEqual(clone(clf).get_params()['variant'], NAME)
            first = clf.decision_function(self.X_test)
            np.testing.assert_array_equal(clf.decision_function(self.X_test), first)
            loaded = pickle.loads(pickle.dumps(clf))
            np.testing.assert_array_equal(loaded.decision_function(self.X_test), first)

    def test_untrained_is_lewm(self):
        kw = dict(self.kw, epochs=0)
        mine = TSJEPAOD(**kw).fit(self.X_train).decision_scores_
        lewm = TSJEPAOD(**dict(kw, variant='lewm')).fit(self.X_train).decision_scores_
        np.testing.assert_array_equal(mine, lewm)
        self.assertFalse(np.allclose(mine, self.fitted.decision_scores_))
        # without the two terms of the operator, the loss of a batch is that of 'lewm' at the same weight
        clf, xb = self.fitted, self.batch(self.fitted)
        off = dict(clf.variant_params_, inv_weight=0.0, goal_weight=0.0, sigreg_weight=0.1)
        with torch.no_grad():
            a = RECIPES[NAME].loss(clf, clf.model_, xb, None, None, torch.Generator().manual_seed(0), STATE, off)
            b = RECIPES['lewm'].loss(
                clf, clf.model_, xb, None, None, torch.Generator().manual_seed(0), STATE, RECIPES['lewm'].params
            )
            full = RECIPES[NAME].loss(
                clf, clf.model_, xb, None, None, torch.Generator().manual_seed(0), STATE, clf.variant_params_
            )
        self.assertEqual([v.item() for v in a], [v.item() for v in b])
        self.assertEqual(full[1].item(), b[1].item())  # the second value is the latent loss alone
        self.assertNotEqual(full[0].item(), b[0].item())

    def test_univariate_small_windows(self):
        for params in (None, ACTION):
            uni = TSJEPAOD(variant_params=params, **dict(self.kw, epochs=1)).fit(self.X_train[:, 0])
            self.assertTrue(np.isfinite(uni.decision_scores_).all())
            for patch_len in (1, 5):  # two and three patches; one timestamp per patch
                for n in (2, 3):
                    small = TSJEPAOD(
                        variant=NAME,
                        variant_params=params,
                        window_size=n * patch_len,
                        patch_len=patch_len,
                        epochs=1,
                        random_state=0,
                    ).fit(self.X_train[:400])
                    self.assertTrue(np.isfinite(small.decision_scores_).all(), (params, patch_len, n))

    def test_masks_are_ignored(self):
        other = TSJEPAOD(**dict(self.kw, mask_mode='forecast', mask_ratio=0.6)).fit(self.X_train)
        np.testing.assert_array_equal(other.decision_scores_, self.fitted.decision_scores_)

    def test_variant_params(self):
        for change in (
            dict(inv_weight=0.0),
            dict(goal_weight=0.0),
            dict(sigreg_weight=0.1),
            dict(head_width=24),
            ACTION,
        ):
            clf = TSJEPAOD(variant_params=change, **self.kw).fit(self.X_train)
            for key, value in change.items():
                self.assertEqual(clf.variant_params_[key], value)
            self.assertFalse(np.allclose(clf.decision_scores_, self.fitted.decision_scores_), change)
        self.assertEqual(self.fitted.model_.operator[0].out_features, 4 * self.fitted.model_.d_model)
        with self.assertRaises(ValueError):
            TSJEPAOD(variant_params=dict(action_weight=1.0), **self.kw).fit(self.X_train)
        with self.assertRaises(ValueError):
            TSJEPAOD(variant_params=dict(pred_score='energy'), **self.kw).fit(self.X_train)

    def test_training_lowers_the_losses(self):
        """The latent loss and the two losses of the operator on a batch
        of training windows, before and after training."""
        values = []
        for det in (TSJEPAOD(**dict(self.kw, epochs=0)).fit(self.X_train), self.fitted):
            xb = self.batch(det, 128)
            with torch.no_grad():
                gen = torch.Generator().manual_seed(0)
                latent = RECIPES[NAME].loss(det, det.model_, xb, None, None, gen, STATE, det.variant_params_)[1].item()
                z = det.model_.token_embeddings(xb)
                # SIGReg spreads the embeddings out: compare with their variance
                latent /= z.reshape(-1, z.size(-1)).var(0).mean().item()
                local, goal = Intact4OD.intent_losses(det.model_, xb, z)
            values.append((latent, local.item(), goal.item()))
        for before, after in zip(*values):
            self.assertLess(after, before)

    def test_changes(self):
        x = torch.arange(24, dtype=torch.float32).reshape(1, 4, 6) ** 2
        action, previous = Intact4ODCore.changes(x)
        self.assertEqual(action.shape, (1, 3, 6))
        torch.testing.assert_close(action, x[:, 1:] - x[:, :-1])
        self.assertEqual(previous[:, 0].abs().sum().item(), 0.0)  # nothing before the first patch
        torch.testing.assert_close(previous[:, 1:], action[:, :-1])

    def test_operator(self):
        torch.manual_seed(0)
        net = Intact4ODCore(n_tokens=6, in_dim=8, **SMALL)
        self.assertEqual(net.operator[0].in_features, 4 * 16)
        self.assertEqual(net.operator[-1].out_features, 2 * 8)
        z, intent = torch.randn(5, 4, 16), torch.randn(5, 4, 16)
        previous, action = torch.randn(5, 4, 8), torch.randn(5, 4, 8)
        mean, log_std = net.action_law(z, intent, previous)
        self.assertEqual((mean.shape, log_std.shape), ((5, 4, 8), (5, 4, 8)))
        # a Gaussian likelihood, averaged over the values of a patch
        want = -torch.distributions.Normal(mean, log_std.exp()).log_prob(action).mean(-1)
        torch.testing.assert_close(net.action_nll(z, intent, previous, action), want)
        # every input is read: the embedding, the intent, their product and the previous action
        for changed in (
            net.action_law(z + 1.0, intent, previous),
            net.action_law(z, intent + 1.0, previous),
            net.action_law(z, intent, previous + 1.0),
        ):
            self.assertFalse(torch.allclose(changed[0], mean))
        # the log standard deviation stays in [-5, 2]
        with torch.no_grad():
            net.operator[-1].bias[8:] = 50.0
            self.assertTrue((net.action_law(z, intent, previous)[1] == 2.0).all())
            net.operator[-1].bias[8:] = -50.0
            self.assertTrue((net.action_law(z, intent, previous)[1] == -5.0).all())
            # an operator that knows nothing: mean 0 and standard deviation 1
            torch.nn.init.zeros_(net.operator[-1].weight)
            torch.nn.init.zeros_(net.operator[-1].bias)
            nll = net.action_nll(z, intent, previous, action)
        torch.testing.assert_close(nll, 0.5 * action.pow(2).mean(-1) + 0.5 * math.log(2 * math.pi))

    def test_intents(self):
        """The local intent trains the embeddings of both patches; the goal
        intent sends no gradient to the goal."""
        torch.manual_seed(0)
        net = Intact4ODCore(n_tokens=6, in_dim=8, **SMALL)
        xb = torch.randn(4, 6, 8)
        z = torch.randn(4, 6, 16, requires_grad=True)
        local, goal = Intact4OD.intent_losses(net, xb, z)
        (g_local,) = torch.autograd.grad(local, z, retain_graph=True)
        (g_goal,) = torch.autograd.grad(goal, z)
        self.assertTrue((g_local.abs().sum(-1) > 0).all())
        self.assertTrue((g_goal[:, :-1].abs().sum(-1) > 0).all())
        self.assertEqual(g_goal[:, -1].abs().sum().item(), 0.0)
        # the two calls differ in the intent only: equal where the next patch is the goal
        action, previous = net.changes(xb)
        with torch.no_grad():
            here = z[:, :-1]
            per_local = net.action_nll(here, z[:, 1:] - here, previous, action)
            per_goal = net.action_nll(here, z[:, -1:] - here, previous, action)
        torch.testing.assert_close(per_local[:, -1], per_goal[:, -1])
        self.assertFalse(torch.allclose(per_local[:, :-1], per_goal[:, :-1]))
        torch.testing.assert_close(local, per_local.mean())
        torch.testing.assert_close(goal, per_goal.mean())

    def test_pred_scores(self):
        torch.manual_seed(0)
        x = torch.randn(3, 6, 8)
        idx = torch.arange(1, 6).unsqueeze(0)
        latent = Intact4ODCore(n_tokens=6, in_dim=8, **SMALL).eval()
        acting = Intact4ODCore(n_tokens=6, in_dim=8, pred_score='action', **SMALL).eval()
        acting.load_state_dict(latent.state_dict())
        with torch.no_grad():
            pred, tgt, reg, _ = latent(x)
            z = reg[0]
            action, previous = latent.changes(x)
            err_latent, h = latent.multi_mask_errors(x, None, idx)
            err_action, h_action = acting.multi_mask_errors(x, None, idx)
            torch.testing.assert_close(err_latent, (pred - tgt).pow(2).mean(-1).unsqueeze(1))
            # the operator is called with the move the predictor expects
            want = acting.action_nll(z[:, :-1], pred - z[:, :-1], previous, action)
            torch.testing.assert_close(err_action, want.unsqueeze(1))
            torch.testing.assert_close(h, z)
            torch.testing.assert_close(h_action, z)
            # the law of a change is made without that change: another last patch leaves it as it was
            law = acting.action_law(z[:, :-1], pred - z[:, :-1], previous)
            other = x.clone()
            other[:, -1] += 3.0
            pred2, _, reg2, _ = acting(other)
            z2 = reg2[0]
            law2 = acting.action_law(z2[:, :-1], pred2 - z2[:, :-1], acting.changes(other)[1])
            torch.testing.assert_close(law2[0], law[0])
            torch.testing.assert_close(law2[1], law[1])
            self.assertFalse(
                torch.allclose(acting.multi_mask_errors(other, None, idx)[0][:, 0, -1], err_action[:, 0, -1])
            )
        with self.assertRaises(ValueError):
            Intact4ODCore(n_tokens=6, in_dim=8, pred_score='energy', **SMALL)

    def test_action_score_stays_finite(self):
        """Values many orders of magnitude outside the training range overflow the operator; the score of such
        a patch is a large finite value, not NaN, and the detector returns finite scores."""
        torch.manual_seed(0)
        net = Intact4ODCore(n_tokens=6, in_dim=8, pred_score='action', **SMALL).eval()
        x = torch.randn(3, 6, 8)
        x[1, 3:] = 1e30
        idx = torch.arange(1, 6).unsqueeze(0)
        with torch.no_grad():
            pred, _, reg, _ = net(x)
            raw = net.action_nll(reg[0][:, :-1], pred - reg[0][:, :-1], *net.changes(x)[::-1])
            err = net.multi_mask_errors(x, None, idx)[0][:, 0]
        self.assertFalse(torch.isfinite(raw[1]).all())  # without the guard the likelihood is not a number
        self.assertTrue(torch.isfinite(err).all())
        self.assertEqual(err[1].max().item(), float(np.float32(OVERFLOW_SCORE)))  # as a float32
        torch.testing.assert_close(err[0], raw[0])  # ordinary windows are untouched
        torch.testing.assert_close(err[2], raw[2])
        # 1e25 is past the point where the squared error of the default score overflows in every version of
        # the detector; 1e15 is not
        for clf, value in ((self.fitted_action, 1e25), (self.fitted_action, 1e15), (self.fitted, 1e15)):
            far = self.X_test.copy()
            far[300:320] = value
            s = clf.decision_function(far)
            self.assertTrue(np.isfinite(s).all(), value)
            self.assertGreater(s[300:320].min(), np.delete(s, np.s_[290:330]).max())

    def test_action_score_follows_the_series(self):
        """With the 'action' score, a jump of the series raises the score
        of the patch it leads into."""
        clf = self.fitted_action
        calm = (self.X_train[:400] - clf.X_mean_) / clf.X_std_
        jump = calm.copy()
        jump[200:] += 6.0
        s_calm = clf._score_series(calm, torch.device('cpu'))[0]
        s_jump = clf._score_series(jump, torch.device('cpu'))[0]
        self.assertGreater(s_jump[200:205].mean(), s_calm[200:205].mean() + 1.0)


if __name__ == '__main__':
    unittest.main()
