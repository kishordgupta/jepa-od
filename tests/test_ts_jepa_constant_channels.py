"""Unit tests for the ``constant_channels`` setting of TSJEPAOD."""

import pickle
import unittest

import numpy as np
from sklearn.base import clone

from jepa_od import TSJEPAOD

KW = dict(
    window_size=40,
    patch_len=5,
    epochs=1,
    max_train_windows=200,
    d_model=16,
    n_heads=2,
    n_layers=1,
    device='cpu',
)


def _series(n=600, seed=0, constant=True):
    """Two moving channels and, with ``constant``, two channels that have one value."""
    rng = np.random.RandomState(seed)
    t = np.arange(n)
    columns = [np.sin(t / 7.0) + 0.1 * rng.randn(n), np.cos(t / 11.0) + 0.1 * rng.randn(n)]
    if constant:
        columns += [np.full(n, 3.7), np.zeros(n)]
    return np.column_stack(columns)


def _share(moved, window_size, step=1, use_max=False):
    """The alarm of every timestamp, window by window."""
    n = len(moved)
    hit, over = np.zeros(n), np.zeros(n)
    for start in range(0, n - window_size + 1, step):
        over[start : start + window_size] += 1
        hit[start : start + window_size] += moved[start : start + window_size].any()
    if use_max:
        return (hit > 0).astype(float)
    return hit / np.maximum(over, 1)


class TestConstantChannels(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X = _series()
        cls.Y = _series(n=400, seed=1)
        cls.moved = np.zeros(len(cls.Y), dtype=bool)
        cls.moved[[150, 151, 152, 300]] = True
        cls.Y[cls.moved, 2] = 4.2  # a channel that is constant in training has another value in four rows
        cls.fitted = {name: TSJEPAOD(constant_channels=name, **KW).fit(cls.X) for name in ('amplify', 'unit', 'alarm')}

    def test_default_is_the_rule_of_before(self):
        plain = TSJEPAOD(**KW).fit(self.X)
        self.assertEqual(plain.constant_channels, 'amplify')
        np.testing.assert_array_equal(plain.X_mean_, self.X.mean(0))
        np.testing.assert_array_equal(plain.X_std_, self.X.std(0) + 1e-8)
        np.testing.assert_array_equal(plain.const_channels_, [False, False, True, True])
        amplify = self.fitted['amplify']
        np.testing.assert_array_equal(plain.decision_scores_, amplify.decision_scores_)
        np.testing.assert_array_equal(plain.decision_function(self.Y), amplify.decision_function(self.Y))

    def test_amplify_multiplies_a_change_by_1e8(self):
        det = self.fitted['amplify']
        Ys = (self.Y - det.X_mean_) / det.X_std_
        self.assertGreater(np.abs(Ys[self.moved, 2]).min(), 1e7)

    def test_unit_divides_by_one(self):
        det = self.fitted['unit']
        np.testing.assert_array_equal(det.X_std_[2:], [1.0, 1.0])
        np.testing.assert_array_equal(det.X_mean_[2:], [3.7, 0.0])
        np.testing.assert_array_equal(det.X_std_[:2], self.X[:, :2].std(0) + 1e-8)
        Xs = (self.X - det.X_mean_) / det.X_std_
        self.assertTrue((Xs[:, 2:] == 0).all())  # exactly zero in training
        scores = det.decision_function(self.Y)
        self.assertTrue(np.isfinite(scores).all())
        self.assertLess(scores.max(), 1e-3 * self.fitted['amplify'].decision_function(self.Y).max())

    def test_training_scores_are_those_of_unit(self):
        unit, alarm = self.fitted['unit'], self.fitted['alarm']
        np.testing.assert_array_equal(unit.decision_scores_, alarm.decision_scores_)
        self.assertEqual(unit.threshold_, alarm.threshold_)
        np.testing.assert_array_equal(unit.labels_, alarm.labels_)
        np.testing.assert_array_equal(alarm.decision_function(self.X), unit.decision_function(self.X))
        self.assertEqual(alarm.alarm_size_, np.ptp(alarm.decision_scores_))
        self.assertGreater(alarm.alarm_size_, 0)

    def test_alarm_is_unit_plus_the_share_of_raised_windows(self):
        unit, alarm = self.fitted['unit'], self.fitted['alarm']
        base, raised = unit.decision_function(self.Y), alarm.decision_function(self.Y)
        share = _share(self.moved, KW['window_size'])
        np.testing.assert_allclose(raised - base, alarm.alarm_size_ * share, rtol=0, atol=1e-9 * alarm.alarm_size_)
        self.assertEqual(share.max(), 1.0)  # rows 150 to 152: every window over them holds one of the rows
        far = share == 0
        self.assertTrue(far.any())
        np.testing.assert_array_equal(raised[far], base[far])
        # a row all of whose windows are raised is an outlier
        self.assertTrue((alarm.predict(self.Y)[share == 1] == 1).all())

    def test_another_value_in_every_row_keeps_the_order(self):
        unit, alarm = self.fitted['unit'], self.fitted['alarm']
        Z = _series(n=400, seed=2)
        Z[:, 3] = 1.0
        base, raised = unit.decision_function(Z), alarm.decision_function(Z)
        np.testing.assert_allclose(raised - base, alarm.alarm_size_, rtol=0, atol=1e-9 * alarm.alarm_size_)
        np.testing.assert_array_equal(np.argsort(raised, kind='stable'), np.argsort(base, kind='stable'))

    def test_step_and_max_aggregation(self):
        for step, aggregation in ((1, 'max'), (3, 'mean'), (7, 'max')):
            det = TSJEPAOD(constant_channels='alarm', step=step, score_aggregation=aggregation, **KW).fit(self.X)
            raised = det.decision_function(self.Y)
            det.constant_channels = 'unit'
            base = det.decision_function(self.Y)
            share = _share(self.moved, KW['window_size'], step, aggregation == 'max')
            np.testing.assert_allclose(raised - base, det.alarm_size_ * share, rtol=0, atol=1e-9 * det.alarm_size_)

    def test_every_score_and_other_versions(self):
        cases = [dict(score=score) for score in ('pred', 'embed', 'combined', 'window', 'multiscale')]
        cases += [dict(variant=variant) for variant in ('tsjepa', 'lewm', 'phasejepa')]
        for case in cases:
            det = TSJEPAOD(constant_channels='alarm', **dict(KW, **case)).fit(self.X)
            raised = det.decision_function(self.Y)
            det.constant_channels = 'unit'
            base = det.decision_function(self.Y)
            share = _share(self.moved, KW['window_size'])
            np.testing.assert_allclose(
                raised - base, det.alarm_size_ * share, rtol=0, atol=1e-9 * det.alarm_size_, err_msg=str(case)
            )
            self.assertEqual(det.alarm_size_, np.ptp(det.decision_scores_), case)

    def test_no_constant_channel_no_difference(self):
        X, Y = _series(constant=False), _series(n=400, seed=1, constant=False)
        scores = []
        for name in ('amplify', 'unit', 'alarm'):
            det = TSJEPAOD(constant_channels=name, **KW).fit(X)
            self.assertFalse(det.const_channels_.any())
            scores.append(det.decision_function(Y))
        np.testing.assert_array_equal(scores[0], scores[1])
        np.testing.assert_array_equal(scores[0], scores[2])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            TSJEPAOD(constant_channels='drop', **KW).fit(self.X)

    def test_clone_and_pickle(self):
        alarm = self.fitted['alarm']
        self.assertEqual(clone(alarm).constant_channels, 'alarm')
        again = pickle.loads(pickle.dumps(alarm))
        np.testing.assert_array_equal(again.decision_function(self.Y), alarm.decision_function(self.Y))


if __name__ == '__main__':
    unittest.main()
