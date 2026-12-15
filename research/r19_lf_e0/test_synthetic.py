"""No H600, detector, GPU or historical pool files. Run with the repository on PYTHONPATH."""
import unittest
import numpy as np
from sklearn.metrics import roc_auc_score
import lf_e0 as L


class Synthetic(unittest.TestCase):
    def test_assignment_and_features(self):
        b = L.Box(1, (.4, .4, .2, .2), .5)
        c = L.replace(b, category=2, confidence=.7)
        d = L.replace(b, confidence=.4)
        self.assertEqual(L.match([d, b, c], [b]), {0: 1})
        X, y, _, _, up, _ = L.table({'im': [b, c, d]}, {'im': [b]})
        np.testing.assert_equal(y, [1, 0, 0])
        np.testing.assert_equal(up, [False, True, False])
        np.testing.assert_allclose(X[2], [.4, 3, 2, .2, .2, .04, 1., .8, 1, .7, 1])
        self.assertEqual(X[0, 7], 0.)
        self.assertEqual(len(L.nms([d, b, c], .7)), 2)

    def test_dose_and_order(self):
        p = np.array([.004, .009, .01, .05, .04])
        hi = p > .004
        mask = L.select(hi, p, np.ones(5), .5)
        np.testing.assert_array_equal(mask, [0, 1, 1, 0, 0])
        bank = {'x': [L.Box(0, (.5, .5, .1, .1), v) for v in p]}
        np.testing.assert_allclose([r.confidence for r in L.suppress(bank, mask)['x']], [.004, .001, .05, .04])
        self.assertEqual(len(bank['x']), 5)

    def test_auc(self):
        p = np.array([.5, .5, .4, .9, .5, .9])
        y = np.array([1, 0, 1, 1, 0, 0], np.uint8)
        idx = np.repeat(np.arange(3), 2)
        d = np.array([[2, 1, 0], [1, 1, 1], [3, 0, 0]])
        auc, out = L.auc_draws(p, y, idx, d)
        self.assertAlmostEqual(roc_auc_score(y, p), auc)
        np.testing.assert_allclose(out, [roc_auc_score(y, p, sample_weight=w[idx]) for w in d])

    def test_synthetic_heads(self):
        rng = np.random.default_rng(31)
        X = rng.random((1300, 11))
        y = (X[:, 3] < .3).astype(np.uint8)
        cls = rng.integers(0, 12, len(y))
        z = L.permute(y, cls, X[:, 5])
        k = 3*cls + np.searchsorted(np.quantile(X[:, 5], [1/3, 2/3]), X[:, 5])
        np.testing.assert_equal(np.bincount(k, weights=y), np.bincount(k, weights=z))
        models = {**L.heads(X, y, cls, 'B'), **L.heads(X, y, cls, 'A')}
        self.assertEqual(set(models), {'SCORE', 'L5', 'PERM', 'INS'})
        self.assertEqual(models['SCORE'].n_features_in_, 1)
        self.assertEqual(models['L5'].n_features_in_, 11)
        with self.assertRaises(AssertionError):
            L.heads(X, y, cls, 'H')
        bank = {i: [L.Box(0, (.5, .5, .1, .1), .95), L.Box(1, (.2, .3, .1, .1), .75),
                    L.Box(1, (.5, .5, .1, .1), .01), L.Box(0, (.8, .8, .1, .1), .1)] for i in range(4)}
        d, cuts, _ = L.diagnostics(bank, {i: v[:1] for i, v in bank.items()}, models, .5, np.eye(4, dtype=int))
        self.assertTrue(all(mask.sum() == 4 for mask in cuts.values()))
        self.assertFalse(L.g0(d)['frozen'])

    def test_admission(self):
        x = {a: dict(delta=d, ci95=[.001, .05]) for a, d in
             [('NATIVE', .02), ('INS', -.01), ('SCORE', .003), ('PERM', .01)]}
        self.assertEqual(L.g0({'L5_minus': x}), dict(frozen=True, kiro=False))
        x['SCORE']['delta'] = 0
        self.assertFalse(L.g0({'L5_minus': x})['frozen'])


if __name__ == '__main__':
    unittest.main()
