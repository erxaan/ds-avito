import sys
import unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / name) for name in ("src", "intent", "research", "v9")]

from metric import NDCG
from group_metric import Metric
from pointwise import prop
from neighbors_exact import corrected
from check_metric import reference


class RankingTest(unittest.TestCase):
    def test_linear_gain_and_ties(self):
        y = np.array([0, 1, 3, 0, 0, 1, 0])
        s = np.array([0, 0, 0, 1, 1, 2, 2])
        score = np.array([.5, .5, .9, .1, .2, .5, .5])
        expected = reference(s, y, score)
        np.testing.assert_allclose(NDCG(s, y).per_group(score), expected)
        np.testing.assert_allclose(Metric([3, 2, 2], y).per_group(score), expected)

    def test_cutoff(self):
        y = np.zeros(12)
        y[11] = 3
        e = Metric([12], y)
        self.assertEqual(e.score(-np.arange(12.)), 0)
        self.assertEqual(e.score(np.arange(12.)), 1)

    def test_no_evidence_preserves_order(self):
        e = Metric([3, 3], np.array([0, 1, 3, 1, 0, 3]))
        z = {"e": e, "norep": np.array([True, False])}
        base = np.array([.4, .5, .5, 0, 3, 2])
        zero = np.zeros((6, 3), "f")
        answer = prop(z, corrected(z, base, zero, .25, "all"),
                      np.zeros(6), .05, "no_history_repeat")
        np.testing.assert_array_equal(np.lexsort((-answer, e.g)),
                                      np.lexsort((-base, e.g)))


if __name__ == "__main__":
    unittest.main()
