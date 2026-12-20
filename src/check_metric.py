import numpy as np
from metric import NDCG


def reference(s, y, v):
    result = []
    for group in np.unique(s):
        ix = np.flatnonzero(s == group)
        if max(y[ix]) == 0:
            continue
        top = sorted(ix, key=lambda i: (-v[i], i))[:10]
        best = sorted(ix, key=lambda i: -y[i])[:10]

        def dcg(ids):
            return sum(float(y[i]) / np.log2(2 + j) for j, i in enumerate(ids))

        result.append(dcg(top) / dcg(best))
    return np.array(result)


def test():
    r = np.random.default_rng(128)
    s = np.repeat(np.arange(70), r.integers(1, 70, 70))
    y = r.choice([0, 1, 3], len(s), p=[0.87, 0.1, 0.03])
    y[s == 0] = 0
    eval = NDCG(s, y)
    for v in (r.normal(size=len(s)), r.integers(0, 5, len(s)), np.zeros(len(s)), y):
        np.testing.assert_allclose(eval.per_group(v), reference(s, y, v), rtol=1e-12)
    print("OK")


if __name__ == "__main__":
    test()
