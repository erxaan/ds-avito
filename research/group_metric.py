"""NDCG@10 с линейным gain"""

import numpy as np
W = 1 / np.log2(np.arange(2, 12))
C = np.r_[0.0, W.cumsum()]

class Metric:

    def __init__(self, lengths, y):
        self.y = np.asarray(y, dtype=np.float64)
        self.lengths = np.asarray(lengths, dtype=np.int64)
        assert self.lengths.size and self.lengths.min() > 0 and (self.lengths.sum() == len(y))
        self.starts = np.r_[0, np.cumsum(self.lengths)[:-1]]
        self.g = np.repeat(np.arange(len(self.starts)), self.lengths)
        a = np.add.reduceat(self.y > 0, self.starts)
        b = np.add.reduceat(self.y == 3, self.starts)
        self.idcg = C[a.clip(0, 10)] + 2 * C[b.clip(0, 10)]
        self.ok = self.idcg > 0
        self.norm = self.y / np.where(self.ok, self.idcg, 1)[self.g]
        self.weights = np.r_[W, 0.0][np.minimum(np.arange(len(y)) - self.starts[self.g], 10)]

    def per_group(self, p):
        p = np.asarray(p)
        assert p.shape == self.y.shape and np.isfinite(p).all()
        ix = np.lexsort((-p, self.g))
        return np.add.reduceat(self.weights * self.norm[ix], self.starts)[self.ok]

    def score(self, p):
        return float(self.per_group(p).mean())

    def stats(self, p):
        ix = np.lexsort((-np.asarray(p), self.g))
        top = self.weights > 0
        y = self.y[ix]
        v = self.per_group(p)
        return dict(ndcg=float(v.mean()), miss=int(np.sum(v == 0)), action10=int(np.sum((y > 0) & top)), contact10=int(np.sum((y == 3) & top)))


def center(x, e):
    c = x - np.add.reduceat(x, e.starts)[e.g] / e.lengths[e.g]
    return (c, np.sqrt(np.add.reduceat(c * c, e.starts)[e.g] / e.lengths[e.g]).clip(0.0001))


def interval(diff, blocks):
    gid = np.unique(blocks, return_inverse=True)[1]
    size = np.bincount(gid)
    total = np.bincount(gid, weights=diff)
    rng = np.random.default_rng(550)
    v = []
    for i in range(40):
        a = rng.integers(0, len(size), (100, len(size)))
        v.extend(total[a].sum(1) / size[a].sum(1))
    return np.quantile(v, [0.025, 0.975]).tolist()
