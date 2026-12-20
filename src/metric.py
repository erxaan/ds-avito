import numpy as np

W = 1.0 / np.log2(np.arange(2, 12))
C = np.r_[0.0, W.cumsum()]


class NDCG:
    """строки должны идти по (search_id, item_id), при равных скорах решает item_id"""

    def __init__(self, groups, y):
        self.y = np.asarray(y, dtype=np.float64)
        self.starts = np.r_[0, 1 + np.flatnonzero(np.diff(groups))]
        self.lengths = np.diff(np.r_[self.starts, len(y)])
        self.g = np.repeat(np.arange(len(self.starts), dtype=np.int32), self.lengths)
        cnt = np.add.reduceat((self.y > 0).astype(np.int32), self.starts)
        cnt3 = np.add.reduceat((self.y == 3).astype(np.int32), self.starts)
        self.idcg = C[cnt.clip(0, 10)] + 2 * C[cnt3.clip(0, 10)]
        self.ok = self.idcg > 0
        self.norm = self.y / np.where(self.ok, self.idcg, 1.0)[self.g]
        self.top = (np.arange(len(self.y)) - self.starts[self.g]).clip(max=10)
        self.weights = np.r_[W, 0.0][self.top]

    def per_group(self, p):
        idx = np.lexsort((-np.asarray(p), self.g))
        return np.add.reduceat(self.weights * self.norm[idx], self.starts)[self.ok]

    def score(self, p):
        return self.per_group(p).mean()
