"""фиксированная смесь базовых моделей"""

import numpy as np
from submission import submit


def scores(test):
    tag = "5" if test else "4"
    recency = np.load("era" + tag + ".npz")["120"]
    context = np.load("plus" + tag + ".npz")["140"]
    mlp = np.load("nn" + tag + ".npy")
    correction = np.load("nncorr" + tag + ".npy")
    assert all(v.shape == recency.shape for v in (context, mlp, correction))
    score = 0.10 * recency + 0.45 * context + 0.45 * (mlp + correction)
    assert np.isfinite(score).all()
    return score


def finish(data, dst):
    submit(scores(True), data, dst)
    (dst / "submission-top10.txt").rename(dst / "submission-top10-v3.txt")
