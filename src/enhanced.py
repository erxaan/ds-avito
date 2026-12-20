"""LightGBM с признаками повторных показов"""

import numpy as np
from rank import fit, load_data


def extra():
    h = np.load("broad.npz")
    flag = np.load("labels.npz")["day"] >= 3
    F = {}
    for k in [
        "delta",
        "gap",
        "n",
        "normalized",
        "aligned",
        "samecity",
        "samequery",
        "time_err",
        "third_delta",
        "third_gap",
        "abs_change",
        "share",
        "newp",
        "prior_delta",
        "slope_resid",
        "mean",
    ]:
        F["flex_" + k] = h["later_" + k]
    F["flex_age_change"] = h["earlier_delta"]
    F["flex_prev_gap"] = h["earlier_gap"]
    F["flex_jump"] = np.where(flag, h["later_delta"], -999)
    F["flex_move"] = np.where(flag, h["later_abs_change"], -999)
    F["flex_rise"] = np.where(flag, h["later_slope_resid"], -999)
    F["flex_rel"] = h["later_delta"] / (np.load("num.npz")["pstd"] + 0.001)
    np.savez("extra.npz", **F)


def train(split=4, seed=617, recency=1.5):
    extra()
    matrix = load_data(
        split == 4, "more", split, extras=["era.npz", "session.npz", "extra.npz"]
    )
    fit(matrix, "soft", 140, seed, 23, 0.108, "plus" + str(split), recency=recency)


if __name__ == "__main__":
    train()
