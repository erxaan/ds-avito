"""дополнительные признаки сравнения повторных показов"""

import numpy as np


def wider_inputs():
    h = np.load("broad.npz")
    near = np.load("neighbors.npz")
    a = dict(np.load("labels.npz"))
    av = (h["later_n"] > 0) & (h["later_gap"] > 0)
    old = (near["later_n"] > 0) & (near["later_gap"] > 0)
    f = {k: h[k][av] for k in h.files if k.startswith("later_")}
    n = np.load("num.npz")
    c = np.load("context.npz")
    for k in [
        "pctr",
        "pmed",
        "pstd",
        "prank",
        "user_item_views_7d",
        "user_logcat_views_7d",
        "user_views_7d",
        "pmax",
        "pz",
        "size",
        "item_age_days",
        "category",
        "pricez",
        "agez",
        "pricepct",
        "user_price_err",
    ]:
        f[k] = n[k][av]
    for k in [
        "repeat_p",
        "repeat_rel",
        "repeat_share",
        "repeats",
        "last_gap",
        "first_gap",
    ]:
        f[k] = c[k][av]
    delta = f["later_delta"]
    f["relative_to_dispersion"] = delta / (f["pstd"] + 0.001)
    f["delta_share"] = delta / (f["pctr"] + 0.001)
    f["norm_abs"] = np.abs(f["later_normalized"])
    f["shift"] = delta - f["later_mean"]
    f["multiple"] = f["last_gap"] - f["later_gap"]
    f["scale"] = np.abs(f["later_slope_resid"])
    f["upper"] = f["later_newp"] - f["pmed"]
    f["old"] = old[av]
    f["previously_seen"] = h["earlier_n"][av] > 0
    f["high_pctr_regime"] = n["pmed"][av] > 0.15
    f["jump"] = np.abs(delta) / (f["later_position_shift"] + 0.0002)
    f["ratio"] = f["later_newp"] / (f["pmax"] + 0.0001)
    f["dist_med"] = np.abs(f["upper"])
    f["pctr_cross"] = np.abs(delta) / (f["pmed"] + 0.01)
    f["high_change"] = np.abs(delta) / (np.abs(f["later_mean"]) + 0.0005)
    f["bestmatch"] = np.load("adjust.npz")["text_rank"][av]
    f["match"] = np.load("sim.npz")["match_blend"][av]
    return (a, av, np.stack(list(f.values()), axis=1).astype("float32"), list(f)), old
