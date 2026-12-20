"""Listwise-поправка для повторных показов

базовые скоры берём с отложенного дня
если повтора нет, поправка равна 0"""

import lightgbm as lgb
import numpy as np
from metric import NDCG


def make_inputs():
    a = dict(np.load("labels.npz"))
    h = np.load("neighbors.npz")
    c = np.load("context.npz")
    n = np.load("num.npz")
    available = (h["later_n"] > 0) & (h["later_gap"] > 0)
    F = {k: h[k][available] for k in h.files if k.startswith("later_")}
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
    ]:
        F[k] = n[k][available]
    for k in [
        "repeat_p",
        "repeat_rel",
        "repeat_share",
        "repeats",
        "last_gap",
        "first_gap",
    ]:
        F[k] = c[k][available]
    delta = F["later_delta"]
    F["absolute"] = np.abs(delta)
    F["relative_to_dispersion"] = delta / (F["pstd"] + 0.001)
    F["delta_share"] = delta / (F["pctr"] + 0.001)
    F["norm_abs"] = np.abs(F["later_normalized"])
    F["shift"] = delta - F["later_mean"]
    F["multiple"] = F["last_gap"] - F["later_gap"]
    F["strength"] = F["later_n"] / F["size"]
    F["scale"] = np.abs(F["later_slope_resid"])
    F["upper"] = F["later_newp"] - F["pmed"]
    F["prev_delta"] = np.where(
        h["earlier_n"][available] > 0, h["earlier_delta"][available], -999
    )
    return a, available, np.stack(list(F.values()), axis=1).astype("float32"), list(F)


def calibrate(
    inputs,
    base_cal,
    base_out,
    fit_mask,
    out_mask,
    steps=65,
    seed=421,
    rate=0.11,
    leaves=9,
    verbose=False,
):
    a, available, X, names = inputs
    train = fit_mask[available]
    infer = out_mask[available]
    rows = np.flatnonzero(available[fit_mask])
    out_rows = np.flatnonzero(available[out_mask])
    if not len(out_rows) or len(rows) < 100:
        # без достаточного числа повторов поправка не обучается
        return np.zeros_like(base_out)
    nd = NDCG(a["s"][fit_mask], a["target"][fit_mask])
    g = nd.g[rows]
    target = nd.norm[rows]
    total = np.add.reduceat(nd.norm, nd.starts)
    w = np.exp(np.clip(base_cal, -15, 15))
    w /= np.add.reduceat(w, nd.starts)[nd.g]
    w = w[rows]
    # для остальных объявлений логиты в softmax фиксированы
    other = np.maximum(0, 1.0 - np.bincount(g, weights=w, minlength=len(total)))

    def objective(raw, ds):
        u = w * np.exp(np.clip(raw, -10, 10))
        p = u / np.maximum(
            (other + np.bincount(g, weights=u, minlength=len(total)))[g], 1e-12
        )
        pred = total[g] * p
        return pred - target, pred * (1 - p) + 1e-6

    model = lgb.train(
        {
            "objective": objective,
            "metric": "None",
            "learning_rate": rate,
            "max_depth": 5,
            "num_leaves": leaves,
            "min_data_in_leaf": 42,
            "lambda_l2": 2.8,
            "feature_fraction": 0.76,
            "bagging_fraction": 0.90,
            "bagging_freq": 1,
            "seed": seed,
            "num_threads": 1,
            "force_col_wise": True,
            "deterministic": True,
            "verbosity": -1,
            "max_bin": 100,
        },
        lgb.Dataset(X[train], label=target, feature_name=names),
        num_boost_round=steps,
    )
    correction = np.zeros_like(base_out)
    correction[out_rows] = model.predict(X[infer], raw_score=True, num_threads=1)
    if verbose:
        imp = model.feature_importance("gain")
        print(
            "calib",
            len(rows),
            len(out_rows),
            [
                (names[i], round(float(100 * imp[i] / imp.sum()), 2))
                for i in np.argsort(-imp)[:8]
            ],
            flush=True,
        )
    return correction
