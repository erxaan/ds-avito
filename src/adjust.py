"""сравнение цены, возраста, pCTR и текста внутри выдачи"""

import numpy as np
import pandas as pd


def build():
    n = np.load("num.npz")
    t = np.load("text.npz")
    sm = np.load("sim.npz")
    meta = np.load("labels.npz")
    starts = np.r_[0, 1 + np.flatnonzero(np.diff(meta["s"]))]
    sz = np.diff(np.r_[starts, len(meta["s"])])
    g = np.repeat(np.arange(len(sz), dtype="int32"), sz)

    def mean(v):
        return (np.add.reduceat(v.astype("float64"), starts) / sz)[g].astype("float32")

    def high(v):
        return np.maximum.reduceat(v, starts)[g]

    def rank(v):
        return (
            pd.Series(-v)
            .groupby(g, sort=False)
            .rank(method="average")
            .to_numpy("float32")
        )

    F = {}
    price = np.log(np.maximum(1, n["price"]))
    age = np.log1p(n["item_age_days"])
    u = n["price_vs_user_logcat_median_7d"]
    ua = n["user_price_err"]
    seen = n["user_item_views_7d"] > 0
    history = n["user_logcat_views_7d"]
    p = n["pctr"]
    match = (t["wlenmatch"] + sm["match_blend"] + t["trif1"]) / 3
    w = np.exp(6 * match)
    qcenter = mean(price * w) / mean(w)
    distance = price - qcenter
    for i, frac in enumerate([0.33, 0.75]):
        e = np.where(u > -100, abs(frac * u + (1 - frac) * distance), abs(distance))
        F["price_mix" + str(i)] = e
        F["price_mix_delta" + str(i)] = e - mean(e)
    F["prior_taste"] = np.where(u > -100, price - u - qcenter, -999)
    F["user_match"] = np.where(
        ua >= 0, np.exp(-np.clip(ua, 0, 10)) * (1 + 0.5 * match), 0
    )
    F["match_typical"] = match - 0.2 * abs(distance)
    F["match_max_gap"] = high(match) - match
    F["text_rank"] = rank(match)
    F["age_rel_history"] = age - np.log1p(
        np.maximum(0, n["user_logcat_hours_since_view"]) / 24
    )
    F["before_last"] = n["age_vs_last"] < 0
    F["cheap_sim"] = np.maximum(-2, np.minimum(2, sm["relative_price_sim"])) * match
    F["age_spread"] = high(age) + high(-age)
    F["mean_taste"] = mean(F["user_match"])
    F["max_taste"] = high(F["user_match"]) - F["user_match"]
    F["p_robust"] = (p - n["pmed"]) / (mean(np.abs(p - n["pmed"])) + 0.0002)
    F["p_corr_price"] = mean(n["pz"] * n["pricez"])
    F["p_corr_age"] = mean(n["pz"] * n["agez"])
    F["p_corr_match"] = mean(n["pz"] * (match - mean(match))) / (
        np.sqrt(mean((match - mean(match)) ** 2)) + 0.01
    )
    F["p_residual"] = (
        n["pz"] - n["pricez"] * F["p_corr_price"] - n["agez"] * F["p_corr_age"]
    )
    F["p_mad"] = mean(abs(p - n["pmed"]))
    F["seen_relative_price"] = np.where(
        high(seen), abs(price - mean(price * seen) / (mean(seen) + 1e-6)), -999
    )
    F["seen_max"] = np.where(
        seen, n["user_item_views_7d"] / (high(n["user_item_views_7d"]) + 0.01), 0
    )
    F["evidence"] = np.log1p(np.maximum(history, 0)) * F["user_match"]
    F["ctr_ref"] = np.log(p + 0.01) - np.log(mean(p) + 0.01)
    F["near_market"] = np.exp(-abs(distance)) * F["user_match"]
    np.savez("adjust.npz", **{k: v.astype("float32") for k, v in F.items()})


if __name__ == "__main__":
    build()
