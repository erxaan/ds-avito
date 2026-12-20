import numpy as np
import pandas as pd


def build():
    meta = np.load("labels.npz")
    s = meta["s"]
    n = np.load("num.npz")
    t = np.load("text.npz")
    r = np.load("sim.npz")
    learn = np.load("termsplus.npz")
    st = np.r_[0, np.flatnonzero(np.diff(s)) + 1]
    sz = np.diff(np.r_[st, len(s)])
    g = np.repeat(np.arange(len(st)), sz)

    def mean(v):
        return (np.add.reduceat(v.astype("float64"), st) / sz)[g].astype("float32")

    def med(v):
        return (
            pd.Series(v).groupby(g, sort=False).transform("median").to_numpy("float32")
        )

    def rank(v):
        return (
            pd.Series(v)
            .groupby(g, sort=False)
            .rank(method="average")
            .to_numpy("float32")
            - 0.5
        ) / sz[g]

    def high(v):
        return np.maximum.reduceat(v, st)[g]

    def add(k, v):
        F["shop_" + k] = np.nan_to_num(
            v.astype("float32"), nan=0.0, posinf=10.0, neginf=-10.0
        )

    F = {}
    price = n["price"]
    lp = np.log(price.clip(1))
    age = n["item_age_days"]
    la = np.log1p(age)
    match = (
        t["wlenmatch"]
        + r["match_blend"]
        + t["trif1"]
        + learn["concept_cover"]
        + learn["concept_title_specific"]
    ) / 5
    p = n["pctr"]
    w = np.exp(match * 8)
    center = mean(w * lp) / mean(w)
    dist = lp - center
    act = n["price_vs_user_logcat_median_7d"]
    avail = act > -100
    user = np.where(avail, lp - act, center)
    offer = n["user_logcat_views_7d"].clip(0)
    # относительная цена и история просмотров
    spread = np.sqrt(mean(w * dist * dist) / mean(w))
    precision = 1.0 / (
        1.0
        + np.exp(1.7 - 0.85 * np.log1p(offer) - spread + np.abs(center - user) * 1.3)
    )
    pref = precision * user + (1 - precision) * center
    for name, val in [("fair", lp - pref), ("user", lp - user), ("relative", dist)]:
        er = abs(val)
        add(name + "_er", er)
        add(name + "_pct", rank(er))
        add(name + "_exp", np.exp(-2 * er))
        add(name + "_cuts", np.maximum(0, val))
        add(name + "_adj", er / (spread + 0.12))
    add("best", match)
    add("top", high(match) - match)
    add("percent", rank(-match))
    add("std", spread)
    add("user_ratio", precision)
    add("mid", user - center)
    add("free", price <= 10)
    add("99", price % 100 >= 90)
    add(
        "round",
        np.where(
            price > 0,
            np.log1p(price / np.power(10, np.floor(np.log10(price.clip(1))))),
            0,
        ),
    )
    add("recent", np.exp(-age / 5))
    add("age_pct", rank(abs(la - med(la))))
    add("hour", np.sin(age * 6.283))
    add("hourcos", np.cos(age * 6.283))
    add(
        "last",
        np.where(
            offer > 0,
            np.log1p(offer) / (np.log1p(n["user_logcat_hours_since_view"].clip(0)) + 1),
            0,
        ),
    )
    lpctr = np.log(0.02 + p) - np.log(1.01 - p)
    for k, v in [("pl", lpctr), ("sq", np.sqrt(p))]:
        z = v - mean(v)
        add(k + "delta", z)
        add(k + "z", z / (np.sqrt(mean(z * z)) + 0.001))
    add("corr_fair", mean(n["pz"] * (abs(lp - pref) - mean(abs(lp - pref)))))
    add("rankprice", rank(lp) - rank(p))
    add("rankage", rank(la) - rank(p))
    add("purch", match * (lp - pref))
    add("pop", p * match)
    add("tmo", np.log1p(offer) * abs(lp - pref))
    add("term", t["isbad"])
    add("promo", t["ispromo"])
    add("new", t["isnew"])
    add("qfeats", np.log1p(n["queryfreq"]))
    add("title", np.log1p(n["titlefreq"]))
    add("item", np.log1p(n["itemfreq"]))
    add("pitem", n["item_other_p"])
    add("ptitle", n["title_other_p"])
    np.savez("shop.npz", **F)


if __name__ == "__main__":
    build()
