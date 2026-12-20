"""признаки выдачи, объявления и истории просмотров"""

import time

import numpy as np
import pandas as pd


def build():
    a = dict(np.load("arr.npz"))
    s = a["s"]
    it = a["item_id"]
    p = a["pctr"]
    y = a["target"]
    start = np.r_[0, 1 + np.flatnonzero(np.diff(s))]
    keep = np.maximum.reduceat(y, start)[s] != 0
    idx = np.flatnonzero(keep)
    np.save("keep.npy", idx)
    b = {k: v[idx] for k, v in a.items()}
    st = np.r_[0, 1 + np.flatnonzero(np.diff(b["s"]))]
    sz = np.diff(np.r_[st, len(idx)])
    g = np.repeat(np.arange(len(sz), dtype="int32"), sz)
    np.savez("labels.npz", **{k: b[k] for k in ("s", "day", "target")})
    F = {}

    def add(k, v):
        arr = np.broadcast_to(v, len(idx)).astype("float32", copy=False)
        F[k] = np.nan_to_num(arr, nan=-999.0, posinf=9999.0, neginf=-999.0)

    def mean(v):
        return (np.add.reduceat(v.astype("float64"), st) / sz)[g].astype("float32")

    def high(v):
        return np.maximum.reduceat(v, st)[g]

    def low(v):
        return np.minimum.reduceat(v, st)[g]

    def rank(v):
        return (
            pd.Series(v)
            .groupby(g, sort=False)
            .rank(method="average")
            .to_numpy("float32")
        )

    def median(v):
        return (
            pd.Series(v).groupby(g, sort=False).transform("median").to_numpy("float32")
        )

    def count(v):
        return np.bincount(v)[v[idx]].astype("float32")

    for k in (
        "pctr",
        "price",
        "item_age_days",
        "category",
        "user_views_7d",
        "user_item_views_7d",
        "user_logcat_views_7d",
        "user_item_hours_since_view",
        "user_logcat_hours_since_view",
        "user_logcat_view_share_7d",
        "price_vs_user_logcat_median_7d",
        "user_logcat_median_view_price_7d",
    ):
        add(k, b[k])
    add("size", sz[g])
    add("locfreq", count(a["location_id"]))
    add("queryfreq", count(a["query"]))
    add("titlefreq", count(a["title"]))
    add("itemfreq", count(it))
    print("base done", time.ctime(), flush=True)
    ph = b["pctr"]
    price = b["price"]
    age = b["item_age_days"]
    lpr = np.log(np.maximum(price, 1.0)).astype("float32")
    la = np.log1p(age).astype("float32")
    for nm, v in [("p", ph), ("price", lpr), ("age", la)]:
        m = mean(v)
        d = v - m
        sd = np.sqrt(mean(d * d))
        med = median(v)
        r = rank(-v if nm == "p" else v)
        add(nm + "med", med)
        add(nm + "std", sd)
        add(nm + "diff", v - med)
        add(nm + "z", d / (sd + 1e-5))
        add(nm + "pct", (r - 0.5) / sz[g])
        if nm == "p":
            add("prank", r)
            add("pratio", ph / (m + 0.001))
            add("pmaxgap", high(ph) - ph)
            add("pmax", high(ph))
            add("prel", ph / (high(ph) + 0.001))
            add("pmin", low(ph))
            add("pzlog", np.log(0.002 + ph) - mean(np.log(0.002 + ph)))
        else:
            add(nm + "min_gap", v - low(v))
            add(nm + "abs_d", abs(v - med))
            add(nm + "rank", r)
            add(nm + "p_weight", v - mean(ph * v) / (mean(ph) + 0.0001))
        print(nm, "done", time.ctime(), flush=True)
    add(
        "price_round",
        (price % 100 == 0) * 1
        + (price % 1000 == 0)
        + (price % 50 == 0)
        + (price % 10 == 0)
        + (price % 5 == 0),
    )
    add("price_digit", price % 100)
    add("pricelow", low(lpr))
    add("pricehigh", high(lpr))
    add("agehours", age % 1)
    # ценовой диапазон и история просмотров
    u = b["price_vs_user_logcat_median_7d"]
    add("user_price_err", abs(u))
    add("user_price_cent", abs(u) - mean(abs(u)))
    add("user_price_pct", rank(abs(u)) / sz[g])
    uv = np.nan_to_num(b["user_logcat_views_7d"])
    add("cat_match", (uv + 1) / (high(uv) + 1))
    add("cat_share_in_search", mean(uv > 0))
    add("cat_views_max", high(uv))
    seen = np.nan_to_num(b["user_item_views_7d"])
    add("seen_num", mean(seen > 0) * sz[g])
    add("item_share", seen / (1 + uv))
    add("age_vs_last", age - b["user_logcat_hours_since_view"] / 24)
    add(
        "price_vs_seen",
        np.where(
            high(seen) > 0,
            lpr - mean(lpr * (seen > 0)) / (mean(seen > 0) + 1e-7),
            np.nan,
        ),
    )
    print("user done", time.ctime(), flush=True)
    # нормализуем два диапазона pCTR отдельно
    prel = p - (np.add.reduceat(p, start) / np.diff(np.r_[start, len(p)]))[s]
    for k, nm in [("item_id", "item"), ("title", "title")]:
        v = a[k]
        other = np.bincount(v, weights=prel)[v[idx]] - prel[idx]
        add(nm + "_other_p", other / (F[nm + "freq"] + 0.3))
        add(nm + "_p_surprise", prel[idx] - other / (F[nm + "freq"] + 0.3))
    # повторы заголовков и цен
    for k, nm in [("price", "same_price"), ("title", "same_title")]:
        v = b[k].astype("int64") + (g.astype("int64") << 33)
        c = pd.factorize(v, sort=False)[0]
        n = np.bincount(c)[c]
        add(nm, n)
        add(nm + "_share", n / sz[g])
        add(nm + "_max", high(n))
    print("write", len(F), time.ctime(), flush=True)
    np.savez("num.npz", **F)


if __name__ == "__main__":
    build()
