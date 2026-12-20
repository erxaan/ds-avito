"""контекст поисковых выдач за один день"""

import numpy as np
import pandas as pd


def build():
    a = dict(np.load("arr.npz"))
    idx = np.load("keep.npy")
    s = a["s"]
    it = a["item_id"]
    p = a["pctr"]
    st = np.r_[0, 1 + np.flatnonzero(np.diff(s))]
    sz = np.diff(np.r_[st, len(s)])

    def avg(v):
        return (np.add.reduceat(v.astype("float64"), st) / sz).astype("float32")

    def key(cols):
        return (
            pd.DataFrame({k: a[k][st] for k in cols})
            .groupby(cols, sort=False, dropna=False)
            .ngroup()
            .values
        )

    def add(name, v):
        F[name] = np.nan_to_num(v[idx].astype("float32"), nan=-999.0)

    F = {}
    # повторные запросы с похожей историей
    key1 = key(["day", "query", "location_id", "user_views_7d"])
    k = key(["day", "location_id", "user_views_7d", "category"])
    k = np.where(a["user_views_7d"][st] > 0, k, key1 + len(st))
    ng = np.bincount(k)[k]
    add("searches", ng[s])
    add("query_repeat", np.bincount(key1)[key1][s])

    def med(v):
        return pd.Series(v).groupby(s, sort=False).median().to_numpy("float32")

    lp = np.log(np.maximum(1, a["price"])).astype("float32")
    ag = np.log1p(a["item_age_days"]).astype("float32")
    pp = avg(p)
    for name, v, center in [
        ("session_price", lp, med(lp)),
        ("session_age", ag, med(ag)),
        ("session_ctr", p, pp),
    ]:
        other = (np.bincount(k, weights=center)[k] - center) / np.maximum(ng - 1, 1)
        other = np.where(ng > 1, other, center).astype("float32")
        add(name + "_diff", (center - other)[s])
        add(name + "_dist", abs(v - other[s]))
    # сравниваем показы одного объявления в этот же день
    group = pd.factorize((k[s] << 32) + it, sort=False)[0]
    n = np.bincount(group)[group]
    rep = n > 1
    add("repeats", n)
    add("repeat_share", avg(rep)[s])
    add("unique_in_repeat", np.where(rep, 0, avg(rep)[s]))
    add(
        "same_query_repeats",
        pd.Series((key1[s] << 32) + it).duplicated(keep=False).values,
    )
    for name, v in [
        ("age", a["item_age_days"]),
        ("p", p),
        ("rel", p - pp[s]),
        ("other_price", lp - med(lp)[s]),
    ]:
        total = np.bincount(group, weights=v)[group]
        if name == "age":
            lo = np.full(group.max() + 1, 1e9)
            hi = np.zeros(group.max() + 1)
            np.minimum.at(lo, group, v)
            np.maximum.at(hi, group, v)
            add("first_gap", (v - lo[group]) * 86400)
            add("last_gap", (hi[group] - v) * 86400)
            add("first_share", avg((v > lo[group]) & rep)[s])
            add("last_share", avg((v < hi[group]) & rep)[s])
        else:
            add(
                "repeat_" + name,
                np.where(rep, (total - v) / np.maximum(1, n - 1) - v, -999.0),
            )
    # типичная цена для одинакового заголовка
    t = a["title"]
    ct = np.bincount(t)[t]
    total = np.bincount(t, weights=lp)[t]
    add(
        "title_vs_price",
        np.where(ct > 1, (total - lp) / np.maximum(ct - 1, 1) - lp, -999),
    )
    # сравнение с объявлениями близкой цены внутри выдачи
    R = a["price_vs_user_logcat_median_7d"]
    sim = np.exp(-np.minimum(12.0, np.abs(np.nan_to_num(R, nan=12.0))) * 1.5)
    add("user_price_similarity", sim - avg(sim)[s])
    add("median_match", np.where(np.isfinite(R), abs(R) - abs(lp - med(lp)[s]), -999.0))
    print("context", len(F), flush=True)
    np.savez("context.npz", **F)


if __name__ == "__main__":
    build()
