"""признаки соседних выдач и изменений состава кандидатов"""

import numpy as np
import pandas as pd


def build():
    a = dict(np.load("arr.npz"))
    s = a["s"]
    it = a["item_id"]
    p = a["pctr"]
    st = np.r_[0, np.flatnonzero(np.diff(s)) + 1]
    n = np.diff(np.r_[st, len(s)])
    size = len(s)
    keep = np.load("keep.npy")
    b = s[keep]
    cols = [
        "day",
        "category",
        "user_views_7d",
        "user_logcat_views_7d",
        "user_logcat_median_view_price_7d",
    ]
    keys = pd.DataFrame({k: a[k][st] for k in cols})
    keys["fallback"] = np.where(
        (a["user_logcat_views_7d"][st] > 0) & (a["user_views_7d"][st] > 1),
        -1,
        a["location_id"][st],
    )
    keys["fallback2"] = np.where(a["user_views_7d"][st] > 0, -1, a["query"][st])
    k = keys.groupby(list(keys), sort=False, dropna=False).ngroup().values
    tm = np.nan_to_num(a["user_logcat_hours_since_view"][st], nan=-1.0) * 3600
    q = a["query"][st]
    F = {}

    def add(key, v):
        F["seq_" + key] = np.nan_to_num(v.astype("float32"), nan=-1.0)

    lp = np.log(a["price"].clip(1)).astype("float32")
    la = np.log1p(a["item_age_days"]).astype("float32")

    def avg(v):
        return (np.add.reduceat(v.astype("float64"), st) / n).astype("float32")

    def med(v):
        return pd.Series(v).groupby(s, sort=False).median().values

    mid = med(lp)
    mage = med(la)
    mu = avg(p)
    dp = lp - mid[s]
    px = p - mu[s]
    # приближённый порядок соседних выдач
    pages = np.lexsort((tm, k))
    pair = (np.diff(k[pages]) == 0) & (np.diff(tm[pages]) > 0)
    left = pages[:-1][pair]
    right = pages[1:][pair]
    # сопоставляем повторные показы по возрасту объявления
    h = (k[s] << 32) + it
    rep = np.flatnonzero(pd.Series(h).duplicated(keep=False).values)
    ordered = rep[np.lexsort((a["item_age_days"][rep], h[rep]))]
    same = h[ordered[1:]] == h[ordered[:-1]]
    i = ordered[:-1][same]
    j = ordered[1:][same]
    dt = (a["item_age_days"][j] - a["item_age_days"][i]) * 86400
    delta = p[j] - p[i]
    p2 = pd.factorize((s[i].astype("int64") << 32) + s[j], sort=False)[0]
    true_gap = pd.Series(dt).groupby(p2, sort=False).transform("median").values
    gap = np.where(
        (tm[s[i]] >= 0) & (abs(tm[s[j]] - tm[s[i]] - true_gap) < 30),
        tm[s[j]] - tm[s[i]],
        true_gap,
    )
    # ближайшая предыдущая и последующая выдачи по общим объявлениям
    for sign, name, u, v, x, y in [
        (1, "f", left, right, i, j),
        (-1, "b", right, left, j, i),
    ]:
        ng = np.full(len(st), 1e9)
        np.minimum.at(ng, s[x], np.where(gap > 0, gap, 1e9))
        ng[u] = np.minimum(ng[u], abs(tm[u] - tm[v]))
        link = np.full(len(st), -1, dtype="int32")
        elig = (gap == ng[s[x]]) & (gap > 0)
        link[s[x][elig]] = s[y][elig]
        cand = abs(tm[u] - tm[v]) <= ng[u]
        link[u[cand]] = v[cand]
        other = link[b]
        valid = other >= 0
        rel = np.full(size, -1, dtype="int32")
        rel[x] = y
        near = (rel[keep] >= 0) & (s[rel[keep]] == other)
        share = avg((rel >= 0) & (s[rel] == link[s]))
        add(name + "gap", np.where(valid, np.log1p(ng[b]), -1))
        add(name + "share", share[b])
        add(name + "sameq", valid & (q[b] == q[other]))
        add(name + "same", near)
        add(name + "other_mid", np.where(valid, mid[other] - mid[b], 0))
        add(name + "prior_diff", np.where(valid, mu[other] - mu[b], 0))
        add(
            name + "aff", np.where(valid, abs(lp[keep] - mid[other]) - abs(dp[keep]), 0)
        )
        add(
            name + "age_aff",
            np.where(valid, abs(la[keep] - mage[other]) - abs(la[keep] - mage[b]), 0),
        )
        # изменение позиции и контекста объявления
        gapvec = np.zeros(size, dtype="float32")
        gapvec[x] = gap
        add(
            name + "miss",
            np.where(
                rel[keep] >= 0, np.log1p(np.clip(gapvec[keep] - ng[b], 0, 1e6)), -1
            ),
        )
        raw = np.full(size, -99, dtype="float32")
        raw[x] = delta
        add(name + "delta", raw[keep])
        add(name + "zshift", np.where(rel[keep] >= 0, px[rel[keep]] - px[keep], 0))
        add(name + "freq", np.bincount(k)[k[b]])
        add(name + "alone", np.where(near, 0, share[b]))
        add(name + "min", np.where(near, ng[b].clip(max=1e5), -1))
        add(name + "exclusive", np.where(near, 0, avg((rel >= 0) * p)[b]))
        add(name + "shift", np.where(near, np.abs(raw[keep]), 0))
        add(name + "next", np.where(near, raw[keep], -99))
        add(name + "near_query", np.where(valid, q[other], -1))
        add(name + "next_id", other)
    # локальная плотность цен и возрастов
    hits = (delta > 0.013) & (gap > 10) & (gap < 10000)
    for mark, x in [
        ("up", i[hits]),
        ("seen", np.flatnonzero(a["user_item_views_7d"] > 0)),
    ]:
        grp = k[s[x]]
        sz = np.bincount(grp, minlength=len(st))[k[b]]

        def wmean(v, grp=grp, x=x, sz=sz):
            return np.bincount(grp, weights=v[x], minlength=len(st))[k[b]] / np.maximum(
                1, sz
            )

        add(mark + "w", sz)
        add(mark + "price", np.where(sz > 0, abs(lp[keep] - wmean(lp)), -1))
        add(mark + "pricecorr", np.where(sz > 0, abs(dp[keep] - wmean(dp)), -1))
        add(mark + "age", np.where(sz > 0, abs(la[keep] - wmean(la)), -1))
        add(mark + "shift", np.where(sz > 0, wmean(px), 0))
    nextqs = F.pop("seq_fnear_query").astype("int32")
    prevqs = F.pop("seq_bnear_query").astype("int32")
    nxt = F.pop("seq_fnext_id").astype("int32")
    prev = F.pop("seq_bnext_id").astype("int32")
    np.stack([nextqs, prevqs, nxt, prev], axis=1).tofile("qs.bin")
    np.savez("sequence.npz", **F)


if __name__ == "__main__":
    build()
