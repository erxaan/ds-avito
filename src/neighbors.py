"""признаки повторных показов в предоставленном наборе"""

import numpy as np
import pandas as pd


def build(expand=False):
    a = dict(np.load("arr.npz"))
    idx = np.load("keep.npy")
    s = a["s"]
    it = a["item_id"]
    p = a["pctr"]
    st = np.r_[0, 1 + np.flatnonzero(np.diff(s))]

    def key(cols):
        return (
            pd.DataFrame({k: a[k][st] for k in cols})
            .groupby(cols, sort=False, dropna=False)
            .ngroup()
            .values
        )

    q = key(["day", "query", "location_id", "user_views_7d"])
    k = key(["day", "location_id", "user_views_7d", "category"])
    k = np.where(a["user_views_7d"][st] > 0, k, q + len(st))
    if expand:
        k = key(["day", "user_views_7d"])
    keyit = (k[s] << 32) + it
    rep = np.flatnonzero(pd.Series(keyit).duplicated(keep=False).values)
    order = rep[np.lexsort((a["item_age_days"][rep], keyit[rep]))]
    paired = keyit[order[1:]] == keyit[order[:-1]]
    i = order[:-1][paired]
    j = order[1:][paired]
    # изменения pCTR у общих объявлений двух выдач
    pair = pd.factorize((s[i].astype("int64") << 32) + s[j], sort=False)[0]
    n = np.bincount(pair)[pair]
    gap = (a["item_age_days"][j] - a["item_age_days"][i]) * 86400
    same = (a["query"][i] == a["query"][j]).astype(float)
    delta = p[j] - p[i]
    dl = np.log(p[j] + 0.001) - np.log(p[i] + 0.001)

    def avg(v):
        return (np.bincount(pair, weights=v)[pair] / n).astype("float32")

    def med(v):
        return (
            pd.Series(v)
            .groupby(pair, sort=False)
            .transform("median")
            .to_numpy("float32")
        )

    resid = delta - med(delta)
    spread = med(abs(resid))
    r = (
        pd.Series(delta)
        .groupby(pair, sort=False)
        .rank(ascending=False)
        .to_numpy("float32")
    )
    ps = avg(p[i])
    dv = avg(delta)
    x = p[i] - ps
    slope = avg(x * delta) / (avg(x * x) + 0.00004)
    slres = delta - dv - slope * x
    tgt = np.full(len(s), -1, dtype="int32")
    tgt[idx] = np.arange(len(idx))
    F = {}
    for prefix, h in [("later", i), ("earlier", j)]:
        m = tgt[h] >= 0
        pos = tgt[h][m]

        def store(name, v, pos=pos, m=m, prefix=prefix):
            arr = np.full(len(idx), -999, dtype="float32")
            arr[pos] = v[m]
            F[prefix + "_" + name] = arr

        store("delta", delta)
        store("log_delta", dl)
        store("diff", resid)
        store("slope_resid", slres)
        store("normalized", resid / (spread + 0.0007))
        store("absdiff", abs(resid))
        store("rank", (r - 0.5) / n)
        store("gap", gap)
        store("samequery", same)
        store("n", n)
        store("spread", spread)
        store("mean", dv)
        store("newp", p[j if prefix == "later" else i])
        store(
            "max",
            pd.Series(delta)
            .groupby(pair, sort=False)
            .transform("max")
            .to_numpy("float32")
            - delta,
        )
        if expand:
            matchloc = a["location_id"][i] == a["location_id"][j]
            matchcat = a["category"][i] == a["category"][j]
            typical = matchloc & np.where(a["user_views_7d"][i] > 0, matchcat, same > 0)
            store("aligned", typical)
            store("samecity", matchloc)
            store("cat", matchcat)
            t1 = a["user_logcat_hours_since_view"][i]
            t2 = a["user_logcat_hours_since_view"][j]
            store("time_err", np.nan_to_num(abs(gap - (t2 - t1) * 3600), nan=-1))
            store("position_shift", avg(abs(delta)))
            store("norm_p", delta / (p[i] + 0.005))
            store("abs_change", abs(delta))
            store("std_p", np.sqrt(avg(x * x)))
            store("share", n / np.diff(np.r_[st, len(s)])[s[h]])
            store("slope", slope)
            store("is_first", r == 1)
            store("large_changes", avg(abs(delta) > 0.011))
            # следующий повтор того же объявления
            link = np.full(len(s), -1, dtype="int32")
            link[i] = j
            second = link[j]
            store("third_delta", np.where(second != -1, p[second] - p[j], -999))
            store(
                "third_gap",
                np.where(
                    second != -1,
                    (a["item_age_days"][second] - a["item_age_days"][i]) * 86400,
                    -999,
                ),
            )
            store("third_shift", np.where(second != -1, p[second] - p[i], -999))
            link.fill(-1)
            link[j] = i
            prev = link[i]
            store("prior_delta", np.where(prev != -1, p[i] - p[prev], -999))
            store(
                "prior_gap",
                np.where(
                    prev != -1,
                    (a["item_age_days"][i] - a["item_age_days"][prev]) * 86400,
                    -999,
                ),
            )
    print("neighbors", len(F), len(i), flush=True)
    np.savez("broad.npz" if expand else "neighbors.npz", **F)


if __name__ == "__main__":
    build()
