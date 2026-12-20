"""признаки цены, локального предложения и истории просмотров"""

import numpy as np
import pandas as pd
from scipy import sparse


def code(x, y):
    return pd.factorize((x.astype("int64") << 32) + y)[0].astype("int32")


def build():
    a = dict(np.load("arr.npz"))
    keep = np.load("keep.npy")
    s = a["s"]
    q = a["query"]
    it = a["item_id"]
    d = a["day"]
    city = pd.factorize(a["location_id"])[0].astype("int32")
    p = a["pctr"]
    lp = np.log(a["price"].clip(1)).astype("float32")
    ag = a["item_age_days"]
    la = np.log1p(ag).astype("float32")
    starts = np.r_[0, np.flatnonzero(np.diff(s)) + 1]
    n = np.diff(np.r_[starts, len(p)])

    def avg(v):
        return (np.add.reduceat(v.astype("float64"), starts) / n).astype("float32")[s]

    def norm(v):
        c = v - avg(v)
        return c / (np.sqrt(avg(c * c)) + 0.0005)

    u = norm(p)
    F = {}

    def add(k, v):
        x = v[keep] if len(v) == len(s) else v
        F[k] = np.nan_to_num(x.astype("float32"), nan=0, neginf=-5, posinf=5)

    def delta(k, values):
        for name, v in values.items():
            add(k + name, v)
            add(k + name + "_vs", v - avg(v))

    unit = np.bincount(it)[it]
    add("it_all", np.log(unit))
    same = code(it, d)
    ct = unit - np.bincount(same)[same]

    def past_or_other(key, val):
        # исключаем текущий день
        total = np.bincount(it, weights=val)[it] - np.bincount(same, weights=val)[same]
        return (total / (ct + 1)).astype("float32")

    base = past_or_other(it, u)
    du = u - base
    add("it_other", np.log1p(ct))
    delta(
        "it_",
        {
            "mean": base,
            "du": du,
            "logratio": np.log(p + 0.001) - avg(np.log(p + 0.001)) - 0.28 * base,
        },
    )
    add("it_absdu", np.where(ct > 0, abs(du), 0))
    add("it_pmax", np.maximum(du, u))
    add("it_var", np.sqrt(np.maximum(0, past_or_other(it, u * u) - base**2)))
    add("it_cost", lp * ct / (ct + 1) - past_or_other(it, lp))
    add("it_recent", past_or_other(it, (d >= 8) * 1.0))
    add("it_priorseen", past_or_other(it, (a["user_item_views_7d"] > 0) * 1.0))

    def geo():
        # близость локаций по общим объявлениям
        C = sparse.csr_matrix((np.ones(len(it), "f"), (it, city)))
        C.data[:] = 1.0
        weights = 1 / np.maximum(np.asarray(C.sum(axis=1)).ravel(), 1)
        gram = (C.T @ C.multiply(weights[:, None])).toarray()
        denom = gram.diagonal().copy().clip(1)
        mat = gram / np.sqrt(denom[:, None] * denom[None, :])
        np.fill_diagonal(mat, 1.0)
        counts = code(it, city)
        a0 = np.bincount(counts)[counts]
        add("geo_same", np.log(a0))
        add("geo_local", a0 / unit)
        add("geo_uniq", np.log(1 / weights[it]))
        add("geo_n", np.log1p(denom[city]))
        # совпадения учитываем только за другие дни
        cd = code(counts, d)
        older = a0 - np.bincount(cd)[cd]
        add("geo_earlier", np.log1p(older))
        add("geo_match", (older + 0.1) / (ct + 1))
        add("geo_scarce", np.log1p(older * 1.0e4 / denom[city]))
        # статистика без текущей выдачи
        ix = np.argsort(it, kind="stable")
        begin = np.cumsum(np.bincount(it)) - np.bincount(it)
        strength = np.zeros(len(it), "f")
        peak = strength.copy()
        for j in range(24):
            i = np.flatnonzero(unit > j)
            r = ix[begin[it[i]] + j]
            x = np.where(d[i] != d[r], mat[city[i], city[r]], 0)
            strength[i] += x
            peak[i] = np.maximum(peak[i], x)
        delta("geo_", {"lift": np.log1p(strength * 10), "near": peak})

    geo()
    print("geo", len(F), flush=True)

    # цены по запросу без текущей выдачи
    def mode_price(key, name):
        cnt = np.bincount(key)[key] - n[s]

        def outside(x):
            return (
                (
                    np.bincount(key, weights=x)[key]
                    - np.add.reduceat(x.astype("float64"), starts)[s]
                )
                / (cnt + 1.0e-6)
            ).astype("float32")

        pri = outside(lp)
        prior_age = outside(la)
        sd = np.sqrt(np.clip(outside(lp**2) - pri**2, 0.01, 25))
        sz = cnt / (cnt + 50.0)
        error = lp - pri
        shift = avg(lp) - pri
        add(name + "market", sz)
        add(name + "shift", sz * shift)
        add(name + "width", sz * sd)
        add(name + "diff", sz * error)
        add(name + "rel", sz * error / sd)
        add(name + "delta", sz * abs(error))
        add(name + "select", sz * (abs(error) - abs(lp - avg(lp))))
        add(name + "time", sz * (la - prior_age))
        add(name + "contrast", sz * shift * (lp - avg(lp)))
        taste = np.nan_to_num(a["price_vs_user_logcat_median_7d"], nan=0.0)
        add(name + "intent", sz * abs(taste - error))
        add(name + "align", sz * (lp - avg(lp)) * (error - taste))

    mode_price(q, "q_")
    mode_price(code(q, city), "city_")
    print("price", len(F), flush=True)
    c = np.load("num.npz")
    pp = c["pctr"]
    price = c["price"]
    b = s[keep]
    st = np.r_[0, np.flatnonzero(np.diff(b)) + 1]
    nn = np.diff(np.r_[st, len(b)])

    def mean(v):
        return np.repeat(np.add.reduceat(v.astype("float64"), st) / nn, nn).astype(
            "float32"
        )

    def rel(v):
        return v - mean(v)

    # остаток pCTR после учёта цены, возраста и других признаков
    sim = np.load("sim.npz")
    text = np.load("text.npz")
    match = (sim["match_blend"] + text["trif1"] + text["wlenmatch"]) / 3
    hist = np.where(
        c["user_price_err"] >= 0, np.exp(-c["user_price_err"].clip(0, 20)), 0
    )
    z = [
        c["pricez"],
        c["agez"],
        rel(match) * 4,
        rel(hist) * 3,
        rel(c["user_item_views_7d"] > 0),
        rel(c["priceabs_d"].clip(0, 3)),
        rel(c["item_age_days"] < 2),
    ]
    # LOO-поправка для ridge-регрессии
    x = np.array(z, dtype="float32")
    gram = np.array([[np.add.reduceat(i * j, st) for j in x] for i in x]).transpose(
        2, 0, 1
    )
    vec = np.stack([np.add.reduceat(i * c["pz"], st) for i in x], axis=1)
    inv = np.linalg.inv(gram + np.eye(len(z)) * 2.0).astype("float32")
    coefs = (inv @ vec[..., None])[:, :, 0]
    fit = np.sum(x * np.repeat(coefs.T, nn, axis=1), axis=0)
    h = np.zeros(len(keep), "f")
    for j in range(len(x)):
        for k in range(j + 1):
            h += np.repeat(inv[:, j, k], nn) * x[j] * x[k] * (1 if k == j else 2)
    res = (c["pz"] - fit) / (1 - h.clip(0, 0.95))
    add("ridge_fit", fit)
    add("ridge_resid", res)
    add("ridge_h", h)
    add("ridge_abs", rel(abs(res)))
    for i, k in enumerate(
        ["price", "age", "match", "taste", "seen", "spread", "recent"]
    ):
        v = np.repeat(coefs[:, i], nn)
        add("b_" + k, v)
        add("eff_" + k, v * x[i])
    add("p_outside", rel(abs(pp - c["pmed"])))
    add(
        "p_above",
        pp - np.repeat(np.maximum.reduceat(np.where(c["prank"] > 1, pp, 0), st), nn),
    )
    add("cheap_bait", rel((price < 100) | (price % 1000 == 1)))
    add("ending", price % 1000)
    add("oldtime", ag % 1)
    add("newtime", rel(np.cos(ag[keep] * 2 * np.pi)))
    add("days", np.minimum((ag * 24) % 24, 24 - (ag * 24) % 24))
    add("price_relative", np.log(price.clip(1)) - mean(np.log(price.clip(1))))
    add(
        "last_diff",
        np.abs(
            c["user_item_hours_since_view"] - c["user_logcat_hours_since_view"]
        ).clip(0, 180),
    )
    print("all", len(F), flush=True)
    np.savez("market.npz", **F)


if __name__ == "__main__":
    build()
