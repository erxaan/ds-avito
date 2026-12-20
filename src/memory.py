"""статистики по объявлениям за предыдущие дни и контекст каталога"""

import numpy as np
import pandas as pd


def build():
    a = dict(np.load("arr.npz"))
    s = a["s"]
    d = a["day"]
    it = a["item_id"]
    title = a["title"]
    sel = np.load("keep.npy")
    y = a["target"]
    price = a["price"]
    p = a["pctr"]
    lp = np.log(price.clip(1)).astype("float32")
    la = np.log1p(a["item_age_days"]).astype("float32")
    F = {}
    st = np.r_[0, np.flatnonzero(np.diff(s)) + 1]
    n = np.diff(np.r_[st, len(s)])

    def avg(v):
        return (np.add.reduceat(v.astype("float64"), st) / n)[s].astype("float32")

    v = p - avg(p)
    pz = np.clip(v / (np.sqrt(avg(v * v)) + 0.0005), -5, 5)
    ctr = np.exp(0.42 * pz)
    prior = ctr / (avg(ctr) * n[s])
    seen = a["user_item_views_7d"] > 0

    def store(name, z):
        F["mem_" + name] = np.nan_to_num(
            z.astype("float32"), nan=0.0, neginf=-5.0, posinf=5.0
        )

    def previous(key, label):
        gr = key[sel]
        ct = np.bincount(key)[gr]
        store(label + "_freq", np.log(ct))

        def estimate(v, base=0):
            return (np.bincount(key, weights=v)[gr] - v[sel]) / np.maximum(ct - 1, 1)

        store(label + "_p", estimate(pz))
        store(label + "_diff", np.where(ct > 1, pz[sel] - estimate(pz), 0.0))
        store(label + "_seen", np.log1p(estimate(seen) * 10))
        if label != "item":
            store(label + "_delta", np.where(ct > 1, lp[sel] - estimate(lp), 0.0))
            store(label + "_age", np.where(ct > 1, la[sel] - estimate(la), 0.0))
        kmax = key.max() + 1
        counts = np.zeros(kmax, dtype="float32")
        total = np.zeros_like(counts)
        hits = np.zeros_like(counts)
        expected = np.zeros_like(counts)
        cnt = np.zeros(len(sel), "float32")
        yh = cnt.copy()
        yh3 = cnt.copy()
        yp = cnt.copy()
        for day in [0, 1, 2, 3, 4, 8]:
            want = np.flatnonzero(d[sel] == day if day < 8 else d[sel] >= day)
            r = gr[want]
            cnt[want] = counts[r]
            yh[want] = total[r]
            yh3[want] = hits[r]
            yp[want] = expected[r]
            if day == 8:
                break
            before = np.flatnonzero(d == day)
            z = key[before]
            np.add.at(counts, z, 1)
            np.add.at(total, z, (y[before] > 0).astype("float32"))
            np.add.at(hits, z, (y[before] == 3).astype("float32"))
            np.add.at(expected, z, prior[before] * 0.65)
        store(label + "_ct", np.log1p(cnt))
        store(label + "_rate", (yh - 0.02 * cnt) / (cnt + 4.0))
        store(label + "_res", (yh - yp) / (cnt + 4.0))
        store(label + "_contact", yh3 / (cnt + 4.0))

    previous(it, "item")
    previous(title, "name")
    price_key = pd.factorize((title.astype("int64") << 36) + price.astype("int64"))[0]
    previous(price_key, "offer")
    for k in [
        "item_p",
        "name_p",
        "item_rate",
        "name_rate",
        "offer_rate",
        "name_delta",
        "item_ct",
        "name_ct",
    ]:
        z = F["mem_" + k]
        starts = np.r_[0, np.flatnonzero(np.diff(s[sel])) + 1]
        m = np.diff(np.r_[starts, len(z)])
        store(k + "_rel", z - np.repeat(np.add.reduceat(z, starts) / m, m))
    np.savez("memory.npz", **F)


if __name__ == "__main__":
    build()
