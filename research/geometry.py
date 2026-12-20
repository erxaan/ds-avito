"""сходство заголовков и запросов внутри выдачи"""

import contextlib

import numpy as np
from choice import design
from neural import fit

from embed import Encoder, soft, unit


def vectors(include_test=False):
    e = Encoder()
    weights = np.load("embed3.npy")
    a = np.load("arr.npz")
    labs = np.load("labels.npz")
    keep = np.load("keep.npy")
    if not include_test:
        keep = keep[labs["day"] < 5]
    q = a["query"][keep]
    t = a["title"][keep] + e.nq
    Q = unit(e.project(np.arange(e.nq, dtype="i4"), weights))[0][q]
    T = unit(e.project(t, weights))[0]
    cos = (Q * T).sum(axis=1)
    g = a["s"][keep]
    start = np.r_[0, np.flatnonzero(g[1:] != g[:-1]) + 1]
    lengths = np.diff(np.r_[start, len(g)])
    print(
        len(g),
        len(start),
        max(lengths),
        np.quantile(cos, [0, 0.1, 0.5, 0.9, 1]),
        flush=True,
    )
    views = np.nan_to_num(a["user_item_views_7d"][keep])
    ctr = a["pctr"][keep]
    budget = np.nan_to_num(a["price_vs_user_logcat_median_7d"][keep])
    price = np.log1p(a["price"][keep]).astype("f")
    age = np.log1p(a["item_age_days"][keep]).astype("f")
    features = {"cos": cos}
    for size in np.unique(lengths):
        sel = start[lengths == size]
        for j in range(0, len(sel), 256):
            r = sel[j : j + 256, None] + np.arange(size)

            def record(k, x, r=r):
                if k not in features:
                    features[k] = np.zeros(len(g), "f")
                features[k][r] = x

            def rel(k, x):
                centered = x - x.mean(axis=1, keepdims=True)
                record(k, x)
                record(k + "_c", centered)
                record(k + "_z", centered / (x.std(axis=1, keepdims=True) + 0.015))

            s = cos[r]
            rel("cos", s)
            record("gap", s.max(1, keepdims=True) - s)
            if size == 1:
                continue
            u = T[r]
            v = Q[r]
            p = ctr[r]
            b = budget[r]
            cosmat = u @ u.transpose(0, 2, 1)
            mask = np.eye(size, dtype="f")[None, :, :]
            G = cosmat - 5.0 * mask
            rel("near", G.max(-1))
            rel("cohesion", (G.sum(-1) + 5.0) / (size - 1))
            record("density", np.exp((G - 1) * 12).sum(-1))
            residual = u - s[:, :, None] * v
            R = residual @ residual.transpose(0, 2, 1)
            rel("niche", (R * (1 - mask)).sum(2) / (size - 1))
            rel("res_max", (R - 5 * mask).max(-1))
            weights = soft(15 * G)

            def smooth(x, weights=weights):
                return (weights @ x[..., None])[..., 0]

            record("alt_match", s - smooth(s))
            rel("p_surprise", p - smooth(p))
            rel("price_resid", price[r] - smooth(price[r]))
            record("age_resid", age[r] - smooth(age[r]))
            record(
                "cheaper",
                (weights * (price[r][:, None, :] > price[r][:, :, None])).sum(2),
            )
            record("competition", (weights * (p[:, None, :] > p[:, :, None])).sum(2))
            record("alt_view", smooth(np.log1p(views[r])))
            for name, w in [
                ("hot", p * 18),
                ("budget", -np.abs(b) * 2),
                ("fresh", -age[r] * 0.6),
                ("match", s * 10),
                ("seen", np.log1p(views[r]) * 10),
            ]:
                h = soft(w)[:, :, None]
                center = (R @ h)[:, :, 0]
                record("fit_" + name, center - center.mean(1, keepdims=True))
                record("others_" + name, center - (R * mask).sum(-1) * h[:, :, 0])
    x = np.stack(list(features.values()), 1)
    assert np.isfinite(x).all()
    np.save("all_geo.npy" if include_test else "geo.npy", x)
    print("geometry", x.shape, list(features), flush=True)


def samples(split):
    a = np.load("labels.npz")
    day = a["day"]
    day = day[day < 5]
    geo = np.load("geo.npy")
    with contextlib.chdir("thin" if split == 4 else "."):
        x, v, nd, ev = design(split, "choice")
    tr = geo[day < split]
    val = geo[day == split]
    mean = tr.mean(0, dtype="float64").astype("f")
    scale = tr.std(0, dtype="float64").astype("f").clip(min=1e-4)

    def join(x, z):
        return np.c_[x, np.clip((z - mean) / scale, -4, 4)]

    return join(x, tr), join(v, val), nd, ev


def learn(split):
    data = samples(split)
    print("training", split, data[0].shape, flush=True)
    predictions = []
    for seed in [139, 463]:
        predictions.append(fit(data, seed=seed, epochs=8))
    output = np.mean(predictions, axis=0)
    print("combined", split, data[-1].score(output), flush=True)
    np.save(f"new{split}.npy", output)


if __name__ == "__main__":
    vectors()
    learn(3)
