"""MLP с групповым softmax и Adam"""

import numpy as np
from metric import NDCG

KEEP = {
    "num": """pctr pmed pstd pz ppct prank pratio pmaxgap pzlog price item_age_days pricez pricepct priceabs_d pricediff pricemed pricestd agez agepct agediff agemed agestd size price_round same_title same_price user_price_err price_vs_user_logcat_median_7d user_item_views_7d user_logcat_views_7d user_views_7d user_item_hours_since_view user_logcat_hours_since_view user_logcat_view_share_7d user_price_pct item_share seen_num cat_match""",
    "text": """qlen qtokens tlen ttokens tnums tupper tlatshare tdigitshare tmarks qins wcover wprecision wlenmatch wsoft wsoftmin numfrac numwrong trirecall triprecision trif1 longestpart firstpos title_common title_popular samebegin tlen_diff tlen_avg trirecall_diff trif1_avg trif1_diff wlenmatch_diff wlenmatch_avg match_price match_price_err extra_words""",
    "adjust": """price_mix_delta0 price_mix_delta1 price_mix0 price_mix1 prior_taste user_match match_typical match_max_gap text_rank before_last cheap_sim mean_taste max_taste p_robust p_corr_price p_corr_age p_corr_match p_residual seen_relative_price seen_max evidence ctr_ref near_market""",
    "sim": """lcs_dice match_blend contrast_lcs contrast_raw contrast_text digitq digit_overlap lenfirst n_competitors price_neighbors relative_price_sim relative_price_top similar_max similar_avg similar_user relative_ctr_sim age_sim relative_ctr_price user_gain downside upside familiar_text strong_compete""",
    "session": """other_q_affinity other_q_shared other_q_count other_price_min other_price_error other_price_dist other_price_signed other_q_affinity_rel other_price_error_rel neighbor_hint neighbor_price_hint neighbor_hint_rel neighbor_price_hint_rel""",
    "context": """median_match user_price_similarity""",
}
LOG = {
    "price",
    "item_age_days",
    "user_item_views_7d",
    "user_logcat_views_7d",
    "user_views_7d",
    "user_item_hours_since_view",
    "user_logcat_hours_since_view",
    "priceabs_d",
    "prank",
    "seen_num",
    "user_price_err",
    "n_competitors",
    "other_q_count",
    "text_rank",
}


def build(split):
    meta = dict(np.load("labels.npz"))
    day = meta["day"]
    tr = day < split
    va = (day >= split) & (day < 8) if split <= 4 else day >= 8
    groups = meta["s"]
    nd = NDCG(groups[tr], meta["target"][tr])
    ev = NDCG(groups[va], meta["target"][va]) if split <= 4 else None
    cols = []

    def z(v):
        a = v[tr]
        mu = a.mean(dtype="float64")
        sd = float(a.std(dtype="float64"))
        cols.append(
            np.clip((v - np.float32(mu)) / max(sd, 1e-4), -4, 4).astype("float32")
        )

    for src, names in KEEP.items():
        d = np.load(src + ".npz")
        for k in names.split():
            v = d[k].astype("float32")
            if k in LOG:
                v = np.log1p(np.maximum(0, v))
            else:
                v[v <= -990] = 0.0
            z(v)
    n = np.load("num.npz")
    z((day >= 3).astype("float32"))
    for k in ["user_item_views_7d", "user_logcat_views_7d", "user_views_7d"]:
        z((n[k] > 0).astype("float32"))
    z((n["pmed"] > 0.16).astype("float32"))
    z((n["prank"] == 1).astype("float32"))
    for k in [27, 10, 101, 20, 19, 97, 29, 39]:
        z((n["category"] == k).astype("float32"))
    x = np.ascontiguousarray(np.array(cols, dtype="float32").T)
    return x[tr], x[va], nd, ev


def fit(data, seed=345, epochs=8, train_output=False):
    train, valid, nd, ev = data
    rng = np.random.default_rng(seed)

    def weight(a, b):
        return rng.standard_normal((a, b), dtype="float32") * np.float32(
            np.sqrt(1.0 / a)
        )

    def bias(n):
        return np.zeros(n, "float32")

    theta = [
        weight(train.shape[1], 64),
        bias(64),
        weight(64, 24),
        bias(24),
        weight(24, 1),
    ]
    mom = [np.zeros_like(p) for p in theta]
    sq = [np.zeros_like(p) for p in theta]

    def forward(x, drop=False):
        a, b, c, d, e = theta
        u = np.maximum(0, x @ a + b)
        if drop:
            u *= (rng.random(u.shape, dtype="float32") > 0.10) / np.float32(0.90)
        v = np.maximum(0, u @ c + d)
        return u, v, (v @ e)[:, 0]

    def predict(x):
        return np.concatenate(
            [forward(x[k : k + 16384])[2] for k in range(0, len(x), 16384)]
        )

    gain = nd.norm.astype("float32")
    mass = np.add.reduceat(gain, nd.starts)
    step = 0
    preds = []
    for epoch in range(epochs):
        order = rng.permutation(len(nd.starts))
        for st in range(0, len(order), 180):
            step += 1
            g = order[st : st + 180]
            sizes = nd.lengths[g]
            starts = np.r_[0, np.cumsum(sizes)[:-1]]
            ix = np.repeat(nd.starts[g] - starts, sizes) + np.arange(sizes.sum())
            x = train[ix]
            u, v, f = forward(x, True)
            w = np.exp(np.clip(f, -13, 13))
            der = (
                w * np.repeat(mass[g] / np.add.reduceat(w, starts), sizes) - gain[ix]
            )[:, None] / len(g)
            dv = (der @ theta[4].T) * (v > 0)
            du = (dv @ theta[2].T) * (u > 0) / np.float32(0.90)
            grad = [x.T @ du, du.sum(axis=0), u.T @ dv, dv.sum(axis=0), v.T @ der]
            lr = 0.003 * min(1, step / 30) * (0.4 if epoch >= 5 else 1.0)
            for p, m, r, a in zip(theta, mom, sq, grad):
                m *= 0.9
                m += 0.1 * a
                r *= 0.999
                r += 0.001 * a * a
                p -= (
                    lr
                    * np.sqrt(1 - 0.999**step)
                    / (1 - 0.9**step)
                    * m
                    / (np.sqrt(r) + 1e-7)
                )
        if epoch in (1, 3, 5, 7, epochs - 1):
            o = predict(train if train_output else valid)
            print(
                seed,
                epoch + 1,
                ev.score(o) if ev and not train_output else o.std(),
                flush=True,
            )
            if epoch >= 3:
                preds.append(o)
    return np.mean(preds, axis=0)


def train(split=4, seeds=(345, 704)):
    data = build(split)
    print("neural", data[0].shape, flush=True)
    scores = []
    for seed in seeds:
        scores.append(fit(data, seed))
        np.save("nn" + str(split) + ".npy", np.mean(scores, axis=0))


if __name__ == "__main__":
    train()
