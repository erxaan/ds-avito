"""LightGBM для ранжирования с линейными весами"""

import time

import lightgbm as lgb
import numpy as np
from metric import NDCG


def load_data(validation=True, scope="base", split=3, with_test=False, extras=()):
    meta = dict(np.load("labels.npz"))
    use = meta["target"] >= 0
    train = (meta["day"] < split) & use if validation else use
    valid = use & ~train if validation and not with_test else ~train
    files = [np.load(f + ".npz") for f in ("num", "text", "context", "neighbors")]
    keep = {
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
        "size",
        "queryfreq",
        "titlefreq",
        "itemfreq",
        "pmed",
        "pstd",
        "pdiff",
        "pz",
        "ppct",
        "prank",
        "pratio",
        "pmaxgap",
        "pmax",
        "prel",
        "pzlog",
        "pricemed",
        "pricestd",
        "pricediff",
        "pricez",
        "pricepct",
        "pricemin_gap",
        "priceabs_d",
        "pricerank",
        "agemed",
        "agestd",
        "agediff",
        "agez",
        "agepct",
        "agemin_gap",
        "agerank",
        "price_round",
        "price_digit",
        "user_price_err",
        "user_price_cent",
        "user_price_pct",
        "cat_match",
        "seen_num",
        "item_share",
        "age_vs_last",
        "item_other_p",
        "title_other_p",
        "title_p_surprise",
        "same_price",
        "same_title",
        "qlen",
        "qtokens",
        "tlen",
        "ttokens",
        "tnums",
        "tdigits",
        "tupper",
        "tlatin",
        "tmarks",
        "tlatshare",
        "tdigitshare",
        "qteq",
        "qins",
        "wcover",
        "wprecision",
        "wlenmatch",
        "wsoft",
        "wsoftmin",
        "wsoftlast",
        "numfrac",
        "numwrong",
        "trirecall",
        "triprecision",
        "trif1",
        "longestpart",
        "commonlen",
        "firstpos",
        "qrare",
        "title_common",
        "title_popular",
        "samebegin",
        "isnew",
        "isused",
        "isbad",
        "ispromo",
        "tlen_diff",
        "tlen_avg",
        "trirecall_diff",
        "trif1_diff",
        "trif1_avg",
        "wlenmatch_diff",
        "wlenmatch_avg",
        "nummatch_diff",
        "title_common_diff",
        "match_price",
        "match_price_err",
        "extra_words",
        "searches",
        "query_repeat",
        "session_price_diff",
        "session_price_dist",
        "session_age_dist",
        "session_ctr_diff",
        "repeats",
        "repeat_share",
        "unique_in_repeat",
        "same_query_repeats",
        "first_gap",
        "last_gap",
        "first_share",
        "last_share",
        "repeat_p",
        "repeat_rel",
        "repeat_other_price",
        "title_vs_price",
        "user_price_similarity",
        "median_match",
    }
    names = [
        k
        for o in files
        for k in o.files
        if k in keep or k.startswith(("earlier_", "later_"))
    ]
    assert set(names) >= keep, keep - set(names)
    if scope in ("strict", "more", "strict_basic"):
        if scope.startswith("strict"):
            avoid = {
                "queryfreq",
                "titlefreq",
                "itemfreq",
                "item_other_p",
                "title_other_p",
                "title_p_surprise",
                "searches",
                "query_repeat",
                "session_price_diff",
                "session_price_dist",
                "session_age_dist",
                "session_ctr_diff",
                "repeats",
                "repeat_share",
                "unique_in_repeat",
                "same_query_repeats",
                "first_gap",
                "last_gap",
                "first_share",
                "last_share",
                "repeat_p",
                "repeat_rel",
                "repeat_other_price",
                "title_vs_price",
            }
            names = [
                k
                for k in names
                if k not in avoid and not k.startswith(("earlier_", "later_"))
            ]
        if scope != "strict_basic":
            files.append(np.load("sim.npz"))
            names += files[-1].files
            files.append(np.load("adjust.npz"))
            names += files[-1].files
        assert len(set(names)) == len(names)

    for path in extras:
        files.append(np.load(path))
        names.extend(files[-1].files)
    assert len(set(names)) == len(names)
    tr = np.empty((train.sum(), len(names)), dtype=np.float32, order="F")
    va = np.empty((valid.sum(), len(names)), dtype=np.float32, order="F")
    j = 0
    tridx = np.flatnonzero(train)
    vidx = np.flatnonzero(valid)
    for o in files:
        for k in o.files:
            if k in names:
                v = o[k]
                tr[:, j] = v[tridx]
                va[:, j] = v[vidx]
                j += 1
    nd = NDCG(meta["s"][train], meta["target"][train])
    ev = (
        NDCG(meta["s"][valid & use], meta["target"][valid & use])
        if validation
        else None
    )
    print("train", tr.shape, "eval", va.shape, time.ctime(), flush=True)
    return tr, va, names, nd, ev


def fit(data, kind, steps, seed, leaves, lr, out, threads=2, recency=1.0):
    tr, va, names, nd, ev = data
    opt = {
        "learning_rate": lr,
        "metric": "None",
        "num_leaves": leaves,
        "max_depth": 7,
        "min_data_in_leaf": 200,
        "max_bin": 47,
        "bin_construct_sample_cnt": 70000,
        "feature_fraction": 0.61,
        "bagging_fraction": 0.80,
        "bagging_freq": 1,
        "lambda_l2": 5,
        "verbosity": -1,
        "seed": seed,
        "num_threads": threads,
        "force_col_wise": True,
        "deterministic": True,
    }
    if kind == "soft":
        gain = nd.norm.astype("float32")
        if recency != 1.0:
            gain[tr[:, names.index("modern")] > 0] *= recency
        total = np.add.reduceat(gain, nd.starts)

        def objective(raw, train):
            w = np.exp(np.clip(raw.astype("float32"), -14, 14))
            p = w * (1 / np.add.reduceat(w, nd.starts))[nd.g]
            v = p * total[nd.g]
            return v - gain, v * (1 - p) + 1.0e-6

        opt.update(objective=objective)
    elif kind == "ce":
        opt.update(objective="cross_entropy")
    else:
        raise ValueError(kind)
    ds = lgb.Dataset(tr, label=nd.norm, feature_name=names)

    def log(env):
        if env.iteration % 25 == 0:
            print(kind, env.iteration, time.ctime(), flush=True)

    model = lgb.train(opt, ds, num_boost_round=steps, callbacks=[log])
    gain = model.feature_importance(importance_type="gain")
    print(
        "Top features",
        [
            (names[i], round(float(100 * gain[i] / gain.sum()), 2))
            for i in np.argsort(-gain)[:20]
        ],
        flush=True,
    )
    checkpoints = (
        sorted(set([v for v in (40, 80, 120, 160, 200) if v < steps] + [steps]))
        if ev
        else [steps]
    )
    preds = {}
    raw = np.zeros(len(va))
    prev = 0
    for end in checkpoints:
        raw += model.predict(
            va,
            start_iteration=prev,
            num_iteration=end - prev,
            num_threads=threads,
            raw_score=True,
        )
        prev = end
        assert np.isfinite(raw).all()
        preds[str(end)] = raw.copy()
        if ev:
            print(
                out, end, round(ev.score(raw[: len(ev.y)]), 8), time.ctime(), flush=True
            )
    np.savez(out + ".npz", **preds)
    return raw
