"""Listwise-ранжировщик с текстовыми и рыночными признаками"""

from pathlib import Path

import numpy as np
from metric import NDCG
from neural import KEEP, LOG, fit

KEYS = {
    "market": """it_other it_mean it_du it_var it_cost it_priorseen geo_same geo_local geo_match geo_near geo_lift geo_scarce q_diff q_shift q_select q_width q_time q_align city_time city_rel ridge_fit ridge_resid ridge_abs ridge_h eff_price eff_age eff_match eff_taste eff_recent p_outside p_above ending last_diff""",
    "taste": """token_pref token_high token_low token_first token_rest token_num token_contact token_pair token_best token_worst token_rank token_long token_word_count token_price_rel token_price_max token_price_min token_user token_rarity token_pos local_worth local_price local_max local_min local_age local_style local_prior local_ctr local_related local_disk local_specific local_worst local_num local_pref local_below local_budget local_med local_new local_expensive local_rare""",
    "shop": """shop_rankage shop_rankprice shop_fair_exp shop_fair_er shop_user_pct shop_promo shop_plz shop_recent shop_pitem shop_ptitle shop_best shop_pop""",
    "memory": """mem_name_age mem_item_res mem_name_res mem_item_ct mem_name_ct mem_item_seen mem_name_diff mem_offer_res mem_offer_freq mem_name_p_rel""",
    "trajectory": """token_ctr token_price token_age token_density token_extra token_worst token_age_max token_pop token_ctr_weight token_new_price price_local_min price_local_max price_cluster age_cluster age_same title_siblings rare_sibling next_match_rel next_newfrac_rel next_dist_rel prev_match_rel prev_dist_rel next_support_rel""",
    "sequence": """seq_seenprice seq_upprice seq_seenpricecorr seq_upage seq_bsame seq_fsame seq_fmiss seq_falone seq_fexclusive seq_faff seq_fage_aff""",
}


def design(split, variant):
    """собираем по столбцам, чтобы не копировать матрицу целиком"""
    keys = dict(KEYS)
    if variant == "language":
        keys = {k: v for k, v in keys.items() if k in ["taste", "market", "memory"]}
    if variant == "standard":
        keys = {}
    a = np.load("labels.npz")
    d = a["day"]
    train = d < split
    valid = d == split if split <= 4 else d >= 8
    nd = NDCG(a["s"][train], a["target"][train])
    ev = NDCG(a["s"][valid], a["target"][valid]) if split <= 4 else None
    cols = (
        sum(len(v.split()) for v in KEEP.values())
        + 14
        + len(np.load("termsplus.npz").files)
        + sum(len(v.split()) for v in keys.values())
    )
    x = np.empty((train.sum(), cols), dtype="float32")
    z = np.empty((valid.sum(), cols), dtype="float32")
    j = 0

    def add(v):
        nonlocal j
        v = v.astype("float32")
        y = v[train]
        mu = np.float32(y.mean(dtype="float64"))
        sd = max(float(y.std(dtype="float64")), 1.0e-4)
        x[:, j] = np.clip((y - mu) / sd, -4, 4)
        z[:, j] = np.clip((v[valid] - mu) / sd, -4, 4)
        j += 1

    for src, names in KEEP.items():
        with np.load(src + ".npz") as f:
            for k in names.split():
                v = f[k].astype("float32")
                if k in LOG:
                    v = np.log1p(np.maximum(0, v))
                else:
                    v[v <= -990] = 0.0
                add(v)
    n = np.load("num.npz")
    add(d >= 3)
    for k in ["user_item_views_7d", "user_logcat_views_7d", "user_views_7d"]:
        add(n[k] > 0)
    add(n["pmed"] > 0.16)
    add(n["prank"] == 1)
    for k in [27, 10, 101, 20, 19, 97, 29, 39]:
        add(n["category"] == k)
    for file, names in {"termsplus": None, **keys}.items():
        src = Path(file + ".npz")
        if not src.exists():
            src = Path("..") / src
        with np.load(src) as f:
            for k in f.files if names is None else names.split():
                v = f[k].astype("float32")
                v[v <= -990] = 0.0
                add(v)
    assert j == cols and np.isfinite(x).all() and np.isfinite(z).all()
    return x, z, nd, ev


def learn(split=4, variant="choice", seeds=(139, 463)):
    data = design(split, variant)
    print("neural", variant, data[0].shape, flush=True)
    preds = []
    for seed in seeds:
        p = fit(data, seed=seed, epochs=8)
        preds.append(p)
        out = np.mean(preds, axis=0)
        if split <= 4:
            print(variant, seed, data[-1].score(out), flush=True)
        np.save(variant + str(split) + ".npy", out)
    return out
