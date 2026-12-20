"""поправки к основному скору"""
from pathlib import Path
import json
import numpy as np
from scipy.special import logit

from group_metric import Metric
from neighbors_exact import exact_features
from pointwise import (
    zraw, legacy_block, typed_counts, control, center_mat, base_z,
    fit_point, point_test,
)
from static_features import LEX, SEED, get_lex, build_static, auxiliary_fit

FIELDS = [
    "query", "title", "category", "location_id", "pctr", "price",
    "item_age_days", "user_views_7d", "user_item_views_7d",
    "user_logcat_views_7d", "user_logcat_median_view_price_7d",
    "price_vs_user_logcat_median_7d",
]


def from_groups(search, target):
    starts = np.r_[0, np.flatnonzero(np.diff(search)) + 1]
    return Metric(np.diff(np.r_[starts, len(search)]), target)


def history(root):
    cache = root / "cache"
    with np.load(cache / "labels.npz") as lab, np.load(cache / "arr.npz") as a:
        keep = np.load(cache / "keep.npy")
        day, search, target = lab["day"], lab["s"], lab["target"]
        assert np.array_equal(a["s"][keep], search)
        assert np.array_equal(a["target"][keep], target)
        rows = {k: a[k][keep] for k in FIELDS}
    hist = {}
    for d in range(5):
        m = day == d
        e = from_groups(search[m], target[m])
        raw = {k: v[m] for k, v in rows.items()}
        if d == 0:
            b = np.log(np.maximum(raw["pctr"], 1e-5))
        else:
            b = np.load(cache / ("thin/choice4.npy" if d == 4 else f"choice{d}.npy"))
        z = zraw(raw, e, b)
        p = np.exp(np.clip(b.astype("d") - np.maximum.reduceat(b, e.starts)[e.g], -30, 0))
        z["expect"] = (p / np.add.reduceat(p, e.starts)[e.g] *
                       np.add.reduceat(e.norm, e.starts)[e.g]).astype("f")
        hist[d] = z
    return hist


def test_frame(root):
    c = root / "cache"
    with np.load(c / "arr.npz") as raw, np.load(c / "labels.npz") as lab:
        take = lab["day"] >= 8
        idx = np.load(c / "keep.npy")[take]
        ntrain = int((raw["day"] < 5).sum())
        assert np.array_equal(idx, np.arange(ntrain, ntrain + take.sum()))
        data = {k: raw[k][idx] for k in raw.files if k != "target"}
        assert np.array_equal(data["s"], lab["s"][take])
    e = from_groups(data["s"], np.zeros(len(idx), "i1"))
    return data, take, e


def prepare_auxiliary(root):
    """прогноз pCTR по предыдущему дню, включая выдачи без действий"""
    work = root / "auxiliary"
    work.mkdir(parents=True, exist_ok=True)
    with np.load(root / "cache/arr.npz") as raw:
        ntrain = int((raw["day"] < 5).sum())
        a = {k: raw[k][:ntrain] for k in raw.files if k not in ("target", "item_id")}
    lex, names = get_lex(root, work / "lex", ntrain)
    keep = np.load(root / "cache/keep.npy")
    keep = keep[keep < ntrain]
    with np.load(root / "cache/text.npz") as reference:
        for key in ("wcover", "wlenmatch", "trif1", "qnums"):
            np.testing.assert_allclose(lex[keep, names.index(key)],
                                       reference[key][:len(keep)], atol=2e-6)
    prev = None
    for d in range(5):
        idx = np.flatnonzero(a["day"] == d)
        X, cols, starts, n, g = build_static(a, lex, names, idx)
        y = logit(np.clip(a["pctr"][idx].astype("d"), .005, .995)).astype("f")
        np.savez(work / f"static{d}.npz", idx=idx, X=X, y=y)
        if prev is not None:
            reg = auxiliary_fit(*prev, "tree", SEED + 500 + d)
            pred = np.asarray(reg(X), dtype="f")
            np.savez(work / f"forecast{d}.npz", idx=idx, tree_temporal=pred)
        prev = (X, y)
        print("Static features:", d, X.shape, flush=True)
    (work / "columns.json").write_text(json.dumps(cols, indent=2) + "\n")


def point_training_data(root, hist):
    c = root / "cache"
    work = root / "auxiliary"
    lab = np.load(c / "labels.npz")
    days = lab["day"]
    keep = np.load(c / "keep.npy")
    geo = np.load(c / "geo.npy", mmap_mode="r")
    offers = np.load(c / "offers9.npy", mmap_mode="r")
    old = np.load(c / "market.npz")["ridge_resid"]
    cols = json.loads((work / "columns.json").read_text())
    for d in range(1, 5):
        z, e = hist[d], hist[d]["e"]
        take = days == d
        with np.load(work / f"static{d}.npz") as sf, np.load(work / f"forecast{d}.npz") as ff:
            j = np.searchsorted(sf["idx"], keep[take])
            assert np.array_equal(sf["idx"][j], keep[take])
            assert np.array_equal(sf["idx"], ff["idx"])
            X, p, expected = sf["X"][j], sf["y"][j], ff["tree_temporal"][j]
        stat = typed_counts(root, z)
        raw = np.column_stack([
            control(z, X, cols, p, old[take]), base_z(z["choice"], e),
            z["pctr"], z["lp"], z["budget"], z["budget_known"],
            geo[days[days < 5] == d], offers[take], legacy_block(root, take),
            expected, stat[:, 0], stat[:, 1], stat[:, 2],
        ]).astype("f")
        core = center_mat(np.clip(raw, -20, 20), e)
        extra = np.column_stack([
            base_z(z["choice"], e), z["pctr"], z["lp"], z["budget"],
            z["budget_known"], z["category"], np.log1p(e.lengths)[e.g],
            np.log1p(np.nan_to_num(z["item_age_days"], nan=0).clip(0)),
            np.log1p(np.nan_to_num(z["user_item_views_7d"], nan=0).clip(0)),
            np.log1p(np.nan_to_num(z["user_logcat_views_7d"], nan=0).clip(0)),
        ]).astype("f")
        z["X"] = np.column_stack([core, extra]).astype("f")
        inv = 1 / e.idcg[e.g]
        z["inv"] = inv
        z["A"] = (e.y > 0) * inv
        z["C"] = (e.y == 3) * inv
        assert np.isfinite(z["X"]).all() and z["X"].shape[1] == 208
        print("Pointwise training:", d, z["X"].shape, flush=True)
    return hist


def train(root, out, *, use_auxiliary=False):
    """обучение поправок на train и расчёт для test"""
    out.mkdir(exist_ok=True, parents=True)
    if not use_auxiliary:
        prepare_auxiliary(root)
    hist = history(root)
    raw, take, e = test_frame(root)
    choice = np.load(root / "cache/choice5.npy").astype("f")
    z = zraw(raw, e, choice)
    kn = exact_features(root, [hist[d] for d in range(5)], z)
    np.save(out / "nearest.npy", kn)
    models = fit_point(point_training_data(root, hist), 8)
    del hist
    _, df = point_test(root, raw, take, e, choice, models, out)
    np.save(out / "pointwise.npy", df)
    return kn, df
