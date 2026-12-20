from pathlib import Path

import numpy as np
from neural import build, fit

src = Path(__file__).resolve().parent


def read_terms():
    n = np.load("num.npz")
    labels = np.load("labels.npz")
    st = np.r_[0, np.flatnonzero(np.diff(labels["s"])) + 1]
    sz = np.diff(np.r_[st, len(labels["s"])])
    g = np.repeat(np.arange(len(st)), sz)

    def mean(v):
        return (np.add.reduceat(v.astype("float64"), st) / sz)[g].astype("float32")

    names = Path("concepts.names").read_text().split()
    vals = np.fromfile("concepts.bin", dtype="float32").reshape(-1, len(names))
    F = dict(zip(names, vals.T.copy()))
    assert np.isfinite(vals).all()
    for k in [
        "cover",
        "min",
        "extra",
        "other",
        "title_specific",
        "recall",
        "prec",
        "jaccard",
        "pop",
        "first",
        "rare",
        "missing",
        "disagree",
    ]:
        v = F["concept_" + k]
        F["diff_" + k] = v - mean(v)
    lp = np.log(np.maximum(n["price"], 1))
    w = np.exp(4 * F["concept_cover"] + 4 * F["concept_title_specific"])
    F["concept_price"] = lp - mean(w * lp) / mean(w)
    F["concept_error"] = abs(F["concept_price"])
    np.savez("termsplus.npz", **F)


def extended(split, files):
    tr, va, nd, ev = build(split)
    d = np.load("labels.npz")["day"]
    train = d < split
    valid = (d == 4) if split == 4 else d >= 8
    cols = []
    for f in files:
        f = np.load(f + ".npz")
        for k in f.files:
            v = f[k].astype("float32")
            v[v <= -990] = 0.0
            a = v[train]
            mu = a.mean(dtype="float64")
            sd = a.std(dtype="float64")
            z = np.clip((v - np.float32(mu)) / max(sd, 1e-4), -4, 4).astype("float32")
            cols.append(z)
    col = np.stack(cols, axis=1)
    return np.column_stack([tr, col[train]]), np.column_stack([va, col[valid]]), nd, ev


def run(tag="semantic", files=("termsplus",), split=4, seeds=(345, 704)):
    data = extended(split, files)
    print(tag, data[0].shape, flush=True)
    preds = []
    for seed in seeds:
        p = fit(data, seed=seed)
        preds.append(p)
        out = np.mean(preds, axis=0)
        np.save(tag + str(split) + ".npy", out)


def build_terms():
    import subprocess

    subprocess.run(
        [
            "g++",
            "-O3",
            "-std=c++17",
            "-pthread",
            "-I",
            str(src),
            str(src / "concepts.cpp"),
            "-o",
            "concepts",
        ],
        check=True,
    )
    subprocess.run(["./concepts"], check=True)
    read_terms()


if __name__ == "__main__":
    build_terms()
