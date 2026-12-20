import subprocess
from pathlib import Path

import numpy as np

src = Path(__file__).resolve().parent


def build():
    a = np.load("arr.npz")
    np.stack(
        [np.log(a["price"].clip(1)), np.log1p(a["item_age_days"]), a["pctr"]], axis=1
    ).astype("float32").tofile("traj.bin")
    subprocess.run(
        [
            "g++",
            "-O3",
            "-pthread",
            "-std=c++17",
            "-I",
            str(src),
            str(src / "trajectory.cpp"),
            "-o",
            "trajectory",
        ],
        check=True,
    )
    subprocess.run(["./trajectory"], check=True)
    names = Path("trajectory.names").read_text().split()
    vals = np.fromfile("trajectory.out", dtype="float32").reshape(-1, len(names))
    F = dict(zip(names, vals.T.copy()))
    assert np.isfinite(vals).all()
    g = np.load("labels.npz")["s"]
    st = np.r_[0, np.flatnonzero(np.diff(g)) + 1]
    n = np.diff(np.r_[st, len(g)])
    for k in [
        "next_match",
        "next_newfrac",
        "next_dist",
        "next_support",
        "prev_match",
        "prev_newfrac",
        "prev_dist",
        "prev_support",
        "token_ctr",
        "token_price",
        "token_extra",
    ]:
        x = F[k]
        F[k + "_rel"] = x - np.repeat(np.add.reduceat(x, st) / n, n)
    np.savez("trajectory.npz", **F)


if __name__ == "__main__":
    build()
