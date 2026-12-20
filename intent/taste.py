import subprocess
from pathlib import Path

import numpy as np
from metric import NDCG


def build():
    me = Path(__file__).resolve().parent
    a = np.load("labels.npz")
    f = np.load("num.npz")
    m = np.load("sim.npz")
    s = a["s"]
    day = a["day"]
    target = a["target"]
    # -1 обозначает отсутствие метки в тесте
    ev = NDCG(s, np.maximum(target, 0))
    lp = np.log(f["price"].clip(1))
    u = f["price_vs_user_logcat_median_7d"]
    user = np.where(u > -100, lp - u, f["pricemed"])
    logits = (
        0.45 * f["pz"]
        - 0.2 * f["agez"]
        - 0.22 * abs(lp - user)
        + 1.4 * m["match_blend"]
    )
    p = np.exp(np.clip(logits, -10, 10))
    base = (
        p * (np.add.reduceat(ev.norm, ev.starts) / np.add.reduceat(p, ev.starts))[ev.g]
    )
    np.stack(
        [
            day,
            lp,
            np.log1p(f["item_age_days"]),
            f["pz"],
            ev.norm,
            base,
            target == 3,
            user,
        ],
        axis=1,
    ).astype("float32").tofile("attrs.bin")
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-pthread",
            "-O3",
            "-I",
            str(me.parent / "src"),
            str(me / "taste.cpp"),
            "-o",
            "taste",
        ],
        check=True,
    )
    subprocess.run(["./taste"], check=True)
    keys = Path("taste.names").read_text().split()
    vals = np.fromfile("taste.bin", "float32").reshape(len(s), len(keys))
    assert np.isfinite(vals).all()
    np.savez("taste.npz", **dict(zip(keys, vals.T)))
    print("taste", vals.shape, flush=True)


if __name__ == "__main__":
    build()
