import subprocess
from pathlib import Path

import numpy as np


def build():
    ids = np.load("keep.npy")
    ids.astype(np.int64).tofile("ids.bin")
    n = np.load("num.npz")
    np.stack(
        [
            np.log(np.maximum(1, n["price"])),
            np.log1p(n["item_age_days"]),
            n["pctr"],
            n["user_item_views_7d"],
            n["user_price_err"],
        ],
        axis=1,
    ).astype("float32").tofile("values.bin")
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-pthread",
            "-O3",
            str(Path(__file__).with_name("similar.cpp")),
            "-o",
            "similar",
        ],
        check=True,
    )
    subprocess.run(["./similar"], check=True)
    names = Path("sim.names").read_text().split()
    vals = np.fromfile("sim.bin", dtype="float32").reshape(len(ids), len(names))
    F = dict(zip(names, vals.T.copy()))
    np.savez("sim.npz", **F)


if __name__ == "__main__":
    build()
