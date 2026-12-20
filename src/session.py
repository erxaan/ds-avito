"""приближённое сопоставление связанных запросов в течение дня"""

import subprocess
from pathlib import Path

import numpy as np
import pandas as pd


def build():
    a = dict(np.load("arr.npz"))
    s = a["s"]
    st = np.r_[0, np.flatnonzero(np.diff(s)) + 1]
    cols = [
        "day",
        "location_id",
        "category",
        "user_views_7d",
        "user_logcat_views_7d",
        "user_logcat_median_view_price_7d",
    ]
    keys = pd.DataFrame({k: a[k][st] for k in cols})
    keys["fallback"] = np.where(a["user_views_7d"][st] > 0, -1, a["query"][st])
    group = keys.groupby(list(keys), sort=False, dropna=False).ngroup().values
    lp = np.log(np.maximum(1, a["price"])).astype("float32")
    ref = pd.Series(lp).groupby(s, sort=False).median().values
    pairs = np.load("pairs.npz")
    i, j = pairs["i"], pairs["j"]
    gap = (a["item_age_days"][j] - a["item_age_days"][i]) * 86400
    delta = a["pctr"][j] - a["pctr"][i]
    proxy = (delta > 0.014) & (gap > 12) & (gap < 10000)
    x = np.zeros(len(s), dtype="i4,i4,f4,f4,f4")
    x["f0"] = group[s]
    x["f1"] = a["item_id"]
    x["f2"] = lp
    x["f3"] = ref[s]
    x["f4"][i[proxy]] = 1
    x.tofile("session.bin")
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-pthread",
            "-O3",
            str(Path(__file__).with_name("session.cpp")),
            "-o",
            "session",
        ],
        check=True,
    )
    subprocess.run(["./session"], check=True)
    names = Path("session.names").read_text().split()
    vals = np.fromfile("session.out", dtype="float32").reshape(-1, len(names))
    use = np.load("keep.npy")
    assert len(vals) == len(use)
    f = dict(zip(names, vals.T.copy()))
    starts = np.r_[0, np.flatnonzero(np.diff(s[use])) + 1]
    size = np.diff(np.r_[starts, len(use)])
    g = np.repeat(np.arange(len(size)), size)
    for k in [
        "other_q_affinity",
        "other_price_error",
        "neighbor_price_hint",
        "neighbor_hint",
    ]:
        v = f[k]
        f[k + "_rel"] = (v - (np.add.reduceat(v, starts) / size)[g]).astype("float32")
    np.savez("session.npz", **f)


if __name__ == "__main__":
    build()
