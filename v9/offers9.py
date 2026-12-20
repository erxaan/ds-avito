import ctypes
import subprocess
from pathlib import Path

import numpy as np


def build():
    src = Path(__file__).with_name("compare.cpp")
    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-march=native",
            "-shared",
            "-fPIC",
            str(src),
            "-o",
            "compare.so",
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(Path("compare.so").resolve()))
    a = np.load("canon9.npz")
    label = np.load("labels.npz")
    f = np.load("num.npz")
    codes = a["codes"]
    ids = a["ids"]
    idf = np.minimum(
        9, np.log(1 + len(a["ptr"]) / np.bincount(ids, minlength=len(codes)).clip(1))
    )
    s = label["s"]
    b = np.r_[0, np.flatnonzero(np.diff(s)) + 1, len(s)]
    features = [
        b,
        a["q"],
        a["t"],
        a["ptr"],
        ids,
        codes,
        idf,
        np.log(f["price"].clip(1)),
        np.log1p(f["item_age_days"]),
        f["pz"],
        np.log1p(f["user_item_views_7d"].clip(0)),
        f["price_vs_user_logcat_median_7d"],
    ]
    args = [
        np.ascontiguousarray(x, dtype="i4" if j < 6 else "f4")
        for j, x in enumerate(features)
    ]
    out = np.full((len(s), 56), np.nan, dtype="f4")
    assert all(len(x) == len(s) for x in args[7:])
    fn = lib.compare
    fn.argtypes = [ctypes.c_int] + [ctypes.c_void_p] * (len(args) + 1) + [ctypes.c_int]
    status = fn(
        len(b) - 1, *[x.ctypes.data for x in args], out.ctypes.data, out.shape[1]
    )
    assert status == 0, status
    assert np.isfinite(out).all()
    print(out.shape, out.mean(0))
    np.save("offers9.npy", out)


if __name__ == "__main__":
    build()
