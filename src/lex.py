import subprocess
from pathlib import Path

import numpy as np


def lex(compile=True):
    n = len(np.load("keep.npy"))
    if compile:
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-pthread",
                "-O3",
                str(Path(__file__).with_name("lexical.cpp")),
                "-o",
                "lexical",
            ],
            check=True,
        )
        subprocess.run(["./lexical", str(n), "4"], check=True)
    names = Path("lexical.names").read_text().split()
    vals = np.fromfile("lexical.bin", dtype="float32").reshape(n, len(names))
    F = dict(zip(names, vals.T.copy()))
    del vals
    s = np.load("labels.npz")["s"]
    st = np.r_[0, 1 + np.flatnonzero(np.diff(s))]
    sz = np.diff(np.r_[st, len(s)])
    g = np.repeat(np.arange(len(sz), dtype="int32"), sz)
    num = np.load("num.npz")
    lp = np.log(np.maximum(num["price"], 1.0))

    def avg(v):
        return (np.add.reduceat(v.astype("float64"), st) / sz)[g].astype("float32")

    for k in ("tlen", "trirecall", "trif1", "wlenmatch", "nummatch", "title_common"):
        v = F[k]
        m = avg(v)
        F[k + "_diff"] = v - m
        F[k + "_avg"] = m
    v = F["wlenmatch"]
    w = np.exp(5 * v + 2 * F["trif1"])
    F["match_price"] = lp - avg(lp * w) / avg(w)
    F["match_price_err"] = abs(F["match_price"])
    F["shorttitle"] = F["tlen"] - F["qlen"]
    F["extra_words"] = F["ttokens"] - F["qtokens"]
    np.savez("text.npz", **F)


if __name__ == "__main__":
    lex()
