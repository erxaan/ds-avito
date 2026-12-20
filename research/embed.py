"""обучение текстовых эмбеддингов на парах запрос и заголовок"""

import ctypes as ct
import subprocess
from pathlib import Path
from time import time

import numpy as np

SRC = Path(__file__).resolve().parent
D = 48


def compile_codec():
    args = [
        "g++",
        "-std=c++17",
        "-O3",
        "-march=native",
        "-ffast-math",
        "-I",
        str(SRC.parent / "src"),
        str(SRC / "codec.cpp"),
    ]
    subprocess.run(args + ["-DCOMPILE_CODEC", "-o", "codebook"], check=True)
    subprocess.run(["./codebook"], check=True)
    subprocess.run(args + ["-fPIC", "-shared", "-o", "encoder.so"], check=True)


class Encoder:
    def __init__(self):
        b = np.memmap("bags.bin", dtype="i4", mode="r")
        self.nq, self.nt, self.nv, n = b[:4]
        pos = 4 + self.nq + self.nt + 1
        self.offset = b[4:pos]
        self.ids = b[pos : pos + n]
        self.w = b[pos + n :].view("f4")
        assert len(self.w) == n and self.offset[0] == 0 and self.offset[-1] == n
        assert (
            np.all(np.diff(self.offset) > 0)
            and self.ids.min() >= 0
            and self.ids.max() < self.nv
        )
        assert np.isfinite(self.w).all()
        self.lib = ct.CDLL(str(Path("encoder.so").resolve()))
        self.lib.project.argtypes = [ct.c_int] + [ct.c_void_p] * 6
        self.lib.update.argtypes = [ct.c_int] + [ct.c_void_p] * 7 + [ct.c_float]
        self.lib.update.restype = None
        self.lib.project.restype = None
        self.args = [i.ctypes.data for i in [self.offset, self.ids, self.w]]

    def project(self, idx, emb):
        assert idx.dtype == np.int32 and idx.ndim == 1 and idx.flags.c_contiguous
        assert idx.min() >= 0 and idx.max() < len(self.offset) - 1
        assert (
            emb.dtype == np.float32
            and emb.flags.c_contiguous
            and emb.shape == (self.nv, D)
        )
        z = np.empty((len(idx), D), "f")
        self.lib.project(
            len(idx), idx.ctypes.data, *self.args, emb.ctypes.data, z.ctypes.data
        )
        return z

    def update(self, idx, emb, grad, acc, lr):
        g = np.ascontiguousarray(grad, dtype="float32")
        assert idx.dtype == np.int32 and idx.flags.c_contiguous and idx.ndim == 1
        assert idx.min() >= 0 and idx.max() < len(self.offset) - 1
        assert (
            emb.dtype == np.float32
            and emb.flags.c_contiguous
            and emb.shape == (self.nv, D)
        )
        assert (
            acc.dtype == np.float32
            and acc.flags.c_contiguous
            and acc.shape == (self.nv,)
        )
        assert g.shape == (len(idx), D)
        self.lib.update(
            len(idx),
            idx.ctypes.data,
            *self.args,
            emb.ctypes.data,
            g.ctypes.data,
            acc.ctypes.data,
            lr,
        )


def unit(z):
    norm = np.sqrt(np.sum(z * z, axis=1, keepdims=True) + 1.0e-6)
    return z / norm, norm


def soft(h):
    x = np.exp(h - h.max(axis=-1, keepdims=True))
    return x / x.sum(axis=-1, keepdims=True)


def train(max_day=3, passes=4):
    enc = Encoder()
    a = np.load("arr.npz")
    q = a["query"]
    t = a["title"] + enc.nq
    day = a["day"]
    cat = a["category"]
    train = np.flatnonzero(day < max_day)
    # используем и выдачи без действий
    rng = np.random.default_rng(411)
    emb = rng.standard_normal((enc.nv, D), dtype="float32") * 0.1
    acc = np.full(enc.nv, 0.1, "f")
    B = 64
    M = 32
    print(len(train), "training pairs", flush=True)
    for epoch in range(passes):
        t0 = time()
        if epoch % 2 == 0:
            ids = rng.permutation(train)
        else:
            ids = train[np.argsort(cat[train] + rng.random(len(train)))]
        total = []
        for start in range(0, len(ids) - M * B + 1, B * M):
            ii = ids[start : start + M * B]
            i = q[ii]
            j = t[ii]
            qry, nq = unit(enc.project(i, emb))
            ttl, nt = unit(enc.project(j, emb))
            A = qry.reshape(M, B, D)
            H = ttl.reshape(M, B, D)
            logits = (A @ H.transpose(0, 2, 1)) * 10.0
            diag = np.arange(B)
            P = soft(logits)
            total.append(-np.log(P[:, diag, diag] + 1.0e-8).mean())
            # одинаковые запросы тоже считаем положительными
            eq = i.reshape(M, B, 1) == i.reshape(M, 1, B)
            desired = eq.astype("float32")
            desired /= desired.sum(axis=-1, keepdims=True)
            grad = (
                P + soft(logits.transpose(0, 2, 1)).transpose(0, 2, 1) - 2 * desired
            ) * 5
            dq = (grad @ H).reshape(-1, D)
            dt = (grad.transpose(0, 2, 1) @ A).reshape(-1, D)
            dq = (dq - qry * (dq * qry).sum(axis=1, keepdims=True)) / nq
            dt = (dt - ttl * (dt * ttl).sum(axis=1, keepdims=True)) / nt
            rate = 0.30 if epoch < 2 else 0.16
            enc.update(i, emb, dq, acc, rate)
            enc.update(j, emb, dt, acc, rate)
        print(epoch, round(time() - t0, 2), np.mean(total), flush=True)
        assert np.isfinite(emb).all()
        np.save(f"embed{max_day}.npy", emb)


if __name__ == "__main__":
    compile_codec()
    train()
