"""подготовка полного набора и разреженного контекста для валидации"""

import contextlib
import subprocess
import sys
from pathlib import Path

import numpy as np

SRC = Path(__file__).resolve().parent / "src"
sys.path.insert(0, str(SRC))


def call(name, *args):
    print("Preprocessing", name, flush=True)
    subprocess.run(
        [sys.executable, "-u", str(SRC / (name + ".py")), *map(str, args)], check=True
    )


def extra():
    import enhanced

    day = np.load("labels.npz")["day"]
    np.savez("era.npz", modern=(day >= 3).astype("float32"))
    enhanced.extra()


def full(data):
    import neighbors

    call("check_metric")
    call("build_data", data)
    for name in [
        "features",
        "lex",
        "context",
        "neighbors",
        "similar",
        "adjust",
        "diagnose",
        "session",
    ]:
        call(name)
    neighbors.build(True)
    for name in ["expand", "shop", "memory", "sequence", "trajectory"]:
        call(name)
    extra()


def sparse(seed=605):
    # для 4-го дня делим выдачи на три части
    import neighbors

    root = Path("thin")
    root.mkdir()
    for name in [
        "num.npz",
        "labels.npz",
        "text.npz",
        "adjust.npz",
        "sim.npz",
        "tokens.bin",
        "ids.bin",
        "words.txt",
        "keep.npy",
        "shop.npz",
        "termsplus.npz",
        "memory.npz",
    ]:
        (root / name).symlink_to(Path(name).resolve(strict=True))
    a = dict(np.load("arr.npz"))
    s, day = a["s"], a["day"]
    folds = np.random.default_rng(seed).integers(0, 3, size=s[-1] + 1)
    a["day"] = (day + np.where(day == 4, folds[s] * 100, 0)).astype("int16")
    np.savez(root / "arr.npz", **a)
    del a, s, day, folds
    with contextlib.chdir(root):
        for name in ["diagnose", "context", "neighbors"]:
            call(name)
        neighbors.build(True)
        for name in ["session", "sequence", "trajectory"]:
            call(name)
        extra()
