"""обучение MLP с признаками текстового сходства"""

import contextlib
import sys

import numpy as np
from choice import design
from neural import fit


def side(day, variant):
    d = np.load("labels.npz")["day"]
    tr = d < day
    va = d == day if day < 5 else d >= 8
    assert variant == "geo"
    extra = [np.load("all_geo.npy", mmap_mode="r")]
    width = sum(x.shape[1] for x in extra)

    def join(x, m):
        out = np.empty((len(x), x.shape[1] + width), "f")
        out[:, : x.shape[1]] = x
        j = x.shape[1]
        for arr in extra:
            # масштабируем признаки по обучающей выборке
            train = arr[tr]
            mu = train.mean(0, dtype="float64").astype("f")
            sd = train.std(0, dtype="float64").astype("f").clip(1.0e-4)
            del train
            out[:, j : j + len(mu)] = np.clip((arr[m] - mu) / sd, -4, 4)
            j += len(mu)
        return out

    with contextlib.chdir("thin" if day == 4 else "."):
        x, z, train, ev = design(day, "choice")
    x = join(x, tr)
    z = join(z, va)
    print("X", day, variant, x.shape, z.shape, flush=True)
    return x, z, train, None


def train(day, variant):
    data = side(day, variant)
    parts = [fit(data, seed=s, epochs=8) for s in (139, 463)]
    final = np.mean(parts, axis=0)
    assert np.isfinite(final).all()
    np.save(f"v9_{variant}{day}.npy", final)


if __name__ == "__main__":
    for day in sys.argv[2:]:
        train(int(day), sys.argv[1])
