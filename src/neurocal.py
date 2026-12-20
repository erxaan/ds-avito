"""калибровка скоров повторных показов"""

import numpy as np
from neural import build, fit
from pipeline import update
from wider import wider_inputs


def prior():
    data = build(3)
    pred = np.mean([fit(data, seed=i) for i in [345, 704]], axis=0)
    np.save("nn3.npy", pred)


def corrections(test=False):
    inputs, _old = wider_inputs()
    labels = inputs[0]
    day = labels["day"]
    tr = np.isin(day, [3, 4]) if test else day == 3
    va = day >= 8 if test else day == 4
    src = np.load("nn3.npy")
    if test:
        src = src.copy()
        src[day[(day == 3) | (day == 4)] == 4] = np.load("nn4.npy")
    else:
        src = src[day[(day == 3) | (day == 4)] == 3]
    b = np.load("nn5.npy" if test else "nn4.npy")
    pred = update(inputs, src, b, tr, va)
    np.save("nncorr" + ("5" if test else "4") + ".npy", pred)


if __name__ == "__main__":
    prior()
    corrections()
