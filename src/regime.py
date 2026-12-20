import numpy as np
from rank import fit, load_data


def train(split=4):
    a = np.load("labels.npz")
    np.savez("era.npz", modern=(a["day"] >= 3).astype("float32"))
    matrix = load_data(split == 4, "more", split, extras=["era.npz"])
    fit(matrix, "soft", 120, 731, 19, 0.125, "era" + str(split), recency=2.5)


if __name__ == "__main__":
    train()
