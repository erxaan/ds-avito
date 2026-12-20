from rank import fit, load_data


def train(split=4):
    names = [
        "era",
        "session",
        "extra",
        "termsplus",
        "trajectory",
        "sequence",
        "memory",
        "shop",
    ]
    matrix = load_data(split == 4, "more", split, extras=[k + ".npz" for k in names])
    fit(matrix, "soft", 140, 271, 20, 0.112, "forest" + str(split), recency=1.6)
