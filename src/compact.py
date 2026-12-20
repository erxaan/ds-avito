import numpy as np


def compact(df):
    with open("words.txt", "w", encoding="utf-8") as f:
        for col in ["query", "title"]:
            vals = df[col].cat.categories
            f.write(str(len(vals)) + "\n")
            f.writelines(
                val.replace("\r", " ").replace("\n", " ") + "\n" for val in vals
            )
            print(col, len(vals), flush=True)
    for col in ["query", "title", "item_id"]:
        df[col] = df[col].cat.codes.astype("int32")
    assert ((df.s.diff() != 0) | (df.item_id.diff() > 0)).all()
    df[["s", "query", "title"]].to_numpy("int32").tofile("tokens.bin")
    np.savez("arr.npz", **{c: df[c].values.copy() for c in df.columns})
