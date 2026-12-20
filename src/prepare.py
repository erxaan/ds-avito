import os

import numpy as np
import pandas as pd


def prepare(d="data"):
    parts = []
    for split in ["train", "test"]:
        fn = os.path.join(d, split + ".csv.gz")
        cols = list(pd.read_csv(fn, nrows=0))
        dtype = {
            c: "float32"
            for c in cols
            if c not in ["search_id", "item_id", "title", "query"]
        }
        dtype.update(
            {
                "price": "float64",
                "item_age_days": "float64",
                "day": "int16",
                "location_id": "int32",
                "category": "int32",
            }
        )
        f = pd.read_csv(
            fn, dtype=dtype, keep_default_na=False, na_values={c: [""] for c in dtype}
        )
        assert f.search_id.is_monotonic_increasing
        if split == "train":
            f["target"] = f.target.astype("int8")
        else:
            f["target"] = np.int8(-1)
        f["s"] = pd.factorize(f.pop("search_id"), sort=False)[0].astype("int32") + (
            0 if not parts else parts[0].s.max() + 1
        )
        print(split, f.shape, f.s.nunique(), flush=True)
        parts.append(f)
    df = pd.concat(parts, ignore_index=True)
    del parts, f
    for v in ["item_id", "query", "title"]:
        df[v] = pd.Categorical(df[v])
    print(df.dtypes, df.memory_usage(deep=True).sum(), flush=True)
    return df
