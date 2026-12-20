"""диагностика повторов по всем показам, включая выдачи без действий"""

import numpy as np
import pandas as pd


def diagnose():
    a = dict(np.load("arr.npz"))
    s = a["s"]
    st = np.r_[0, np.flatnonzero(np.diff(s)) + 1]
    n = np.diff(np.r_[st, len(s)])

    def key(cols):
        return (
            pd.DataFrame({k: a[k][st] for k in cols})
            .groupby(cols, sort=False, dropna=False)
            .ngroup()
            .values
        )

    def avg(v):
        return np.add.reduceat(v.astype(float), st) / n

    f = pd.DataFrame(
        {
            k: a[k][st]
            for k in [
                "day",
                "user_known",
                "user_history_present",
                "user_views_7d",
                "category",
            ]
        }
    )
    f["n"] = n
    f["seen"] = avg(a["user_item_views_7d"] > 0)
    f["history"] = avg(a["user_logcat_views_7d"] > 0)
    f["hours"] = np.nan_to_num(a["user_logcat_hours_since_view"][st], nan=-1)
    f["pctr"] = avg(a["pctr"])
    f["sd"] = np.sqrt(np.maximum(0, avg(a["pctr"] ** 2) - f.pctr**2))
    f["y"] = np.maximum.reduceat(a["target"], st)
    f["active"] = f.y > 0
    f["contact"] = f.y == 3
    print(
        "Variation within searches",
        [
            (
                k,
                int(
                    (
                        np.nan_to_num(a[k], nan=-999)
                        != np.nan_to_num(a[k][st][s], nan=-999)
                    ).sum()
                ),
            )
            for k in [
                "location_id",
                "query",
                "category",
                "user_views_7d",
                "user_logcat_hours_since_view",
            ]
        ],
    )

    def matches(k, prefix):
        keyit = (k[s] << 32) + a["item_id"]
        rep = np.flatnonzero(pd.Series(keyit).duplicated(keep=False).values)
        order = rep[np.lexsort((a["item_age_days"][rep], keyit[rep]))]
        paired = keyit[order[1:]] == keyit[order[:-1]]
        i = order[:-1][paired]
        j = order[1:][paired]
        gap = (a["item_age_days"][j] - a["item_age_days"][i]) * 86400
        use = gap > 0
        i, j, gap = i[use], j[use], gap[use]
        if not prefix:
            np.savez("pairs.npz", i=i, j=j)
        present = np.bincount(s[i], minlength=len(st))
        f[prefix + "frac"] = present / n
        f[prefix + "has"] = present > 0
        f[prefix + "past"] = np.bincount(s[j], minlength=len(st)) > 0
        mx = np.full(len(st), -1.0)
        np.maximum.at(mx, s[i], a["pctr"][j] - a["pctr"][i])
        f[prefix + "mx"] = mx
        f[prefix + "jump"] = mx > 0.02
        f[prefix + "drop"] = (
            np.bincount(s[i][a["pctr"][j] - a["pctr"][i] < -0.02], minlength=len(st))
            > 0
        )
        f[prefix + "near"] = np.bincount(s[i][gap < 1800], minlength=len(st)) > 0

    q = key(["day", "query", "location_id", "user_views_7d"])
    k = key(["day", "location_id", "user_views_7d", "category"])
    k = np.where(a["user_views_7d"][st] > 0, k, q + len(st))
    matches(k, "")
    f.to_csv("shift.csv", index=False)
    print("Computed exposures", len(f), flush=True)


if __name__ == "__main__":
    diagnose()
