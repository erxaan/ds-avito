"""обучение и формирование файла с прогнозами"""
import argparse
import contextlib
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

CODE = Path(__file__).resolve().parent
sys.path[:0] = [str(CODE / name) for name in ("src", "intent", "research", "v9")]
stage = sys.argv[sys.argv.index("--stage") + 1] if "--stage" in sys.argv and sys.argv.index("--stage") + 1 < len(sys.argv) else "all"
os.environ.update(
    OPENBLAS_NUM_THREADS="1" if stage in ("prepare", "base") else "2",
    OMP_NUM_THREADS="2",
    MKL_NUM_THREADS="1",
    OMP_WAIT_POLICY="PASSIVE",
)

import numpy as np


def prepare(data, root):
    import prepare_features
    import choice
    import market
    import taste
    import embed
    import geometry
    import tokens9
    import offers9

    cache = root / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    if any(cache.iterdir()):
        raise FileExistsError("Use an empty cache for preprocessing, or resume at --stage base.")
    with contextlib.chdir(cache):
        prepare_features.full(data)
        prepare_features.sparse()
        market.build()
        taste.build()
        embed.compile_codec()
        embed.train()
        geometry.vectors()
        geometry.vectors(include_test=True)
        tokens9.build()
        offers9.build()


def train_base(root):
    import choice
    import neural
    import neurocal
    import regime
    import enhanced
    import forest
    import train9
    from stack import score_v5
    from blend import scores

    with contextlib.chdir(root / "cache"):
        # прогнозы по предыдущим дням для поправки по истории
        for day in (1, 2, 3):
            choice.learn(day)
        with contextlib.chdir("thin"):
            choice.learn(4)
        choice.learn(5, "standard", (345, 704))
        choice.learn(5)
        neural.train(5)
        regime.train(5)
        enhanced.train(5)
        neurocal.prior()
        neural.train(4)
        neurocal.corrections(True)
        forest.train(5)
        # исходный порядок вычислений, чтобы не менять округление
        semantic = np.load("standard5.npy")
        previous = scores(True)
        v4 = .30 * previous + .30 * np.load("forest5.npz")["140"] + .40 * (
            semantic + np.load("nncorr5.npy")
        )
        v5 = score_v5(v4.astype("d"), semantic, np.load("choice5.npy"), np.load("nn5.npy"))
        np.save("legacy_v5.npy", v5)
        train9.train(5, "geo")


def train_new(root):
    from pooled import train as pooled_train
    from corrections import train as residual_train

    models = root / "predictions"
    models.mkdir(exist_ok=True, parents=True)
    pooled_train(root, models / "pooled.npy")
    residual_train(root, models)


def predict(root, data, out):
    from group_metric import Metric
    from pooled import align
    from neighbors_exact import corrected
    from pointwise import prop
    from submission import submit
    from verify9 import verify_answer

    c = root / "cache"
    with np.load(c / "labels.npz") as label:
        take = label["day"] >= 8
        s = label["s"][take]
        assert np.all(label["target"][take] == -1)
    starts = np.r_[0, np.flatnonzero(np.diff(s)) + 1]
    e = Metric(np.diff(np.r_[starts, len(s)]), np.zeros(len(s), "i1"))
    prior = np.load(c / "num.npz")["user_item_views_7d"][take] > 0
    repeat = np.load(c / "broad.npz")["later_gap"][take] > 0
    z = {"e": e, "norep": ~np.maximum.reduceat(prior | repeat, e.starts)}
    choice = np.load(c / "choice5.npy")
    geom = np.load(c / "v9_geo5.npy")
    repeat_score = np.load(c / "nncorr5.npy")
    original = np.load(c / "legacy_v5.npy")
    tree = original - .535 * choice - .535 * repeat_score
    # приводим pooled MLP к шкале исходной сети внутри выдачи
    raw = np.load(root / "predictions/pooled.npy")
    new_geom = geom + np.float32(.5) * (align(e, raw, geom) - geom)
    margin = tree + .535 * new_geom + .535 * (1.35 / 1.15) * repeat_score
    # итоговый скор без RRF, затем две поправки
    kn = np.load(root / "predictions/nearest.npy")
    pt = np.load(root / "predictions/pointwise.npy")
    score = prop(z, corrected(z, margin, kn, .25, "all"), pt, .05, "no_history_repeat")
    assert len(score) == len(s) and np.isfinite(score).all()
    submit(score, data, out)
    verify_answer(out, data)
    digest = hashlib.sha256((out / "submission-top10.txt").read_bytes()).hexdigest()
    print("Packed SHA-256:", digest)
    (out / "result.json").write_text(json.dumps({"sha256": digest, "rows": len(s),
                                               "searches": len(starts)}, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--work", type=Path, default=Path("work"))
    parser.add_argument("--out", type=Path, default=Path("output"))
    parser.add_argument("--stage", choices=("all", "prepare", "base", "new", "predict"),
                        default="all")
    a = parser.parse_args()
    root, data, out = a.work.resolve(), a.data.resolve(), a.out.resolve()
    for name in ("train.csv.gz", "test.csv.gz", "sample_submission.csv",
                 "pack_submission.py", "packed_sample_submission.csv"):
        if not (data / name).is_file():
            parser.error(f"Missing input: {data / name}")
    stages = ("prepare", "base", "new", "predict")
    if a.stage == "all" and root.exists() and any(root.iterdir()):
        parser.error("Choose an empty --work for a full run, or select a stage to resume.")
    root.mkdir(parents=True, exist_ok=True)
    if a.stage == "all":
        # каждый этап в отдельном процессе, чтобы освободить память
        for stage in stages:
            subprocess.run(
                [sys.executable, str(CODE / "run.py"), "--data", str(data),
                 "--work", str(root), "--out", str(out), "--stage", stage],
                check=True,
            )
        return
    for stage in (a.stage,):
        print(f"\n[{stage}]", flush=True)
        if stage == "prepare":
            prepare(data, root)
        elif stage == "base":
            train_base(root)
        elif stage == "new":
            train_new(root)
        elif stage == "predict":
            predict(root, data, out)


if __name__ == "__main__":
    main()
