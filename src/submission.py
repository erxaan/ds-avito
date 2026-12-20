"""формирование CSV, упаковка и проверка ответа"""

import base64
import subprocess
import sys
import zlib
from pathlib import Path

import numpy as np
import pandas as pd


def submit(score, data_dir="data", dst=".", check=True):
    data_dir = Path(data_dir)
    dst = Path(dst)
    dst.mkdir(parents=True, exist_ok=True)
    full = dst / "submission.csv"
    packed = dst / "submission-top10.txt"
    if packed.exists() or full.exists():
        raise FileExistsError("Use a new empty output directory.")
    sample = pd.read_csv(
        data_dir / "sample_submission.csv",
        dtype={"search_id": str, "item_id": str},
        keep_default_na=False,
    )
    assert list(sample) == ["search_id", "item_id", "score"]
    assert len(sample) == len(score) and np.isfinite(score).all()
    # проверка лексикографической сортировки пар в шаблоне
    s = sample.search_id.values
    t = sample.item_id.values
    same = s[1:] == s[:-1]
    assert np.all((s[1:] > s[:-1]) | (same & (t[1:] > t[:-1])))
    starts = np.r_[0, np.flatnonzero(~same) + 1]
    sizes = np.diff(np.r_[starts, len(sample)])
    print("Template:", len(sample), "rows,", len(starts), "searches.", flush=True)
    sample["score"] = np.asarray(score, dtype=np.float64)
    sample.to_csv(full, index=False, float_format="%.17g")
    del sample, s, t
    subprocess.run(
        [
            sys.executable,
            str(data_dir / "pack_submission.py"),
            str(full),
            "--candidates",
            str(data_dir / "test.csv.gz"),
            "--output",
            str(packed),
        ],
        check=True,
    )
    if check:
        header, fp, code = packed.read_text(encoding="ascii").splitlines()
        assert (
            header == "BOOTCAMP-TOP10-1"
            and fp
            == (data_dir / "packed_sample_submission.csv")
            .read_text(encoding="ascii")
            .splitlines()[1]
        )
        dtype = "u1" if max(sizes) <= 256 else "<u2" if max(sizes) <= 65536 else "<u4"
        idx = np.frombuffer(
            zlib.decompress(base64.b64decode(code, validate=True)), dtype=dtype
        )
        wanted = np.concatenate(
            [
                np.argsort(-score[i : i + n], kind="stable")[:10]
                for i, n in zip(starts, sizes)
            ]
        )
        assert np.array_equal(idx, wanted)
        print(
            "Verified",
            len(idx),
            "top positions,",
            packed.stat().st_size,
            "packed bytes, fingerprint",
            fp,
            flush=True,
        )
