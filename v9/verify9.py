"""проверка локальных метрик и упакованного ответа"""

import base64
import csv
import hashlib
import sys
import zlib
from itertools import groupby, zip_longest
from pathlib import Path

import numpy as np


def verify_metrics(out):
    x = dict(np.load(out / "audit.npz"))
    assert len(x["before"]) == 6397 and x["dev"].sum() == 3852
    assert not np.intersect1d(x["cid"][x["dev"]], x["cid"][~x["dev"]]).size
    with (out / "validation.csv").open() as f:
        for record in csv.DictReader(f):
            name = record["part"]
            take = ~x["dev"] if name == "control" else x[name]
            a = x["before"][take]
            b = x["after"][take]
            cid = np.unique(x["cid"][take], return_inverse=True)[1]
            n = np.bincount(cid)
            total = np.bincount(cid, weights=b - a)
            assert len(a) == int(record["searches"]) and len(n) == int(record["blocks"])
            rng = np.random.default_rng(550)
            estimates = []
            for _ in range(50):
                resampled = rng.integers(len(n), size=(100, len(n)))
                estimates.extend(total[resampled].sum(1) / n[resampled].sum(1))
            lo, hi = np.quantile(estimates, [0.025, 0.975])
            np.testing.assert_allclose(
                [a.mean(), b.mean(), (b - a).mean(), lo, hi],
                [float(record[k]) for k in ("V5", "candidate", "delta", "low", "high")],
                rtol=0.0,
                atol=2.0e-11,
            )
            assert ((a == 0) & (b > 0)).sum() == int(record["recovered"])
            assert ((a > 0) & (b == 0)).sum() == int(record["lost"])
            print(name, len(a), a.mean(), b.mean(), lo, hi)


def verify_answer(folder, data):
    template = data / "sample_submission.csv"
    header, fingerprint, b64 = (
        (folder / "submission-top10.txt").read_text(encoding="ascii").splitlines()
    )
    assert header == "BOOTCAMP-TOP10-1"
    indices = zlib.decompress(base64.b64decode(b64, validate=True))
    digest = hashlib.sha256()
    position = rows = groups = 0
    prev = ""
    with (
        (folder / "submission.csv").open(newline="", encoding="utf-8") as file,
        template.open(newline="", encoding="utf-8") as sample,
    ):
        reader, ref = csv.reader(file), csv.reader(sample)
        assert next(reader) == next(ref) == ["search_id", "item_id", "score"]
        for search, block in groupby(
            zip_longest(reader, ref), key=lambda pair: pair[0][0]
        ):
            assert prev < search
            prev = search
            groups += 1
            offers = []
            for (s, item, value), (s0, i0, _) in block:
                assert s == s0 and item == i0 and np.isfinite(float(value))
                if offers:
                    assert offers[-1][1] < item
                offers.append((-float(value), item, len(offers)))
                digest.update(f"{len(s)}:{s}{len(item)}:{item}".encode())
            assert 0 < len(offers) <= 256
            expected = bytes(x[2] for x in sorted(offers)[:10])
            assert indices[position : position + len(expected)] == expected
            rows += len(offers)
            position += len(expected)
    assert position == len(indices) and digest.hexdigest() == fingerprint
    print(
        rows, "unique predictions", groups, "searches", position, "verified positions"
    )
    assert (rows, groups, position) == (979632, 29368, 287393)


if __name__ == "__main__":
    verify_metrics(Path(__file__).with_name("results"))
    if len(sys.argv) > 1:
        verify_answer(Path(sys.argv[1]), Path(sys.argv[2]))
