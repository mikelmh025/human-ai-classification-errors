"""Build the paired Hugging Face table and the offline browser data from one split."""

import argparse
import base64
import json
import shutil
from pathlib import Path

import numpy as np

from dataset import CLASSES, ROOT, VARIANTS, labels, predictions, split


def pack(arr):
    return base64.b64encode(arr.tobytes(order="C")).decode("ascii")


def build(output, web=None):
    import pyarrow as pa
    import pyarrow.parquet as pq

    idx = split()[1].astype("<i4")
    y, human, agg = labels()
    cols = {"cifar10_train_index": idx, "reference_label": y[idx].astype("uint8")}
    for n, arr in enumerate(human, 1):
        cols[f"human_{n}"] = arr[idx].astype("uint8")
    cols["human_aggregate"] = agg[idx].astype("uint8")
    names = predictions()[0]
    common = {
        "classes": CLASSES,
        "methods": names,
        "index": pack(idx),
        "labels": pack(np.stack(list(cols.values())[1:])),
    }
    if web:
        web.mkdir(exist_ok=True, parents=True)
        (web / "study.js").write_text("window.study=" + json.dumps(common) + ";\n")
        shutil.copyfile(
            ROOT / "release/CIFAR-N-LICENSE.md", web / "CIFAR-N-LICENSE.txt"
        )
    columns = dict(cols)
    for variant in VARIANTS:
        methods, pred, conf = predictions(variant)
        if methods != names:
            raise ValueError(f"Method order changed in {variant}")
        for key, data in [("votes", pred), ("confidence", conf)]:
            columns[f"{variant}_{key}"] = pa.array(
                data.T.tolist(), type=pa.list_(pa.from_numpy_dtype(data.dtype))
            )
        if web:
            (web / f"{variant}.js").write_text(
                f'window.study["{variant}"]='
                + json.dumps(
                    {"votes": pack(pred), "confidence": pack(conf.astype("<f4"))}
                )
                + ";\n"
            )
    table = pa.table(columns).replace_schema_metadata(
        {
            "method_order": json.dumps(names),
            "class_order": json.dumps(CLASSES),
            "source": "CIFAR-10 (Krizhevsky et al.), CIFAR-10N (Wei et al., 2022), predictions (Liu et al., 2025)",
        }
    )
    (output / "data").mkdir(parents=True, exist_ok=True)
    path = output / "data/test-00000-of-00001.parquet"
    pq.write_table(table, path, compression="zstd")
    check = pq.read_table(path)
    if not check.equals(table) or check.num_rows != 10000 or len(set(idx)) != 10000:
        raise ValueError("Parquet round trip failed")
    for variant in VARIANTS:
        _, pred, conf = predictions(variant)
        for key, data in [("votes", pred), ("confidence", conf)]:
            np.testing.assert_array_equal(check[f"{variant}_{key}"].to_pylist(), data.T)
    for src, dest in [
        ("dataset-card.md", "README.md"),
        ("paired-votes.png", "paired-votes.png"),
        ("CIFAR-N-LICENSE.md", "CIFAR-N-LICENSE.md"),
    ]:
        shutil.copyfile(ROOT / "release" / src, output / dest)
    print(
        f"Verified {len(idx):,} images, {human.shape[0] * len(idx):,} human votes, "
        f"{len(names) * len(idx) * len(VARIANTS):,} model predictions and scores"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Target dataset directory")
    parser.add_argument(
        "--web", type=Path, help="Also generate offline JavaScript data files"
    )
    args = parser.parse_args()
    build(args.output, args.web)
