"""Compare a local copy of the model repository with all archived CIFAR decisions."""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np
import torch
from torchvision.datasets import CIFAR10

from dataset import ROOT, VARIANTS, labels, predictions, split
from modeling import MEAN, STD, load_model


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_manifest(folder, archives):
    with (folder / "manifest.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    expected = {(v, m) for v in VARIANTS for m in archives[v][0]}
    if (
        len(rows) != len(expected)
        or {(r["variant"], r["method"]) for r in rows} != expected
    ):
        raise ValueError("Expected one checkpoint per archived method and variant")
    for r in rows:
        file = (folder / r["file"]).resolve()
        if file.suffix != ".safetensors" or not file.is_relative_to(folder.resolve()):
            raise ValueError(f"Invalid checkpoint path {file}")
    return rows


def inputs(device):
    idx = split()[1]
    truth = labels()[0]
    ds = CIFAR10(ROOT / ".cache", train=True, download=True)
    np.testing.assert_array_equal(ds.targets, truth)
    images = (
        torch.from_numpy(ds.data[idx]).permute(0, 3, 1, 2).contiguous().float() / 255
    )
    images = (images - torch.tensor(MEAN)[None, :, None, None]) / torch.tensor(STD)[
        None, :, None, None
    ]
    return images.to(device), idx, truth[idx]


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path, help="Local model repository with manifest.csv")
    p.add_argument("--out", type=Path, required=True, help="New directory for results")
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()
    if args.batch < 1:
        p.error("Use a positive batch size")
    if args.device.startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
    archives = {v: predictions(v) for v in VARIANTS}
    rows = read_manifest(args.folder, archives)
    images, idx, truth = inputs(args.device)
    args.out.mkdir(parents=True, exist_ok=False)
    total = 0
    with (
        (args.out / "metrics.csv").open("w", newline="") as file,
        (args.out / "differences.csv").open("w", newline="") as diffs,
    ):
        scores = csv.writer(file)
        scores.writerow(
            [
                "variant",
                "method",
                "n",
                "matches",
                "archive_correct",
                "rerun_correct",
                "confidence_mae",
                "confidence_max_error",
            ]
        )
        changes = csv.writer(diffs)
        changes.writerow(
            [
                "variant",
                "method",
                "row_1based",
                "cifar10_train_index",
                "reference",
                "archive_label",
                "rerun_label",
                "archive_confidence",
                "rerun_confidence",
                "top2_margin",
            ]
        )
        for r in rows:
            v, m = r["variant"], r["method"]
            path = args.folder / r["file"]
            if sha256(path) != r["sha256"]:
                raise ValueError(f"Checksum mismatch for {path}")
            model = load_model(path, v).to(args.device)
            probs = torch.cat(
                [model(batch).softmax(1) for batch in images.split(args.batch)]
            )
            if probs.shape != (len(idx), 10) or not torch.isfinite(probs).all():
                raise ValueError(f"Invalid predictions for {path}")
            top = probs.topk(2, dim=1).values.cpu().numpy()
            pred = probs.argmax(1).byte().cpu().numpy()
            conf = top[:, 0]
            names, decisions, confidence = archives[v]
            i = names.index(m)
            old = decisions[i]
            delta = np.abs(conf - confidence[i])
            bad = np.flatnonzero(pred != old)
            total += len(bad)
            scores.writerow(
                [
                    v,
                    m,
                    len(idx),
                    len(idx) - len(bad),
                    np.sum(old == truth),
                    np.sum(pred == truth),
                    delta.mean(dtype=np.float64),
                    delta.max(),
                ]
            )
            for j in bad:
                changes.writerow(
                    [
                        v,
                        m,
                        j + 1,
                        idx[j],
                        truth[j],
                        old[j],
                        pred[j],
                        confidence[i, j],
                        conf[j],
                        top[j, 0] - top[j, 1],
                    ]
                )
            np.savez_compressed(
                args.out / (v + "__" + path.stem + ".npz"),
                index=idx,
                prediction=pred,
                confidence=conf,
            )
            print(f"{v} {m}: {len(bad)} changed labels", flush=True)
    print(f"{total} differences over {len(idx) * len(rows):,} predictions")


if __name__ == "__main__":
    main()
