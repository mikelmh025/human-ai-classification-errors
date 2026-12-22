"""Run a CIFAR checkpoint on the study split and compare with archived outputs."""

import argparse
from pathlib import Path

import numpy as np
import torch

from dataset import VARIANTS, predictions
from modeling import load_model
from train import evaluate, loaders


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--variant", choices=VARIANTS, default="rand1")
    parser.add_argument("--compare", help="Archived method name, for example CE")
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument(
        "--smoke", action="store_true", help="First 16 held-out rows only"
    )
    parser.add_argument(
        "--out", type=Path, help="New output file for predictions (.npz)"
    )
    parser.add_argument(
        "--allow-tf32",
        action="store_true",
        help="Permit cuDNN TF32 convolutions on supported GPUs",
    )
    args = parser.parse_args()
    if args.device.startswith("cuda"):
        torch.backends.cudnn.allow_tf32 = args.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
    if args.batch < 1:
        parser.error("--batch must be positive")
    if args.out and args.out.exists():
        parser.error("Choose a new --out file")
    if args.compare:
        methods, labels, scores = predictions(args.variant)
        if args.compare not in methods:
            parser.error(f"Choose --compare from {methods}")
    model = load_model(args.checkpoint, args.variant).to(args.device)
    _, test, idx = loaders(1, args.batch, args.smoke)
    accuracy, pred, conf = evaluate(model, test, args.device)
    print(f"{len(idx):,} held-out images, accuracy {accuracy:.2%}")
    if args.compare:
        row = methods.index(args.compare)
        matches = np.count_nonzero(pred == labels[row, : len(idx)])
        diff = np.abs(conf - scores[row, : len(idx)])
        print(f"{args.variant} {args.compare} top-1 matches {matches:,}/{len(idx):,}")
        print(
            f"Absolute confidence error, mean {diff.mean():.6g}, max {diff.max():.6g}"
        )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("xb") as stream:
            np.savez_compressed(
                stream, index=idx, prediction=pred.astype(np.uint8), confidence=conf
            )


if __name__ == "__main__":
    main()
