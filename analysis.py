"""Compute classification, paired-error, difficulty, and teaming statistics."""

import argparse
import csv
from itertools import permutations, product
from pathlib import Path

import numpy as np

from dataset import CLASSES, VARIANTS, labels, predictions, split


def joint_errors(left, right, truth, pairs):
    """Pool ordered pairs over images where both answers are wrong."""
    counts = np.zeros((10, 10), dtype=np.int64)
    for i, j in pairs:
        a, b = left[i], right[j]
        both = (a != truth) & (b != truth)
        np.add.at(counts, (a[both], b[both]), 1)
    return counts


def matrices(names, models, humans, truth, archived=False):
    mm = permutations(range(len(models)), 2)
    hh = permutations(range(len(humans)), 2)
    mh = product(range(len(models)), range(len(humans)))
    if archived:
        # The historical cross-group loop skipped matching array positions.
        # Recover its three omissions by name so row ordering cannot change them.
        skipped = {("Co-teaching", 0), ("PeerLoss", 1), ("CORES", 2)}
        mh = [(i, j) for i, j in mh if (names[i], j) not in skipped]
    return {
        "hu_hu": joint_errors(humans, humans, truth, hh),
        "ml_ml": joint_errors(models, models, truth, mm),
        "hu_ml": joint_errors(models, humans, truth, mh),
    }


def accuracy(correct):
    return round(100 * float(correct.mean()), 6)


def team(base, partner, confidence, threshold):
    """Inputs base and partner are correctness masks, not class IDs."""
    defer = confidence <= threshold
    return [
        accuracy(base | partner),
        accuracy(np.where(defer, partner, base)),
        int(defer.sum()),
        int((defer & ~base & partner).sum()),
        int((defer & base & ~partner).sum()),
    ]


def difficulty(names, correct, confidence, human_correct, archived=False):
    """Summarize across eligible model bins and model × human bins."""
    total = correct.sum(axis=0)
    for criterion in ("confidence", "agreement"):
        cells = {}
        for i in range(len(names)):
            if criterion == "confidence":
                bins = np.floor(10 * confidence[i]).astype(int)
            else:
                held_out = names.index("BW") if archived else i
                bins = total - correct[held_out]
            for key in np.unique(bins):
                mask = bins == key
                if mask.sum() <= 30:
                    continue
                ml, hu = cells.setdefault(key, ([], []))
                ml.append(correct[i, mask].mean())
                hu.extend(human_correct[:, mask].mean(axis=1))
        for key, groups in sorted(cells.items()):
            for group, values in zip(("ml", "hu"), groups):
                yield [
                    criterion,
                    group,
                    int(key),
                    len(values),
                    min(values),
                    np.mean(values),
                    max(values),
                ]


def write_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def analyze(out, variant="rand1", threshold=0.6, archived=False):
    if archived and variant != "rand1":
        raise ValueError("Historical fixtures only exist for rand1")
    if not 0 <= threshold <= 1:
        raise ValueError("Threshold must be in [0, 1]")
    names, models, confidence = predictions(variant)
    idx = split()[1]
    clean, human, aggregate = labels()
    y, people = clean[idx], human[:, idx]
    correct, human_correct = models == y, people == y
    partners = names + ["Human 1", "Human 2", "Human 3", "Aggregate"]
    masks = np.vstack([correct, human_correct, aggregate[idx] == y])
    out.mkdir(parents=True, exist_ok=True)
    write_csv(
        out / "accuracy.csv",
        ["classifier", "correct", "n", "accuracy_pct"],
        (
            [name, mask.sum(), len(y), accuracy(mask)]
            for name, mask in zip(partners, masks)
        ),
    )
    write_csv(
        out / "teaming.csv",
        [
            "base",
            "partner",
            "threshold",
            "oracle_pct",
            "routed_pct",
            "deferred",
            "fixed",
            "spoiled",
        ],
        (
            [
                name,
                partner,
                threshold,
                *team(correct[i], masks[j], confidence[i], threshold),
            ]
            for i, name in enumerate(names)
            for j, partner in enumerate(partners)
            if i != j
        ),
    )
    write_csv(
        out / "difficulty.csv",
        ["criterion", "group", "bin", "n", "min", "mean", "max"],
        difficulty(names, correct, confidence, human_correct, archived),
    )
    for group, table in matrices(names, models, people, y, archived).items():
        write_csv(
            out / f"{group}.csv",
            ["prediction", *CLASSES],
            ([label, *row] for label, row in zip(CLASSES, table)),
        )
        print(
            f"{group}  {table.trace():,}/{table.sum():,} shared errors "
            f"({table.trace() / table.sum():.2%})"
        )
    print(f"{variant} · {len(y):,} images · results in {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=VARIANTS, default="rand1")
    parser.add_argument("--threshold", type=float, default=0.6)
    parser.add_argument(
        "--archive", action="store_true", help="Match archived analysis conventions"
    )
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    target = args.out or Path("runs") / ("archive" if args.archive else args.variant)
    analyze(target, args.variant, args.threshold, args.archive)
