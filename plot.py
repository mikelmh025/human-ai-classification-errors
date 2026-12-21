"""Render the paired errors and difficulty curves from an analysis directory."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from dataset import CLASSES

INK, MODEL, HUMAN = "#162e40", "#156083", "#b84a24"
plt.rcParams.update(
    {
        "text.color": INK,
        "axes.labelcolor": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "font.size": 11,
        "axes.edgecolor": "#cedae0",
        "axes.spines.right": False,
        "axes.spines.top": False,
    }
)


def errors(folder):
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.3))
    fig.subplots_adjust(left=0.089, right=0.985, bottom=0.23, top=0.79, wspace=0.16)
    cmap = LinearSegmentedColormap.from_list(
        "errors", ["#f4f8fa", "#74c6c4", "#186583", "#092a44"]
    )
    names = ["Human × human", "Model × model", "Model × human"]
    labels = ["plane", "car", *CLASSES[2:]]
    for i, (ax, stem, title) in enumerate(
        zip(axes, ["hu_hu", "ml_ml", "hu_ml"], names)
    ):
        data = np.loadtxt(
            folder / f"{stem}.csv", delimiter=",", skiprows=1, usecols=range(1, 11)
        )
        rates = data / data.sum(1, keepdims=True)
        im = ax.imshow(rates, cmap=cmap, vmin=0, vmax=1)
        ax.set_xticks(range(10), labels, rotation=55, ha="right", fontsize=10)
        ax.set_yticks(range(10), labels if i == 0 else [""] * 10)
        ax.tick_params(length=0)
        ax.set_title(title, loc="left", weight="bold", pad=12, fontsize=13)
        ax.set_title(
            f"{data.trace() / data.sum():.1%}",
            loc="right",
            weight="bold",
            pad=12,
            color=HUMAN,
            fontsize=14,
        )
        for j, v in enumerate(rates.diagonal()):
            ax.text(
                j,
                j,
                f"{v * 100:.0f}",
                color="white" if v > 0.52 else INK,
                fontsize=9,
                ha="center",
                va="center",
            )
    fig.text(
        0.094,
        0.93,
        "When both are wrong, how often do they choose the same class?",
        size=18,
        weight="bold",
    )
    fig.text(
        0.094,
        0.045,
        "Orange shows overall agreement. Diagonal cells show agreement (%) by row class.",
        fontsize=10.5,
    )
    bar = fig.colorbar(
        im,
        cax=fig.add_axes([0.73, 0.074, 0.245, 0.018]),
        orientation="horizontal",
        ticks=[0, 0.25, 0.5, 0.75, 1],
        format=matplotlib.ticker.PercentFormatter(1),
    )
    bar.ax.tick_params(labelsize=9, length=0)
    fig.savefig(folder / "errors.png", dpi=170)
    plt.close(fig)


def difficulty(folder):
    with (folder / "difficulty.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True, layout="constrained")
    for ax, key, title, scale in zip(
        axes,
        ("confidence", "agreement"),
        ("Model confidence", "Other models correct"),
        (10, 1),
    ):
        for group, label, color in (("ml", "Model", MODEL), ("hu", "Human", HUMAN)):
            points = [r for r in rows if r["criterion"] == key and r["group"] == group]
            x, low, avg, high = np.array(
                [[float(r[k]) for k in ("bin", "min", "mean", "max")] for r in points]
            ).T
            ax.fill_between(x / scale, low, high, color=color, alpha=0.12)
            ax.plot(x / scale, avg, "o-", color=color, label=label, lw=2, markersize=4)
        ax.set_title(title, loc="left", weight="bold")
        ax.grid(axis="y", alpha=0.2)
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    axes[0].set_ylabel("Accuracy")
    axes[0].legend(frameon=False)
    axes[0].set_xlabel("Lower edge of confidence bin")
    axes[1].set_xlabel("Number correct out of 12")
    fig.savefig(folder / "difficulty.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=Path("runs/rand1"))
    args = parser.parse_args()
    errors(args.folder)
    difficulty(args.folder)
