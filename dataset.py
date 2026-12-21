"""Recreate the study split and align the public CIFAR-10N annotations."""

import hashlib
import io
import pickle
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parent
URL = (
    "https://raw.githubusercontent.com/UCSC-REAL/cifar-10-100n/"
    "49df7d8a69e355470c77c1c2f2424916325a394b/data/CIFAR-10_human.pt"
)
SHA256 = "873e69c39cb9b5e97fb6bae2d60bb59b38a5cbc31d2b868f7903dcb2b9dd2310"
VARIANTS = ("rand1", "rand2", "rand3", "vgg", "inception")
CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]


def split():
    # Preserve the legacy RandomState permutation and its order.
    order = np.random.RandomState(233).permutation(50_000)
    return order[:40_000], order[40_000:]


def labels(path=ROOT / ".cache/CIFAR-10_human.pt"):
    cached = path.exists()
    if cached:
        raw = path.read_bytes()
    else:
        with urlopen(URL, timeout=30) as response:
            raw = response.read(3_000_000)
    # The upstream .pt file wraps NumPy arrays in a pickle. Only decode
    # the exact reviewed bytes, even for an existing local cache.
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError(
            f"CIFAR-10N checksum mismatch. Check {path} and the pinned URL."
        )
    if not cached:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    with ZipFile(io.BytesIO(raw)) as archive:
        data = pickle.loads(archive.read("archive/data.pkl"))
    human = np.stack([data[f"random_label{i}"] for i in (1, 2, 3)])
    return data["clean_label"], human, data["aggre_label"]


def predictions(variant="rand1"):
    if variant not in VARIANTS:
        raise ValueError(variant)
    with np.load(ROOT / "data" / f"{variant}.npz", allow_pickle=False) as data:
        names = data["methods"].tolist()
        if not np.array_equal(data["index"], split()[1]):
            raise ValueError("Prediction order does not match the evaluation split")
        pred, conf = data["prediction"], data["confidence"]
    if pred.shape != conf.shape or pred.shape != (13, 10000) or len(set(names)) != 13:
        raise ValueError("Expected 13 distinct models with 10,000 predictions each")
    if (
        pred.dtype != np.uint8
        or pred.max() >= 10
        or not ((conf >= 0) & (conf <= 1)).all()
    ):
        raise ValueError("Invalid class or confidence")
    return names, pred, conf
