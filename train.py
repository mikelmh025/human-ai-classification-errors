"""Train a CIFAR ResNet-34 reference baseline on the study split."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models, transforms

from dataset import ROOT, labels, split


def network():
    model = models.resnet34(weights=None, num_classes=10)
    model.conv1 = nn.Conv2d(3, 64, 3, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model


def objective(logits, target, loss):
    ce = F.cross_entropy(logits, target, reduction="none")
    if loss == "ce":
        return ce.mean()
    if loss == "gce":
        return ((1 - torch.exp(-0.7 * ce)) / 0.7).mean()
    smoothing = {"pls": 0.6, "nls": -6.0}[loss]
    uniform = -(logits.softmax(1) + 1e-8).log().mean(1)
    return ((1 - smoothing) * ce + smoothing * uniform).mean()


def loaders(annotation, batch, smoke):
    clean, human, _ = labels()
    train, test = split()
    if smoke:
        train, test = train[:16], test[:16]
    normalize = transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
    augment = [transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip()]
    loaders = []
    for training, indices in ((True, train), (False, test)):
        ops = augment if training else []
        transform = transforms.Compose([*ops, transforms.ToTensor(), normalize])
        images = datasets.CIFAR10(
            ROOT / ".cache", train=True, transform=transform, download=True
        )
        if not np.array_equal(images.targets, clean):
            raise ValueError("CIFAR-10 and CIFAR-10N image orders differ")
        if training:
            images.targets = human[annotation - 1].tolist()
        loaders.append(
            DataLoader(Subset(images, indices.tolist()), batch, shuffle=training)
        )
    return *loaders, test


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    probs, targets = [], []
    for images, target in loader:
        probs.append(model(images.to(device)).softmax(1).cpu())
        targets.append(target)
    confidence, prediction = torch.cat(probs).max(1)
    score = (prediction == torch.cat(targets)).float().mean().item()
    return score, prediction.numpy(), confidence.numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--loss", choices=["ce", "gce", "pls", "nls"], default="ce")
    parser.add_argument("--annotation", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--init", type=Path, help="CE weights produced by this script")
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--smoke", action="store_true", help="One epoch on 16 train and 16 test images"
    )
    args = parser.parse_args()
    if args.loss != "ce" and not args.init:
        parser.error("Fine-tuning requires --init pointing to a CE checkpoint")
    if args.epochs < 1 or args.batch < 2:
        parser.error("Choose at least one epoch and a batch size of two or more")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    model = network()
    if args.init:
        model.load_state_dict(
            torch.load(args.init, map_location="cpu", weights_only=True)
        )
    model.to(args.device)
    train, test, idx = loaders(args.annotation, args.batch, args.smoke)
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    optimizer = torch.optim.SGD(
        model.parameters(), lr=0.1, weight_decay=5e-4, momentum=0.9
    )
    for epoch in range(1 if args.smoke else args.epochs):
        beta = min(1.0, max(0.0, (epoch - 10) / 29))
        lr = 1e-6 if args.init else (0.1 if epoch < 60 else 0.01) / (1 + beta)
        for group in optimizer.param_groups:
            group["lr"] = lr
        model.train()
        for images, target in train:
            optimizer.zero_grad(set_to_none=True)
            loss = objective(
                model(images.to(args.device)), target.to(args.device), args.loss
            )
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite loss")
            loss.backward()
            optimizer.step()
        score, pred, conf = evaluate(model, test, args.device)
        print(
            f"epoch {epoch + 1}   lr {lr:g}   held-out accuracy {score:.2%}", flush=True
        )
    torch.save(model.state_dict(), args.out / "final.pt")
    np.savez_compressed(
        args.out / "predictions.npz",
        index=idx,
        prediction=pred.astype(np.uint8),
        confidence=conf,
    )


if __name__ == "__main__":
    main()
