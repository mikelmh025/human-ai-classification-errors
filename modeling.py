"""CIFAR-10 classifiers and loading utilities for the AAAI 2025 checkpoint release."""

from collections import OrderedDict
from pathlib import Path

import torch
from torch import nn
from torchvision import models
from torchvision.models.inception import BasicConv2d, Inception3
from torchvision.models.vgg import cfgs, make_layers

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2023, 0.1994, 0.2010)
CLASSES = (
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
)


def network():
    model = models.resnet34(weights=None, num_classes=10)
    model.conv1 = nn.Conv2d(3, 64, 3, padding=1, bias=False)
    model.maxpool = nn.Identity()
    return model


def classifier(variant):
    if variant == "vgg":
        return nn.Sequential(
            # The CIFAR VGG11 ends at 512 × 1 × 1 after five pooling layers.
            # Retain the original names for strict checkpoint loading.
            OrderedDict(
                features=make_layers(cfgs["A"]),
                flatten=nn.Flatten(),
                classifier=nn.Sequential(
                    nn.Dropout(),
                    nn.Linear(512, 512),
                    nn.ReLU(),
                    nn.Dropout(),
                    nn.Linear(512, 512),
                    nn.ReLU(),
                    nn.Linear(512, 10),
                ),
            )
        )
    if variant == "inception":
        net = Inception3(num_classes=10, aux_logits=False, init_weights=False)
        net.Conv2d_1a_3x3 = BasicConv2d(3, 192, kernel_size=3, padding=1)
        for attr in (
            "Conv2d_2a_3x3",
            "Conv2d_2b_3x3",
            "maxpool1",
            "Conv2d_3b_1x1",
            "Conv2d_4a_3x3",
            "maxpool2",
        ):
            setattr(net, attr, nn.Identity())
        return net
    if variant not in ("rand1", "rand2", "rand3"):
        raise ValueError(f"Unknown experiment {variant}")
    return network()


def load_model(path, variant):
    if Path(path).suffix == ".safetensors":
        from safetensors import safe_open

        with safe_open(str(path), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            if meta.get("variant", variant) != variant:
                raise ValueError(f"Expected {variant}, got {meta['variant']}")
            raw = {key: f.get_tensor(key) for key in f.keys()}  # noqa: SIM118 - safe_open exposes keys() only
    else:
        raw = torch.load(path, weights_only=True, map_location="cpu")
    state = {}
    for key, tensor in raw.get("state_dict", raw).items():
        name = key.removeprefix("module.")
        if variant.startswith("rand"):
            # Legacy CIFAR ResNet names differ from torchvision's.
            name = name.replace(".shortcut.", ".downsample.")
            if name.startswith("linear."):
                name = "fc." + name.removeprefix("linear.")
        if name in state:
            raise ValueError(f"Duplicate parameter {name}")
        state[name] = tensor
    net = classifier(variant)
    net.load_state_dict(state, strict=True)
    return net.eval()
