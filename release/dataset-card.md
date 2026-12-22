---
pretty_name: Human and model votes on CIFAR-10N
task_categories:
- image-classification
tags:
- cifar-10n
- human-ai-collaboration
- noisy-labels
- model-predictions
configs:
- config_name: default
  data_files:
  - split: test
    path: data/test-*.parquet
---

# Human and model votes on CIFAR-10N

[Project and interactive analysis](https://mikelmh025.github.io/Minghao-web-page/labs/human-ai-perception/) · [Code](https://github.com/mikelmh025/human-ai-classification-errors) · [Models](https://huggingface.co/mikelmh025/human-ai-classification-errors) · [AAAI 2025 paper](https://doi.org/10.1609/aaai.v39i13.33568)

Each row pairs **three existing CIFAR-10N human votes** with **65 archived model predictions** for one image. This derived table contains 10,000 rows, 30,000 human votes and 650,000 model decisions. The same images and human answers are shared across five experiment variants. No images, worker identifiers, timing records or model weights are included.

## One row in the viewer

![Row 2798. Three human labels split evenly across dog, bird and cat. Seven of thirteen models predicted dog.](paired-votes.png)

[Open row 2,798](https://mikelmh025.github.io/Minghao-web-page/labs/human-ai-perception/#sources) · CIFAR-10 training index **21,724** · reference class **cat**. The three CIFAR-10N annotations are dog, cat and bird. In the `rand1` subset of 13 models, seven predicted dog, five bird and one cat. This example excludes the supplied aggregate and the other four model variants.

## Who contributed what?

**Image indices and reference labels.** [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) by Alex Krizhevsky, Vinod Nair and Geoffrey Hinton defines the training indices, class IDs and reference labels. We selected training indices and read their reference labels from the CIFAR-10N release.

**Human annotations.** [CIFAR-N](https://github.com/UCSC-REAL/cifar-10-100n/tree/49df7d8a69e355470c77c1c2f2424916325a394b) by Jiaheng Wei, Zhaowei Zhu, Hao Cheng, Tongliang Liu, Gang Niu and Yang Liu (ICLR 2022) supplied the three votes and aggregate. We selected and reordered the upstream arrays, converted them to `uint8` and joined them by image index, preserving all four values.

**Model predictions and split.** Minghao Liu, Jiaheng Wei, Yang Liu and James Davis (AAAI 2025) defined the experimental split, trained the classifiers, saved top-1 predictions and confidence scores, and paired the results with the existing annotations.

The AAAI study collected no new human votes for these rows. The [CIFAR-N license](CIFAR-N-LICENSE.md) is [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). Retain attribution and the modification notice. The source data have their own terms. No additional license for model outputs is granted here.

## Read a row

```python
from datasets import load_dataset

rows = load_dataset("mikelmh025/human-ai-classification-errors", split="test")
row = rows[2797]  # Viewer row 2,798 (one-based)
print(row["cifar10_train_index"], row["reference_label"])
print([row[f"human_{i}"] for i in (1, 2, 3)])
print(row["rand1_votes"][1], row["rand1_confidence"][1])  # CE
```

For a local copy use `load_dataset("parquet", data_files={"test": "data/test-00000-of-00001.parquet"}, split="test")`.

## Schema

- `cifar10_train_index` is the unique, zero-based index into the original CIFAR-10 **training** set. The evaluation split consists of the final 10,000 indices of `numpy.random.RandomState(233).permutation(50000)`. The other 40,000 indices form the training split. Never join by position in the standard CIFAR-10 test set.
- `reference_label` is the original class. `human_1`, `human_2`, `human_3` correspond to upstream `random_label1`, `random_label2`, `random_label3`. They are annotation slots, not persistent worker identities. `human_aggregate` is the supplied `aggre_label`, not a fourth independent vote.
- Each of `rand1`, `rand2`, `rand3`, `vgg`, `inception` has two columns ending in `_votes` and `_confidence`. Each list contains 13 top-1 class IDs or 13 maximum softmax scores (float32) in the order below. The first three runs vary the noisy training-label column. The other two use alternate backbones with the first annotation set.
- **Method order, from index 0** — CORES, CE, PLS, F-Div, GCE, FW, PeerLoss, BW, NLS, CAL, Co-teaching+, JoCoR, Co-teaching.
- **Class order, from index 0** — airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck.

## Scope and limitations

Use the paired observations to study mistakes, complementarity and confidence-based routing. Votes on the same image are dependent. Scores may differ in calibration. This release uses study filenames for variant identification. The VGG CE and F-Div runs have identical predicted classes and slightly different confidence values. Treat them cautiously. The [reproduction notes](https://github.com/mikelmh025/human-ai-classification-errors/blob/main/REPRODUCTION.md) document differences from the printed numbers and the original pair selection. The 65 recovered checkpoints reproduced 649,971 of 650,000 archived classes in FP32. The table retains the original votes and confidences. See the [verification report](https://huggingface.co/mikelmh025/human-ai-classification-errors/blob/main/VERIFICATION.md) for the 29 changed decisions.

## Please cite all relevant sources

1. Alex Krizhevsky. [Learning Multiple Layers of Features from Tiny Images](https://www.cs.toronto.edu/~kriz/learning-features-2009-TR.pdf). 2009. CIFAR-10 was created by Alex Krizhevsky, Vinod Nair and Geoffrey Hinton.
2. Jiaheng Wei, Zhaowei Zhu, Hao Cheng, Tongliang Liu, Gang Niu and Yang Liu. [Learning with Noisy Labels Revisited: A Study Using Real-World Human Annotations](https://openreview.net/forum?id=TBWA6PLJZQm). ICLR 2022.
3. Minghao Liu, Jiaheng Wei, Yang Liu and James Davis. [Human and AI Perceptual Differences in Image Classification Errors](https://doi.org/10.1609/aaai.v39i13.33568). AAAI 2025.
