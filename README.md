# Human and AI Perceptual Differences in Image Classification Errors

**AAAI 2025** · Minghao Liu, Jiaheng Wei, Yang Liu, James Davis<br>
[Paper](https://doi.org/10.1609/aaai.v39i13.33568) · [Interactive analysis](https://mikelmh025.github.io/Minghao-web-page/labs/human-ai-perception/) · [Paired votes](https://huggingface.co/datasets/mikelmh025/human-ai-classification-errors) · [65 checkpoints](https://huggingface.co/mikelmh025/human-ai-classification-errors)

## Agreement on joint errors

Across 10,000 held-out CIFAR-10N images, agreement on the wrong class was **37.22%** for human pairs, **78.75%** for model pairs and **34.96%** for model–human pairs. For each group, we count ordered pairs where both predictions were wrong in the first ResNet experiment (`rand1`). One image can contribute several pairs.

![Row-normalized errors by class. Model pairs have the strongest diagonal, followed by human pairs and mixed pairs.](results/errors.png)

[Human pairs](results/hu_hu.csv) · [Model pairs](results/ml_ml.csv) · [Mixed pairs](results/hu_ml.csv) · [Pair selection and reproduction notes](REPRODUCTION.md)

## Choose a starting point

- **Inspect an image’s votes** in the [interactive viewer](https://mikelmh025.github.io/Minghao-web-page/labs/human-ai-perception/#sources). Human votes come from [CIFAR-N](https://github.com/UCSC-REAL/cifar-10-100n). Our study supplies model predictions and confidence scores.
- **Analyze on CPU** with the saved predictions below. No retraining or image download is required. See [accuracy](results/accuracy.csv) and [teaming results](results/teaming.csv).
- **Run inference** with the [recovered classifiers](https://huggingface.co/mikelmh025/human-ai-classification-errors). The study covers 13 methods across five variants, including three training annotation sets and two additional backbones.

## Reproduce the results

Use Python 3.11 or 3.12. From the repository root, run

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python analysis.py
python plot.py
python -m unittest discover -s tests -v
```

The first run downloads the [CIFAR-10N labels](https://github.com/UCSC-REAL/cifar-10-100n) (about 2.4 MB) and verifies their checksum. Later runs use the local cache. Compare `runs/rand1/` with the [checked-in results](results/).

| Question | Command | Output |
| --- | --- | --- |
| Can I match the archived matrices and difficulty curves? | `python analysis.py --archive` | `runs/archive/` |
| What changes with another annotation set? | `python analysis.py --variant rand2` | `runs/rand2/` |
| What changes with another backbone? | `python analysis.py --variant vgg` | `runs/vgg/` |
| What if the confidence cutoff is 0.5? | `python analysis.py --threshold 0.5 --out runs/half` | `runs/half/` |

Other variants are `rand3` and `inception`. Pass an output directory to `python plot.py runs/half` to plot its matrices and difficulty curves. The threshold only changes the teaming table.

## How much can a partner help?

The cross-entropy model (CE) classifies **84.96%** correctly. Routing sends its 1,954 predictions with confidence at or below 0.6 to the partner. The oracle uses the ground truth to pick a correct answer whenever either partner has one. It measures an upper bound.

| Partner for CE | Partner alone | Routed accuracy | Oracle upper bound |
| --- | ---: | ---: | ---: |
| Human 1 | 82.65% | 89.31% | 95.82% |
| Three annotations, aggregated | 91.35% | 91.35% | 97.13% |
| Co-teaching | 89.95% | 89.03% | 93.79% |
| CORES | 84.52% | 87.01% | 92.34% |

These are recalculations on one shared split. [Reproduction notes](REPRODUCTION.md) explain differences from the paper, including the human baselines and the 92.34% example.

![Human and model accuracy by confidence and by the number of other models that are correct.](results/difficulty.png)

Lines show the mean accuracy across eligible classifiers or classifier pairs. Shading spans their minimum and maximum. The right panel holds each evaluated model out of its own difficulty estimate.

## Paired votes

We pair our predictions with existing human answers from [CIFAR-N](https://openreview.net/forum?id=TBWA6PLJZQm) by Wei, Zhu, Cheng, Liu, Niu and Liu. [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) by Krizhevsky, Nair and Hinton supplies the image indices, class order and reference labels. Our study contributes the split, model predictions and analysis. The 30,000 individual human votes were collected for CIFAR-N. Its [CC BY-NC 4.0 terms](release/CIFAR-N-LICENSE.md) apply to the reused annotations.

The [dataset card](release/dataset-card.md) documents all fields, source citations and modifications. Each of the 10,000 rows pairs the three human votes and supplied aggregate with 65 model predictions and confidence scores. The aggregate is derived from the votes. The package excludes images and worker metadata.

```bash
python -m pip install pyarrow
python export_votes.py runs/paired --web runs/browser-data
```

The exporter checks every model class and score after reading the Parquet back. The optional browser files supply the [interactive page](https://github.com/mikelmh025/Minghao-web-page/tree/master/labs/human-ai-perception). Replace the contents of its `data/` directory with the generated files to refresh it.

## Training and scope

The [65 recovered checkpoints](https://huggingface.co/mikelmh025/human-ai-classification-errors) reproduce 649,971 of the 650,000 archived top-1 decisions. The 29 changes involve 25 images. The analyses here use the original predictions and confidences.

[Train a reference ResNet-34](REPRODUCTION.md#reference-training) with CE and optionally fine-tune with GCE, PLS or NLS. Use `python infer.py runs/ce/final.pt --variant rand1` to evaluate a local checkpoint. The [inference guide](REPRODUCTION.md#checkpoint-inference) covers the three architectures and comparisons with the archived predictions. The prediction files support analysis of all 13 methods. The training script covers four losses. The remaining training pipelines, annotation-time analysis, balanced-set experiments and significance tests are outside this release.

## Citation

```bibtex
@article{liu2025human,
  title   = {Human and AI Perceptual Differences in Image Classification Errors},
  author  = {Liu, Minghao and Wei, Jiaheng and Liu, Yang and Davis, James},
  journal = {Proceedings of the AAAI Conference on Artificial Intelligence},
  volume  = {39},
  number  = {13},
  pages   = {14318--14326},
  year    = {2025},
  doi     = {10.1609/aaai.v39i13.33568}
}
```

Please also credit [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html) and [CIFAR-N](https://github.com/UCSC-REAL/cifar-10-100n) when using the corresponding data. The original datasets remain subject to their providers' terms.
