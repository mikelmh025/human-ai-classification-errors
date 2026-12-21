# Human and AI Perceptual Differences in Image Classification Errors

**AAAI 2025** · Minghao Liu, Jiaheng Wei, Yang Liu, James Davis<br>
[Paper](https://doi.org/10.1609/aaai.v39i13.33568) · [Reproduction notes](REPRODUCTION.md) · [Accuracy](results/accuracy.csv) · [Teaming results](results/teaming.csv)

When two classifiers both get an image wrong, do they pick the same wrong answer? On 10,000 held-out CIFAR-10N images, two models agreed on **78.75%** of their joint errors. A model and a human agreed on **34.96%**. Each percentage pools pairs of predictions across images where both predictions were incorrect.

![Three row-normalized matrices of joint mistakes. Agreement is highest between models.](results/errors.png)

This repository reconstructs the analysis from saved top-1 predictions and confidence scores. It includes 13 methods, three training annotation sets and two additional backbone variants. The main analysis runs on a CPU without training or downloading images.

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

## Training and scope

[Train a reference ResNet-34](REPRODUCTION.md#reference-training) with CE and optionally fine-tune with GCE, PLS or NLS. The prediction files support analysis of all 13 methods. The training script covers four losses. The remaining training pipelines, checkpoints, annotation-time analysis, balanced-set experiments and significance tests are outside this release.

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
