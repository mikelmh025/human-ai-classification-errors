# Reproduction notes

## Which images and predictions?

The experiment partitions the 50,000 **training** images of CIFAR-10. Generate `np.random.RandomState(233).permutation(50000)`, take the first 40,000 indices for training and keep the last 10,000 in order for evaluation. The official CIFAR-10 test split is unused. The recovered training index array matches the first 40,000 entries exactly. We checked the full clean-label sequence of every exported run against the corresponding held-out labels.

The five archives in [data](data/) each store 13 methods. Load them with `np.load(path, allow_pickle=False)`. The [manifest](data/manifest.csv) lists the source filename, original file SHA-256 and number correct for each row. Its hashes refer to the original research files before conversion. The export discards loss histories, labels, timing data and serialized Python objects.

| Field | Dimensions | Meaning |
| --- | --- | --- |
| `methods` | 13 | Row names in Table 1 order |
| `index` | 10,000 | Zero-based position in the original CIFAR-10 training set |
| `prediction` | 13 × 10,000 | Top-1 predicted class, uint8, CIFAR order 0–9 |
| `confidence` | 13 × 10,000 | Maximum softmax probability, float32 |

The primary archive uses the first noisy training annotation (`rand1`). The `rand2` and `rand3` exports follow the other two training-label runs. The `vgg` and `inception` exports follow the corresponding first-annotation backbone runs. Variant names come from the experiment scripts and filenames. We have no independent checkpoint verification for every variant. In particular, VGG CE and F-Div have identical top-1 classes and slightly different confidence scores.

For the first annotation we used the complete three-annotation experiment directory, including `cores2_rand1.npy` (84.52%). A different early CORES file scored 73.44%. The selected set matches all 13 machine rows in Table 1 to the displayed precision and exactly reproduces the archived within-model error counts.

## Paper and archive comparison

[Table 1 and the collaboration example](https://ojs.aaai.org/index.php/AAAI/article/download/33568/35723) use several numbers that differ from the common evaluation split. These comparisons describe numerical matches. They do not establish the cause of a discrepancy.

| Quantity | Paper | Recalculation |
| --- | ---: | --- |
| Human 1 / 2 / 3 | 82.8 / 81.9 / 82.4% | 82.65 / 82.68 / 82.60% on 10k. The full 50k give 82.766 / 81.878 / 82.360%, matching the rounded table. |
| Aggregate | 90.97% | 91.35% on 10k and 90.99% on 50k using the provided aggregate |
| CE and single human, oracle | 95.82% | 95.82% with Human 1 on 10k. The quoted standalone 81.88% matches Human 2 on 50k. |
| CE and aggregate, oracle | 97.13% | 97.13% |
| CE and Co-teaching, oracle | 92.34% | 93.79%. CE and CORES give 92.34%. |

Human 1–3 refer to the three annotation columns, not three individuals who each labeled every image. We use the upstream `aggre_label` so ties follow the dataset's convention. For offline use, put the [pinned label file](https://raw.githubusercontent.com/UCSC-REAL/cifar-10-100n/49df7d8a69e355470c77c1c2f2424916325a394b/data/CIFAR-10_human.pt) at `.cache/CIFAR-10_human.pt`. The checksum in [dataset.py](dataset.py) applies to both cached and downloaded bytes.

## Two analysis modes

**Default.** For each ordered pair, retain images where both predictions are wrong. Increment the cell at their predicted classes. In the mixed matrix the model indexes the row and the human indexes the column. Sum counts over 6 human pairs, 156 model pairs and 39 mixed pairs, excluding self-pairs within each group. The agreement rate is the trace divided by the sum of raw counts. The chart normalizes each row separately. A single image can contribute multiple pair observations.

**Archive.** The original mixed-group loop skipped equal array positions even though the two groups have different members. Omitting Co-teaching × Human 1, PeerLoss × Human 2 and CORES × Human 3 reproduces all 100 archived mixed-matrix cells. This gives 4,658 / 13,287 shared mistakes (35.06%) compared with 5,020 / 14,360 (34.96%) using every pair.

The confidence curves use `floor(10 × confidence)` with a separate bin for exactly 1.0. Each model contributes bins with more than 30 images. Human curves use the same images for each model and annotation column. For agreement, the default counts correct predictions among the other 12 models for each evaluated model. The archived curve uses one fixed panel excluding BW for all evaluated models. These conventions reproduce the [saved matrix counts and trend summaries](tests/fixtures/) in archive mode. The column `n` in difficulty tables counts contributing accuracies, not images.

For each base model, the teaming table includes every distinct model partner, all three annotation columns and their aggregate. A handoff fixes an error when only the partner was correct and spoils a correct answer when only the base was correct. The gain in percentage points is `100 × (fixed − spoiled) / 10000`. Oracle gains cannot be used as deployable performance estimates.

## Reference training

Use a separate output directory for each run. Training also needs the CIFAR-10 image files. The script uses torchvision's downloader, verifies image order against CIFAR-10N, and trains a ResNet-34 with a 3×3 stride-one stem and no initial max pooling. CUDA is selected when available. Use `--device cpu` for a CPU run.

```bash
python -m pip install 'torch>=2.2' 'torchvision>=0.17'
python train.py --smoke --out runs/smoke
python train.py --annotation 1 --loss ce --out runs/ce
python train.py --annotation 1 --loss gce --init runs/ce/final.pt --out runs/gce
```

Replace `gce` with `pls` or `nls` and change the output path for the other fine-tuning losses. The smoke run uses just 16 training and 16 evaluation images for one epoch. It checks execution only. Full defaults are 100 epochs, batch size 128, seed 0, SGD with momentum 0.9 and weight decay 0.0005. CE uses the recovered two-stage learning rate and beta adjustment. Fine-tuning uses 1e-6, with GCE exponent 0.7 or smoothing coefficients 0.6 and −6.0.

This is a reference implementation. It retains optimizer state across fine-tuning epochs and saves final weights instead of selecting the best epoch on the evaluation split. It writes the configuration, final weights and per-image predictions to the specified folder. It never overwrites the study archives. New runs can differ from the saved predictions.
