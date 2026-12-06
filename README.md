# MSMT-BHNet

PyTorch implementation of MSMT-BHNet for bullet-hole detection, instance masks,
and an auxiliary target-paper mask, using Ultralytics **8.3.253**. The source is
published directly in this repository; the ZIP contains the same source files.

The implemented comparison model is **YOLO11-Seg with an auxiliary Target head**.
It shares features with the hole detector but does not use the Target map to gate
hole features. MSMT-BHNet additionally uses a P2 neck, coordinate attention, Target
conditioning, and the mixed-supervision losses in `msmt/loss.py`.

## Installation

Use Python 3.10–3.12 in a separate environment. Install a PyTorch 2.6.0 /
torchvision 0.21.0 build appropriate for your device, then install the pinned
requirements:

```sh
python -m venv .venv
# Activate .venv using your shell, then:
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m tests.smoke_cli --output /path/to/new/synthetic_smoke_output
```

The tests use small, artificial images. Their outputs are software checks and
are not experimental measurements. CUDA is needed for GPU training and GPU
throughput measurements; `--device cpu --scale n` can be used for smoke checks.
Only load `.pt` checkpoints from a trusted source.

## Training configuration

`configs/training.json` defines five seeds: **38, 238, 987, 761, 561**. Both model
kinds use the same default schedule, AdamW, batch size 16 and 640 × 640 input.

| Setting | Base stage | Convergence stage |
|---|---:|---:|
| Epochs | 300 | 50 |
| Initial learning rate | 0.001 | 0.0001 |
| Horizontal flip probability | 0.5 | 0.5 |
| Rotation | ±5° | ±3° |
| Translation, each axis | ±5% | ±2% |
| Scale | 0.90–1.10 | 0.95–1.05 |
| HSV h / s / v | 0.01 / 0.30 / 0.20 | 0.005 / 0.15 / 0.10 |

Each stage has its own cosine schedule (`lrf=0.1`). Convergence starts from the
base stage's best validation checkpoint and uses a new optimizer. `--resume`
instead continues an interrupted stage with its saved optimizer and schedule.
`--stage base` is a **300-epoch** run; `--stage both` is a **350-epoch** run. Keep
these outputs distinct when comparing results. Validation and test transforms
are deterministic, and training applies geometry jointly to images and labels.

The released configuration uses NMS IoU **0.60**, an AP confidence floor of
**0.001**, and an operating confidence of **0.25**. Evaluation reads these values
from the same configuration. The prediction CLI defaults match them and permits
explicit overrides.

## Data and fixed partitions

Data are supplied as images plus JSONL manifests. Each image record contains
`image`, `width`, `height`, `source_key`, and `objects`. Each object records
`semantic_class`, normalized `bbox_xyxy_norm`, `polygon_xy_norm` (or `null`),
`detection_valid` and `mask_valid`. The reader applies these rules:

- Box-only holes contribute to detection, not to mask supervision.
- Mask supervision and mask AP use eligible hole polygons.
- Missing Target annotations do not become all-background Target labels.
- Train/validation/test source groups and image paths must be disjoint.
- The test partition is never substituted for validation.

Prepare the two original export archives with:

```sh
python prepare_data.py --archives /path/to/archives --output data
```

The expected archive names are `ProjectileImpactEvaluationSegm.v2i.yolov7pytorch.zip`
and `Bullet holes external.v3i.yolov7pytorch.zip`. This command preserves their
exported partitions. It writes `data/projectile.json`, `data/external.json` and
the JSONL manifests. Existing manifests may be used directly by supplying a
dataset JSON with paths relative to its `path` root.

For external fitting, use the **actual experiment's source-group assignments**:

```sh
python prepare_data.py --archives /path/to/archives --output data_fitted --external-partition-map /path/to/actual_external_partition_map.json --require-paper-external-counts
```

The map is a JSON object with exactly three keys, `train`, `val` and `test`, each
holding its list of `source_key` strings. Every available group must appear
exactly once. The count check requires **464/74/143 images** and **187/28/54 source
groups**. Matching counts alone do not establish identical membership; use the
original map. Its SHA-256 is saved in `preparation_summary.json`.

`--external-fit` remains available to create a **new** random 70/10/20 group split.
It must not be used as a substitute for the original external experiment's
partition. The original partition map is not bundled with this release.
The manifest checks establish group/path separation, not zero near-duplicate
images under an image-similarity algorithm.

## Training and evaluation

Run both stages independently for each of the five configured seeds:

```sh
python train.py --data data/projectile.json --kind msmt --stage both --device 0 --output runs_msmt
python train.py --data data/projectile.json --kind baseline --stage both --device 0 --output runs_baseline
```

Native YOLO11 weights initialize the shared backbone (and compatible baseline
layers); additional modules are initialized for training. Use `--from-scratch`
to disable pretrained initialization. `--dry-run` prints the resolved plans
without training. Run directories are not overwritten.

For external fitting without Target annotations, initialize each run from its
corresponding internal checkpoint and freeze the Target branch, including its
batch-normalization statistics. For example, for seed 38:

```sh
python train.py --data configs/external_fitted.json --kind msmt --seeds 38 --init runs_msmt/msmt_seed_38/converge/weights/best.pt --freeze-target --stage both --device 0 --output runs_external
```

Repeat with the matching seed and checkpoint for the other four seeds. The
baseline accepts the same workflow using its own auxiliary-Target checkpoint.
MSMT also detaches the frozen Target map from hole-task gradients. No Target IoU
is reported for a partition without Target annotations.

Evaluate the held-out partition explicitly after model selection:

```sh
python evaluate.py --weights runs_msmt/msmt_seed_38/converge/weights/best.pt --data data/projectile.json --split test --device 0 --output evaluations/msmt_38.json
```

Repeat for all five checkpoints, then aggregate their actual evaluation files:

```sh
python summarize_runs.py evaluations/msmt_38.json evaluations/msmt_238.json evaluations/msmt_987.json evaluations/msmt_761.json evaluations/msmt_561.json --output evaluations/msmt_summary.json
```

The summary reports the mean, sample standard deviation and 95% Student t
interval for the mean (`n=5`, `df=4`). It rejects repeated seeds/checkpoints,
different manifests, model kinds or evaluation protocols, and partially missing
metrics. AP, recall and IoU retain the input units (fractions, not percentages).
Evaluation files include seed, checkpoint and manifest hashes and support counts.
No run-level experimental measurements are generated or filled in by the summary
script.

## Prediction

```sh
python predict.py --weights /path/to/best.pt --source /path/to/images --device 0 --save-masks --save-target --output predictions
```

Outputs include boxes, instance masks, counts, centroids, Target probability maps
when available, and per-image timings from the predictor. The auxiliary Target
head executes as part of both model forward passes, so its computation is
included in inference timing. These timings must be measured on the stated
hardware; CPU smoke-test timings are not RTX 3060 experimental FPS.

## Release coverage

This release contains the full MSMT model and the YOLO11 auxiliary-Target
comparison, data preparation, training, basic evaluation, prediction and
five-run aggregation. It does not contain the separate Mask R-CNN, YOLOv8 or
RTMDet experiment implementations, all architectural/loss ablation variants,
or the specialized Boundary IoU, merge-rate and illumination-group evaluation
scripts. Original datasets, fixed partition assignments, fitted checkpoints and
per-seed experimental result files are not bundled. Those artifacts are needed
to reproduce the full set of article tables.

The auxiliary baseline is a corrected public implementation. Historical
single-head `BaselineModel` checkpoints cannot supply a Target IoU or initialize
frozen-Target fitting. Train the auxiliary model or supply a matching original
experiment checkpoint; a source-code correction does not recreate past results.

See `LICENSE` for the AGPL-3.0 terms.
