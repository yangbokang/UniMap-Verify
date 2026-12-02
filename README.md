# UniMap-Verify: One-Class Map-Image Consistency Verification with MLLM-Guided Semantic Hard Negatives

[![IEEE TGRS](https://img.shields.io/badge/IEEE%20TGRS-10.1109%2FTGRS.2026.3758887-00629B.svg)](https://ieeexplore.ieee.org/document/11816775)
[![arXiv](https://img.shields.io/badge/arXiv-2611.37133-b31b1b.svg)](https://arxiv.org/abs/2611.37133)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

PyTorch implementation of [UniMap-Verify](https://ieeexplore.ieee.org/document/11816775) ([arXiv](https://arxiv.org/abs/2611.37133)) for one-class map–image consistency verification on MapCheck-Bench (`inria`, `whu`, and `openmapcd`).

## Installation

Requires Python 3.10+ and PyTorch 2.0+.

```bash
pip install -r requirements.txt
```

`torchvision` automatically downloads `WideResNet-50-2` ImageNet-1K weights on the first run.

## Dataset Layout

Download `MapCheck-Bench.tar.gz` from [Google Drive](https://drive.google.com/file/d/1tFYZjsWru7xA5_p7p1AZ3Sdd3h9hpATq/view?usp=sharing) and extract it into the repository root:

```bash
tar -xzf MapCheck-Bench.tar.gz
```

Expected directory layout:

```text
datasets/
├── inria/
│   ├── jsonl/Inria_qwen3-8b.jsonl
│   └── {train,val,test}/{no_change,change}/{image,osm,mask}/
├── whu/
│   ├── jsonl/WHU_qwen3-8b.jsonl
│   └── {train,val,test}/{no_change,change}/{image,osm,mask}/
└── openmapcd/
    ├── jsonl/OpenMapCD_qwen3-8b.jsonl
    └── {train,val,test}/{no_change,change}/{image,osm,mask}/
```

- Training uses **only** `train/no_change/`.
- Validation and testing use both `no_change` (`0`) and `change` (`1`).
- See [dataset/README.md](dataset/README.md) for split counts, JSONL schema, and upstream dataset licenses.

## Usage

`main.py` dispatches `--train` to `train.py` and `--val` to `evaluate.py`.

### 1. Train

Frozen backbone patch features for `train` and `val` are cached to `--feature-cache-root` on the first run.

```bash
# Inria
python main.py --train \
  --data-root datasets/inria \
  --jsonl-path datasets/inria/jsonl/Inria_qwen3-8b.jsonl \
  --save-root runs/inria \
  --feature-cache-root runs/inria/feature_cache \
  --epochs 50 \
  --batch-size 128 \
  --seed 13

# WHU
python main.py --train \
  --data-root datasets/whu \
  --jsonl-path datasets/whu/jsonl/WHU_qwen3-8b.jsonl \
  --save-root runs/whu \
  --feature-cache-root runs/whu/feature_cache

# OpenMapCD
python main.py --train \
  --data-root datasets/openmapcd \
  --jsonl-path datasets/openmapcd/jsonl/OpenMapCD_qwen3-8b.jsonl \
  --save-root runs/openmapcd \
  --feature-cache-root runs/openmapcd/feature_cache
```

Common options:
- `--no-curriculum --hard-mining-prob 0.9`: use fixed hard-negative probability instead of linear curriculum (`0.2 -> 0.9`).
- Omit `--jsonl-path`: train with uniform random negative sampling.
- `--rebuild-cache`: recompute cached features.
- `--device cpu`: run on CPU.

### 2. Cache Test Features

```bash
python cache_features.py \
  --data-root datasets/inria \
  --cache-root runs/inria/feature_cache \
  --split test \
  --batch-size 128
```

### 3. Evaluate & Visualize

Thresholds are calibrated on `val` (Youden's *J*) and applied to `--eval-split` (`val` or `test`).

```bash
python main.py --val \
  --dataset inria \
  --checkpoint runs/inria/best_model.pth \
  --cache-root runs/inria/feature_cache \
  --eval-split test \
  --output-csv runs/inria/test_metrics.csv
```

To save test heatmaps (`Aerial image | Map | GT | Result`), add `--visualize-results`:

```bash
python main.py --val \
  --dataset inria \
  --checkpoint runs/inria/best_model.pth \
  --cache-root runs/inria/feature_cache \
  --eval-split test \
  --visualize-results \
  --visual-save-dir visual_results_test \
  --visual-limit 50
```

### 4. Run Tests

```bash
python -m unittest discover -s tests -v
```

## Code Structure

```text
.
├── main.py                  # Unified CLI entry point (--train / --val)
├── train.py                 # Training script and CLI arguments
├── evaluate.py              # Validation threshold calibration, evaluation, and heatmap export
├── cache_features.py        # Offline frozen backbone feature caching for val/test
├── model.py                 # ProtoDiscNet, Projection, Discriminator, PrototypeBank, disk cache
├── data.py                  # ChangeMatchDataset and JSONL semantic descriptor loader
├── requirements.txt         # Python dependencies
├── LICENSE                  # MIT License
├── dataset/README.md        # MapCheck-Bench dataset card
└── tests/                   # Unit and end-to-end smoke tests
```

## Citation

> Bokang Yang, Lichao Mou, Yuhang Yan, Qingyu Li. UniMap-Verify: One-Class Map-Image Consistency Verification with MLLM-Guided Semantic Hard Negatives. IEEE Transactions on Geoscience and Remote Sensing, 2026. doi: [10.1109/TGRS.2026.3758887](https://ieeexplore.ieee.org/document/11816775).

```bibtex
@ARTICLE{11816775,
  author={Yang, Bokang and Mou, Lichao and Yan, Yuhang and Li, Qingyu},
  journal={IEEE Transactions on Geoscience and Remote Sensing},
  title={UniMap-Verify: One-Class Map-Image Consistency Verification with MLLM-Guided Semantic Hard Negatives},
  year={2026},
  volume={},
  number={},
  pages={1-1},
  doi={10.1109/TGRS.2026.3758887}
}
```

## License

Code is released under the [MIT License](LICENSE). See [dataset/README.md](dataset/README.md) for upstream dataset licenses.
