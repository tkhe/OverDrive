# SegFormer

English | [简体中文](README_zh.md)

> [SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers](https://arxiv.org/abs/2105.15203)

SegFormer uses a lightweight MLP decoder to fuse multi-scale features from a hierarchical Transformer encoder for semantic segmentation.

## What's New

### v1.0.0

Initial release of SegFormer on OverDrive.

- Implement the Mix Transformer (MiT) backbone and a lightweight MLP decoder that fuses features from four stages.
- Provide ADE20K semantic segmentation configurations for MiT-B0 through MiT-B5, all using 512×512 crops and a 160,000-iteration schedule.
- Use AdamW with linear warmup and polynomial learning rate decay. The segmentation head uses ten times the backbone learning rate.
- Provide model zoo APIs, an installation script, and a distributed training and evaluation entry point.

## Installation

Follow the [OverDrive installation guide](../../docs/en/get_started.md#installation) to install OverDrive 1.0.0 or later and build its compiled extension. From the repository root, install SegFormer in editable mode in the same Python environment.

```bash
cd projects/SegFormer
python -m pip install -e . --no-build-isolation
```

## Getting Started

Run the following commands from `projects/SegFormer`. Follow the [ADE20K dataset layout](../../docs/en/get_started.md#ade20k) and place the dataset in `datasets/ADEChallengeData2016`. To use an external dataset root, run `export OVERDRIVE_DATASETS=/path/to/datasets` before starting Python.

Run the following command once to convert the labels into `ADEChallengeData2016/annotations_overdrive/`.

```bash
python ../../datasets/prepare_ade20k_sem_seg.py
```

### Training

Train SegFormer with MiT-B0 on ADE20K for 160,000 iterations using eight GPUs and a total batch size of 16.

```bash
python tools/train_net.py \
  --config-file configs/ADE20K-SemanticSegmentation/segformer_mit_b0_160k.py \
  --num-gpus 8
```

To resume training, append `--resume` to the training command and keep the same output directory.

### Evaluation

Evaluate the final checkpoint on the ADE20K validation split using one GPU.

```bash
python tools/train_net.py \
  --config-file configs/ADE20K-SemanticSegmentation/segformer_mit_b0_160k.py \
  --num-gpus 1 --eval-only \
  train.init_checkpoint=./output/segformer_mit_b0_160k_ade20k_sem_seg/model_final.pth
```

By default, whole-image inference preserves the aspect ratio and resizes the short edge to 512 pixels, limiting the long edge to 2048 pixels. To round both dimensions up to multiples of 32 after resizing, add these imports at the top of the selected configuration and the final line at the end.

```python
from overdrive.config import LazyCall as L

from segformer.data.transforms import ResizeToMultiple

dataloader.test.mapper.augmentations.append(L(ResizeToMultiple)(size_divisibility=32))
```

## Model Zoo

### ADE20K Semantic Segmentation

| Backbone | Schedule | mIoU | fwIoU | mACC | pACC | mDice | Config | Weight |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| MiT-B0 | 160k |  |  |  |  |  | [config](configs/ADE20K-SemanticSegmentation/segformer_mit_b0_160k.py) |  |
| MiT-B1 | 160k |  |  |  |  |  | [config](configs/ADE20K-SemanticSegmentation/segformer_mit_b1_160k.py) |  |
| MiT-B2 | 160k |  |  |  |  |  | [config](configs/ADE20K-SemanticSegmentation/segformer_mit_b2_160k.py) |  |
| MiT-B3 | 160k |  |  |  |  |  | [config](configs/ADE20K-SemanticSegmentation/segformer_mit_b3_160k.py) |  |
| MiT-B4 | 160k |  |  |  |  |  | [config](configs/ADE20K-SemanticSegmentation/segformer_mit_b4_160k.py) |  |
| MiT-B5 | 160k |  |  |  |  |  | [config](configs/ADE20K-SemanticSegmentation/segformer_mit_b5_160k.py) |  |
