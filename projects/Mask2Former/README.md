# Mask2Former

English | [简体中文](README_zh.md)

> [Masked-attention Mask Transformer for Universal Image Segmentation](https://arxiv.org/abs/2112.01527)

Mask2Former unifies panoptic, instance, and semantic segmentation in a single architecture that restricts cross-attention to predicted mask regions.

## What's New

### v1.0.0

Initial release of Mask2Former on OverDrive.

- Implement a multi-scale deformable transformer encoder and a masked-attention decoder shared by all three segmentation tasks.
- Provide ResNet-50 configurations for 50 epochs of COCO instance or panoptic segmentation and 160,000 iterations of ADE20K semantic segmentation.
- Use AdamW for all three tasks, with large-scale jitter for COCO and color jitter for ADE20K.
- Provide model zoo APIs, an installation script, and a distributed training and evaluation entry point.

## Installation

Follow the [OverDrive installation guide](../../docs/en/get_started.md#installation) to install OverDrive 1.0.0 or later and build its compiled extension. For COCO panoptic segmentation, install the `all` extra from the repository root to include `panopticapi`.

Install Mask2Former in editable mode in the same Python environment.

```bash
cd projects/Mask2Former
python -m pip install -e . --no-build-isolation
```

## Getting Started

Run the following commands from `projects/Mask2Former`. By default, OverDrive looks for datasets under `datasets/` in this directory. To use an external dataset root, run `export OVERDRIVE_DATASETS=/path/to/datasets` before starting Python.

- **COCO instance segmentation** uses the [COCO 2017 images and instance annotations](../../docs/en/get_started.md#coco-2017).
- **COCO panoptic segmentation** uses the same training and validation images. Place the panoptic PNG masks in `coco/panoptic_train2017/` and `coco/panoptic_val2017/` under the dataset root. Put `panoptic_train2017.json` and `panoptic_val2017.json` in `coco/annotations/`.
- **ADE20K semantic segmentation** uses the [ADE20K dataset layout](../../docs/en/get_started.md#ade20k). Run `python ../../datasets/prepare_ade20k_sem_seg.py` once to convert the labels into `ADEChallengeData2016/annotations_overdrive/`.

### Training

Each configuration uses a ResNet-50 backbone and a total batch size of 16 across eight GPUs. Replace `/path/to/resnet50.safetensors` with the path to your local ImageNet checkpoint to override the default `torchvision://ImageNet/ResNet-50`.

**COCO Instance Segmentation (50 epochs)**

```bash
python tools/train_net.py \
  --config-file configs/COCO-InstanceSegmentation/mask2former_resnet50_50e.py \
  --num-gpus 8 \
  train.init_checkpoint=/path/to/resnet50.safetensors
```

**COCO Panoptic Segmentation (50 epochs)**

```bash
python tools/train_net.py \
  --config-file configs/COCO-PanopticSegmentation/mask2former_resnet50_50e.py \
  --num-gpus 8 \
  train.init_checkpoint=/path/to/resnet50.safetensors
```

**ADE20K Semantic Segmentation (160,000 iterations)**

```bash
python tools/train_net.py \
  --config-file configs/ADE20K-SemanticSegmentation/mask2former_resnet50_160k.py \
  --num-gpus 8 \
  train.init_checkpoint=/path/to/resnet50.safetensors
```

To resume training, add `--resume` after `--num-gpus 8` and keep the same output directory.

### Evaluation

Evaluate each model's final checkpoint on its validation split using one GPU.

**COCO Instance Segmentation**

```bash
python tools/train_net.py \
  --config-file configs/COCO-InstanceSegmentation/mask2former_resnet50_50e.py \
  --num-gpus 1 --eval-only \
  train.init_checkpoint=./output/mask2former_resnet50_50e_coco_instance_segmentation/model_final.pth
```

**COCO Panoptic Segmentation**

```bash
python tools/train_net.py \
  --config-file configs/COCO-PanopticSegmentation/mask2former_resnet50_50e.py \
  --num-gpus 1 --eval-only \
  train.init_checkpoint=./output/mask2former_resnet50_50e_coco_panoptic_segmentation/model_final.pth
```

**ADE20K Semantic Segmentation**

```bash
python tools/train_net.py \
  --config-file configs/ADE20K-SemanticSegmentation/mask2former_resnet50_160k.py \
  --num-gpus 1 --eval-only \
  train.init_checkpoint=./output/mask2former_resnet50_160k_ade20k_sem_seg/model_final.pth
```

## Model Zoo

### COCO Instance Segmentation

| Backbone | Schedule | $\mathrm{AP}^{\mathrm{bbox}}$ | $\mathrm{AP}_{50}^{\mathrm{bbox}}$ | $\mathrm{AP}_{75}^{\mathrm{bbox}}$ | $\mathrm{AP}^{\mathrm{mask}}$ | $\mathrm{AP}_{50}^{\mathrm{mask}}$ | $\mathrm{AP}_{75}^{\mathrm{mask}}$ | Config | Weight |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ResNet-50 | 50e |  |  |  |  |  |  | [config](configs/COCO-InstanceSegmentation/mask2former_resnet50_50e.py) | [overdrive://COCO-InstanceSegmentation/Mask2Former/Mask2Former-ResNet-50-50e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-InstanceSegmentation/Mask2Former/Mask2Former-ResNet-50-50e.pth) |

### COCO Panoptic Segmentation

| Backbone | Schedule | PQ | PQ_th | PQ_st | SQ | RQ | Config | Weight |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ResNet-50 | 50e |  |  |  |  |  | [config](configs/COCO-PanopticSegmentation/mask2former_resnet50_50e.py) | [overdrive://COCO-PanopticSegmentation/Mask2Former/Mask2Former-ResNet-50-50e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-PanopticSegmentation/Mask2Former/Mask2Former-ResNet-50-50e.pth) |

### ADE20K Semantic Segmentation

| Backbone | Schedule | mIoU | fwIoU | mACC | pACC | mDice | Config | Weight |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ResNet-50 | 160k |  |  |  |  |  | [config](configs/ADE20K-SemanticSegmentation/mask2former_resnet50_160k.py) | [overdrive://ADE20K-SemanticSegmentation/Mask2Former/Mask2Former-ResNet-50-160k](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/ADE20K-SemanticSegmentation/Mask2Former/Mask2Former-ResNet-50-160k.pth) |
