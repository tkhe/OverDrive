# CenterNeXt

English | [简体中文](README_zh.md)

CenterNeXt extends CenterNet by predicting object centers at multiple scales and dynamically matching predictions to ground-truth objects during training.

## What's New

### v1.0.0

Initial release of the CenterNeXt object detection project built on OverDrive.

- Predict object centers, box sizes, and center offsets at multiple feature levels. Match each object to at most one center across all levels using classification and GIoU costs.
- Provide four 100-epoch COCO detection configurations for Spark, Flame, Blaze, and Inferno.
- Use Mosaic augmentation for the first 80 epochs and disable it for the final 20. All four configurations use AdamW by default, with MuSGD available as an alternative.
- Include a model zoo API, an installation script, and a distributed training and evaluation entry point.

## Installation

Follow the [OverDrive installation guide](../../docs/en/get_started.md#installation) to install OverDrive 1.1.0 or later and build its compiled extension. From the repository root, install CenterNeXt in the same Python environment.

```bash
cd projects/CenterNeXt
python -m pip install -e . --no-build-isolation
```

## Getting Started

Run the following commands from `projects/CenterNeXt`. Prepare the [COCO 2017 training and validation splits](../../docs/en/get_started.md#coco-2017) under `datasets/coco`. If the dataset is elsewhere, set `export OVERDRIVE_DATASETS=/path/to/datasets` to point to the parent directory of `coco`.

### Training

Train CenterNeXt-Spark from scratch on COCO 2017 for 100 epochs using eight GPUs.

```bash
python tools/train_net.py \
  --config-file configs/COCO-Detection/centernext_spark_100e.py \
  --num-gpus 8 \
  train.init_checkpoint='""'
```

To initialize the backbone from pretrained weights, replace the last argument with `train.init_checkpoint=/path/to/checkpoint.pth`. To resume training, add `--resume` after `--num-gpus 8` and keep the same output directory.

### Evaluation

Evaluate the final checkpoint on the COCO 2017 validation split.

```bash
python tools/train_net.py \
  --config-file configs/COCO-Detection/centernext_spark_100e.py \
  --num-gpus 8 --eval-only \
  train.init_checkpoint=./output/centernext_spark_100e_coco_detection/model_final.pth
```

## Model Zoo

### COCO Detection

| Model | Backbone | Neck | Schedule | AP | AP50 | AP75 | APs | APm | APl | Config | Weight |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Spark | MobileNetV3-Large | GhostPAN | 100e |  |  |  |  |  |  | [config](configs/COCO-Detection/centernext_spark_100e.py) | [overdrive://COCO-Detection/CenterNeXt/CenterNeXt-Spark-100e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/CenterNeXt/CenterNeXt-Spark-100e.pth) |
| Flame | ResNet-50 | FPN | 100e |  |  |  |  |  |  | [config](configs/COCO-Detection/centernext_flame_100e.py) | [overdrive://COCO-Detection/CenterNeXt/CenterNeXt-Flame-100e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/CenterNeXt/CenterNeXt-Flame-100e.pth) |
| Blaze | ConvNeXt-Base | CSPNeXtPAFPN-Large | 100e |  |  |  |  |  |  | [config](configs/COCO-Detection/centernext_blaze_100e.py) | [overdrive://COCO-Detection/CenterNeXt/CenterNeXt-Blaze-100e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/CenterNeXt/CenterNeXt-Blaze-100e.pth) |
| Inferno | DINOv3 ViT-H+/16 | SimpleFPN | 100e |  |  |  |  |  |  | [config](configs/COCO-Detection/centernext_inferno_100e.py) | [overdrive://COCO-Detection/CenterNeXt/CenterNeXt-Inferno-100e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/CenterNeXt/CenterNeXt-Inferno-100e.pth) |
