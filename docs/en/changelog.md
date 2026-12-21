# Changelog

[Back to README](../../README.md) | English | [简体中文](../zh/changelog.md)

**Contents**

- [v1.1.0](#v110)
- [v1.0.0](#v100)

## v1.1.0

### Standalone Projects

+ [DN-DETR](../../projects/DN-DETR)
+ [DINO](../../projects/DINO)
+ [ViTDet](../../projects/ViTDet)
+ [CenterNet](../../projects/CenterNet)
+ [RTMDet](../../projects/RTMDet)

### Model Components

- The [PVTv2](../../overdrive/modeling/backbone/pvt_v2.py) and [MobileViT](../../overdrive/modeling/backbone/mobilevit.py) backbones support feature extraction and optional classification heads.
- The [GhostPAN](../../overdrive/modeling/neck/ghost_pan.py) neck fuses features across scales using top-down and bottom-up paths.

## v1.0.0

### Tasks and Models

The first release includes [21 architectures](../../README.md#architectures) for six vision tasks.

| Task | Models |
| --- | --- |
| Object detection | Faster R-CNN, Cascade R-CNN, RetinaNet, FCOS, ATSS, GFL, AutoAssign, DETR, Conditional DETR, DAB-DETR, Deformable DETR |
| Instance segmentation | Mask R-CNN, Cascade Mask R-CNN |
| Keypoint detection | Keypoint R-CNN |
| Semantic segmentation | DeepLab v3, DeepLab v3+, UPerNet |
| Panoptic segmentation | PanopticFPN |
| Image classification | ResNet, ResNeXt, MobileNetV2 |

### Model Components

- [LazyConfig](advanced_usage.md) composes backbones, necks, prediction heads, and losses from shared Python configurations.
- [Reusable components](modeling.md) include ResNet, ConvNeXt, Swin Transformer, DINOv3, and FPN.
- The C++ extension accelerates COCO evaluation. The CUDA build also supports multi-scale deformable attention.

### Datasets and Evaluation

- [Dataset registration and mappers](data.md) cover COCO, LVIS, Cityscapes, ADE20K, PASCAL VOC, ImageNet-1K, and VisDrone.
- The [training entry point](../../tools/train_net.py) selects an evaluator for each dataset. [Validation metrics](advanced_usage.md#output-files) include AP, mIoU, PQ, SQ, RQ, and top-1 and top-5 accuracy.

### Training and Inference

- The trainer supports epoch and iteration schedules, distributed training, FP16/BF16 mixed precision, gradient accumulation and clipping, EMA, custom hooks, and TensorBoard logging.
- Training can resume from checkpoints and save the best model by a validation metric. The checkpoint loader accepts PyTorch and Safetensors weights.
- [DefaultPredictor and the demo](get_started.md#image-video-and-webcam-inference) support single-image inference and visualization on images, videos, and webcams.

### Knowledge Distillation

- [Single-teacher distillation](distillation.md) supports feature and prediction matching with PKD, channel-wise divergence, and KL divergence. The trainer freezes the teacher and evaluates the student alone.
- The detection and instance segmentation examples show how to select features, align channels, and combine losses.

### Requirements

[Source installation](get_started.md#installation) requires Python 3.10+, PyTorch 2.6+, a compatible TorchVision build, and a C++ toolchain. Building the CUDA extension also requires a compatible CUDA Toolkit with `nvcc`.
