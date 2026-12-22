<div align="center">
  <img src="assets/overdrive-logo-stacked.svg" alt="OverDrive" width="420" />
  <p><strong>An open source computer vision toolbox built on PyTorch.</strong></p>

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](docs/en/get_started.md#requirements) [![PyTorch](https://img.shields.io/badge/PyTorch-2.6%2B-orange)](docs/en/get_started.md#requirements) [![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

[Installation](#installation) | [Getting Started](#getting-started) | [Model Zoo](#model-zoo) | [What's New](#whats-new) | [FAQ](#faq) | [Reporting Issues](https://github.com/tkhe/OverDrive/issues)

English | [简体中文](README_zh.md)

</div>

## Introduction

OverDrive is an open source computer vision toolbox built on PyTorch. It supports object detection, instance segmentation, keypoint detection, semantic segmentation, panoptic segmentation, and image classification. All six tasks share a training and evaluation entry point and a Python inference API. Start from an experiment and use LazyConfig to swap model components, change augmentations, or combine distillation losses.

You can also use OverDrive as a library to build standalone projects. Each example in [projects/](projects) can be installed separately and includes its own models, configurations, and training scripts.

<details open>
<summary>Major features</summary>

- [Build models](docs/en/modeling.md) by choosing a backbone, prediction heads, and losses. Check feature names, channels, and strides when connecting components.
- [Prepare data](docs/en/data.md) by registering datasets, choosing a mapper, and configuring augmentations. Geometric transforms keep images and spatial annotations aligned.
- [Train and evaluate](docs/en/advanced_usage.md) by epoch or iteration. The trainer supports distributed training, FP16/BF16 mixed precision, gradient accumulation and clipping, an exponential moving average (EMA) of model weights, custom hooks, checkpoint selection and resumption, and TensorBoard logging.
- [Distill a model](docs/en/distillation.md) by matching features or predictions from a frozen teacher, combining multiple losses, and evaluating the student independently.
- [Run inference in Python](docs/en/get_started.md#python-inference-api) or use the [demo](docs/en/get_started.md#image-video-and-webcam-inference) to draw boxes, masks, and keypoints on images, videos, and webcam streams.

</details>

## What's New

- **[v1.1.0](docs/en/changelog.md#v110)** adds five standalone projects (DN-DETR, DINO, ViTDet, CenterNet, and RTMDet), the PVTv2 and MobileViT backbones, and the GhostPAN neck.

<details>
<summary>Previous releases</summary>

- **[v1.0.0](docs/en/changelog.md#v100)** introduced 21 model architectures, distributed training, and single-teacher knowledge distillation.

</details>

See the [full changelog](docs/en/changelog.md) for details.

## Installation

Use **Python 3.10+** and follow the [PyTorch installation guide](https://pytorch.org/get-started/locally/) to install **PyTorch 2.6+** and a compatible TorchVision build. Then install OverDrive from source.

```bash
git clone https://github.com/tkhe/OverDrive.git
cd OverDrive
python -m pip install -e . --no-build-isolation
```

Installation compiles a C++ extension and requires a compatible compiler toolchain. See the [installation guide](docs/en/get_started.md#installation) for virtual environment setup, CPU/CUDA requirements, optional dependencies, and installation checks.

## Getting Started

Follow the [User Guide](docs/en/get_started.md) to prepare data, train a model, evaluate a checkpoint, and run inference. The examples use Faster R-CNN with ResNet-50 FPN on COCO.

<details open>
<summary>User guides</summary>

- [Prepare datasets](docs/en/get_started.md#dataset-preparation)
- [Train on one GPU](docs/en/get_started.md#training-on-one-gpu)
- [Train on multiple GPUs or machines](docs/en/get_started.md#training-on-multiple-gpus-or-machines)
- [Resume training](docs/en/get_started.md#resuming-training)
- [Evaluate a model](docs/en/get_started.md#evaluating-a-model)
- [Run image, video, and webcam inference](docs/en/get_started.md#image-video-and-webcam-inference)
- [Use the Python inference API](docs/en/get_started.md#python-inference-api)

</details>

<details>
<summary>Advanced guides</summary>

- [Experiment configuration and training](docs/en/advanced_usage.md)
- [Custom datasets](docs/en/data.md#custom-datasets), [augmentation](docs/en/data.md#data-augmentation), [sampling](docs/en/data.md#sampling-and-batching), and [visualization tools](docs/en/data.md#visualization-tools)
- [Model construction, inputs, and outputs](docs/en/modeling.md)
- [Knowledge distillation](docs/en/distillation.md)
- [Project structure](docs/en/advanced_usage.md#project-structure)

</details>

## Model Zoo

Browse [configs/](configs) for built-in experiments and [configs/common](configs/common) for shared models, data pipelines, optimizers, and learning rate schedules. Each standalone project in [projects/](projects) has its own configurations and training entry point.

### Architectures

<table>
  <thead>
    <tr>
      <th>Object Detection</th>
      <th>Instance Segmentation</th>
      <th>Keypoint Detection</th>
      <th>Semantic Segmentation</th>
      <th>Panoptic Segmentation</th>
      <th>Image Classification</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td valign="top">
        <ul>
          <li><a href="configs/COCO-Detection/faster_rcnn">Faster R-CNN</a></li>
          <li><a href="configs/COCO-Detection/cascade_rcnn">Cascade R-CNN</a></li>
          <li><a href="configs/COCO-Detection/retinanet">RetinaNet</a></li>
          <li><a href="configs/COCO-Detection/fcos">FCOS</a></li>
          <li><a href="configs/COCO-Detection/atss">ATSS</a></li>
          <li><a href="configs/COCO-Detection/gfl">GFL</a></li>
          <li><a href="configs/COCO-Detection/autoassign">AutoAssign</a></li>
          <li><a href="configs/COCO-Detection/detr">DETR</a></li>
          <li><a href="configs/COCO-Detection/conditional_detr">Conditional DETR</a></li>
          <li><a href="configs/COCO-Detection/dab_detr">DAB-DETR</a></li>
          <li><a href="configs/COCO-Detection/deformable_detr">Deformable DETR</a></li>
          <li><a href="projects/DN-DETR">DN-DETR</a></li>
          <li><a href="projects/DINO">DINO</a></li>
          <li><a href="projects/ViTDet">ViTDet</a></li>
          <li><a href="projects/CenterNet">CenterNet</a></li>
          <li><a href="projects/RTMDet">RTMDet</a></li>
          <li><a href="projects/CenterNeXt">CenterNeXt</a></li>
        </ul>
      </td>
      <td valign="top">
        <ul>
          <li><a href="configs/COCO-InstanceSegmentation/mask_rcnn">Mask R-CNN</a></li>
          <li><a href="configs/COCO-InstanceSegmentation/cascade_mask_rcnn">Cascade Mask R-CNN</a></li>
          <li><a href="projects/ViTDet">ViTDet</a></li>
          <li><a href="projects/Mask2Former">Mask2Former</a></li>
        </ul>
      </td>
      <td valign="top">
        <ul>
          <li><a href="configs/COCO-Keypoint/keypoint_rcnn">Keypoint R-CNN</a></li>
          <li><a href="projects/CenterNet">CenterNet</a></li>
        </ul>
      </td>
      <td valign="top">
        <ul>
          <li><a href="configs/ADE20K-SemanticSegmentation/deeplabv3">DeepLab v3</a></li>
          <li><a href="configs/ADE20K-SemanticSegmentation/deeplabv3plus">DeepLab v3+</a></li>
          <li><a href="configs/ADE20K-SemanticSegmentation/upernet">UPerNet</a></li>
          <li><a href="projects/Mask2Former">Mask2Former</a></li>
        </ul>
      </td>
      <td valign="top">
        <ul>
          <li><a href="configs/COCO-PanopticSegmentation/panoptic_fpn">PanopticFPN</a></li>
          <li><a href="projects/Mask2Former">Mask2Former</a></li>
        </ul>
      </td>
      <td valign="top">
        <ul>
          <li><a href="configs/ImageNet1K-Classification/resnet">ResNet</a></li>
          <li><a href="configs/ImageNet1K-Classification/resnext">ResNeXt</a></li>
          <li><a href="configs/ImageNet1K-Classification/mobilenetv2">MobileNetV2</a></li>
        </ul>
      </td>
    </tr>
  </tbody>
</table>

### Datasets and Evaluation

Built-in datasets include COCO, LVIS, Cityscapes, ADE20K, PASCAL VOC, ImageNet-1K, and VisDrone. The trainer selects an [evaluator](overdrive/evaluation) from each test dataset's metadata.

See [dataset preparation](datasets/README.md), [registered names and sample formats](docs/en/data.md), and [validation metrics and checkpoint selection](docs/en/advanced_usage.md#output-files).

## FAQ

See the [FAQ](docs/en/faq.md) for installation, operator compatibility, dataset paths, GPU memory, checkpoint loading, and command-line overrides.

For other questions, open a [GitHub issue](https://github.com/tkhe/OverDrive/issues) with your environment information, configuration, full command, and relevant logs.

## Contributing

We welcome bug reports, fixes, new visual tasks and models, dataset integrations, and documentation improvements. Contributions for new tasks or models should include implementations, experiment configurations, and reproducible validation instructions. Standalone research extensions can be organized under [projects/](projects).

Changes to model behavior, data processing, or the training engine should include the corresponding runtime validation results.

## Acknowledgements

We thank the following open source projects for their tools and research contributions:

- [PyTorch](https://github.com/pytorch/pytorch)
- [TorchVision](https://github.com/pytorch/vision)
- [Detectron2](https://github.com/facebookresearch/detectron2)
- [detrex](https://github.com/IDEA-Research/detrex)
- [MMDetection](https://github.com/open-mmlab/mmdetection)
- [MMSegmentation](https://github.com/open-mmlab/mmsegmentation)
- [timm](https://github.com/huggingface/pytorch-image-models)

## License

OverDrive is released under the [MIT License](LICENSE). Datasets, third-party code, and pretrained weights are subject to their own licenses and release terms.
