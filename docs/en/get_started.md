# User Guide

[Back to README](../../README.md) | English | [简体中文](../zh/get_started.md)

- [Installation](#installation)
- [Dataset Preparation](#dataset-preparation)
- [Getting Started](#getting-started)

## Installation

### Requirements

| Dependency | Requirement or notes |
| --- | --- |
| Python | **3.10 or newer** |
| PyTorch | **2.6 or newer**, checked during installation and import |
| TorchVision | Install a build compatible with PyTorch for operators such as NMS and ROIAlign |
| C++ compiler | A toolchain compatible with PyTorch is required to build the `overdrive._C` extension during installation |
| CUDA | GPU training requires an NVIDIA GPU and driver. Building the CUDA extension also requires a compatible CUDA Toolkit and `nvcc` |

The examples use Bash or Zsh from the repository root. The main GPU training environment is Linux with NVIDIA CUDA. Configurations default to `train.device=cuda`. Use `train.device=cpu` for CPU inference or debugging.

### Install from Source

```bash
git clone https://github.com/tkhe/OverDrive.git
cd OverDrive

python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install ninja
```

Install PyTorch and TorchVision first. Use the [PyTorch installation guide](https://pytorch.org/get-started/locally/) to choose a command for your platform and a package index for your CPU or CUDA build. The following example is for macOS.

```bash
python -m pip install "torch>=2.6" torchvision
```

Then install OverDrive from the repository root.

```bash
python -m pip install -e . --no-build-isolation
```

`setup.py` imports PyTorch during the build, so install it first and use `--no-build-isolation` to build with the current environment. Installation compiles the C++ extension and links or copies `configs/` to `overdrive/model_zoo/configs/` for the Model Zoo configuration API.

To install all optional dependencies, use the following command.

```bash
# Dependencies for optional features such as LVIS, Cityscapes, and panoptic segmentation
python -m pip install -e ".[all]" --no-build-isolation
```

The `all` extra installs `panopticapi` from GitHub and requires network access to GitHub. Standard COCO detection only needs the base installation.

### Verify Installation

```bash
python -c "import torch, torchvision, overdrive; print('PyTorch:', torch.__version__); print('TorchVision:', torchvision.__version__); print('OverDrive:', overdrive.__version__); print('CUDA available:', torch.cuda.is_available())"
python -c "from overdrive import _C; print('Compiler:', _C.get_compiler_version()); print('Built with CUDA:', _C.has_cuda()); print('Extension CUDA:', _C.get_cuda_version())"
python -c "from overdrive.utils.collect_env import collect_env_info; print(collect_env_info())"
```

`torch.cuda.is_available()` reports whether PyTorch can use a GPU at runtime. `_C.has_cuda()` reports whether OverDrive was built with CUDA. The C++ extension accelerates COCO evaluation. Deformable DETR uses the CUDA extension for multi-scale deformable attention on GPUs and a PyTorch implementation on CPUs.

[setup.py](../../setup.py) builds the CUDA operators when PyTorch detects a GPU and `CUDA_HOME` is available. On a build host without a visible GPU, use `FORCE_CUDA=1` and set `TORCH_CUDA_ARCH_LIST` for the target GPUs. You still need a CUDA build of PyTorch, the CUDA Toolkit, and `nvcc`. Use `NVCC_FLAGS` for extra compiler flags.

## Dataset Preparation

The default dataset root is `./datasets` relative to the working directory. To use another location, set `OVERDRIVE_DATASETS` before importing `overdrive.data`.

```bash
export OVERDRIVE_DATASETS=/path/to/datasets
```

OverDrive registers dataset paths at import time. Restart the Python process if you change the variable. Download the data separately and follow the [directory layouts and preparation steps](../../datasets/README.md). See [built-in datasets](data.md#built-in-datasets) for the registered names.

### COCO 2017

For the detection and instance segmentation examples, prepare the following images and annotations.

```text
datasets/
└── coco/
    ├── train2017/
    │   └── *.jpg
    ├── val2017/
    │   └── *.jpg
    └── annotations/
        ├── instances_train2017.json
        └── instances_val2017.json
```

The detection configurations use `coco_2017_train` and `coco_2017_val`. Keypoint detection uses `keypoints_coco_2017_train` and `keypoints_coco_2017_val` with the corresponding `person_keypoints_*.json` files.

For `coco_2017_train_panoptic` and `coco_2017_val_panoptic`, install `panopticapi` and prepare the original panoptic RGB PNGs and JSON files. The [panoptic mapper](data.md#panoptic-labels) builds the semantic labels and instance masks directly from these annotations.

### ADE20K

After extracting ADE20K under the dataset root, convert its semantic labels with the bundled script.

```bash
python datasets/prepare_ade20k_sem_seg.py
```

The script also reads `OVERDRIVE_DATASETS`. It creates `annotations_overdrive/training/` and `annotations_overdrive/validation/`, converts labels `1–150` to `0–149`, and maps label `0` to the ignore label `255`. The built-in datasets `ade20k_sem_seg_train` and `ade20k_sem_seg_val` use these converted annotations.

### ImageNet-1K

Organize images under `imagenet/train/<class>/` and `imagenet/val/<class>/` with matching class folder names, such as `n01440764`. The [loader](../../overdrive/data/datasets/imagenet.py) assigns category IDs in sorted training folder order. The registered splits are `imagenet_1k_train` and `imagenet_1k_val`.

## Getting Started

Use `tools/train_net.py` to train or evaluate any of the [example configurations](modeling.md#inputs-and-outputs). Pass the experiment path with `--config-file` and prepare the datasets it names. For single-image inference, provide an image and a full model checkpoint matching the configuration.

The commands below use [Faster R-CNN with ResNet-50 FPN](../../configs/COCO-Detection/faster_rcnn/faster_rcnn_resnet50_fpn_1x.py) on COCO 2017. When switching experiments, start with the batch size and learning rate in the new configuration.

### Training on One GPU

Check `train.init_checkpoint` before starting a run. The Faster R-CNN example uses `torchvision://ImageNet/ResNet-50` for the backbone. If this URI is missing from the [weight catalog](../../overdrive/checkpoint/catalog.py) or you are offline, append `train.init_checkpoint=/path/to/resnet50.pth` to the command to load matching local weights. To start from random weights, append `train.init_checkpoint='""'`.

```bash
python tools/train_net.py \
  --config-file configs/COCO-Detection/faster_rcnn/faster_rcnn_resnet50_fpn_1x.py \
  --num-gpus 1 \
  train.output_dir=./output/faster_rcnn_r50 \
  dataloader.train.total_batch_size=2 \
  train.gradient_accumulation_steps=8
```

The [1x schedule](../../configs/common/scheduler/coco_scheduler.py) runs for `90,000` optimizer steps. The base learning rate is `0.02` and drops by a factor of 10 at steps `60,000` and `80,000`. The trainer evaluates and saves a checkpoint every `5,000` steps.

The original global batch size is `16`. On one GPU, this example processes `2` images at a time and accumulates gradients over `8` batches, keeping `16` images per optimizer step and the same learning rate. OverDrive does not automatically scale the learning rate with GPU count.

### Training on Multiple GPUs or Machines

On a single machine with eight GPUs, the default global batch of `16` gives each GPU two images per step.

```bash
python tools/train_net.py \
  --config-file configs/COCO-Detection/faster_rcnn/faster_rcnn_resnet50_fpn_1x.py \
  --num-gpus 8 \
  --dist-url auto \
  train.output_dir=./output/faster_rcnn_r50_8gpu
```

`--num-gpus` specifies the number of GPUs per machine. The global batch size must be divisible by the total number of training processes. For two machines with four GPUs each, run the command below on both machines. Set `MACHINE_RANK=0` on the first and `MACHINE_RANK=1` on the second. Replace `192.168.1.10` with the address of the first machine as seen from both machines.

```bash
MACHINE_RANK=0
python tools/train_net.py \
  --config-file configs/COCO-Detection/faster_rcnn/faster_rcnn_resnet50_fpn_1x.py \
  --num-gpus 4 --num-machines 2 --machine-rank "$MACHINE_RANK" \
  --dist-url tcp://192.168.1.10:29500 \
  train.output_dir=./output/faster_rcnn_r50_2nodes
```

Use the same code and configuration on all nodes, with accessible dataset paths and a reachable initialization address and port. `--dist-url auto` is only supported for one machine.

### Resuming Training

```bash
python tools/train_net.py \
  --config-file configs/COCO-Detection/faster_rcnn/faster_rcnn_resnet50_fpn_1x.py \
  --num-gpus 1 \
  --resume \
  train.output_dir=./output/faster_rcnn_r50 \
  dataloader.train.total_batch_size=2 \
  train.gradient_accumulation_steps=8
```

`--resume` first loads the checkpoint referenced by `last_checkpoint` in the output directory and restores the model and training state. If no checkpoint exists there, it loads `train.init_checkpoint`. Keep the configuration and settings consistent with the original experiment when resuming. Without `--resume`, initialization only loads model weights.

### Evaluating a Model

After training, evaluate the final checkpoint using `--eval-only`.

```bash
python tools/train_net.py \
  --config-file configs/COCO-Detection/faster_rcnn/faster_rcnn_resnet50_fpn_1x.py \
  --num-gpus 1 \
  --eval-only \
  train.init_checkpoint=./output/faster_rcnn_r50/model_final.pth \
  train.output_dir=./output/faster_rcnn_r50_eval
```

`tools/train_net.py` selects the evaluator from each test dataset's `evaluator_type` and logs the [validation metrics](advanced_usage.md#output-files). Evaluators that save predictions write them under `inference/` in the output directory. To evaluate the latest saved checkpoint, use `--eval-only --resume` with the original output directory.

### Image, Video, and Webcam Inference

Save a visualization of detections with a score threshold of `0.5`.

```bash
mkdir -p output/demo
python demo/demo.py \
  --config-file configs/COCO-Detection/faster_rcnn/faster_rcnn_resnet50_fpn_1x.py \
  --input /path/to/image.jpg \
  --output output/demo \
  --opts train.init_checkpoint=./output/faster_rcnn_r50/model_final.pth \
    model.roi_head.box_head.test_score_threshold=0.5
```

Put `key=value` overrides after `--opts` at the end of the command. The score threshold depends on the model. Faster R-CNN uses `model.roi_head.box_head.test_score_threshold` and RetinaNet uses `model.box_head.test_score_threshold`. For CPU inference, append `train.device=cpu`.

Before `--opts`, use `--precision` to select `fp32` (default), `fp16` (CUDA only), or `bf16` (requires device and operator support). For multiple images, use `--input '/path/to/images/*.jpg'` and create the output directory first. For video, replace `--input` with `--video-input /path/to/video.mp4`. For a webcam, use `--webcam` and omit `--output`. Without an output path, the demo displays results in an OpenCV window. Press `Esc` to exit.

### Python Inference API

```python
import cv2

from overdrive.config import LazyConfig
from overdrive.engine import DefaultPredictor

cfg = LazyConfig.load("configs/COCO-Detection/faster_rcnn/faster_rcnn_resnet50_fpn_1x.py")
cfg.train.init_checkpoint = "./output/faster_rcnn_r50/model_final.pth"
cfg.train.device = "cuda"  # Use "cpu" for CPU inference

predictor = DefaultPredictor(cfg)
image = cv2.imread("/path/to/image.jpg")  # Input uses BGR channel order
if image is None:
    raise FileNotFoundError("/path/to/image.jpg")

predictions = predictor(image)
instances = predictions["instances"].to("cpu")
print(instances.pred_boxes.tensor)
print(instances.scores)
print(instances.pred_classes)
```

`DefaultPredictor` loads the checkpoint and applies the test mapper's preprocessing. Use the [model's output fields](modeling.md#inputs-and-outputs) to read the result for one image.

| Task | Example using `predictions` |
| --- | --- |
| Object detection | `boxes = predictions["instances"].pred_boxes.tensor` |
| Instance segmentation | `masks = predictions["instances"].pred_masks` |
| Keypoint detection | `keypoints = predictions["instances"].pred_keypoints` |
| Semantic segmentation | `labels = predictions["sem_seg"].argmax(dim=0)` |
| Panoptic segmentation | `panoptic_seg, segments_info = predictions["panoptic_seg"]` |
| Image classification | `category_id = predictions["scores"].argmax().item()` |
