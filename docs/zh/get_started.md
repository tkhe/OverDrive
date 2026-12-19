# 使用指南

[返回 README](../../README_zh.md) | [English](../en/get_started.md) | 简体中文

- [安装](#安装)
- [数据准备](#数据准备)
- [快速开始](#快速开始)

## 安装

### 环境要求

| 依赖 | 要求或说明 |
| --- | --- |
| Python | **3.10 及以上** |
| PyTorch | **2.6 及以上**，安装与导入时都会检查版本 |
| TorchVision | 预先安装与 PyTorch 匹配的版本，提供 NMS、ROIAlign 等算子 |
| C++ 编译器 | 安装时编译 `overdrive._C` 扩展，需要与 PyTorch 兼容的编译工具链 |
| CUDA | GPU 训练需要可用的 NVIDIA GPU 和驱动。构建 CUDA 扩展还需要匹配的 CUDA Toolkit 与 `nvcc` |

以下命令使用 Bash 或 Zsh，在仓库根目录执行。GPU 训练主要使用 Linux 和 NVIDIA CUDA。默认配置为 `train.device=cuda`，CPU 推理或调试时请改为 `train.device=cpu`。

### 从源码安装

```bash
git clone https://github.com/tkhe/OverDrive.git
cd OverDrive

python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install ninja
```

先安装 PyTorch 和 TorchVision。请根据操作系统及 CPU 或 CUDA 版本，在 [PyTorch 官方安装向导](https://pytorch.org/get-started/locally/)中选择命令和软件源。以下命令适用于 macOS。

```bash
python -m pip install "torch>=2.6" torchvision
```

接着在仓库根目录安装 OverDrive。

```bash
python -m pip install -e . --no-build-isolation
```

`setup.py` 在构建时会导入 PyTorch，因此需要先安装它，并通过 `--no-build-isolation` 使用当前环境。安装会编译 C++ 扩展，同时将 `configs/` 链接或复制到 `overdrive/model_zoo/configs/`，供 Model Zoo 配置接口使用。

如需安装全部可选依赖，使用以下命令。

```bash
# LVIS、Cityscapes、全景分割等可选功能的依赖
python -m pip install -e ".[all]" --no-build-isolation
```

`all` 包含从 GitHub 安装的 `panopticapi`，需要能够访问 GitHub。常规 COCO 检测只需基础安装。

### 检查安装

```bash
python -c "import torch, torchvision, overdrive; print('PyTorch:', torch.__version__); print('TorchVision:', torchvision.__version__); print('OverDrive:', overdrive.__version__); print('CUDA available:', torch.cuda.is_available())"
python -c "from overdrive import _C; print('Compiler:', _C.get_compiler_version()); print('Built with CUDA:', _C.has_cuda()); print('Extension CUDA:', _C.get_cuda_version())"
python -c "from overdrive.utils.collect_env import collect_env_info; print(collect_env_info())"
```

`torch.cuda.is_available()` 检查 PyTorch 在运行时能否使用 GPU，`_C.has_cuda()` 检查 OverDrive 编译时是否启用了 CUDA。C++ 扩展可加速 COCO 评估。Deformable DETR 的多尺度可变形注意力在 GPU 上使用 CUDA 扩展，在 CPU 上使用 PyTorch 实现。

当 PyTorch 检测到 GPU 且 `CUDA_HOME` 可用时，[setup.py](../../setup.py) 会编译 CUDA 算子。若构建环境中没有可见的 GPU，可设置 `FORCE_CUDA=1` 并通过 `TORCH_CUDA_ARCH_LIST` 指定目标 GPU 架构。此时仍需安装 CUDA 版 PyTorch、CUDA Toolkit 和 `nvcc`。额外编译选项可通过 `NVCC_FLAGS` 传递。

## 数据准备

数据集根目录默认为当前工作目录下的 `./datasets`。如需使用其他路径，请在导入 `overdrive.data` 前设置 `OVERDRIVE_DATASETS`。

```bash
export OVERDRIVE_DATASETS=/path/to/datasets
```

OverDrive 在导入时注册数据集路径。修改环境变量后请重启 Python 进程。数据需自行下载，目录结构和准备步骤见[数据集说明](../../datasets/README_zh.md)，注册名称见[内置数据集](data.md#内置数据集)。

### COCO 2017

目标检测和实例分割示例需要以下图片和标注。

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

检测配置使用 `coco_2017_train` 和 `coco_2017_val`。关键点检测使用 `keypoints_coco_2017_train` 和 `keypoints_coco_2017_val`，需准备对应的 `person_keypoints_*.json` 标注。

使用 `coco_2017_train_panoptic` 和 `coco_2017_val_panoptic` 时，请安装 `panopticapi` 并准备原始全景 RGB PNG 和 JSON 标注。[全景 Mapper](data.md#全景标注) 会直接从这些标注生成语义标签和实例掩码。

### ADE20K

将 ADE20K 解压到数据集根目录后，使用仓库提供的脚本转换语义标签。

```bash
python datasets/prepare_ade20k_sem_seg.py
```

脚本同样读取 `OVERDRIVE_DATASETS`，生成 `annotations_overdrive/training/` 和 `annotations_overdrive/validation/`，将类别标签 `1–150` 转成 `0–149`，原标签 `0` 转为忽略标签 `255`。内置注册名为 `ade20k_sem_seg_train`、`ade20k_sem_seg_val`，读取的是转换后的标注。

### ImageNet-1K

将图像按类别放入 `imagenet/train/<class>/` 和 `imagenet/val/<class>/`，训练集与验证集使用相同的类别目录名，例如 `n01440764`。[加载器](../../overdrive/data/datasets/imagenet.py)按训练集类别目录名的排序分配类别 ID。训练集和验证集的注册名分别为 `imagenet_1k_train` 和 `imagenet_1k_val`。

## 快速开始

各任务均使用 `tools/train_net.py` 训练和评估。选择[示例配置](modeling.md#输入与输出)，通过 `--config-file` 指定实验路径，并准备配置中指定的数据集。单图推理需要输入图片和与配置匹配的完整模型权重。

以下命令使用 COCO 2017 上的 [Faster R-CNN ResNet-50 FPN](../../configs/COCO-Detection/faster_rcnn/faster_rcnn_resnet50_fpn_1x.py)。切换实验时，建议从新配置中的批量大小和学习率开始。

### 单卡训练

训练前先检查 `train.init_checkpoint`。Faster R-CNN 示例将骨干网络的初始权重设为 `torchvision://ImageNet/ResNet-50`。若[权重目录](../../overdrive/checkpoint/catalog.py)未注册该地址或当前环境离线，可在命令末尾追加 `train.init_checkpoint=/path/to/resnet50.pth`，加载匹配的本地权重。如需随机初始化，可追加 `train.init_checkpoint='""'`。

```bash
python tools/train_net.py \
  --config-file configs/COCO-Detection/faster_rcnn/faster_rcnn_resnet50_fpn_1x.py \
  --num-gpus 1 \
  train.output_dir=./output/faster_rcnn_r50 \
  dataloader.train.total_batch_size=2 \
  train.gradient_accumulation_steps=8
```

[1x 计划](../../configs/common/scheduler/coco_scheduler.py) 共执行 `90,000` 次优化器更新，基础学习率为 `0.02`，在第 `60,000` 和 `80,000` 步各降至原来的十分之一。训练器每 `5,000` 步评估一次并保存检查点。

原配置的全局批量大小为 `16`。单卡示例每批处理 `2` 张图片，累积 `8` 批梯度后再更新参数，每次更新仍使用 `16` 张图片，学习率保持不变。OverDrive 不会根据 GPU 数量自动缩放学习率。

### 多卡与多机训练

单机八卡训练时，沿用原配置的全局批量大小 `16`，每张 GPU 每步处理两张图片。

```bash
python tools/train_net.py \
  --config-file configs/COCO-Detection/faster_rcnn/faster_rcnn_resnet50_fpn_1x.py \
  --num-gpus 8 \
  --dist-url auto \
  train.output_dir=./output/faster_rcnn_r50_8gpu
```

`--num-gpus` 表示每台机器的 GPU 数量。全局批量大小必须能被训练进程总数整除。两台机器各用四张 GPU 时，在两台机器上分别执行以下命令。第一台设置 `MACHINE_RANK=0`，第二台设置 `MACHINE_RANK=1`。将 `192.168.1.10` 换成两台机器都能访问的第一台机器的地址。

```bash
MACHINE_RANK=0
python tools/train_net.py \
  --config-file configs/COCO-Detection/faster_rcnn/faster_rcnn_resnet50_fpn_1x.py \
  --num-gpus 4 --num-machines 2 --machine-rank "$MACHINE_RANK" \
  --dist-url tcp://192.168.1.10:29500 \
  train.output_dir=./output/faster_rcnn_r50_2nodes
```

各节点需使用相同代码、配置和可访问的数据路径，初始化地址与端口必须互通。`--dist-url auto` 仅适用于单机。

### 恢复训练

```bash
python tools/train_net.py \
  --config-file configs/COCO-Detection/faster_rcnn/faster_rcnn_resnet50_fpn_1x.py \
  --num-gpus 1 \
  --resume \
  train.output_dir=./output/faster_rcnn_r50 \
  dataloader.train.total_batch_size=2 \
  train.gradient_accumulation_steps=8
```

`--resume` 优先读取输出目录中 `last_checkpoint` 指向的检查点，恢复模型和训练状态；找不到检查点时，加载 `train.init_checkpoint`。恢复时请沿用原实验的配置与参数。未指定 `--resume` 时，初始化只加载模型权重。

### 评估模型

训练结束后，使用 `--eval-only` 评估最终检查点。

```bash
python tools/train_net.py \
  --config-file configs/COCO-Detection/faster_rcnn/faster_rcnn_resnet50_fpn_1x.py \
  --num-gpus 1 \
  --eval-only \
  train.init_checkpoint=./output/faster_rcnn_r50/model_final.pth \
  train.output_dir=./output/faster_rcnn_r50_eval
```

`tools/train_net.py` 根据各测试数据集的 `evaluator_type` 选择评估器，并将[验证指标](advanced_usage.md#输出文件)写入日志。需要保存预测结果的评估器会将文件写入输出目录下的 `inference/`。如需评估最近保存的检查点，可同时使用 `--eval-only --resume` 和原输出目录。

### 图片、视频与摄像头推理

将检测分数阈值设为 `0.5`，并保存单张图片的可视化结果。

```bash
mkdir -p output/demo
python demo/demo.py \
  --config-file configs/COCO-Detection/faster_rcnn/faster_rcnn_resnet50_fpn_1x.py \
  --input /path/to/image.jpg \
  --output output/demo \
  --opts train.init_checkpoint=./output/faster_rcnn_r50/model_final.pth \
    model.roi_head.box_head.test_score_threshold=0.5
```

配置覆盖项使用 `key=value` 格式，放在命令末尾的 `--opts` 后。分数阈值的配置路径取决于模型。Faster R-CNN 使用 `model.roi_head.box_head.test_score_threshold`，RetinaNet 使用 `model.box_head.test_score_threshold`。CPU 推理可追加 `train.device=cpu`。

在 `--opts` 前使用 `--precision` 选择推理精度，可选 `fp32`（默认）、`fp16`（仅 CUDA）和 `bf16`（需设备与算子支持）。批量处理图片可使用 `--input '/path/to/images/*.jpg'`，并提前创建输出目录。视频推理将 `--input` 换成 `--video-input /path/to/video.mp4`。摄像头推理使用 `--webcam` 并省略 `--output`。省略输出路径时，Demo 在 OpenCV 窗口中显示结果，按 `Esc` 退出。

### Python 推理接口

```python
import cv2

from overdrive.config import LazyConfig
from overdrive.engine import DefaultPredictor

cfg = LazyConfig.load("configs/COCO-Detection/faster_rcnn/faster_rcnn_resnet50_fpn_1x.py")
cfg.train.init_checkpoint = "./output/faster_rcnn_r50/model_final.pth"
cfg.train.device = "cuda"  # CPU 推理改为 "cpu"

predictor = DefaultPredictor(cfg)
image = cv2.imread("/path/to/image.jpg")  # 输入为 BGR 格式
if image is None:
    raise FileNotFoundError("/path/to/image.jpg")

predictions = predictor(image)
instances = predictions["instances"].to("cpu")
print(instances.pred_boxes.tensor)
print(instances.scores)
print(instances.pred_classes)
```

`DefaultPredictor` 加载权重并执行测试 Mapper 中配置的图像预处理。根据[模型的输出字段](modeling.md#输入与输出)读取单张图像的预测结果。

| 任务 | 从 `predictions` 读取结果的示例 |
| --- | --- |
| 目标检测 | `boxes = predictions["instances"].pred_boxes.tensor` |
| 实例分割 | `masks = predictions["instances"].pred_masks` |
| 关键点检测 | `keypoints = predictions["instances"].pred_keypoints` |
| 语义分割 | `labels = predictions["sem_seg"].argmax(dim=0)` |
| 全景分割 | `panoptic_seg, segments_info = predictions["panoptic_seg"]` |
| 图像分类 | `category_id = predictions["scores"].argmax().item()` |
