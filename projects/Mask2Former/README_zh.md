# Mask2Former

[English](README.md) | 简体中文

> [Masked-attention Mask Transformer for Universal Image Segmentation](https://arxiv.org/abs/2112.01527)

Mask2Former 将交叉注意力限制在预测掩码覆盖的区域内，用同一套模型架构完成全景分割、实例分割和语义分割。

## 最新动态

### v1.0.0

基于 OverDrive 的 Mask2Former 项目首次发布。

- 实现三种分割任务共用的多尺度可变形 Transformer 编码器和掩码注意力解码器。
- 提供基于 ResNet-50 的三份配置，COCO 实例分割和全景分割各训练 50 个 epoch，ADE20K 语义分割训练 160,000 次迭代。
- 三份配置均使用 AdamW 优化器。COCO 训练采用大尺度抖动增强，ADE20K 训练采用颜色抖动增强。
- 提供模型库 API、安装脚本及分布式训练和评估入口。

## 安装

按照 [OverDrive 安装指南](../../docs/zh/get_started.md#安装)安装 OverDrive 1.0.0 或更新版本并编译扩展。训练或评估 COCO 全景分割模型时，请在仓库根目录安装 OverDrive 的 `all` 可选依赖，其中包含 `panopticapi`。

在同一个 Python 环境中以可编辑模式安装 Mask2Former。

```bash
cd projects/Mask2Former
python -m pip install -e . --no-build-isolation
```

## 快速开始

以下命令均在 `projects/Mask2Former` 目录下运行。OverDrive 默认从该目录下的 `datasets/` 读取数据。如果数据存放在其他目录，请在启动 Python 前运行 `export OVERDRIVE_DATASETS=/path/to/datasets` 指定数据集根目录。

- **COCO 实例分割**使用 [COCO 2017 图像和实例标注](../../docs/zh/get_started.md#coco-2017)。
- **COCO 全景分割**使用相同的训练集和验证集图像。将全景分割的 PNG 掩码分别放在数据集根目录下的 `coco/panoptic_train2017/` 和 `coco/panoptic_val2017/`，将 `panoptic_train2017.json` 和 `panoptic_val2017.json` 放在 `coco/annotations/`。
- **ADE20K 语义分割**按照 [ADE20K 数据准备指南](../../docs/zh/get_started.md#ade20k)组织数据。首次使用前运行 `python ../../datasets/prepare_ade20k_sem_seg.py`，将标注转换到 `ADEChallengeData2016/annotations_overdrive/` 目录。

### 训练

三份配置均使用 ResNet-50 作为骨干网络，在 8 张 GPU 上训练时总批量大小为 16。将 `/path/to/resnet50.safetensors` 替换为本地 ImageNet 预训练权重路径，即可覆盖默认的 `torchvision://ImageNet/ResNet-50`。

**COCO 实例分割（50 个 epoch）**

```bash
python tools/train_net.py \
  --config-file configs/COCO-InstanceSegmentation/mask2former_resnet50_50e.py \
  --num-gpus 8 \
  train.init_checkpoint=/path/to/resnet50.safetensors
```

**COCO 全景分割（50 个 epoch）**

```bash
python tools/train_net.py \
  --config-file configs/COCO-PanopticSegmentation/mask2former_resnet50_50e.py \
  --num-gpus 8 \
  train.init_checkpoint=/path/to/resnet50.safetensors
```

**ADE20K 语义分割（160,000 次迭代）**

```bash
python tools/train_net.py \
  --config-file configs/ADE20K-SemanticSegmentation/mask2former_resnet50_160k.py \
  --num-gpus 8 \
  train.init_checkpoint=/path/to/resnet50.safetensors
```

如需恢复训练，在 `--num-gpus 8` 后加上 `--resume`，并使用原来的输出目录。

### 评估

使用单张 GPU 在对应的验证集上评估各模型训练生成的最终检查点。

**COCO 实例分割**

```bash
python tools/train_net.py \
  --config-file configs/COCO-InstanceSegmentation/mask2former_resnet50_50e.py \
  --num-gpus 1 --eval-only \
  train.init_checkpoint=./output/mask2former_resnet50_50e_coco_instance_segmentation/model_final.pth
```

**COCO 全景分割**

```bash
python tools/train_net.py \
  --config-file configs/COCO-PanopticSegmentation/mask2former_resnet50_50e.py \
  --num-gpus 1 --eval-only \
  train.init_checkpoint=./output/mask2former_resnet50_50e_coco_panoptic_segmentation/model_final.pth
```

**ADE20K 语义分割**

```bash
python tools/train_net.py \
  --config-file configs/ADE20K-SemanticSegmentation/mask2former_resnet50_160k.py \
  --num-gpus 1 --eval-only \
  train.init_checkpoint=./output/mask2former_resnet50_160k_ade20k_sem_seg/model_final.pth
```

## 模型库

### COCO 实例分割

| 骨干网络 | 训练周期 | $\mathrm{AP}^{\mathrm{bbox}}$ | $\mathrm{AP}_{50}^{\mathrm{bbox}}$ | $\mathrm{AP}_{75}^{\mathrm{bbox}}$ | $\mathrm{AP}^{\mathrm{mask}}$ | $\mathrm{AP}_{50}^{\mathrm{mask}}$ | $\mathrm{AP}_{75}^{\mathrm{mask}}$ | 配置 | 权重 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ResNet-50 | 50e |  |  |  |  |  |  | [配置](configs/COCO-InstanceSegmentation/mask2former_resnet50_50e.py) | [overdrive://COCO-InstanceSegmentation/Mask2Former/Mask2Former-ResNet-50-50e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-InstanceSegmentation/Mask2Former/Mask2Former-ResNet-50-50e.pth) |

### COCO 全景分割

| 骨干网络 | 训练周期 | PQ | PQ_th | PQ_st | SQ | RQ | 配置 | 权重 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ResNet-50 | 50e |  |  |  |  |  | [配置](configs/COCO-PanopticSegmentation/mask2former_resnet50_50e.py) | [overdrive://COCO-PanopticSegmentation/Mask2Former/Mask2Former-ResNet-50-50e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-PanopticSegmentation/Mask2Former/Mask2Former-ResNet-50-50e.pth) |

### ADE20K 语义分割

| 骨干网络 | 训练周期 | mIoU | fwIoU | mACC | pACC | mDice | 配置 | 权重 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ResNet-50 | 160k |  |  |  |  |  | [配置](configs/ADE20K-SemanticSegmentation/mask2former_resnet50_160k.py) | [overdrive://ADE20K-SemanticSegmentation/Mask2Former/Mask2Former-ResNet-50-160k](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/ADE20K-SemanticSegmentation/Mask2Former/Mask2Former-ResNet-50-160k.pth) |
