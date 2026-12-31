# SegFormer

[English](README.md) | 简体中文

> [SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers](https://arxiv.org/abs/2105.15203)

SegFormer 使用轻量级 MLP 解码器融合层次化 Transformer 编码器提取的多尺度特征，完成语义分割。

## 最新动态

### v1.0.0

基于 OverDrive 的 SegFormer 项目首次发布。

- 实现 Mix Transformer（MiT）骨干网络和融合四个阶段特征的轻量级 MLP 解码器。
- 提供 MiT-B0 至 MiT-B5 共 6 份 ADE20K 语义分割配置，均采用 512×512 的裁剪尺寸，训练 160,000 次迭代。
- 使用 AdamW 优化器，学习率先线性预热，再按多项式衰减。分割头的学习率为骨干网络的 10 倍。
- 提供模型库 API、安装脚本以及分布式训练和评估入口。

## 安装

按照 [OverDrive 安装指南](../../docs/zh/get_started.md#安装)安装 OverDrive 1.0.0 或更新版本并编译扩展。在同一个 Python 环境中，从仓库根目录运行以下命令，以可编辑模式安装 SegFormer。

```bash
cd projects/SegFormer
python -m pip install -e . --no-build-isolation
```

## 快速开始

以下命令均在 `projects/SegFormer` 目录下运行。按照 [ADE20K 数据准备指南](../../docs/zh/get_started.md#ade20k)将数据集放在 `datasets/ADEChallengeData2016` 下。如果数据存放在其他目录，请在启动 Python 前运行 `export OVERDRIVE_DATASETS=/path/to/datasets` 指定数据集根目录。

首次使用前运行以下命令，将标注转换到 `ADEChallengeData2016/annotations_overdrive/` 目录。

```bash
python ../../datasets/prepare_ade20k_sem_seg.py
```

### 训练

以下示例采用 MiT-B0 作为骨干网络，使用 8 张 GPU 在 ADE20K 上训练 SegFormer，总批量大小为 16，共训练 160,000 次迭代。

```bash
python tools/train_net.py \
  --config-file configs/ADE20K-SemanticSegmentation/segformer_mit_b0_160k.py \
  --num-gpus 8
```

如需恢复训练，在训练命令末尾加上 `--resume`，并使用原来的输出目录。

### 评估

使用单张 GPU 在 ADE20K 验证集上评估训练生成的最终检查点。

```bash
python tools/train_net.py \
  --config-file configs/ADE20K-SemanticSegmentation/segformer_mit_b0_160k.py \
  --num-gpus 1 --eval-only \
  train.init_checkpoint=./output/segformer_mit_b0_160k_ade20k_sem_seg/model_final.pth
```

默认采用整图推理，将图像等比缩放至短边 512 像素，长边不超过 2048 像素。如需在等比缩放后将高和宽分别向上调整为 32 的倍数，将下面的导入语句放在所选配置文件开头，最后一行放在文件末尾。

```python
from overdrive.config import LazyCall as L

from segformer.data.transforms import ResizeToMultiple

dataloader.test.mapper.augmentations.append(L(ResizeToMultiple)(size_divisibility=32))
```

## 模型库

### ADE20K 语义分割

| 骨干网络 | 训练周期 | mIoU | fwIoU | mACC | pACC | mDice | 配置 | 权重 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| MiT-B0 | 160k |  |  |  |  |  | [配置](configs/ADE20K-SemanticSegmentation/segformer_mit_b0_160k.py) |  |
| MiT-B1 | 160k |  |  |  |  |  | [配置](configs/ADE20K-SemanticSegmentation/segformer_mit_b1_160k.py) |  |
| MiT-B2 | 160k |  |  |  |  |  | [配置](configs/ADE20K-SemanticSegmentation/segformer_mit_b2_160k.py) |  |
| MiT-B3 | 160k |  |  |  |  |  | [配置](configs/ADE20K-SemanticSegmentation/segformer_mit_b3_160k.py) |  |
| MiT-B4 | 160k |  |  |  |  |  | [配置](configs/ADE20K-SemanticSegmentation/segformer_mit_b4_160k.py) |  |
| MiT-B5 | 160k |  |  |  |  |  | [配置](configs/ADE20K-SemanticSegmentation/segformer_mit_b5_160k.py) |  |
