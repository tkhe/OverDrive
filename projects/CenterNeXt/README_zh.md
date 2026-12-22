# CenterNeXt

[English](README.md) | 简体中文

CenterNeXt 在 CenterNet 的基础上保留了中心点预测，引入多尺度预测，并在训练时将预测结果与真实目标动态匹配。

## 最新动态

### v1.0.0

基于 OverDrive 的 CenterNeXt 目标检测项目首次发布。

- 在多层特征图上预测目标中心点、边界框尺寸和中心点偏移量。结合分类代价和 GIoU 代价进行跨层匹配，每个真实目标最多匹配一个中心点。
- 提供 Spark、Flame、Blaze 和 Inferno 四个 COCO 目标检测配置，训练周期均为 100 个 epoch。
- 前 80 个 epoch 使用 Mosaic 数据增强，最后 20 个 epoch 关闭 Mosaic。四个配置默认使用 AdamW，也可选用 MuSGD。
- 提供模型库 API、安装脚本以及分布式训练和评估入口。

## 安装

按照 [OverDrive 安装指南](../../docs/zh/get_started.md#安装) 安装 OverDrive 1.1.0 或更新版本并编译扩展。然后在仓库根目录运行以下命令，在同一 Python 环境中安装 CenterNeXt。

```bash
cd projects/CenterNeXt
python -m pip install -e . --no-build-isolation
```

## 快速开始

以下命令均在 `projects/CenterNeXt` 目录下运行。请将 [COCO 2017 训练集和验证集](../../docs/zh/get_started.md#coco-2017) 放在 `datasets/coco` 下。如果数据存放在其他位置，请运行 `export OVERDRIVE_DATASETS=/path/to/datasets`，将环境变量指向 `coco` 的上级目录。

### 训练

使用 8 张 GPU 在 COCO 2017 上从头训练 CenterNeXt-Spark，共 100 个 epoch。

```bash
python tools/train_net.py \
  --config-file configs/COCO-Detection/centernext_spark_100e.py \
  --num-gpus 8 \
  train.init_checkpoint='""'
```

如需使用预训练权重初始化骨干网络，将最后一个参数替换为 `train.init_checkpoint=/path/to/checkpoint.pth`。如需恢复训练，在 `--num-gpus 8` 后加上 `--resume`，并使用原来的输出目录。

### 评估

在 COCO 2017 验证集上评估训练生成的最终检查点。

```bash
python tools/train_net.py \
  --config-file configs/COCO-Detection/centernext_spark_100e.py \
  --num-gpus 8 --eval-only \
  train.init_checkpoint=./output/centernext_spark_100e_coco_detection/model_final.pth
```

## 模型库

### COCO 目标检测

| 模型 | 骨干网络 | Neck | 训练周期 | AP | AP50 | AP75 | APs | APm | APl | 配置 | 权重 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Spark | MobileNetV3-Large | GhostPAN | 100e |  |  |  |  |  |  | [配置](configs/COCO-Detection/centernext_spark_100e.py) | [overdrive://COCO-Detection/CenterNeXt/CenterNeXt-Spark-100e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/CenterNeXt/CenterNeXt-Spark-100e.pth) |
| Flame | ResNet-50 | FPN | 100e |  |  |  |  |  |  | [配置](configs/COCO-Detection/centernext_flame_100e.py) | [overdrive://COCO-Detection/CenterNeXt/CenterNeXt-Flame-100e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/CenterNeXt/CenterNeXt-Flame-100e.pth) |
| Blaze | ConvNeXt-Base | CSPNeXtPAFPN-Large | 100e |  |  |  |  |  |  | [配置](configs/COCO-Detection/centernext_blaze_100e.py) | [overdrive://COCO-Detection/CenterNeXt/CenterNeXt-Blaze-100e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/CenterNeXt/CenterNeXt-Blaze-100e.pth) |
| Inferno | DINOv3 ViT-H+/16 | SimpleFPN | 100e |  |  |  |  |  |  | [配置](configs/COCO-Detection/centernext_inferno_100e.py) | [overdrive://COCO-Detection/CenterNeXt/CenterNeXt-Inferno-100e](https://huggingface.co/tkhe/OverDrive/resolve/main/overdrive/COCO-Detection/CenterNeXt/CenterNeXt-Inferno-100e.pth) |
