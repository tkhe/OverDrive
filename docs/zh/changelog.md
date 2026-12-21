# 更新日志

[返回 README](../../README_zh.md) | [English](../en/changelog.md) | 简体中文

**目录**

- [v1.1.0](#v110)
- [v1.0.0](#v100)

## v1.1.0

### 独立项目

+ [DN-DETR](../../projects/DN-DETR/README_zh.md)
+ [DINO](../../projects/DINO/README_zh.md)
+ [ViTDet](../../projects/ViTDet/README_zh.md)
+ [CenterNet](../../projects/CenterNet/README_zh.md)
+ [RTMDet](../../projects/RTMDet/README_zh.md)

### 模型组件

- [PVTv2](../../overdrive/modeling/backbone/pvt_v2.py) 和 [MobileViT](../../overdrive/modeling/backbone/mobilevit.py) 骨干网络支持特征提取和可选的分类头。
- [GhostPAN](../../overdrive/modeling/neck/ghost_pan.py) 通过自顶向下和自底向上两条路径融合多尺度特征。

## v1.0.0

### 任务与模型

首个版本提供 [21 种模型架构](../../README_zh.md#模型架构)，覆盖六类视觉任务。

| 任务 | 模型 |
| --- | --- |
| 目标检测 | Faster R-CNN、Cascade R-CNN、RetinaNet、FCOS、ATSS、GFL、AutoAssign、DETR、Conditional DETR、DAB-DETR、Deformable DETR |
| 实例分割 | Mask R-CNN、Cascade Mask R-CNN |
| 关键点检测 | Keypoint R-CNN |
| 语义分割 | DeepLab v3、DeepLab v3+、UPerNet |
| 全景分割 | PanopticFPN |
| 图像分类 | ResNet、ResNeXt、MobileNetV2 |

### 模型组件

- [LazyConfig](advanced_usage.md) 支持通过共享 Python 配置组合骨干网络、特征融合网络、预测头和损失函数。
- [可复用组件](modeling.md)包括 ResNet、ConvNeXt、Swin Transformer、DINOv3 和 FPN。
- C++ 扩展可加速 COCO 评估。启用 CUDA 构建后，还支持多尺度可变形注意力算子。

### 数据集与评估

- [数据集注册与 Mapper](data.md) 覆盖 COCO、LVIS、Cityscapes、ADE20K、PASCAL VOC、ImageNet-1K 和 VisDrone。
- [训练入口](../../tools/train_net.py)根据各数据集选择评估器。[验证指标](advanced_usage.md#输出文件)包括 AP、mIoU、PQ、SQ、RQ 以及 Top-1 和 Top-5 准确率。

### 训练与推理

- 训练器支持按 epoch 或 iteration 训练、分布式训练、FP16/BF16 混合精度、梯度累积与裁剪、EMA、自定义 Hook 和 TensorBoard 日志。
- 支持断点续训和按验证指标保存最优模型。检查点加载器支持 PyTorch 和 Safetensors 权重。
- [DefaultPredictor 和 Demo](get_started.md#图片视频与摄像头推理)提供单图推理及图片、视频与摄像头的结果可视化。

### 知识蒸馏

- [单教师蒸馏](distillation.md)支持通过 PKD、通道级散度（CWD）和 KL 散度匹配特征或预测结果。训练时冻结教师，评估时仅运行学生。
- 目标检测和实例分割示例展示了如何选择特征、对齐通道和组合多项损失。

### 环境要求

[从源码安装](get_started.md#安装)需要 Python 3.10+、PyTorch 2.6+、匹配的 TorchVision 和 C++ 编译工具链。构建 CUDA 扩展还需要包含 `nvcc` 的兼容 CUDA Toolkit。
