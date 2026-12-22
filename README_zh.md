<div align="center">
  <img src="assets/overdrive-logo-stacked.svg" alt="OverDrive" width="420" />
  <p><strong>基于 PyTorch 的开源计算机视觉工具箱。</strong></p>

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](docs/zh/get_started.md#环境要求) [![PyTorch](https://img.shields.io/badge/PyTorch-2.6%2B-orange)](docs/zh/get_started.md#环境要求) [![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

[安装](#安装) | [快速开始](#快速开始) | [模型库](#模型库) | [最新动态](#最新动态) | [常见问题](#常见问题) | [问题反馈](https://github.com/tkhe/OverDrive/issues)

[English](README.md) | 简体中文

</div>

## 简介

OverDrive 是基于 PyTorch 的开源计算机视觉工具箱，支持目标检测、实例分割、关键点检测、语义分割、全景分割和图像分类。六类任务共用训练与评估入口和 Python 推理接口。你可以从现有实验出发，用 LazyConfig 替换模型组件、调整数据增强或组合蒸馏损失。

你也可以将 OverDrive 作为基础库开发独立项目。[projects/](projects) 下的示例项目可按需单独安装，各自提供模型、实验配置和训练脚本。

<details open>
<summary>主要特性</summary>

- [模型构建](docs/zh/modeling.md)支持配置骨干网络、预测头和损失函数。组合组件时，可通过特征名称、通道数和步长检查接口是否匹配。
- [数据处理](docs/zh/data.md)支持注册数据集、选择 Mapper 和配置数据增强。几何变换会同步作用于图像和对应的空间标注。
- [训练与评估](docs/zh/advanced_usage.md)支持按 epoch 或 iteration 设置训练计划。训练器支持分布式训练、FP16/BF16 混合精度、梯度累积与裁剪、模型参数指数移动平均（EMA）、自定义 Hook、最优模型保存、断点续训和 TensorBoard 日志。
- [知识蒸馏](docs/zh/distillation.md)支持从冻结的教师模型提取特征或预测，组合多项蒸馏损失，并单独评估学生模型。
- [Python 推理接口](docs/zh/get_started.md#python-推理接口)可直接获取单张图像的预测结果。[可视化 Demo](docs/zh/get_started.md#图片视频与摄像头推理) 可在图片、视频和摄像头画面上绘制框、掩码和关键点。

</details>

## 最新动态

- **[v1.1.0](docs/zh/changelog.md#v110)** 新增 DN-DETR、DINO、ViTDet、CenterNet 和 RTMDet 五个独立项目，以及 PVTv2 和 MobileViT 骨干网络、GhostPAN 特征融合网络。

<details>
<summary>历史版本</summary>

- **[v1.0.0](docs/zh/changelog.md#v100)** 首次发布，提供 21 种模型架构的实验配置，支持分布式训练和单教师知识蒸馏。

</details>

详细内容见[完整更新日志](docs/zh/changelog.md)。

## 安装

使用 **Python 3.10+**，按照 [PyTorch 官方安装向导](https://pytorch.org/get-started/locally/)安装 **PyTorch 2.6+** 和匹配的 TorchVision，再从源码安装 OverDrive。

```bash
git clone https://github.com/tkhe/OverDrive.git
cd OverDrive
python -m pip install -e . --no-build-isolation
```

安装时会编译 C++ 扩展，需要与 PyTorch 兼容的编译工具链。虚拟环境设置、CPU/CUDA 要求、可选依赖和安装检查见[安装指南](docs/zh/get_started.md#安装)。

## 快速开始

按照[使用指南](docs/zh/get_started.md)完成数据准备、模型训练、检查点评估和推理。示例使用 COCO 数据集上的 Faster R-CNN ResNet-50 FPN。

<details open>
<summary>使用指南</summary>

- [准备数据集](docs/zh/get_started.md#数据准备)
- [单卡训练](docs/zh/get_started.md#单卡训练)
- [多卡与多机训练](docs/zh/get_started.md#多卡与多机训练)
- [恢复训练](docs/zh/get_started.md#恢复训练)
- [评估模型](docs/zh/get_started.md#评估模型)
- [图片、视频与摄像头推理](docs/zh/get_started.md#图片视频与摄像头推理)
- [Python 推理接口](docs/zh/get_started.md#python-推理接口)

</details>

<details>
<summary>进阶指南</summary>

- [实验配置与训练管理](docs/zh/advanced_usage.md)
- [自定义数据集](docs/zh/data.md#自定义数据集)、[数据增强](docs/zh/data.md#数据增强)、[采样与组批](docs/zh/data.md#采样与组批)和[可视化工具](docs/zh/data.md#可视化工具)
- [模型构建与输入输出](docs/zh/modeling.md)
- [知识蒸馏](docs/zh/distillation.md)
- [项目结构](docs/zh/advanced_usage.md#项目结构)

</details>

## 模型库

[configs/](configs) 提供内置实验配置，共享的模型、数据处理流程、优化器和学习率计划位于 [configs/common](configs/common)。[projects/](projects) 下的独立项目各自提供实验配置和训练入口。

### 模型架构

<table>
  <thead>
    <tr>
      <th>目标检测</th>
      <th>实例分割</th>
      <th>关键点检测</th>
      <th>语义分割</th>
      <th>全景分割</th>
      <th>图像分类</th>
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

### 数据集与评估

内置数据集包括 COCO、LVIS、Cityscapes、ADE20K、PASCAL VOC、ImageNet-1K 和 VisDrone。训练器根据各测试数据集的元数据选择[评估器](overdrive/evaluation)。

查看[数据集目录与标注准备](datasets/README_zh.md)、[注册名称和样本格式](docs/zh/data.md)及[验证指标与检查点选择](docs/zh/advanced_usage.md#输出文件)。

## 常见问题

安装、算子兼容性、数据路径、显存、权重加载和命令行参数等问题见[常见问题文档](docs/zh/faq.md)。

其他问题可以通过 [GitHub Issues](https://github.com/tkhe/OverDrive/issues) 反馈，请附上环境信息、所用配置、完整命令和相关日志。

## 参与贡献

欢迎提交问题、修复、新视觉任务与模型、数据集接口和文档改进。新增任务或模型时，请提供实现、实验配置和可复现的验证说明。独立研究扩展可以放在 [projects/](projects) 下。

涉及模型行为、数据处理或训练引擎的改动，请给出相应的运行验证结果。

## 致谢

感谢以下开源项目提供的工具和研究成果：

- [PyTorch](https://github.com/pytorch/pytorch)
- [TorchVision](https://github.com/pytorch/vision)
- [Detectron2](https://github.com/facebookresearch/detectron2)
- [detrex](https://github.com/IDEA-Research/detrex)
- [MMDetection](https://github.com/open-mmlab/mmdetection)
- [MMSegmentation](https://github.com/open-mmlab/mmsegmentation)
- [timm](https://github.com/huggingface/pytorch-image-models)

## 许可证

OverDrive 使用 [MIT License](LICENSE)。数据集、第三方代码和预训练权重的使用条件以各自的许可证和发布说明为准。
