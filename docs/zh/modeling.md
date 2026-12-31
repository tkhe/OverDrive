# 模型指南

[返回 README](../../README_zh.md) | [English](../en/modeling.md) | 简体中文

## 构建模型

选择[示例配置](#输入与输出)，将相对于 [configs/](../../configs) 的配置路径传给 `get_config()`，再用 `instantiate(cfg.model)` 构建模型。以下示例使用随机初始化的 Faster R-CNN，在 CPU 上对一张合成图像进行推理。

```python
import torch

from overdrive.config import instantiate
from overdrive.model_zoo import get_config

cfg = get_config("COCO-Detection/faster_rcnn/faster_rcnn_resnet50_fpn_1x.py")
model = instantiate(cfg.model).eval()

with torch.no_grad():
    result = model([{"image": torch.zeros(3, 96, 128)}])[0]

print(result["instances"].image_size)  # (96, 128)
```

## 输入与输出

模型接收由字典组成的列表，每张图像对应一个字典。`image` 是形状为 `[C, H, W]` 的张量，通道顺序由 [Mapper](data.md#数据映射) 的配置决定。下表示例中的 Mapper 提供像素值范围为 0–255 的 RGB 图像，模型使用 `pixel_mean` 和 `pixel_std` 进行标准化。

推理时，模型按输入顺序为每张图像返回一个预测字典。[DefaultPredictor](get_started.md#python-推理接口) 接收单张形状为 `[H, W, C]` 的 BGR 数组，按配置完成预处理后返回该图像的预测字典。

| 任务 | 示例配置 | 训练标注 | 推理输出 |
| --- | --- | --- | --- |
| 目标检测 | [Faster R-CNN](../../configs/COCO-Detection/faster_rcnn/faster_rcnn_resnet50_fpn_1x.py) | `instances` 包含 `gt_boxes`、`gt_classes` | `instances` 包含 `pred_boxes`、`scores`、`pred_classes` |
| 实例分割 | [Mask R-CNN](../../configs/COCO-InstanceSegmentation/mask_rcnn/mask_rcnn_resnet50_fpn_1x.py) | 检测标注及 `instances.gt_masks` | 检测结果及 `instances.pred_masks` |
| 关键点检测 | [Keypoint R-CNN](../../configs/COCO-Keypoint/keypoint_rcnn/keypoint_rcnn_resnet50_fpn_1x.py) | 检测标注及 `instances.gt_keypoints` | 检测结果及 `instances.pred_keypoints` |
| 语义分割 | [UPerNet](../../configs/ADE20K-SemanticSegmentation/upernet/upernet_resnet50_80k.py) | 形状为 `[H, W]` 的 `sem_seg` 标签图 | 形状为 `[K, H, W]` 的 `sem_seg` logits |
| 全景分割 | [PanopticFPN](../../configs/COCO-PanopticSegmentation/panoptic_fpn/panoptic_fpn_resnet50_fpn_1x.py) | `instances`、`sem_seg` | `instances`、`sem_seg` 和 `panoptic_seg` |
| 图像分类 | [ResNet-50](../../configs/ImageNet1K-Classification/resnet/resnet50_100e.py) | 标量 `category_id` | 形状为 `[K]` 的类别概率 `scores` |

`K` 表示类别数。直接调用模型时，请保留 Mapper 提供的字段。

- 对于框、掩码、关键点和像素级预测，后处理会使用 `height`、`width` 和 `transforms` 恢复原图坐标。
- [PanopticFPN](../../overdrive/modeling/meta_arch/panoptic_fpn.py) 在训练和推理时都需要 `metadata`，用于在数据集的训练 ID 和预测头的类别索引之间转换 Thing 和 Stuff 类别。`PanopticDatasetMapper` 和 `DefaultPredictor` 会自动提供该字段。
- [ImageClassifier](../../overdrive/modeling/meta_arch/image_classifier.py) 将图像堆叠为一个张量，因此同一批次内的图像需具有相同的高度和宽度。

## 配置预测头与损失函数

更换数据集时，模型的类别数和类别顺序要与标注一致。类别数的配置位置取决于执行预测的组件。Faster R-CNN 使用 `model.roi_head.num_classes`，UPerNet 使用 `model.sem_seg_head.num_classes`，ResNet 分类模型使用 `model.backbone.num_classes`。分类模型的骨干网络运行到最后一个特征阶段，通过 `linear` 返回 logits。

训练时，模型返回标量损失或损失字典。[DefaultTrainer](../../overdrive/engine/trainer/defaults.py) 将字典中键名含有 `loss` 且不含 `[metric]` 的项求和。

UPerNet 的 `model.sem_seg_head.loss_sem_seg` 和 ImageClassifier 的 `model.loss_cls` 均可接收单个损失模块或由名称映射到模块的字典。使用字典时，各模块接收相同的预测和标注，模型按配置中的键名返回各项损失。例如，[UPerNet 配置](../../configs/common/models/upernet.py)使用 `loss_ce` 和 `loss_dice` 组合交叉熵损失与 Dice 损失。
