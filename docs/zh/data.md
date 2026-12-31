# 数据指南

[返回 README](../../README_zh.md) | [English](../en/data.md) | 简体中文

## 内置数据集

在导入 `overdrive.data` 前设置 `OVERDRIVE_DATASETS`。默认路径为当前工作目录下的 `./datasets`。各数据集的下载地址、目录结构、所需依赖和标注转换步骤见[数据准备说明](../../datasets/README_zh.md)。

在配置中通过 `dataloader.train.dataset.names` 和 `dataloader.test.dataset.names` 选择训练集和评估集。下表列出常用的注册名称。

| 数据集与任务 | 训练 | 评估 |
| --- | --- | --- |
| COCO 2017 检测与实例分割 | `coco_2017_train` | `coco_2017_val` |
| COCO 2017 关键点检测 | `keypoints_coco_2017_train` | `keypoints_coco_2017_val` |
| COCO 2017 全景分割 | `coco_2017_train_panoptic` | `coco_2017_val_panoptic` |
| LVIS v1 实例分割 | `lvis_v1_train` | `lvis_v1_val` |
| Cityscapes 实例分割 | `cityscapes_fine_instance_seg_train` | `cityscapes_fine_instance_seg_val` |
| Cityscapes 语义分割 | `cityscapes_fine_sem_seg_train` | `cityscapes_fine_sem_seg_val` |
| Cityscapes 全景分割 | `cityscapes_fine_panoptic_train` | `cityscapes_fine_panoptic_val` |
| ADE20K 语义分割 | `ade20k_sem_seg_train` | `ade20k_sem_seg_val` |
| PASCAL VOC 检测 | `voc_2007_trainval`、`voc_2012_trainval` | `voc_2007_test` |
| PASCAL VOC 语义分割 | `voc_2012_sem_seg_train` | `voc_2012_sem_seg_val` |
| ImageNet-1K 图像分类 | `imagenet_1k_train` | `imagenet_1k_val` |
| VisDrone 2019 检测 | `visdrone_2019_train` | `visdrone_2019_val` |

使用 `DatasetCatalog.list()` 查看所有已注册的名称。

## 自定义数据集

[DatasetCatalog](../../overdrive/data/catalog.py) 按名称保存数据加载函数。`DatasetCatalog.get(name)` 调用该函数，得到每张图像对应一条记录的列表。`MetadataCatalog.get(name)` 返回数据集级别的信息，包括类别名称、ID 映射和评估器类型。

下面的 Faster R-CNN 示例使用 COCO 格式的检测标注。假设按 JSON 中 `categories` 的 `id` 升序排列后，类别名称依次为 `cat`、`dog`、`bird`。将示例保存为 `configs/my_dataset.py`，并替换路径和类别名称。

```python
from overdrive.data.datasets import register_coco_instances
from overdrive.model_zoo import get_config

_classes = ["cat", "dog", "bird"]
register_coco_instances("my_train", {"thing_classes": _classes}, "/path/to/train.json", "/path/to/train_images")
register_coco_instances("my_val", {"thing_classes": _classes}, "/path/to/val.json", "/path/to/val_images")

_base = get_config("COCO-Detection/faster_rcnn/faster_rcnn_resnet50_fpn_1x.py")
model = _base.model
dataloader = _base.dataloader
optimizer = _base.optimizer
lr_multiplier = _base.lr_multiplier
train = _base.train

dataloader.train.dataset.names = ["my_train"]
dataloader.test.dataset.names = ["my_val"]
model.roi_head.num_classes = len(_classes)
train.output_dir = "./output/my_dataset"
```

训练、评估和 Demo 都可以使用 `--config-file configs/my_dataset.py`。每个进程加载配置时应完成注册，同一进程内每个名称只能注册一次。

训练集和验证集应使用相同的类别定义。读取 JSON 时，[COCO 加载器](../../overdrive/data/datasets/coco.py) 将原始类别 ID 按升序映射到从 0 开始的连续索引。显式提供 `thing_classes` 后，单独运行 Demo 时无需读取标注文件即可显示类别名称。

其他格式可通过 `DatasetCatalog.register(name, loader)` 注册无参数函数。每次调用 `loader()` 都应按相同顺序返回相同的记录。记录中只需保存路径和标注，由 Mapper 在取样时读取图像。通过 `MetadataCatalog.get(name).set(...)` 设置类别、`evaluator_type` 和对应[评估器](../../overdrive/evaluation)所需的其他字段。

## 数据映射

[Mapper](../../overdrive/data/dataset_mapper.py) 从 `file_name` 读取图像，保留原始 `height`、`width` 和可选的 `image_id`，输出增强后的 `image` 张量，形状为 `[C, H, W]`。下表列出各类训练标注及其对应的[模型输入](modeling.md#输入与输出)。

| Mapper | 训练标注 | 额外输出 |
| --- | --- | --- |
| `InstanceDatasetMapper` | `annotations` 列表 | `instances`，包含类别和启用的框、掩码、关键点 |
| `SemanticDatasetMapper` | `sem_seg_file_name` 指向二维类别索引图 | `sem_seg`，形状为 `[H, W]` 的 `torch.long` 张量 |
| `PanopticDatasetMapper` | `pan_seg_file_name`、`segments_info` | `instances`、`sem_seg`、`metadata` |
| `ClassificationDatasetMapper` | 图像记录顶层的 `category_id`，从 0 开始编号 | `category_id`，`torch.long` 标量 |

检测记录中每个实例应提供 `category_id`、`bbox` 和 `bbox_mode`。实例分割还需提供 `segmentation` 并设置 `use_mask=True`，RLE 掩码需使用 `mask_format="bitmask"`。关键点检测需提供 `keypoints` 并设置 `use_keypoint=True`。使用水平翻转时，按[关键点配置](../../configs/common/data/coco_keypoint.py)设置 `keypoint_hflip_indices` 以交换左右关键点。

推理时，Mapper 跳过训练标注并返回 `transforms`。`PanopticDatasetMapper` 在训练和推理时都会返回构造时传入的 `metadata`。自定义 Mapper 时，请保留评估器所需的图像标识。例如，`COCOEvaluator` 通过 `image_id` 匹配预测与标注，`SemSegEvaluator` 和 `ClassificationEvaluator` 通过 `file_name` 查询真实标签。

## 全景标注

COCO 和 Cityscapes 均使用全景 RGB PNG 和保留原始类别 ID 的 JSON 标注。按[数据准备说明](../../datasets/README_zh.md)下载 COCO 全景标注，或运行 `createPanopticImgs.py` 生成 Cityscapes 全景标注。无需额外生成语义标签图。

数据集加载器将每个区域的 `category_id` 转换为训练 ID，并补充 `isthing`。Mapper 使用 `panopticapi` 解码 PNG 中的区域 ID，再用 `segments_info` 中的 `id` 匹配各区域。

| 数据集 | Thing 训练 ID | Stuff 训练 ID | 忽略值 |
| --- | --- | --- | --- |
| COCO 2017 | 0–79 | 80–132 | 255 |
| Cityscapes | 11–18 | 0–10 | 255 |

`instances.gt_classes` 与 `sem_seg` 使用同一套训练 ID。仅非 crowd 的 Thing 生成实例，框由增强后的二值掩码重新计算。crowd 和 Stuff 仍保留语义类别。未匹配的像素填入 `metadata.ignore_label`。模型如何使用这些类别映射，见模型指南的[输入与输出](modeling.md#输入与输出)。

## 数据增强

Mapper 将 BGR 图像和标注放入 `AugInput`。`AugmentationList` 按顺序应用增强操作。每个 `Augmentation` 根据当前输入生成一个 `Transform`，由它同步变换图像、框、掩码、关键点和语义标签。整组操作返回 `TransformList`，Mapper 再按 `image_format` 将图像转换为 RGB 或 BGR。

训练和测试使用各自的增强列表。下表展示了常用数据配置中图像尺寸的处理方式。

| 数据配置 | 训练 | 评估 |
| --- | --- | --- |
| [COCO 目标检测](../../configs/common/data/coco_detection.py) | 在 640 到 800 像素之间随机选择目标短边，随机水平翻转 | 短边缩放至 800，长边不超过 1333 |
| [ADE20K 语义分割](../../configs/common/data/ade20k_semantic_segmentation.py) | 随机缩放，以 512×512 为目标尺寸裁剪，并限制单个类别的面积占比 | 短边缩放至 512，长边不超过 2048 |
| [ImageNet-1K 图像分类](../../configs/common/data/imagenet_1k_classification.py) | 使用 `RandomResizedCrop` 裁剪并缩放至 224×224，随机水平翻转 | 短边缩放至 256，再用 `CenterCrop` 居中裁剪至 224×224 |

将以下代码追加到上面的自定义配置，替换训练增强策略。图像短边的目标长度随机取 512、640 或 768 像素，长边最多为 1280 像素，然后以 50% 的概率水平翻转。测试预处理保持不变。

```python
from overdrive.config import LazyCall as L
from overdrive.data import transforms as T

dataloader.train.mapper.augmentations = [
    L(T.ResizeShortestEdge)(short_edge_length=[512, 640, 768], max_size=1280),
    L(T.RandomFlip)(prob=0.5, direction="horizontal"),
]
```

## 采样与组批

训练时，`get_detection_dataset_dicts` 可按 `dataset.names` 列表顺序合并多个数据集。确保各数据集的类别含义和索引一致。对于带有 `annotations` 的记录，默认会检查可用的 `thing_classes` 并过滤没有非 crowd 实例的图像。评估时，默认训练器依次为各数据集构建测试加载器。

[全景配置](../../configs/common/data/coco_panoptic_segmentation.py) 通过 `get_panoptic_metadata` 获取元数据。多个数据集共用 Mapper 时，Thing 和 Stuff 的类别列表、两套 ID 映射、`ignore_label` 和 `label_divisor` 必须一致。检查通过后使用第一个数据集的元数据。

[训练和测试加载器](../../overdrive/data/build.py)接收样本字典列表或实现了 `__len__` 和 `__getitem__` 的 PyTorch map-style 数据集。每个 rank 的主进程运行采样器，DataLoader 将索引分发给 worker，并默认按分发顺序返回结果（`in_order=True`）。worker 负责读取样本并执行 Mapper。`num_workers=0` 时，这些操作由主进程完成。

训练默认使用 `TrainingSampler`，在各进程间分配持续随机打乱的索引序列。测试默认使用 `InferenceSampler`，各进程合计遍历每个样本一次。[其他采样器](../../overdrive/data/samplers/distributed_sampler.py)包括用于固定随机子集的 `RandomSubsetTrainingSampler` 和用于提高稀有类别采样频率的 `RepeatFactorTrainingSampler`。

全局批量大小 `total_batch_size` 必须能被训练进程数整除。训练加载器默认返回样本字典列表 `list[dict]`，每个进程每批收到 `total_batch_size / world_size` 个样本。

- 默认开启宽高比分组。[`AspectRatioGroupedDataLoader`](../../overdrive/data/common.py) 在主进程中按 Mapper 返回的原图尺寸，将样本分为 `width > height` 和 `width <= height` 两组。每组凑满一批就立即输出。自定义 `collate_fn` 在分组后接收整批样本。
- 对于固定尺寸的裁剪，可参考 [ImageNet-1K 配置](../../configs/common/data/imagenet_1k_classification.py)，设置 `dataloader.train.aspect_ratio_grouping=False`，由 PyTorch DataLoader 按采样顺序直接组批。

按 epoch 训练时，默认训练器跨轮复用同一个数据迭代器。每轮的优化器更新次数为 `ceil(数据集长度 / (total_batch_size × gradient_accumulation_steps))`。

## 可视化工具

在仓库根目录运行以下命令，查看 COCO 训练集的原始标注。

```bash
python tools/visualize_data.py \
  --source annotation \
  --config-file configs/COCO-Detection/faster_rcnn/faster_rcnn_resnet50_fpn_1x.py \
  --output-dir output/data_vis
```

改用 `--source dataloader` 可查看训练增强后的实例标注。该模式读取 `instances`，默认训练采样器会持续产生样本，检查完毕后按 `Ctrl+C` 停止。

完成[模型评估](get_started.md#评估模型)后，使用以下命令将 COCO 预测结果和真实标注并排保存到同一张图中。

```bash
python tools/visualize_json_results.py \
  --input output/faster_rcnn_r50_eval/inference/coco_instances_results.json \
  --output output/prediction_vis \
  --dataset coco_2017_val \
  --conf-threshold 0.5
```
