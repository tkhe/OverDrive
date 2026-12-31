# 进阶指南

[返回 README](../../README_zh.md) | [English](../en/advanced_usage.md) | 简体中文

- [配置与实验管理](#配置与实验管理)
- [训练设置](#训练设置)
- [输出文件](#输出文件)
- [项目结构](#项目结构)

## 配置与实验管理

### 配置组织

[configs/common](../../configs/common) 存放共享的模型、数据、优化器、训练设置和学习率计划。任务目录中的配置将这些组件组合成实验。通过 `LazyConfig.load()` 加载文件时，相对路径从当前工作目录算起。通过 `get_config()` 加载内置配置时，路径相对于 `configs/`。

```python
from overdrive.config import LazyConfig
from overdrive.config import instantiate
from overdrive.model_zoo import get_config

cfg = get_config("COCO-Detection/faster_rcnn/faster_rcnn_resnet50_fpn_1x.py")
cfg.model.roi_head.num_classes = 3
assert cfg.model.roi_head.box_head.num_classes == 3

print(LazyConfig.to_py(cfg.model.roi_head.box_head))
LazyConfig.save(cfg, "experiment.yaml")
model = instantiate(cfg.model)
```

[Faster R-CNN 配置](../../configs/common/models/faster_rcnn.py)中，`box_head.num_classes` 通过 `${..num_classes}` 引用上一级的 `roi_head.num_classes`。因此修改父级的类别数就能同步调整预测头。训练时要保证模型的类别数和顺序与数据集一致。其他模型的配置字段可能不同，模型组件和输入输出请参阅[模型指南](modeling.md)。

`LazyConfig.to_py()` 展开引用，便于检查最终参数。`LazyConfig.save()` 在 YAML 中保留插值表达式。若配置含有无法用 YAML 还原的对象（例如 lambda），请留意保存时的警告和额外的 `.pkl` 文件。`instantiate(cfg.model)` 递归构建模型，权重由训练器或推理接口另行加载。

### 延迟构建组件

`LazyCall` 用 `_target_` 保存待调用的类或函数，并记录关键字参数。可以在实例化前替换 `_target_`，此时要检查新组件是否接受保留的参数。下面的例子根据[全景分割配置](../../configs/common/data/coco_panoptic_segmentation.py)改写 COCO 检测的训练数据加载器。

```python
from overdrive.config import LazyCall as L
from overdrive.config import instantiate
from overdrive.data import PanopticDatasetMapper
from overdrive.data.utils import get_panoptic_metadata
from overdrive.model_zoo import get_config

dataloader = get_config("common/data/coco_detection.py").dataloader
dataloader.train.dataset.names = ["coco_2017_train_panoptic"]
dataloader.train.dataset.filter_empty = False
dataloader.train.mapper._target_ = PanopticDatasetMapper
dataloader.train.mapper.metadata = L(get_panoptic_metadata)(dataset_names="${...dataset.names}")

mapper = instantiate(dataloader.train.mapper)
```

`${...dataset.names}` 从 `metadata` 回到 `dataloader.train`，再读取 `dataset.names`。将示例写入训练配置时，最后的 `instantiate()` 调用应交给训练器执行，这样 `get_panoptic_metadata` 才能使用命令行覆盖后的数据集名称。[关键点配置](../../configs/common/data/coco_keypoint.py)用相同方式构造水平翻转索引。自定义数据集注册、增强和可视化请参阅[数据指南](data.md)。

### 常用覆盖项

训练命令的覆盖项放在末尾，Demo 的覆盖项放在末尾的 `--opts` 后，两者均使用 `path.key=value`。

| 配置项 | 用途 |
| --- | --- |
| `train.output_dir` | 日志、配置快照、检查点与 TensorBoard 输出目录 |
| `train.init_checkpoint` | 初始化权重路径或已登记的权重 URI |
| `train.device` | 模型设备，默认 `cuda` |
| `train.mode` | `epoch` 或 `iteration` |
| `train.max_epoch` / `train.max_iter` | 对应模式的训练长度 |
| `dataloader.train.total_batch_size` | 每次前向所有进程合计的样本数 |
| `dataloader.train.num_workers` | 每个进程的数据加载 worker 数量 |
| `optimizer.lr` | 优化器基础学习率 |
| `train.amp.enable` | 在训练和评估时启用 CUDA 混合精度 |
| `train.amp.mixed_precision` | `fp16` 或 `bf16`，默认 `fp16` |
| `train.gradient_accumulation_steps` | 每次参数更新累积的 batch 数量 |
| `train.checkpointer.period` / `train.eval_period` | 保存与评估周期，单位取决于训练模式 |
| `train.checkpointer.max_to_keep` | 保留的周期检查点数量，默认 `1` |
| `train.best_checkpointer.val_metric` | 选择最佳检查点的评估指标 |
| `train.log_period` | 日志与 TensorBoard 记录间隔，按训练步数计 |
| `train.seed` | 随机种子，未指定时自动生成 |

## 训练设置

### 优化器与学习率计划

[共享优化器配置](../../configs/common/optim.py)提供 SGD 和 AdamW。训练器将模型传给 `optimizer.params` 中的参数分组函数，再实例化优化器。`lr_multiplier` 控制各参数组学习率随训练进度变化的倍率。

根据训练模式和训练长度选择学习率计划。[COCO 学习率计划](../../configs/common/scheduler/coco_scheduler.py)为两种模式分别提供了 `1x`、`2x` 和 `3x` 配置。下表中的两个 COCO `1x` 实验均先用 500 步进行线性预热。

| 实验 | 训练模式 | 训练长度 | 学习率衰减 | 评估周期 |
| --- | --- | --- | --- | --- |
| COCO 上的 [Faster R-CNN R50](../../configs/COCO-Detection/faster_rcnn/faster_rcnn_resnet50_fpn_1x.py) | `iteration` | 90,000 步 | 第 60,000、80,000 步 | 5,000 步 |
| COCO 上的 [ATSS R50](../../configs/COCO-Detection/atss/atss_resnet50_fpn_1x.py) | `epoch` | 12 个 epoch | 第 8、11 个 epoch 结束后 | 1 个 epoch |
| ADE20K 上的 [UPerNet](../../configs/ADE20K-SemanticSegmentation/upernet/upernet_resnet50_80k.py) | `iteration` | 80,000 步 | 预热 500 步后按[多项式衰减](../../configs/common/scheduler/ade20k_scheduler.py) | 8,000 步 |
| ImageNet-1K 上的 [ResNet-50](../../configs/ImageNet1K-Classification/resnet/resnet50_100e.py) | `epoch` | 100 个 epoch | [第 30、60、90 个 epoch 结束后](../../configs/common/scheduler/imagenet_scheduler.py) | 1 个 epoch |

修改训练长度时，调度器的总步数必须与训练循环一致。下面将 Faster R-CNN 的训练长度和学习率计划一起切换到 `2x`。可以将示例保存为 `configs/my_faster_rcnn.py`，再通过 `--config-file configs/my_faster_rcnn.py` 加载。

```python
from overdrive.model_zoo import get_config

_base = get_config("COCO-Detection/faster_rcnn/faster_rcnn_resnet50_fpn_1x.py")
model = _base.model
dataloader = _base.dataloader
optimizer = _base.optimizer
lr_multiplier = get_config("common/scheduler/coco_scheduler.py").lr_multiplier_2x_iteration
train = _base.train
train.max_iter = 180000
train.output_dir = "./output/my_faster_rcnn"
```

`LazyConfig.load()` 默认跳过以下划线开头的配置变量，因此 `_base` 不会作为额外的顶层配置项导出。

### 混合精度与梯度累积

以下命令在单卡上启用 FP16 混合精度，每次前向处理 2 张图片，累积 8 次梯度后更新参数。

```bash
python tools/train_net.py \
  --config-file configs/COCO-Detection/faster_rcnn/faster_rcnn_resnet50_fpn_1x.py \
  --num-gpus 1 \
  train.output_dir=./output/faster_rcnn_r50_amp \
  dataloader.train.total_batch_size=2 \
  train.gradient_accumulation_steps=8 \
  train.amp.enable=true \
  train.amp.mixed_precision=fp16
```

有效 batch size 为 `total_batch_size × gradient_accumulation_steps`，本例为 `2 × 8 = 16`。一次 iteration 包含整个累积过程。按 epoch 训练时，每个 epoch 的步数为数据集样本数除以有效 batch size 后向上取整。

[原生训练后端](../../overdrive/engine/backend/native_backend.py)对 FP16 使用梯度缩放。支持 BF16 的设备可设置 `train.amp.mixed_precision=bf16`。多进程训练使用 DDP，每个累积周期只在最后一次反向传播时同步梯度。可单独设置 `train.ddp.fp16_compression=true`，以 FP16 压缩通信中的梯度。

### 梯度裁剪、EMA 与 Hook

可将以下设置追加到上面的 `2x` 配置中，启用梯度裁剪和指数移动平均（EMA），并注册一个周期性释放 CUDA 缓存的 Hook。

```python
from overdrive.config import LazyCall as L
from overdrive.engine.hook import EmptyCacheHook

train.gradient_clipping = dict(enable=True, type="norm", norm=2, value=1.0)
train.ema = dict(decay=0.9999, tau=2000.0, update_period=1)
train.custom_hooks.append(L(EmptyCacheHook)(period=1000))
```

- 梯度累积完成后，训练器在参数更新前将梯度的全局 L2 范数限制为 1.0。改用 `type="value"` 可逐元素裁剪到 `[-value, value]`。
- `train.ema` 默认为 `None`。启用后，[EMAHook](../../overdrive/engine/hook/ema_hook.py) 按 `update_period` 更新平均权重。评估及保存检查点时使用平均权重，恢复训练也从保存的平均权重开始。
- `train.custom_hooks` 追加到默认 Hook 列表中。优先级数值越小，执行越早，同一优先级按注册顺序执行。[SwitchDataloaderHook](../../overdrive/engine/hook/switch_dataloader_hook.py) 可以在指定 epoch 或 iteration 切换数据加载器，`switch_step` 从 0 开始，`dataloader_builder` 应为返回新加载器的无参函数。

## 输出文件

[快速开始](get_started.md#单卡训练)中的 Faster R-CNN `1x` 实验每 5,000 步保存一次检查点并评估一次。训练完成后，输出目录通常如下。

```text
output/faster_rcnn_r50/
├── config.yaml
├── log.txt
├── events.out.tfevents.*
├── last_checkpoint
├── model_0090000.pth
├── model_best.pth
├── model_final.pth
└── inference/
```

- `model_0090000.pth` 是第 90,000 步的周期检查点。`train.checkpointer.max_to_keep` 默认只保留最近一个周期检查点。
- `model_best.pth` 在监控指标首次有效或改善时保存。`model_final.pth` 在最后一步或最后一个 epoch 保存。两者均不计入周期检查点的保留数量。
- `last_checkpoint` 记录最近一次保存的文件名。`--resume` 优先读取该文件指向的检查点，可能包括 `model_best.pth`。

`train.best_checkpointer.val_metric` 使用评估结果展开后的键名。[默认配置](../../configs/common/train.py)中，保存周期和最佳模型检查周期均引用 `train.eval_period`。同时评估多个数据集时，指标需要带数据集前缀，例如 `coco_2017_val/bbox/AP`。

[训练入口](../../tools/train_net.py)根据各数据集的 `evaluator_type` 选择评估器。下表最后一列是各任务的[示例配置](modeling.md#输入与输出)用于选择最优检查点的指标键名。

| 任务 | 评估器 | 指标示例 | 最优检查点指标键名 |
| --- | --- | --- | --- |
| 目标检测 | [COCOEvaluator](../../overdrive/evaluation/coco_evaluation.py) | Box AP、AP50、AP75 | `bbox/AP` |
| 实例分割 | [COCOEvaluator](../../overdrive/evaluation/coco_evaluation.py) | Mask AP、AP50、AP75 | `segm/AP` |
| 关键点检测 | [COCOEvaluator](../../overdrive/evaluation/coco_evaluation.py) | Keypoint AP、AP50、AP75 | `keypoints/AP` |
| 语义分割 | [SemSegEvaluator](../../overdrive/evaluation/sem_seg_evaluation.py) | mIoU、mDice、mACC | `sem_seg/mIoU` |
| 全景分割 | [COCOPanopticEvaluator](../../overdrive/evaluation/panoptic_evaluation.py) | PQ、SQ、RQ | `panoptic_seg/PQ` |
| 图像分类 | [ClassificationEvaluator](../../overdrive/evaluation/classification_evaluation.py) | Top-1 和 Top-5 准确率 | `classification/top1` |

`inference/` 下的文件取决于评估器。例如，COCO 目标检测会生成 `coco_instances_results.json`，全景分割会生成 `predictions.json`。教师和学生模型的检查点请参阅[蒸馏指南](distillation.md)。可用以下命令查看训练曲线。

```bash
tensorboard --logdir output
```

## 项目结构

```text
OverDrive/
├── assets/                  # 项目标志与图标
├── configs/                 # 实验配置与共享配置
├── datasets/                # 数据准备指南、数据目录和转换脚本
├── demo/                    # 图片、视频、摄像头推理与可视化
├── docs/                    # 中英文指南与更新日志
├── overdrive/
│   ├── checkpoint/          # 权重加载、保存与远程权重目录
│   ├── config/              # LazyConfig、LazyCall 与实例化
│   ├── csrc/                # COCO 加速评估与多尺度可变形注意力
│   ├── data/                # 数据注册、加载、采样与增强
│   ├── engine/              # 训练器、后端、循环与 Hook
│   ├── evaluation/          # 各任务与数据集评估器
│   ├── layers/              # 通用网络层与算子封装
│   ├── model_zoo/           # 模型与配置访问接口
│   ├── modeling/            # 模型架构和可组合组件
│   │   └── distillation/    # 蒸馏组件
│   ├── ops/                 # 扩展算子的 Python 接口
│   ├── solver/              # 优化器构建与学习率计划
│   ├── structures/          # Boxes、Instances 等数据结构
│   └── utils/               # 日志、通信、文件访问与可视化
├── projects/                # 独立项目与扩展
├── tools/
│   ├── train_net.py         # 标准训练与评估
│   ├── train_distill.py     # 蒸馏训练与评估
│   ├── visualize_data.py    # 预览标注与增强结果
│   └── visualize_json_results.py  # 可视化 COCO/LVIS JSON 预测
├── setup.py                 # Python 包与扩展构建
├── README.md                # 英文项目介绍
├── README_zh.md             # 中文项目介绍
└── LICENSE
```
