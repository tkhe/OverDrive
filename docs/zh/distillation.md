# 知识蒸馏

[返回 README](../../README_zh.md) | [English](../en/distillation.md) | 简体中文

在 OverDrive 中，学生同时学习任务标注和预训练教师的特征或预测结果。`SingleTeacherDistillation` 冻结教师参数，`DistillTrainer` 负责训练。评估时只运行学生。

- [训练流程](#训练流程)
- [恢复训练与评估](#恢复训练与评估)
- [导出学生模型](#导出学生模型)
- [现有配置](#现有配置)
- [蒸馏组件](#蒸馏组件)
- [编写配置](#编写配置)
- [Recorder 与记录选择](#recorder-与记录选择)
- [Connector 与损失函数](#connector-与损失函数)
- [教师执行与 Delivery](#教师执行与-delivery)
- [常见问题](#常见问题)

## 训练流程

完成[安装](get_started.md#安装)和 [COCO 数据准备](get_started.md#数据准备)后，在仓库根目录运行以下命令。内置 ATSS 配置使用 ATSS ResNet-50 FPN 作为学生、Cascade R-CNN ResNet-101 FPN 作为教师，通过 PKD 匹配两者的 `p3` 至 `p6` 特征。

```bash
python tools/train_distill.py \
  --config-file configs/COCO-Detection/atss/distillation/atss_resnet50_fpn_1x_cascade_rcnn_resnet101_fpn_1x.py \
  --num-gpus 1 \
  train.output_dir=./output/atss_r50_distill \
  dataloader.train.total_batch_size=2 \
  train.gradient_accumulation_steps=8
```

单卡示例每批处理 2 张图片，累积 8 批梯度后更新一次参数，保持原配置的有效 batch size `16`、学习率 `0.01` 和 `12` 个 epoch 的训练计划。框架不会根据 GPU 数量自动缩放学习率。

单机 8 卡时，每张卡处理 2 张图片，可直接使用默认配置。

```bash
python tools/train_distill.py \
  --config-file configs/COCO-Detection/atss/distillation/atss_resnet50_fpn_1x_cascade_rcnn_resnet101_fpn_1x.py \
  --num-gpus 8 --dist-url auto \
  train.output_dir=./output/atss_r50_distill_8gpu
```

多机启动参数 `--num-machines`、`--machine-rank` 和 `--dist-url` 见[分布式训练指南](get_started.md#多卡与多机训练)。每个进程同时持有学生和教师，全局 batch size 必须能被总进程数整除。

`DistillTrainer` 继承通用训练器的 AMP、梯度累积、梯度裁剪、日志和 Hook 功能。可在命令末尾追加 `train.amp.enable=true train.amp.mixed_precision=fp16` 启用混合精度。

### 初始化权重

内置 ATSS 配置分别初始化学生和教师。

```python
train.init_checkpoint = dict(
    student="torchvision://ImageNet/ResNet-50",
    teacher="overdrive://COCO-Detection/Cascade-RCNN/Cascade-RCNN-ResNet-101-FPN-1x",
)
```

字典形式必须同时提供 `student`、`teacher` 两个键。学生可以使用骨干网络预训练权重。教师应使用与其架构、任务及类别定义匹配的已训练权重。教师如果仅加载 ImageNet 骨干权重，其任务头仍未训练，冻结后也不会得到更新。对应路径为空时跳过该子模型的权重加载。

使用本地教师时，在训练命令末尾追加 `train.init_checkpoint.teacher=/path/to/teacher.pth`。将 `train.init_checkpoint` 整体设为**字符串**时，加载的是包含 `student.`、`teacher.` 和 `distiller.` 键的完整蒸馏封装权重。整体设为空字符串会跳过封装权重加载，并记录教师尚未初始化的警告。

## 恢复训练与评估

恢复训练时沿用原配置、输出目录和覆盖项。

```bash
python tools/train_distill.py \
  --config-file configs/COCO-Detection/atss/distillation/atss_resnet50_fpn_1x_cascade_rcnn_resnet101_fpn_1x.py \
  --num-gpus 1 --resume \
  train.output_dir=./output/atss_r50_distill \
  dataloader.train.total_batch_size=2 \
  train.gradient_accumulation_steps=8
```

输出目录存在 `last_checkpoint` 时，`--resume` 优先于初始化配置，恢复完整封装和已登记的训练状态，包括优化器、循环及 Hook 状态。找不到检查点时加载配置中的初始化权重。仅设置检查点路径而不加 `--resume` 时，只初始化模型权重，不恢复训练状态。

可通过蒸馏封装评估学生。

```bash
python tools/train_distill.py \
  --config-file configs/COCO-Detection/atss/distillation/atss_resnet50_fpn_1x_cascade_rcnn_resnet101_fpn_1x.py \
  --num-gpus 1 --eval-only \
  train.init_checkpoint=./output/atss_r50_distill/model_final.pth \
  train.output_dir=./output/atss_r50_distill_eval
```

`--eval-only` 会构建两个模型，只加载权重并执行学生前向，跳过教师前向和蒸馏损失。预测文件保存在评估输出目录的 `inference/` 下。独立推理时可导出学生，省去教师模型的构建开销。

## 导出学生模型

默认生成的 `model_final.pth` 等蒸馏检查点包含整个封装。提取 `student.` 权重并去掉前缀，即可使用普通学生配置。

```python
import torch

checkpoint = torch.load(
    "./output/atss_r50_distill/model_final.pth",
    map_location="cpu",
    weights_only=True,
)
student_weights = {key.removeprefix("student."): value for key, value in checkpoint["model"].items() if key.startswith("student.")}
torch.save(
    {"model": student_weights, "__author__": "overdrive"},
    "./output/atss_r50_distill/student_final.pth",
)
```

将导出文件与 [ATSS 学生配置](../../configs/COCO-Detection/atss/atss_resnet50_fpn_1x.py)配合使用，即可通过 `tools/train_net.py --eval-only`、[Demo](get_started.md#图片视频与摄像头推理) 或 `DefaultPredictor` 运行学生。恢复蒸馏训练时仍需使用原始封装检查点。

## 现有配置

点击学生名称查看 COCO 目标检测或实例分割配置。所有示例均使用 FPN，教师名称中的 `1x` 和 `3x` 表示教师预训练计划。蒸馏训练、检查点和评估周期使用学生配置中的 epoch 或 iteration 设置。

| 学生与配置 | 教师 | 蒸馏方法 | 特征层 | 训练计划 |
| --- | --- | --- | --- | --- |
| [ATSS R50](../../configs/COCO-Detection/atss/distillation/atss_resnet50_fpn_1x_cascade_rcnn_resnet101_fpn_1x.py) | Cascade R-CNN R101 1x | PKD | `p3`–`p6` | 12 个 epoch |
| [AutoAssign R50](../../configs/COCO-Detection/autoassign/distillation/autoassign_resnet50_fpn_1x_autoassign_resnet50_fpn_3x.py) | AutoAssign R50 3x | CWD | `p3`–`p7` | 12 个 epoch |
| [Cascade R-CNN R18](../../configs/COCO-Detection/cascade_rcnn/distillation/cascade_rcnn_resnet18_fpn_1x_cascade_rcnn_resnet101_fpn_1x.py) | Cascade R-CNN R101 1x | PKD | `p2`–`p6` | 90,000 次迭代 |
| [FCOS MobileNetV2](../../configs/COCO-Detection/fcos/distillation/fcos_mobilenetv2_x1_0_fpn_1x_fcos_resnet50_fpn_3x.py) | FCOS R50 3x | PKD | `p3`–`p7` | 12 个 epoch |
| [GFL MobileNetV3-Large](../../configs/COCO-Detection/gfl/distillation/gfl_mobilenetv3_large_x1_0_fpn_1x_gfl_resnet50_fpn_3x.py) | GFL R50 3x | PKD + CWD + KL | `p3`–`p7` | 12 个 epoch |
| [GFL R50](../../configs/COCO-Detection/gfl/distillation/gfl_resnet50_fpn_1x_cascade_rcnn_resnet101_fpn_1x.py) | Cascade R-CNN R101 1x | PKD | `p3`–`p6` | 12 个 epoch |
| [RetinaNet R18](../../configs/COCO-Detection/retinanet/distillation/retinanet_resnet18_fpn_1x_gfl_resnet50_fpn_3x.py) | GFL R50 3x | PKD | `p3`–`p7` | 90,000 次迭代 |
| [Cascade Mask R-CNN R18](../../configs/COCO-InstanceSegmentation/cascade_mask_rcnn/distillation/cascade_mask_rcnn_resnet18_fpn_1x_cascade_mask_rcnn_resnet101_fpn_1x.py) | Cascade Mask R-CNN R101 1x | PKD | `p2`–`p6` | 90,000 次迭代 |
| [Mask R-CNN R50](../../configs/COCO-InstanceSegmentation/mask_rcnn/distillation/mask_rcnn_resnet50_fpn_1x_cascade_mask_rcnn_resnet101_fpn_1x.py) | Cascade Mask R-CNN R101 1x | PKD | `p2`–`p6` | 90,000 次迭代 |

## 蒸馏组件

| 组件 | 职责 |
| --- | --- |
| `SingleTeacherDistillation` | 以固定别名 `student`、`teacher` 管理模型，先运行教师，返回学生任务损失与蒸馏损失 |
| `Distiller` | 将具名 Recorder 绑定到模型，校验观测值并计算配置的损失边 |
| `Recorder` | 记录模块、函数、方法或参数的观测值 |
| `RecordRef` | 选择某次调用及其内部数据，并按需应用 Connector |
| `Edge` | 将教师观测值 detach 后，调用 `loss(student_value, teacher_value, **kwargs)` |
| `DistillTrainer` | 复用通用训练循环，处理学生与教师的独立初始化 |

每个训练批次按以下顺序执行。

1. 在 `torch.no_grad()` 下运行冻结教师，记录所需观测值。
2. 保留梯度运行学生，收集任务损失与观测值。
3. 解析各条边，对教师观测值执行 detach，加入蒸馏损失。
4. 前向结束后清理当前批次的记录。返回的损失张量仍保留反向传播所需的计算图。

训练目标为学生任务损失加上所有边的蒸馏损失。学生输出使用原始键名，例如任务损失 `loss_cls` 和仅用于日志的指标 `[metric]acc`。蒸馏损失的日志键名为 `distill/loss_<edge_name>`，未指定边名时使用 `edge_<index>`。同一个 Distiller 内的边名必须唯一。

## 编写配置

下面的自定义 LazyConfig 保留 ATSS 学生，将教师换成 Faster R-CNN ResNet-50 FPN，并从两者共有的 `p3` 到 `p6` 特征层计算 PKD 损失。保存为 `configs/my_distillation.py` 后，运行 `python tools/train_distill.py --config-file configs/my_distillation.py`。

```python
from overdrive.config import LazyCall as L
from overdrive.model_zoo import get_config
from overdrive.modeling.distillation import Distiller
from overdrive.modeling.distillation import Edge
from overdrive.modeling.distillation import ModuleOutputsRecorder
from overdrive.modeling.distillation import RecordRef
from overdrive.modeling.loss import PKDLoss
from overdrive.modeling.meta_arch import SingleTeacherDistillation

_base = get_config("COCO-Detection/atss/atss_resnet50_fpn_1x.py")

model = L(SingleTeacherDistillation)(
    student=_base.model,
    teacher=get_config("COCO-Detection/faster_rcnn/faster_rcnn_resnet50_fpn_3x.py").model,
    teacher_early_stop=True,
    distiller=L(Distiller)(
        recorders={name: dict(fpn=L(ModuleOutputsRecorder)(source="neck")) for name in ("student", "teacher")},
        edges=[
            L(Edge)(
                name=f"pkd_{level}",
                student=L(RecordRef)(model="student", recorder="fpn", data_idx=level),
                teacher=L(RecordRef)(model="teacher", recorder="fpn", data_idx=level),
                loss=L(PKDLoss)(loss_weight=6.0),
            )
            for level in ("p3", "p4", "p5", "p6")
        ],
    ),
)

dataloader = _base.dataloader
optimizer = _base.optimizer
lr_multiplier = _base.lr_multiplier
train = _base.train
train.init_checkpoint = dict(
    student="torchvision://ImageNet/ResNet-50",
    teacher="overdrive://COCO-Detection/Faster-RCNN/Faster-RCNN-ResNet-50-FPN-3x",
)
train.output_dir = "./output/my_distillation"
```

默认优化器参数构建器会跳过冻结的教师参数，并收集学生、Connector 与损失模块中的可训练参数。`SingleTeacherDistillation` 的每条边必须设置 `student.model="student"`。适配数据集或架构时，应同步调整两个模型的类别定义，并核对预处理、特征步长与观测值形状。

## Recorder 与记录选择

下列 Recorder 均从 `overdrive.modeling.distillation` 导出。

| Recorder | `source` 与记录内容 |
| --- | --- |
| `ModuleOutputsRecorder` | 相对于子模型的模块路径，例如 `neck`，记录每次前向输出 |
| `ModuleInputsRecorder` | 使用相对于子模型的模块路径，在前向开始前记录位置参数组成的 tuple |
| `FunctionOutputsRecorder` / `FunctionInputsRecorder` | 完整调用位置属性路径，例如 `package.module.function`，记录输出或实际传入的输入 |
| `MethodOutputsRecorder` / `MethodInputsRecorder` | 通过完整实例方法路径 `package.module.Class.method` 记录输出或输入。输入记录不包含 `self` |
| `ParameterRecorder` | 通过相对于子模型的参数路径保留实时参数引用 |

函数、方法输入 Recorder 按签名顺序记录实际传入的参数，不补入省略的默认值。函数记录会临时替换指定属性，因此应填写模型实际调用该函数的位置。张量观测值默认 clone，但不切断梯度，以免后续原地操作改变已记录值。`clone=False` 保留引用，`ParameterRecorder` 始终保留实时参数引用。

`RecordRef` 按以下顺序选择数据。

| 字段 | 含义 |
| --- | --- |
| `model` | 模型别名，单教师蒸馏中为 `student` 或 `teacher` |
| `recorder` | 该模型 Recorder 字典中的名称 |
| `record_idx` | 当前前向中从 0 开始的调用序号，默认 `0`。负数从末尾选择 |
| `data_idx` | 在选中记录内取一层 list/tuple 索引或字典键，可省略 |
| `connector` | 可选模块，list/tuple 形式会组合为 `nn.Sequential` |
| `connector_idx` | 可选字段，从 Connector 结果中再取一次索引或键 |

`record_idx` 选择某次调用，`data_idx` 选择该次调用返回的数据。例如，`neck` 一次返回多个特征层，用 `data_idx="p3"` 选择字典中的 `p3`。AutoAssign 在 `p3` 到 `p7` 上重复调用 `box_head.cls_score`，通过 `record_idx=0` 到 `4` 依次取出分类输出。直接索引张量或遍历多层嵌套结构时需要使用 Connector。

## Connector 与损失函数

在 FCOS 蒸馏配置中，MobileNetV2 学生的 FPN 输出 96 通道，ResNet-50 教师的 FPN 输出 256 通道。以下 `RecordRef` 通过 1×1 卷积和 BatchNorm 将学生的 `p3` 特征映射到 256 通道，供 `pkd_p3` 使用。

```python
from overdrive.config import LazyCall as L
from overdrive.layers import Conv2d
from overdrive.modeling.distillation import RecordRef

student_ref = L(RecordRef)(
    model="student",
    recorder="fpn",
    data_idx="p3",
    connector=L(Conv2d)(in_channels=96, out_channels=256, kernel_size=1, bias=False, norm="BN", activation=""),
)
```

将 `student_ref` 用作对应 `Edge` 的 `student`。若特征空间尺寸不同，还需显式配置缩放。教师观测值在进入 Connector **之前**执行 detach，因此教师侧的 Connector 仍可训练。

| 损失函数 | 行为与要求 |
| --- | --- |
| `PKDLoss(loss_weight=...)` | 沿 batch 与空间位置对每个通道标准化，再计算 MSE 的一半。要求 `(N, C, H, W)` 完全一致 |
| `ChannelWiseDivergence(tau=..., loss_weight=...)` | 对齐 `(N, C, H, W)` 张量后，在每个通道内匹配经温度缩放的空间分布 |
| `KLDivergence(tau=..., reduction="batchmean", loss_weight=...)` | 沿类别/通道维 `1` 匹配概率分布 |
| `MSELoss(reduction="mean", loss_weight=...)` | 对齐观测值之间的逐元素回归 |

上述损失从 `overdrive.modeling.loss` 导出。每条边应返回标量损失，并根据任务损失量级调整权重。`Edge` 会先解析额外关键字参数中嵌套的 `RecordRef`，再将参数传给损失函数的 `forward`。来自其他模型的额外观测值在进入 Connector 前 detach，来自接收端学生自身的观测值保留梯度。自定义损失可通过 `LazyCall` 传入普通 `nn.Module`。

### GFL 多损失蒸馏

GFL MobileNetV3-Large 配置在 `p3` 至 `p7` 的每层分别计算三项蒸馏损失，共 15 条边。以 `p3` 为例，三条边分别匹配特征、分类输出和边框回归分布。

| 边 | 记录与变换 | 损失与权重 |
| --- | --- | --- |
| `pkd_p3` | 从 `neck` 取出 `p3`，将学生特征从 128 通道映射到 256 通道 | `PKDLoss` × 6 |
| `cwd_p3` | 取 `box_head.cls_score` 的第 1 次输出（`record_idx=0`），匹配各类别的空间分布 | `ChannelWiseDivergence` × 1 |
| `kl_p3` | 将 `box_head.scales.0` 输出的 68 个通道按边框四条边分组，重排为 `(N × H × W × 4, 17)`，每行表示一条边的 17 个距离分箱 | `KLDivergence` × 1 |

## 教师执行与 Delivery

`teacher_early_stop=True` 为默认值。Distiller 根据**全部**边引用推导所需调用次数，包括额外关键字参数中的引用，在观测值齐备后结束教师前向，从而跳过无用的检测头计算。需要完整教师前向时，可在命令行设置 `model.teacher_early_stop=false`。

配置了 Delivery、必要引用使用负数 `record_idx`，或依赖仅包含参数/没有记录依赖时，教师执行完整前向。启用提前停止时，未被损失引用的调试 Recorder 可能记录不全。学生始终执行完整前向。

封装会冻结教师参数，并将教师的 BatchNorm 转换为 `FrozenBatchNorm2d`。其他层仍跟随封装的训练模式，包括 Dropout 和训练专用分支，选择记录位置时应考虑这一点。

可选的 `Distiller.deliveries` 用于在学生前向中重放教师的函数或方法输出。将其配置为具名字典，值为 `FunctionOutputsDelivery(func_path=..., max_keep_data=...)` 或 `MethodOutputsDelivery(method_path=..., max_keep_data=...)`。教师将输出存入先进先出队列，学生按顺序取出并跳过原调用。队列容量需容纳全部记录，双方的调用顺序、次数和数据格式要匹配。队列已满时写入或队列为空时读取都会报错。

## 常见问题

| 现象 | 排查方式 |
| --- | --- |
| 无法解析 Recorder 的 source | 在对应子模型上检查 `model.named_modules()` 或 `model.named_parameters()`，使用相对于该子模型的路径 |
| 提示必要记录缺失 | 确认所选模块/函数会在训练分支执行，并核对 `record_idx` 与调用次数 |
| `data_idx` 选择失败 | 检查记录是 tuple、list 还是字典。字典使用 `p3` 等实际键 |
| 特征形状不匹配 | 核对层级、步长、通道、batch 预处理及类别定义，显式添加 Connector |
| 教师未初始化或训练不稳定 | 加载匹配的已训练教师，检查缺失参数警告、损失权重和温度 |
| 教师提前结束不符合预期 | 需要后续副作用或调试记录时，关闭 `teacher_early_stop` |
| 显存不足 | 减小 batch size 或分辨率，启用 AMP 与梯度累积，只保留必要观测值 |
| 独立学生加载时提示封装键 | 提取 `student.` 子状态，并使用普通学生配置 |

相关实现见[算法封装](../../overdrive/modeling/meta_arch/single_teacher_distillation.py)、[Distiller 与 Edge](../../overdrive/modeling/distillation)、[训练器](../../overdrive/engine/trainer/distill_trainer.py)和[启动脚本](../../tools/train_distill.py)。
