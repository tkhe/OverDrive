# Advanced Guide

[Back to README](../../README.md) | English | [简体中文](../zh/advanced_usage.md)

- [Configuration and Experiment Management](#configuration-and-experiment-management)
- [Training Settings](#training-settings)
- [Output Files](#output-files)
- [Project Structure](#project-structure)

## Configuration and Experiment Management

### Configuration Layout

[configs/common](../../configs/common) holds shared model, data, optimizer, training, and learning rate configurations. Task configurations combine these components into experiments. `LazyConfig.load()` resolves relative paths from the working directory. `get_config()` looks up built-in configurations relative to `configs/`.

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

In the [Faster R-CNN configuration](../../configs/common/models/faster_rcnn.py), `box_head.num_classes` references `roi_head.num_classes` through `${..num_classes}`. Changing the parent field also updates the prediction head. For training, match the model’s class count and ordering to the dataset. Other architectures may use different fields. See the [modeling guide](modeling.md) for model components, inputs, and outputs.

`LazyConfig.to_py()` resolves references so you can inspect the final arguments. `LazyConfig.save()` preserves interpolation expressions in YAML. If the configuration contains objects such as lambdas that YAML cannot restore, check for a warning and an additional `.pkl` file. `instantiate(cfg.model)` recursively constructs the model. The trainer or predictor loads its weights separately.

### Deferred Construction

`LazyCall` stores a class or function in `_target_` along with its keyword arguments. You can replace `_target_` before instantiation if the new component accepts the retained arguments. This example adapts the COCO detection training loader using the [panoptic segmentation configuration](../../configs/common/data/coco_panoptic_segmentation.py).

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

`${...dataset.names}` goes up from `metadata` to `dataloader.train` and reads `dataset.names`. In a training configuration, defer the final `instantiate()` call to the trainer so that `get_panoptic_metadata` sees any dataset name overrides from the command line. The [keypoint configuration](../../configs/common/data/coco_keypoint.py) uses the same pattern for horizontal flip indices. See the [data guide](data.md) for custom dataset registration, augmentation, and visualization.

### Common Overrides

Put overrides at the end of training commands and after the final `--opts` in Demo commands. Both accept `path.key=value`.

| Configuration key | Purpose |
| --- | --- |
| `train.output_dir` | Directory for logs, configuration snapshots, checkpoints, and TensorBoard events |
| `train.init_checkpoint` | Initial weights from a local path or a registered weight URI |
| `train.device` | Model device, default `cuda` |
| `train.mode` | `epoch` or `iteration` |
| `train.max_epoch` / `train.max_iter` | Training duration in the selected mode |
| `dataloader.train.total_batch_size` | Samples per forward pass across all processes |
| `dataloader.train.num_workers` | Data loading workers per process |
| `optimizer.lr` | Base learning rate |
| `train.amp.enable` | Enable CUDA mixed precision for training and evaluation |
| `train.amp.mixed_precision` | `fp16` or `bf16`, default `fp16` |
| `train.gradient_accumulation_steps` | Batches accumulated per parameter update |
| `train.checkpointer.period` / `train.eval_period` | Checkpoint and evaluation intervals in the selected training unit |
| `train.checkpointer.max_to_keep` | Number of periodic checkpoints to retain, default `1` |
| `train.best_checkpointer.val_metric` | Evaluation metric for selecting the best checkpoint |
| `train.log_period` | Logging and TensorBoard interval in training steps |
| `train.seed` | Random seed, generated automatically when omitted |

## Training Settings

### Optimizers and Learning Rate Schedules

The [shared optimizer configurations](../../configs/common/optim.py) provide SGD and AdamW. The trainer passes the model to the parameter grouping function in `optimizer.params` before instantiating the optimizer. `lr_multiplier` scales each group’s learning rate as training progresses.

Choose a schedule that matches the training mode and duration. The [COCO schedules](../../configs/common/scheduler/coco_scheduler.py) include `1x`, `2x`, and `3x` presets for both modes. The two COCO `1x` examples below use 500 steps of linear warmup.

| Experiment | Mode | Duration | Learning rate decay | Evaluation interval |
| --- | --- | --- | --- | --- |
| [Faster R-CNN R50](../../configs/COCO-Detection/faster_rcnn/faster_rcnn_resnet50_fpn_1x.py) on COCO | `iteration` | 90,000 steps | At steps 60,000 and 80,000 | 5,000 steps |
| [ATSS R50](../../configs/COCO-Detection/atss/atss_resnet50_fpn_1x.py) on COCO | `epoch` | 12 epochs | After epochs 8 and 11 | 1 epoch |
| [UPerNet](../../configs/ADE20K-SemanticSegmentation/upernet/upernet_resnet50_80k.py) on ADE20K | `iteration` | 80,000 steps | [Polynomial decay](../../configs/common/scheduler/ade20k_scheduler.py) after 500 warmup steps | 8,000 steps |
| [ResNet-50](../../configs/ImageNet1K-Classification/resnet/resnet50_100e.py) on ImageNet-1K | `epoch` | 100 epochs | [After epochs 30, 60, and 90](../../configs/common/scheduler/imagenet_scheduler.py) | 1 epoch |

When changing the training duration, match the scheduler’s total step count to the training loop. This example switches both the Faster R-CNN training duration and schedule to `2x`. Save it as `configs/my_faster_rcnn.py` and load it with `--config-file configs/my_faster_rcnn.py`.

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

By default, `LazyConfig.load()` skips configuration variables whose names start with an underscore, so `_base` stays out of the top-level configuration.

### Mixed Precision and Gradient Accumulation

This command enables FP16 mixed precision on one GPU. Each forward pass processes two images, and each parameter update accumulates gradients from eight passes.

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

The effective batch size is `total_batch_size × gradient_accumulation_steps`, or `2 × 8 = 16` here. One iteration covers the entire accumulation window. In epoch mode, steps per epoch equal the dataset size divided by the effective batch size, rounded up.

The [native backend](../../overdrive/engine/backend/native_backend.py) uses gradient scaling for FP16. On supported devices you can select `train.amp.mixed_precision=bf16`. Distributed training uses DDP and synchronizes gradients only on the last backward pass of each accumulation window. Set `train.ddp.fp16_compression=true` independently to compress gradients to FP16 during communication.

### Gradient Clipping, EMA, and Hooks

Append these settings to the `2x` configuration above to enable gradient clipping and exponential moving average (EMA) weights and register a hook that periodically releases unused CUDA cache.

```python
from overdrive.config import LazyCall as L
from overdrive.engine.hook import EmptyCacheHook

train.gradient_clipping = dict(enable=True, type="norm", norm=2, value=1.0)
train.ema = dict(decay=0.9999, tau=2000.0, update_period=1)
train.custom_hooks.append(L(EmptyCacheHook)(period=1000))
```

- After accumulation, the trainer clips the global L2 gradient norm to 1.0 before the optimizer step. Use `type="value"` for elementwise clipping to `[-value, value]`.
- `train.ema` defaults to `None`. When enabled, [EMAHook](../../overdrive/engine/hook/ema_hook.py) updates the moving average every `update_period` steps. Evaluation and checkpoint saving use the averaged weights. Resumed training starts from the saved averages.
- The trainer registers `train.custom_hooks` after the default hooks. Lower priority numbers run first, with ties resolved in registration order. [SwitchDataloaderHook](../../overdrive/engine/hook/switch_dataloader_hook.py) replaces the loader at a chosen epoch or iteration. Its `switch_step` is zero-based, and `dataloader_builder` takes no arguments and returns the new loader.

## Output Files

The Faster R-CNN `1x` run in [Getting Started](get_started.md#training-on-one-gpu) saves a checkpoint and runs evaluation every 5,000 steps. A completed run typically produces the following files.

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

- `model_0090000.pth` is the periodic checkpoint at step 90,000. By default, `train.checkpointer.max_to_keep` retains only the latest periodic checkpoint.
- `model_best.pth` is saved on the first valid measurement of the monitored metric and whenever it improves. `model_final.pth` is saved at the final step or epoch. Both are exempt from the periodic retention limit.
- `last_checkpoint` records the filename written by the most recent save. `--resume` prefers the checkpoint it points to, which can be `model_best.pth`.

Set `train.best_checkpointer.val_metric` to a flattened evaluation key. In the [default configurations](../../configs/common/train.py), the checkpoint and best-model selection intervals both reference `train.eval_period`. When evaluating multiple datasets, prefix the metric with the dataset name, for example `coco_2017_val/bbox/AP`.

The [training entry point](../../tools/train_net.py) selects the evaluator from each dataset's `evaluator_type`. The last column shows the metric monitored by the [example configurations](modeling.md#inputs-and-outputs).

| Task | Evaluator | Example metrics | Best checkpoint key |
| --- | --- | --- | --- |
| Object detection | [COCOEvaluator](../../overdrive/evaluation/coco_evaluation.py) | Box AP, AP50, AP75 | `bbox/AP` |
| Instance segmentation | [COCOEvaluator](../../overdrive/evaluation/coco_evaluation.py) | Mask AP, AP50, AP75 | `segm/AP` |
| Keypoint detection | [COCOEvaluator](../../overdrive/evaluation/coco_evaluation.py) | Keypoint AP, AP50, AP75 | `keypoints/AP` |
| Semantic segmentation | [SemSegEvaluator](../../overdrive/evaluation/sem_seg_evaluation.py) | mIoU, mDice, mACC | `sem_seg/mIoU` |
| Panoptic segmentation | [COCOPanopticEvaluator](../../overdrive/evaluation/panoptic_evaluation.py) | PQ, SQ, RQ | `panoptic_seg/PQ` |
| Image classification | [ClassificationEvaluator](../../overdrive/evaluation/classification_evaluation.py) | Top-1 and top-5 accuracy | `classification/top1` |

The files under `inference/` depend on the evaluator. For example, COCO detection writes `coco_instances_results.json` and panoptic segmentation writes `predictions.json`. See the [distillation guide](distillation.md) for teacher and student checkpoints. To view training curves, run the following command.

```bash
tensorboard --logdir output
```

## Project Structure

```text
OverDrive/
├── assets/                  # Project logos and icons
├── configs/                 # Experiment and shared configurations
├── datasets/                # Dataset setup guide, data, and conversion scripts
├── demo/                    # Image, video, and webcam inference and visualization
├── docs/                    # English and Chinese guides and changelogs
├── overdrive/
│   ├── checkpoint/          # Checkpoint loading, saving, and weight catalogs
│   ├── config/              # LazyConfig, LazyCall, and instantiation
│   ├── csrc/                # Accelerated COCO evaluation and multi-scale deformable attention
│   ├── data/                # Dataset registration, loading, sampling, and augmentation
│   ├── engine/              # Trainer, backend, loops, and hooks
│   ├── evaluation/          # Task and dataset evaluators
│   ├── layers/              # Reusable network layers and operator wrappers
│   ├── model_zoo/           # Model and configuration APIs
│   ├── modeling/            # Model architectures and components
│   │   └── distillation/    # Distillation components
│   ├── ops/                 # Python interfaces for extension operators
│   ├── solver/              # Optimizer construction and learning rate schedules
│   ├── structures/          # Data structures such as Boxes and Instances
│   └── utils/               # Logging, communication, file access, and visualization
├── projects/                # Standalone projects and extensions
├── tools/
│   ├── train_net.py         # Standard training and evaluation
│   ├── train_distill.py     # Distillation training and evaluation
│   ├── visualize_data.py    # Inspect annotations and augmented samples
│   └── visualize_json_results.py  # Visualize COCO/LVIS JSON predictions
├── setup.py                 # Python package and extension build
├── README.md                # Project overview in English
├── README_zh.md             # Project overview in Chinese
└── LICENSE
```
