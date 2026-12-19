# Knowledge Distillation

[Back to README](../../README.md) | English | [简体中文](../zh/distillation.md)

The student learns from task annotations and a pretrained teacher's features or predictions. `SingleTeacherDistillation` freezes the teacher's parameters, and `DistillTrainer` handles training. Evaluation runs only the student.

- [Training Workflow](#training-workflow)
- [Resuming and Evaluating](#resuming-and-evaluating)
- [Exporting the Student](#exporting-the-student)
- [Available Configurations](#available-configurations)
- [Distillation Components](#distillation-components)
- [Writing a Configuration](#writing-a-configuration)
- [Recorders and Record Selection](#recorders-and-record-selection)
- [Connectors and Losses](#connectors-and-losses)
- [Teacher Execution and Deliveries](#teacher-execution-and-deliveries)
- [Troubleshooting](#troubleshooting)

## Training Workflow

After [installation](get_started.md#installation) and [COCO preparation](get_started.md#dataset-preparation), run the commands from the repository root. The built-in ATSS configuration trains an ATSS ResNet-50 FPN student with a Cascade R-CNN ResNet-101 FPN teacher. PKD matches their features at levels `p3` through `p6`.

```bash
python tools/train_distill.py \
  --config-file configs/COCO-Detection/atss/distillation/atss_resnet50_fpn_1x_cascade_rcnn_resnet101_fpn_1x.py \
  --num-gpus 1 \
  train.output_dir=./output/atss_r50_distill \
  dataloader.train.total_batch_size=2 \
  train.gradient_accumulation_steps=8
```

On one GPU, the student processes two images per batch and accumulates gradients over eight batches per optimizer step. This keeps the original effective batch size of `16`, learning rate of `0.01`, and `12`-epoch schedule. The framework does not automatically scale the learning rate with the GPU count.

On one machine with eight GPUs, the default configuration assigns two images to each GPU.

```bash
python tools/train_distill.py \
  --config-file configs/COCO-Detection/atss/distillation/atss_resnet50_fpn_1x_cascade_rcnn_resnet101_fpn_1x.py \
  --num-gpus 8 --dist-url auto \
  train.output_dir=./output/atss_r50_distill_8gpu
```

See the [distributed training guide](get_started.md#training-on-multiple-gpus-or-machines) for `--num-machines`, `--machine-rank`, and `--dist-url`. Each process holds both the student and teacher. The global batch size must be divisible by the total process count.

`DistillTrainer` inherits AMP, gradient accumulation, clipping, logging, and hooks from the standard trainer. Append `train.amp.enable=true train.amp.mixed_precision=fp16` to enable mixed precision.

### Initial Weights

The built-in ATSS configuration initializes the student and teacher separately.

```python
train.init_checkpoint = dict(
    student="torchvision://ImageNet/ResNet-50",
    teacher="overdrive://COCO-Detection/Cascade-RCNN/Cascade-RCNN-ResNet-101-FPN-1x",
)
```

Both `student` and `teacher` keys are required for this mapping. The student may start from backbone weights. The teacher should load a trained checkpoint matching its architecture, task, and class definitions. Freezing a teacher initialized only from ImageNet leaves its task-specific layers untrained. Empty paths skip loading the corresponding model.

To use a local teacher, append `train.init_checkpoint.teacher=/path/to/teacher.pth` to the training command. A **string** assigned to `train.init_checkpoint` loads the complete distillation wrapper, including `student.`, `teacher.`, and `distiller.` keys. An empty string skips wrapper initialization and logs a warning about the teacher.

## Resuming and Evaluating

Resume with the same configuration, output directory, and overrides.

```bash
python tools/train_distill.py \
  --config-file configs/COCO-Detection/atss/distillation/atss_resnet50_fpn_1x_cascade_rcnn_resnet101_fpn_1x.py \
  --num-gpus 1 --resume \
  train.output_dir=./output/atss_r50_distill \
  dataloader.train.total_batch_size=2 \
  train.gradient_accumulation_steps=8
```

When `last_checkpoint` exists in the output directory, `--resume` takes precedence over initialization and restores the wrapper and registered training state, including optimizer, loop, and hook state. Otherwise, the configured initial weights are loaded. Passing a checkpoint path without `--resume` initializes model weights without restoring training state.

Use the distillation wrapper to evaluate the student.

```bash
python tools/train_distill.py \
  --config-file configs/COCO-Detection/atss/distillation/atss_resnet50_fpn_1x_cascade_rcnn_resnet101_fpn_1x.py \
  --num-gpus 1 --eval-only \
  train.init_checkpoint=./output/atss_r50_distill/model_final.pth \
  train.output_dir=./output/atss_r50_distill_eval
```

`--eval-only` constructs both models, loads only the weights, and runs the student without computing distillation losses. Predictions are saved under `inference/` in the evaluation output directory. Export the student for standalone inference to avoid constructing the teacher.

## Exporting the Student

Default distillation checkpoints such as `model_final.pth` contain the entire wrapper. Extract the `student.` weights and remove the prefix to use the standard student configuration.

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

Use the exported file with the [ATSS student configuration](../../configs/COCO-Detection/atss/atss_resnet50_fpn_1x.py) in `tools/train_net.py --eval-only`, the [Demo](get_started.md#image-video-and-webcam-inference), or `DefaultPredictor`. Keep the original wrapper checkpoint for resuming distillation training.

## Available Configurations

Select a student to open its COCO detection or instance segmentation configuration. All examples use FPN. The teacher's `1x` or `3x` label identifies its pretraining schedule. The student configuration sets the training schedule and the units for checkpointing and evaluation.

| Student and configuration | Teacher | Method | Levels | Schedule |
| --- | --- | --- | --- | --- |
| [ATSS R50](../../configs/COCO-Detection/atss/distillation/atss_resnet50_fpn_1x_cascade_rcnn_resnet101_fpn_1x.py) | Cascade R-CNN R101 1x | PKD | `p3`–`p6` | 12 epochs |
| [AutoAssign R50](../../configs/COCO-Detection/autoassign/distillation/autoassign_resnet50_fpn_1x_autoassign_resnet50_fpn_3x.py) | AutoAssign R50 3x | CWD | `p3`–`p7` | 12 epochs |
| [Cascade R-CNN R18](../../configs/COCO-Detection/cascade_rcnn/distillation/cascade_rcnn_resnet18_fpn_1x_cascade_rcnn_resnet101_fpn_1x.py) | Cascade R-CNN R101 1x | PKD | `p2`–`p6` | 90,000 iterations |
| [FCOS MobileNetV2](../../configs/COCO-Detection/fcos/distillation/fcos_mobilenetv2_x1_0_fpn_1x_fcos_resnet50_fpn_3x.py) | FCOS R50 3x | PKD | `p3`–`p7` | 12 epochs |
| [GFL MobileNetV3-Large](../../configs/COCO-Detection/gfl/distillation/gfl_mobilenetv3_large_x1_0_fpn_1x_gfl_resnet50_fpn_3x.py) | GFL R50 3x | PKD + CWD + KL | `p3`–`p7` | 12 epochs |
| [GFL R50](../../configs/COCO-Detection/gfl/distillation/gfl_resnet50_fpn_1x_cascade_rcnn_resnet101_fpn_1x.py) | Cascade R-CNN R101 1x | PKD | `p3`–`p6` | 12 epochs |
| [RetinaNet R18](../../configs/COCO-Detection/retinanet/distillation/retinanet_resnet18_fpn_1x_gfl_resnet50_fpn_3x.py) | GFL R50 3x | PKD | `p3`–`p7` | 90,000 iterations |
| [Cascade Mask R-CNN R18](../../configs/COCO-InstanceSegmentation/cascade_mask_rcnn/distillation/cascade_mask_rcnn_resnet18_fpn_1x_cascade_mask_rcnn_resnet101_fpn_1x.py) | Cascade Mask R-CNN R101 1x | PKD | `p2`–`p6` | 90,000 iterations |
| [Mask R-CNN R50](../../configs/COCO-InstanceSegmentation/mask_rcnn/distillation/mask_rcnn_resnet50_fpn_1x_cascade_mask_rcnn_resnet101_fpn_1x.py) | Cascade Mask R-CNN R101 1x | PKD | `p2`–`p6` | 90,000 iterations |

## Distillation Components

| Component | Responsibility |
| --- | --- |
| `SingleTeacherDistillation` | Manages `student` and `teacher`, runs the teacher first, and returns student task losses plus distillation losses |
| `Distiller` | Binds named recorders to models, validates observations, and computes the configured loss edges |
| `Recorder` | Captures a module, function, method, or parameter observation |
| `RecordRef` | Selects a recorded call and a value within it, optionally applying a connector |
| `Edge` | Calls `loss(student_value, teacher_value, **kwargs)` with a detached teacher observation |
| `DistillTrainer` | Uses the standard training loop and handles separate student/teacher initialization |

Each training microbatch follows these steps.

1. Run the frozen teacher under `torch.no_grad()` and record the required observations.
2. Run the student with gradients and collect its task losses and observations.
3. Resolve each edge, detach its teacher observation, and add its distillation loss.
4. Clear batch observations after the forward pass. The returned loss tensors retain the graphs needed for backward.

The objective is the student task loss plus all configured edge losses. Student outputs use their original keys, such as `loss_cls` for a task loss and `[metric]acc` for a logged metric. Distillation losses are logged as `distill/loss_<edge_name>`. An unnamed edge uses `edge_<index>`. Edge names must be unique within a distiller.

## Writing a Configuration

This custom LazyConfig keeps the ATSS student and switches to a Faster R-CNN ResNet-50 FPN teacher. It computes the PKD loss on their shared FPN levels `p3` through `p6`. Save it as `configs/my_distillation.py` and run `python tools/train_distill.py --config-file configs/my_distillation.py`.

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

The default optimizer parameter builder skips frozen teacher parameters and includes trainable student parameters, connectors, and loss modules. Every edge in `SingleTeacherDistillation` must have `student.model="student"`. When adapting datasets or architectures, update both models' class definitions and verify preprocessing, feature strides, and observation shapes.

## Recorders and Record Selection

Import these recorders from `overdrive.modeling.distillation`.

| Recorder | `source` and recorded value |
| --- | --- |
| `ModuleOutputsRecorder` | Records each forward output at a model-relative module path such as `neck` |
| `ModuleInputsRecorder` | Records the tuple of positional inputs at a model-relative module path before the forward pass |
| `FunctionOutputsRecorder` / `FunctionInputsRecorder` | Records outputs or supplied inputs at a fully qualified call site such as `package.module.function` |
| `MethodOutputsRecorder` / `MethodInputsRecorder` | Records outputs or inputs at `package.module.Class.method`. Input records exclude `self` |
| `ParameterRecorder` | Keeps a live reference to the parameter at a model-relative path |

Function and method input recorders retain supplied arguments in signature order, excluding omitted defaults. Function recording patches the named attribute, so use the path through which the model actually calls the function. Tensor observations are cloned by default without detaching gradients, protecting them against later in-place changes. `clone=False` retains references. `ParameterRecorder` always keeps a live reference.

`RecordRef` selects data in the following order.

| Field | Meaning |
| --- | --- |
| `model` | Model alias, either `student` or `teacher` for single-teacher distillation |
| `recorder` | Recorder name within that model's recorder dictionary |
| `record_idx` | Zero-based call index in the current forward, defaulting to `0`. Negative indices count from the end |
| `data_idx` | Optional single-level list/tuple index or mapping key within the selected record |
| `connector` | Optional module, or list/tuple of modules composed as `nn.Sequential` |
| `connector_idx` | Optional index/key selected from the connector result |

`record_idx` selects a call and `data_idx` selects a value from that call. For example, `neck` returns several levels in one dictionary, so `data_idx="p3"` selects its `p3` feature. AutoAssign calls `box_head.cls_score` once per level from `p3` through `p7`. Use `record_idx=0` through `4` to select those classification outputs. Use a connector to index tensors directly or traverse nested structures.

## Connectors and Losses

In the FCOS configuration, the MobileNetV2 student's FPN outputs 96 channels and the ResNet-50 teacher's FPN outputs 256. The following `RecordRef` uses a 1×1 convolution and batch normalization to project the student's `p3` feature to 256 channels for `pkd_p3`.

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

Pass `student_ref` as the corresponding `Edge`'s `student` argument. If the spatial dimensions differ, configure resizing explicitly. Teacher observations are detached **before** their connectors, so a teacher-side connector can still learn.

| Loss | Behavior and requirements |
| --- | --- |
| `PKDLoss(loss_weight=...)` | Normalizes each channel across batch and spatial positions, then computes half the MSE on identically shaped `(N, C, H, W)` tensors |
| `ChannelWiseDivergence(tau=..., loss_weight=...)` | Matches temperature-scaled spatial distributions within each channel of aligned `(N, C, H, W)` tensors |
| `KLDivergence(tau=..., reduction="batchmean", loss_weight=...)` | Uses the class/channel dimension `1` for probability matching |
| `MSELoss(reduction="mean", loss_weight=...)` | Direct elementwise regression for aligned observations |

These losses are exported from `overdrive.modeling.loss`. Configure each edge to return a scalar loss and tune its weight against task losses. `Edge` resolves any nested `RecordRef` values in its extra keyword arguments before passing them to the loss's `forward` method. Extra observations from another model are detached before their connectors, while observations from the receiving student keep gradients. Custom losses can be supplied as ordinary `nn.Module` instances through `LazyCall`.

### Combining Losses in GFL

The GFL MobileNetV3-Large configuration computes three distillation losses at each level from `p3` through `p7`, for a total of 15 edges. At `p3` the three edges match features, classification outputs, and bounding box distributions.

| Edge | Recording and transformation | Loss and weight |
| --- | --- | --- |
| `pkd_p3` | Select `p3` from `neck` and project the student's features from 128 to 256 channels | `PKDLoss` × 6 |
| `cwd_p3` | Use the first output of `box_head.cls_score` (`record_idx=0`) to match the spatial distribution for each class | `ChannelWiseDivergence` × 1 |
| `kl_p3` | Group the 68 output channels of `box_head.scales.0` by box side and reshape to `(N × H × W × 4, 17)`. Each row represents 17 distance bins for one side | `KLDivergence` × 1 |

## Teacher Execution and Deliveries

`teacher_early_stop=True` is the default. The distiller derives required call counts from **all** edge references, including extra keyword arguments, and stops the teacher when those observations are ready. This can skip unused detection heads. Set `model.teacher_early_stop=false` on the command line when a complete teacher forward is needed.

Early stopping falls back to a full teacher forward when deliveries are configured, a required `record_idx` is negative, or dependencies are parameter-only or empty. Unused debugging recorders may be incomplete when early stopping occurs. Student forwards always complete.

The wrapper freezes the teacher's parameters and converts its batch normalization layers to `FrozenBatchNorm2d`. Other layers follow the wrapper's training mode, including dropout and training-specific branches. Account for this when selecting recording points.

Use the optional `Distiller.deliveries` mapping to replay teacher function or method outputs during the student's forward pass. Give each delivery a name and configure it with `FunctionOutputsDelivery(func_path=..., max_keep_data=...)` or `MethodOutputsDelivery(method_path=..., max_keep_data=...)`. The teacher fills FIFO queues and the student consumes the saved values, skipping the original calls. Size each queue for all recorded calls and ensure matching order, counts, and data formats. Writing to a full queue or reading from an empty one raises an error.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| Recorder source cannot be resolved | Inspect `model.named_modules()` or `model.named_parameters()` on the corresponding submodel and use paths relative to that model |
| Required records are missing | Confirm the selected module/function runs in the training branch and `record_idx` matches its call count |
| `data_idx` fails | Inspect whether the record is a tuple, list, or dictionary. Use a literal mapping key such as `p3` |
| Feature shapes do not match | Align feature levels, strides, channels, batch preprocessing, and class definitions. Add explicit connectors as needed |
| Teacher is uninitialized or distillation is unstable | Load a matching trained teacher, inspect missing-key warnings, and check loss weights and temperature |
| Teacher stops earlier than expected | Disable `teacher_early_stop` when later side effects or debugging observations are required |
| GPU memory is insufficient | Reduce batch size or resolution, enable AMP, use gradient accumulation, and retain only needed observations |
| Standalone student loading reports wrapper keys | Export the `student.` substate and use the ordinary student configuration |

See the [algorithm](../../overdrive/modeling/meta_arch/single_teacher_distillation.py), [distiller and edges](../../overdrive/modeling/distillation), [trainer](../../overdrive/engine/trainer/distill_trainer.py), and [entry point](../../tools/train_distill.py) for implementation details.
