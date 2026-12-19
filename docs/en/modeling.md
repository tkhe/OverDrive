# Modeling Guide

[Back to README](../../README.md) | English | [简体中文](../zh/modeling.md)

## Building a Model

Choose an [example configuration](#inputs-and-outputs) and pass its path relative to [configs/](../../configs) to `get_config()`. Then call `instantiate(cfg.model)` to build the model. This example runs a randomly initialized Faster R-CNN on a synthetic image on the CPU.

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

## Inputs and Outputs

A model takes a list of dictionaries, one per image. Each `image` is a `[C, H, W]` tensor in the channel order set by the [dataset mapper](data.md#dataset-mappers). In the examples below, the mapper supplies RGB images with pixel values in the range 0–255. The model normalizes them using `pixel_mean` and `pixel_std`.

In evaluation mode, the model returns one prediction dictionary per image in input order. [DefaultPredictor](get_started.md#python-inference-api) accepts a single BGR array of shape `[H, W, C]`, applies the configured preprocessing, and returns that image's prediction dictionary.

| Task | Example configuration | Training targets | Inference output |
| --- | --- | --- | --- |
| Object detection | [Faster R-CNN](../../configs/COCO-Detection/faster_rcnn/faster_rcnn_resnet50_fpn_1x.py) | `instances` with `gt_boxes` and `gt_classes` | `instances` with `pred_boxes`, `scores`, and `pred_classes` |
| Instance segmentation | [Mask R-CNN](../../configs/COCO-InstanceSegmentation/mask_rcnn/mask_rcnn_resnet50_fpn_1x.py) | Detection targets plus `instances.gt_masks` | Detections plus `instances.pred_masks` |
| Keypoint detection | [Keypoint R-CNN](../../configs/COCO-Keypoint/keypoint_rcnn/keypoint_rcnn_resnet50_fpn_1x.py) | Detection targets plus `instances.gt_keypoints` | Detections plus `instances.pred_keypoints` |
| Semantic segmentation | [UPerNet](../../configs/ADE20K-SemanticSegmentation/upernet/upernet_resnet50_80k.py) | `sem_seg` labels of shape `[H, W]` | `sem_seg` logits of shape `[K, H, W]` |
| Panoptic segmentation | [PanopticFPN](../../configs/COCO-PanopticSegmentation/panoptic_fpn/panoptic_fpn_resnet50_fpn_1x.py) | `instances` and `sem_seg` | `instances`, `sem_seg`, and `panoptic_seg` |
| Image classification | [ResNet-50](../../configs/ImageNet1K-Classification/resnet/resnet50_100e.py) | Scalar `category_id` | Class probabilities `scores` of shape `[K]` |

`K` is the number of classes. When calling a model directly, keep the fields supplied by the mapper.

- For boxes, masks, keypoints, and pixel predictions, postprocessing uses `height`, `width`, and `transforms` to restore the original image coordinates.
- [PanopticFPN](../../overdrive/modeling/meta_arch/panoptic_fpn.py) also needs `metadata` during training and inference to map thing and stuff categories between dataset IDs and head indices. Both `PanopticDatasetMapper` and `DefaultPredictor` supply it.
- [ImageClassifier](../../overdrive/modeling/meta_arch/image_classifier.py) stacks images into a single tensor, so all images in a batch must have the same height and width.

## Configuring Heads and Losses

When changing datasets, match the class count and ordering to the labels. The field depends on which component makes the prediction. Faster R-CNN uses `model.roi_head.num_classes`, UPerNet uses `model.sem_seg_head.num_classes`, and the ResNet classifier uses `model.backbone.num_classes`. Its backbone runs through the final feature stage and returns the logits as `linear`.

The training forward pass returns a scalar loss or a dictionary. [DefaultTrainer](../../overdrive/engine/trainer/defaults.py) sums dictionary entries whose names contain `loss` and exclude `[metric]`.

Both `model.sem_seg_head.loss_sem_seg` in UPerNet and `model.loss_cls` in ImageClassifier accept a single loss module or a mapping of names to modules. With a mapping, each module receives the same predictions and targets, and the model returns each loss under its configured name. The [UPerNet configuration](../../configs/common/models/upernet.py) combines cross-entropy and Dice loss under `loss_ce` and `loss_dice`.
