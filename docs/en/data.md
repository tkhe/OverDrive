# Data Guide

[Back to README](../../README.md) | English | [简体中文](../zh/data.md)

## Built-in Datasets

Set `OVERDRIVE_DATASETS` before importing `overdrive.data`. The default is `./datasets` relative to the current working directory. See [dataset preparation](../../datasets/README.md) for download links, directory layouts, dependencies, and annotation conversion steps.

Select training and evaluation datasets with `dataloader.train.dataset.names` and `dataloader.test.dataset.names`. The table lists common registered names.

| Dataset and task | Training | Evaluation |
| --- | --- | --- |
| COCO 2017 detection and instance segmentation | `coco_2017_train` | `coco_2017_val` |
| COCO 2017 keypoint detection | `keypoints_coco_2017_train` | `keypoints_coco_2017_val` |
| COCO 2017 panoptic segmentation | `coco_2017_train_panoptic` | `coco_2017_val_panoptic` |
| LVIS v1 instance segmentation | `lvis_v1_train` | `lvis_v1_val` |
| Cityscapes instance segmentation | `cityscapes_fine_instance_seg_train` | `cityscapes_fine_instance_seg_val` |
| Cityscapes semantic segmentation | `cityscapes_fine_sem_seg_train` | `cityscapes_fine_sem_seg_val` |
| Cityscapes panoptic segmentation | `cityscapes_fine_panoptic_train` | `cityscapes_fine_panoptic_val` |
| ADE20K semantic segmentation | `ade20k_sem_seg_train` | `ade20k_sem_seg_val` |
| PASCAL VOC detection | `voc_2007_trainval`, `voc_2012_trainval` | `voc_2007_test` |
| PASCAL VOC semantic segmentation | `voc_2012_sem_seg_train` | `voc_2012_sem_seg_val` |
| ImageNet-1K classification | `imagenet_1k_train` | `imagenet_1k_val` |
| VisDrone 2019 detection | `visdrone_2019_train` | `visdrone_2019_val` |

Use `DatasetCatalog.list()` to see all registered names.

## Custom Datasets

[DatasetCatalog](../../overdrive/data/catalog.py) stores dataset loading functions by name. `DatasetCatalog.get(name)` calls the function to obtain a list of records, one per image. `MetadataCatalog.get(name)` returns dataset information such as class names, ID mappings, and the evaluator type.

This Faster R-CNN example uses detection annotations in COCO format. It assumes the names in the JSON `categories` array are `cat`, `dog`, and `bird` when sorted by ascending `id`. Save the example as `configs/my_dataset.py` and replace the paths and class names.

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

Use `--config-file configs/my_dataset.py` for training, evaluation, and the demo. Each process should register the datasets when loading the configuration. Register each name only once per process.

Use the same category definitions for training and validation. When reading the JSON, the [COCO loader](../../overdrive/data/datasets/coco.py) maps the original category IDs in ascending order to consecutive indices starting at 0. Supplying `thing_classes` lets the standalone demo display class names without reading the annotations.

For other formats, register a zero-argument function with `DatasetCatalog.register(name, loader)`. Each call to `loader()` should return the same records in the same order. Store paths and annotations in each record and let the mapper read the image when sampling. Use `MetadataCatalog.get(name).set(...)` to set class names, `evaluator_type`, and any other fields required by the [evaluator](../../overdrive/evaluation).

## Dataset Mappers

The [dataset mappers](../../overdrive/data/dataset_mapper.py) read each image from `file_name`, preserve the original `height`, `width`, and optional `image_id`, and return the augmented `image` as a `[C, H, W]` tensor. The table shows how training annotations become [model inputs](modeling.md#inputs-and-outputs).

| Mapper | Training annotations | Additional outputs |
| --- | --- | --- |
| `InstanceDatasetMapper` | List of `annotations` | `instances` with classes and enabled boxes, masks, and keypoints |
| `SemanticDatasetMapper` | `sem_seg_file_name` pointing to a 2D class index map | `sem_seg`, a `torch.long` tensor of shape `[H, W]` |
| `PanopticDatasetMapper` | `pan_seg_file_name`, `segments_info` | `instances`, `sem_seg`, `metadata` |
| `ClassificationDatasetMapper` | Zero-based `category_id` on the image record | `category_id`, a `torch.long` scalar |

Each detection instance should include `category_id`, `bbox`, and `bbox_mode`. For instance segmentation, provide `segmentation` and set `use_mask=True`. RLE masks require `mask_format="bitmask"`. For keypoint detection, provide `keypoints` and set `use_keypoint=True`. For horizontal flips, set `keypoint_hflip_indices` as in the [keypoint configuration](../../configs/common/data/coco_keypoint.py) to swap left and right keypoints.

During inference, mappers skip training annotations and return `transforms`. `PanopticDatasetMapper` also returns the `metadata` supplied at construction in both training and inference. Keep the image identifiers when writing a custom mapper. For example, `COCOEvaluator` matches predictions by `image_id`, while `SemSegEvaluator` and `ClassificationEvaluator` look up labels by `file_name`.

## Panoptic Labels

COCO and Cityscapes use panoptic RGB PNGs and JSON annotations with the original category IDs. Download the COCO panoptic annotations or generate the Cityscapes annotations with `createPanopticImgs.py` as described in [dataset preparation](../../datasets/README.md). No separate semantic label maps are required.

The dataset loader converts each segment's `category_id` to a training ID and adds `isthing`. The mapper uses `panopticapi` to decode segment IDs from the PNG and match them to `id` in `segments_info`.

| Dataset | Thing training IDs | Stuff training IDs | Ignore label |
| --- | --- | --- | --- |
| COCO 2017 | 0–79 | 80–132 | 255 |
| Cityscapes | 11–18 | 0–10 | 255 |

`instances.gt_classes` and `sem_seg` share the same training IDs. Only non-crowd things produce instances, with boxes recomputed from the augmented binary masks. Crowd regions and stuff retain their semantic classes. Unmatched pixels receive `metadata.ignore_label`. See [Inputs and Outputs](modeling.md#inputs-and-outputs) for how the model uses these category mappings.

## Data Augmentation

The mapper puts the BGR image and annotations in `AugInput`. `AugmentationList` applies augmentations in order. Each `Augmentation` uses the current input to generate a `Transform` that keeps the image, boxes, masks, keypoints, and semantic labels aligned. The sequence returns a `TransformList`. The mapper then converts the image to RGB or BGR according to `image_format`.

The training and test mappers have separate augmentation lists. These examples show how the shared configurations set image sizes.

| Data configuration | Training | Evaluation |
| --- | --- | --- |
| [COCO detection](../../configs/common/data/coco_detection.py) | Sample a short edge from 640 to 800 pixels and randomly flip horizontally | Resize the short edge to 800, limiting the long edge to 1333 |
| [ADE20K semantic segmentation](../../configs/common/data/ade20k_semantic_segmentation.py) | Randomly rescale and crop with a 512×512 target and a limit on the largest class's area | Resize the short edge to 512, limiting the long edge to 2048 |
| [ImageNet-1K classification](../../configs/common/data/imagenet_1k_classification.py) | Apply `RandomResizedCrop` to 224×224 and randomly flip horizontally | Resize the short edge to 256, then apply a 224×224 `CenterCrop` |

Append the following code to the custom configuration above to replace its training augmentations. It randomly selects a target short edge of 512, 640, or 768 pixels, limits the long edge to 1280 pixels, and then flips the image horizontally with 50% probability. Test preprocessing stays unchanged.

```python
from overdrive.config import LazyCall as L
from overdrive.data import transforms as T

dataloader.train.mapper.augmentations = [
    L(T.ResizeShortestEdge)(short_edge_length=[512, 640, 768], max_size=1280),
    L(T.RandomFlip)(prob=0.5, direction="horizontal"),
]
```

## Sampling and Batching

During training, `get_detection_dataset_dicts` can concatenate multiple datasets in the order of `dataset.names`. Make sure class meanings and indices agree across datasets. For records with `annotations`, it checks `thing_classes` when available and filters out images that have no non-crowd instances by default. During evaluation, the default trainer builds a separate test loader for each dataset.

The [panoptic configuration](../../configs/common/data/coco_panoptic_segmentation.py) uses `get_panoptic_metadata` to retrieve metadata. Datasets sharing a mapper must agree on the thing and stuff class lists, both ID mappings, `ignore_label`, and `label_divisor`. After these checks, the mapper uses the first dataset's metadata.

The [training and test loaders](../../overdrive/data/build.py) accept a list of sample dictionaries or a PyTorch map-style dataset with `__len__` and `__getitem__`. The main process on each rank runs the sampler. The DataLoader dispatches indices to workers and returns results in dispatch order by default (`in_order=True`). Workers read samples and apply the mapper. With `num_workers=0`, the main process handles both operations.

Training uses `TrainingSampler` by default to distribute an infinite stream of shuffled indices across ranks. Testing uses `InferenceSampler` by default to cover each sample once across all ranks. [Other samplers](../../overdrive/data/samplers/distributed_sampler.py) include `RandomSubsetTrainingSampler` for a fixed random subset and `RepeatFactorTrainingSampler` for sampling rare classes more often.

The global `total_batch_size` must be divisible by the number of training processes. By default, the training loader returns a list of sample dictionaries (`list[dict]`) with `total_batch_size / world_size` samples per rank.

- Aspect ratio grouping is enabled by default. In the main process, [`AspectRatioGroupedDataLoader`](../../overdrive/data/common.py) uses the original dimensions returned by the mapper to group samples into two buckets, `width > height` and `width <= height`. The first bucket to fill produces the next batch. A custom `collate_fn` receives the full batch after grouping.
- For fixed-size crops, set `dataloader.train.aspect_ratio_grouping=False` as in the [ImageNet-1K configuration](../../configs/common/data/imagenet_1k_classification.py). The PyTorch DataLoader then batches samples directly in sampler order.

In epoch-based training, the default trainer reuses the same data loader iterator across epochs. The number of optimizer updates per epoch is `ceil(dataset_size / (total_batch_size * gradient_accumulation_steps))`.

## Visualization Tools

Run this command from the repository root to inspect the original COCO training annotations.

```bash
python tools/visualize_data.py \
  --source annotation \
  --config-file configs/COCO-Detection/faster_rcnn/faster_rcnn_resnet50_fpn_1x.py \
  --output-dir output/data_vis
```

Use `--source dataloader` to inspect instance annotations after training augmentations. This mode reads `instances`. The default training sampler runs indefinitely, so press `Ctrl+C` when you finish inspecting the samples.

After [evaluating a model](get_started.md#evaluating-a-model), use this command to save side-by-side comparisons of COCO predictions and ground truth.

```bash
python tools/visualize_json_results.py \
  --input output/faster_rcnn_r50_eval/inference/coco_instances_results.json \
  --output output/prediction_vis \
  --dataset coco_2017_val \
  --conf-threshold 0.5
```
