from omegaconf import OmegaConf

from overdrive.config import LazyCall as L
from overdrive.data import ClassificationDatasetMapper
from overdrive.data import build_detection_test_loader
from overdrive.data import build_detection_train_loader
from overdrive.data import get_detection_dataset_dicts
from overdrive.data import transforms as T

dataloader = OmegaConf.create()

dataloader.train = L(build_detection_train_loader)(
    dataset=L(get_detection_dataset_dicts)(names=["imagenet_1k_train"], filter_empty=False),
    mapper=L(ClassificationDatasetMapper)(
        is_train=True,
        augmentations=[
            L(T.RandomResizedCrop)(scale=224),
            L(T.RandomFlip)(
                prob=0.5,
                direction="horizontal",
            ),
        ],
        image_format="RGB",
    ),
    aspect_ratio_grouping=False,
    total_batch_size=256,
    num_workers=5,
)

dataloader.test = L(build_detection_test_loader)(
    dataset=L(get_detection_dataset_dicts)(names=["imagenet_1k_val"], filter_empty=False),
    mapper=L(ClassificationDatasetMapper)(
        is_train=False,
        augmentations=[
            L(T.ResizeShortestEdge)(short_edge_length=256),
            L(T.CenterCrop)(crop_size=224),
        ],
        image_format="${...train.mapper.image_format}",
    ),
    batch_size=32,
    num_workers=5,
)
