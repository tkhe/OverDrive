from omegaconf import OmegaConf
from overdrive.config import LazyCall as L
from overdrive.data import InstanceDatasetMapper
from overdrive.data import build_detection_test_loader
from overdrive.data import build_detection_train_loader
from overdrive.data import get_detection_dataset_dicts
from overdrive.data import transforms as T

dataloader = OmegaConf.create()

dataloader.train = L(build_detection_train_loader)(
    dataset=L(get_detection_dataset_dicts)(names=["coco_2017_train"]),
    mapper=L(InstanceDatasetMapper)(
        is_train=True,
        augmentations=[
            L(T.Mosaic)(
                img_scale=(1280, 1280),
                max_cached_images=40,
                pad_val=114.0,
            ),
            L(T.ResizeScale)(
                min_scale=0.5,
                max_scale=2.0,
                target_short_edge=1280,
                target_long_edge=1280,
            ),
            L(T.RandomCrop)(
                crop_type="absolute",
                crop_size=(640, 640),
                prob=1.0,
            ),
            L(T.RandomFlip)(
                prob=0.5,
                direction="horizontal",
            ),
            L(T.FixedSizeCrop)(
                crop_size=(640, 640),
                pad=True,
                pad_value=114,
            ),
        ],
        image_format="RGB",
    ),
    aspect_ratio_grouping=False,
    persistent_workers=True,
    pin_memory=True,
    total_batch_size=64,
    num_workers=4,
)

dataloader.train2 = L(build_detection_train_loader)(
    dataset=L(get_detection_dataset_dicts)(names=["coco_2017_train"]),
    mapper=L(InstanceDatasetMapper)(
        is_train=True,
        augmentations=[
            L(T.ResizeScale)(
                min_scale=0.1,
                max_scale=2.0,
                target_short_edge=640,
                target_long_edge=640,
            ),
            L(T.RandomCrop)(
                crop_type="absolute",
                crop_size=(640, 640),
                prob=1.0,
            ),
            L(T.RandomFlip)(
                prob=0.5,
                direction="horizontal",
            ),
            L(T.FixedSizeCrop)(
                crop_size=(640, 640),
                pad=True,
                pad_value=114,
            ),
        ],
        image_format="${...train.mapper.image_format}",
    ),
    aspect_ratio_grouping=False,
    persistent_workers=True,
    pin_memory=True,
    total_batch_size=32,
    num_workers=4,
)

dataloader.test = L(build_detection_test_loader)(
    dataset=L(get_detection_dataset_dicts)(
        names=["coco_2017_val"],
        filter_empty=False,
    ),
    mapper=L(InstanceDatasetMapper)(
        is_train=False,
        augmentations=[
            L(T.LetterBox)(
                shape=(640, 640),
                size_divisibility=32,
                pad_value=114,
            ),
        ],
        image_format="${...train.mapper.image_format}",
    ),
    batch_size=32,
    num_workers=2,
)
