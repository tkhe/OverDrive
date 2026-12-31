from omegaconf import OmegaConf
from overdrive.config import LazyCall as L
from overdrive.data import PanopticDatasetMapper
from overdrive.data import build_detection_test_loader
from overdrive.data import build_detection_train_loader
from overdrive.data import get_detection_dataset_dicts
from overdrive.data import transforms as T
from overdrive.data.utils import get_panoptic_metadata

dataloader = OmegaConf.create()

dataloader.train = L(build_detection_train_loader)(
    dataset=L(get_detection_dataset_dicts)(names=["coco_2017_train_panoptic"], filter_empty=False),
    mapper=L(PanopticDatasetMapper)(
        is_train=True,
        augmentations=[
            L(T.RandomFlip)(prob=0.5),
            L(T.ResizeScale)(
                min_scale=0.1,
                max_scale=2.0,
                target_short_edge=1024,
                target_long_edge=1024,
            ),
            L(T.FixedSizeCrop)(
                crop_size=(1024, 1024),
                pad=True,
                pad_value=128,
                seg_pad_value=255,
            ),
        ],
        image_format="RGB",
        metadata=L(get_panoptic_metadata)(dataset_names="${...dataset.names}"),
    ),
    total_batch_size=16,
    num_workers=4,
)

dataloader.test = L(build_detection_test_loader)(
    dataset=L(get_detection_dataset_dicts)(names=["coco_2017_val_panoptic"], filter_empty=False),
    mapper=L(PanopticDatasetMapper)(
        is_train=False,
        augmentations=[
            L(T.ResizeShortestEdge)(
                short_edge_length=800,
                max_size=1333,
            ),
        ],
        image_format="${...train.mapper.image_format}",
        metadata=L(get_panoptic_metadata)(dataset_names="${...dataset.names}"),
    ),
    batch_size=1,
    num_workers=4,
)
