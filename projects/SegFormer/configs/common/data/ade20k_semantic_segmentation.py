from omegaconf import OmegaConf
from overdrive.config import LazyCall as L
from overdrive.data import SemanticDatasetMapper
from overdrive.data import build_detection_test_loader
from overdrive.data import build_detection_train_loader
from overdrive.data import get_detection_dataset_dicts
from overdrive.data import transforms as T

from segformer.data.transforms import RandomColorJitter

dataloader = OmegaConf.create()

dataloader.train = L(build_detection_train_loader)(
    dataset=L(get_detection_dataset_dicts)(names=["ade20k_sem_seg_train"]),
    mapper=L(SemanticDatasetMapper)(
        is_train=True,
        augmentations=[
            L(T.ResizeScale)(
                min_scale=0.5,
                max_scale=2.0,
                target_short_edge=512,
                target_long_edge=2048,
            ),
            L(T.RandomCrop_CategoryAreaConstraint)(
                crop_type="absolute",
                crop_size=(512, 512),
                single_category_max_area=0.75,
                ignored_category=255,
            ),
            L(T.RandomFlip)(prob=0.5),
            L(RandomColorJitter)(),
            L(T.Pad)(
                shape=(512, 512),
                center=False,
                pad_value=128,
                seg_pad_value=255,
            ),
        ],
        image_format="RGB",
    ),
    total_batch_size=16,
    num_workers=2,
)

dataloader.test = L(build_detection_test_loader)(
    dataset=L(get_detection_dataset_dicts)(names=["ade20k_sem_seg_val"], filter_empty=False),
    mapper=L(SemanticDatasetMapper)(
        is_train=False,
        augmentations=[
            L(T.ResizeShortestEdge)(
                short_edge_length=512,
                max_size=2048,
            ),
        ],
        image_format="${...train.mapper.image_format}",
    ),
    batch_size=1,
    num_workers=4,
)
