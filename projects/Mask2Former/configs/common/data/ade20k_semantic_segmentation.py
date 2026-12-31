from omegaconf import OmegaConf
from overdrive.config import LazyCall as L
from overdrive.data import SemanticDatasetMapper
from overdrive.data import build_detection_test_loader
from overdrive.data import build_detection_train_loader
from overdrive.data import get_detection_dataset_dicts
from overdrive.data import transforms as T

from mask2former.data.transforms import RandomColorJitter

dataloader = OmegaConf.create()

dataloader.train = L(build_detection_train_loader)(
    dataset=L(get_detection_dataset_dicts)(names=["ade20k_sem_seg_train"]),
    mapper=L(SemanticDatasetMapper)(
        is_train=True,
        augmentations=[
            L(T.ResizeShortestEdge)(
                short_edge_length=(256, 307, 358, 409, 460, 512, 563, 614, 665, 716, 768, 819, 870, 921, 972, 1024),
                max_size=2048,
                sample_style="choice",
            ),
            L(T.RandomCrop_CategoryAreaConstraint)(
                crop_type="absolute",
                crop_size=(512, 512),
                single_category_max_area=1.0,
                ignored_category=255,
            ),
            L(RandomColorJitter)(),
            L(T.RandomFlip)(prob=0.5),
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
    num_workers=4,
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
