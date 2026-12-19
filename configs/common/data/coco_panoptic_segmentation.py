from overdrive.config import LazyCall as L
from overdrive.data import PanopticDatasetMapper
from overdrive.data.utils import get_panoptic_metadata
from .coco_detection import dataloader

dataloader.train.dataset.names = ["coco_2017_train_panoptic"]
dataloader.train.dataset.filter_empty = False
dataloader.train.mapper._target_ = PanopticDatasetMapper
dataloader.train.mapper.metadata = L(get_panoptic_metadata)(dataset_names="${...dataset.names}")

dataloader.test.dataset.names = ["coco_2017_val_panoptic"]
dataloader.test.mapper._target_ = PanopticDatasetMapper
dataloader.test.mapper.metadata = L(get_panoptic_metadata)(dataset_names="${...dataset.names}")
