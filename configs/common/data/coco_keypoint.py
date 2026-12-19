from overdrive.config import LazyCall as L
from overdrive.data.utils import create_keypoint_hflip_indices
from .coco_detection import dataloader

dataloader.train.dataset.min_keypoints = 1
dataloader.train.dataset.names = ["keypoints_coco_2017_train"]
dataloader.train.mapper.use_keypoint = True
dataloader.train.mapper.keypoint_hflip_indices = L(create_keypoint_hflip_indices)(dataset_names="${...dataset.names}")

dataloader.test.dataset.names = ["keypoints_coco_2017_val"]
