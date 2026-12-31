from overdrive.config import LazyCall as L
from overdrive.layers import ShapeSpec
from overdrive.modeling.loss import CrossEntropyLoss

from segformer.model_zoo import get_config
from segformer.modeling.backbone import MiT
from segformer.modeling.meta_arch import SegFormer
from segformer.modeling.sem_seg_head import SegFormerHead

constants = get_config("common/data/constants.py").constants

model = L(SegFormer)(
    backbone=L(MiT.build)(
        name="MiT-B0",
        out_features=["stage2", "stage3", "stage4", "stage5"],
        drop_path_rate=0.1,
        freeze_at=0,
    ),
    sem_seg_head=L(SegFormerHead)(
        input_shape={
            "stage2": L(ShapeSpec)(channels=32, stride=4),
            "stage3": L(ShapeSpec)(channels=64, stride=8),
            "stage4": L(ShapeSpec)(channels=160, stride=16),
            "stage5": L(ShapeSpec)(channels=256, stride=32),
        },
        in_features="${..backbone.out_features}",
        num_classes=150,
        channels=256,
        dropout=0.1,
        ignore_index=255,
        norm="SyncBN",
        activation="ReLU",
        loss_sem_seg=L(CrossEntropyLoss)(
            loss_weight=1.0,
            reduction="mean",
            ignore_index=255,
        ),
        align_corners=False,
    ),
    pixel_mean=constants.imagenet_rgb256_mean,
    pixel_std=constants.imagenet_rgb256_std,
)
