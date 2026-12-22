from overdrive.config import LazyCall as L
from overdrive.layers import ShapeSpec
from overdrive.modeling.backbone import MobileNetV3
from overdrive.modeling.loss import DistributionFocalLoss
from overdrive.modeling.loss import GIoULoss
from overdrive.modeling.loss import L1Loss
from overdrive.modeling.loss import QualityFocalLoss
from overdrive.modeling.matcher import FocalLossCost
from overdrive.modeling.matcher import GIoUCost
from overdrive.modeling.neck import GhostPAN
from overdrive.modeling.neck.channel_mapper import LastLevelConvs

from centernext.modeling.dense_head import CenterNeXtHead
from centernext.modeling.meta_arch import CenterNeXt
from ..data.constants import constants

model = L(CenterNeXt)(
    backbone=L(MobileNetV3.build)(
        name="MobileNet-V3-Large-x1.0",
        out_features=["stage2", "stage3", "stage4", "stage5"],
        freeze_at=0,
    ),
    neck=L(GhostPAN)(
        input_shape={
            "stage2": ShapeSpec(channels=24, stride=4),
            "stage3": ShapeSpec(channels=40, stride=8),
            "stage4": ShapeSpec(channels=112, stride=16),
            "stage5": ShapeSpec(channels=160, stride=32),
        },
        in_features="${..backbone.out_features}",
        out_channels=96,
        use_depthwise=True,
        kernel_size=5,
        norm="BN",
        activation="ReLU",
        top_block=L(LastLevelConvs)(
            in_channels="${..out_channels}",
            out_channels="${..out_channels}",
            num_levels=1,
            norm="${..norm}",
            activation="${..activation}",
            in_feature="p5",
        ),
    ),
    box_head=L(CenterNeXtHead)(
        input_shape={
            "p2": ShapeSpec(channels=96, stride=4),
            "p3": ShapeSpec(channels=96, stride=8),
            "p4": ShapeSpec(channels=96, stride=16),
            "p5": ShapeSpec(channels=96, stride=32),
            "p6": ShapeSpec(channels=96, stride=64),
        },
        in_features=["p2", "p3", "p4", "p5", "p6"],
        num_classes=80,
        conv_dims=[96, 96],
        use_depthwise=True,
        kernel_size=5,
        norm="${..neck.norm}",
        activation="${..neck.activation}",
        match_costs=[
            L(FocalLossCost)(weight=1.0),
            L(GIoUCost)(weight=1.0),
        ],
        loss_heatmap=L(QualityFocalLoss)(
            beta=2.0,
            reduction="sum",
            loss_weight=1.0,
        ),
        loss_wh=L(DistributionFocalLoss)(
            reduction="sum",
            loss_weight=0.25,
        ),
        loss_offset=L(L1Loss)(
            reduction="sum",
            loss_weight=1.0,
        ),
        loss_iou=L(GIoULoss)(
            reduction="sum",
            loss_weight=2.0,
        ),
        reg_max=16,
        test_score_threshold=0.05,
        test_topk=1000,
        nms_cfg={
            "nms_threshold": 0.5,
            "class_agnostic": False,
        },
        max_detections_per_image=100,
    ),
    pixel_mean=constants.imagenet_rgb256_mean,
    pixel_std=constants.imagenet_rgb256_std,
)
