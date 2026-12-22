from overdrive.config import LazyCall as L
from overdrive.layers import ShapeSpec
from overdrive.modeling.backbone import ResNet
from overdrive.modeling.loss import DistributionFocalLoss
from overdrive.modeling.loss import GIoULoss
from overdrive.modeling.loss import L1Loss
from overdrive.modeling.loss import QualityFocalLoss
from overdrive.modeling.matcher import FocalLossCost
from overdrive.modeling.matcher import GIoUCost
from overdrive.modeling.neck import FPN
from overdrive.modeling.neck.channel_mapper import LastLevelConvs

from centernext.modeling.dense_head import CenterNeXtHead
from centernext.modeling.meta_arch import CenterNeXt
from ..data.constants import constants

model = L(CenterNeXt)(
    backbone=L(ResNet.build)(
        name="ResNet-50",
        out_features=["res2", "res3", "res4", "res5"],
        freeze_at=0,
    ),
    neck=L(FPN)(
        input_shape={
            "res2": ShapeSpec(channels=256, stride=4),
            "res3": ShapeSpec(channels=512, stride=8),
            "res4": ShapeSpec(channels=1024, stride=16),
            "res5": ShapeSpec(channels=2048, stride=32),
        },
        in_features="${..backbone.out_features}",
        out_channels=128,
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
            "p2": ShapeSpec(channels=128, stride=4),
            "p3": ShapeSpec(channels=128, stride=8),
            "p4": ShapeSpec(channels=128, stride=16),
            "p5": ShapeSpec(channels=128, stride=32),
            "p6": ShapeSpec(channels=128, stride=64),
        },
        in_features=["p2", "p3", "p4", "p5", "p6"],
        num_classes=80,
        conv_dims=[128, 128],
        use_depthwise=False,
        kernel_size=3,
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
