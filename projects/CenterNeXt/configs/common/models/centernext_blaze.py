from overdrive.config import LazyCall as L
from overdrive.layers import ShapeSpec
from overdrive.modeling.backbone import ConvNeXt
from overdrive.modeling.loss import DistributionFocalLoss
from overdrive.modeling.loss import GIoULoss
from overdrive.modeling.loss import L1Loss
from overdrive.modeling.loss import QualityFocalLoss
from overdrive.modeling.matcher import FocalLossCost
from overdrive.modeling.matcher import GIoUCost
from overdrive.modeling.neck import CSPNeXtPAFPN
from overdrive.modeling.neck.channel_mapper import LastLevelConvs

from centernext.modeling.dense_head import CenterNeXtHead
from centernext.modeling.meta_arch import CenterNeXt
from ..data.constants import constants

model = L(CenterNeXt)(
    backbone=L(ConvNeXt.build)(
        name="ConvNeXt-Base",
        out_features=["stage3", "stage4", "stage5"],
        freeze_at=5,
    ),
    neck=L(CSPNeXtPAFPN.build)(
        name="CSPNeXtPAFPN-Large",
        input_shape={
            "stage3": ShapeSpec(channels=256, stride=8),
            "stage4": ShapeSpec(channels=512, stride=16),
            "stage5": ShapeSpec(channels=1024, stride=32),
        },
        in_features="${..backbone.out_features}",
        norm="BN",
        activation="SiLU",
        top_block=L(LastLevelConvs)(
            in_channels=256,
            out_channels=256,
            num_levels=2,
            norm="${..norm}",
            activation="${..activation}",
            in_feature="p5",
        ),
    ),
    box_head=L(CenterNeXtHead)(
        input_shape={
            "p3": ShapeSpec(channels=256, stride=8),
            "p4": ShapeSpec(channels=256, stride=16),
            "p5": ShapeSpec(channels=256, stride=32),
            "p6": ShapeSpec(channels=256, stride=64),
            "p7": ShapeSpec(channels=256, stride=128),
        },
        in_features=["p3", "p4", "p5", "p6", "p7"],
        num_classes=80,
        conv_dims=[256, 256, 256, 256],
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
