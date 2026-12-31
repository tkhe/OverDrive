from overdrive.config import LazyCall as L
from overdrive.layers import ShapeSpec
from overdrive.modeling.backbone import ResNet
from overdrive.modeling.loss import BCEWithLogitsLoss
from overdrive.modeling.loss import CrossEntropyLoss
from overdrive.modeling.loss import SigmoidDiceLoss
from overdrive.modeling.matcher import CrossEntropyCost
from overdrive.modeling.matcher import HungarianMatcher
from overdrive.modeling.neck import ChannelMapper

from mask2former.model_zoo import get_config
from mask2former.modeling.dense_head import Mask2FormerHead
from mask2former.modeling.loss import MaskBCECost
from mask2former.modeling.loss import MaskDiceCost
from mask2former.modeling.meta_arch import Mask2Former
from mask2former.modeling.transformer import Mask2FormerTransformer
from mask2former.modeling.transformer import Mask2FormerTransformerDecoder
from mask2former.modeling.transformer import Mask2FormerTransformerEncoder

constants = get_config("common/data/constants.py").constants

model = L(Mask2Former)(
    backbone=L(ResNet.build)(
        name="ResNet-50",
        out_features=["res2", "res3", "res4", "res5"],
        norm="FrozenBN",
        freeze_at=0,
        stride_in_1x1=False,
    ),
    neck=L(ChannelMapper)(
        input_shape={
            "res2": L(ShapeSpec)(channels=256, stride=4),
            "res3": L(ShapeSpec)(channels=512, stride=8),
            "res4": L(ShapeSpec)(channels=1024, stride=16),
            "res5": L(ShapeSpec)(channels=2048, stride=32),
        },
        in_features="${..backbone.out_features}",
        out_channels=256,
        kernel_size=1,
        norm="GN",
        activation=None,
    ),
    transformer=L(Mask2FormerTransformer)(
        encoder=L(Mask2FormerTransformerEncoder)(
            in_features=["p2", "p3", "p4", "p5"],
            num_layers=6,
            embed_dim=256,
            num_heads=8,
            num_levels=3,
            num_points=4,
            attn_dropout=0.0,
            feedforward_channels=1024,
            ffn_dropout=0.0,
            mask_dim=256,
        ),
        decoder=L(Mask2FormerTransformerDecoder)(
            num_layers=9,
            embed_dim=256,
            num_heads=8,
            num_levels=3,
            num_queries=100,
            attn_dropout=0.0,
            feedforward_channels=2048,
            ffn_dropout=0.0,
        ),
    ),
    mask_head=L(Mask2FormerHead)(
        num_classes=80,
        embed_dim=256,
        mask_dim=256,
        matcher=L(HungarianMatcher)(
            match_costs=[
                L(CrossEntropyCost)(weight=2.0),
                L(MaskBCECost)(weight=5.0),
                L(MaskDiceCost)(weight=5.0),
            ],
        ),
        loss_cls=L(CrossEntropyLoss)(
            weight=[1.0] * 80 + [0.1],
            reduction="mean",
            loss_weight=2.0,
        ),
        loss_mask=L(BCEWithLogitsLoss)(
            reduction="sum",
            loss_weight=5.0,
        ),
        loss_dice=L(SigmoidDiceLoss)(
            reduction="sum",
            eps=1.0,
            loss_weight=5.0,
        ),
        use_auxiliary_loss=True,
        num_points=12544,
        oversample_ratio=3.0,
        importance_sample_ratio=0.75,
        instance_on=True,
        semantic_on=False,
        panoptic_on=False,
        test_score_threshold=0.0,
        max_detections_per_image=100,
        object_mask_threshold=0.8,
        overlap_threshold=0.8,
    ),
    pixel_mean=constants.imagenet_rgb256_mean,
    pixel_std=constants.imagenet_rgb256_std,
)
