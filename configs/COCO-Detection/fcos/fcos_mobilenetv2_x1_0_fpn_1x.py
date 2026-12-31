from overdrive.config import LazyCall as L
from overdrive.layers import ShapeSpec
from overdrive.modeling.backbone import MobileNetV2
from .fcos_resnet50_fpn_1x import dataloader
from .fcos_resnet50_fpn_1x import lr_multiplier
from .fcos_resnet50_fpn_1x import model
from .fcos_resnet50_fpn_1x import optimizer
from .fcos_resnet50_fpn_1x import train

model.backbone = L(MobileNetV2.build)(
    name="MobileNet-V2-x1.0",
    norm="BN",
    out_features=["stage3", "stage4", "stage5"],
    freeze_at=0,
)
model.neck.input_shape = {
    "stage3": L(ShapeSpec)(channels=32, stride=8),
    "stage4": L(ShapeSpec)(channels=96, stride=16),
    "stage5": L(ShapeSpec)(channels=320, stride=32),
}
model.neck.out_channels = 96
model.box_head.input_shape["p3"].channels = 96
model.box_head.input_shape["p4"].channels = 96
model.box_head.input_shape["p5"].channels = 96
model.box_head.input_shape["p6"].channels = 96
model.box_head.input_shape["p7"].channels = 96
model.box_head.conv_dims = [96, 96]

train.init_checkpoint = "torchvision://ImageNet/MobileNet-V2-x1.0"
train.output_dir = "./output/fcos_mobilenetv2_x1_0_fpn_1x_coco_detection"
