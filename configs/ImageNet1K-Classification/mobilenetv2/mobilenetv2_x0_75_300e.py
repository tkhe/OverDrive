from .mobilenetv2_x1_0_300e import dataloader
from .mobilenetv2_x1_0_300e import lr_multiplier
from .mobilenetv2_x1_0_300e import model
from .mobilenetv2_x1_0_300e import optimizer
from .mobilenetv2_x1_0_300e import train

model.backbone.name = "MobileNet-V2-x0.75"

train.output_dir = "./output/mobilenetv2_x0_75_300e_imagenet_1k_classification"
