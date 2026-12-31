from .resnext50_32x4d_100e import dataloader
from .resnext50_32x4d_100e import lr_multiplier
from .resnext50_32x4d_100e import model
from .resnext50_32x4d_100e import optimizer
from .resnext50_32x4d_100e import train

model.backbone.name = "ResNeXt-101-64x4d"

train.output_dir = "./output/resnext101_64x4d_100e_imagenet_1k_classification"
