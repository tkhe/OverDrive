from .resnet50_100e import dataloader
from .resnet50_100e import lr_multiplier
from .resnet50_100e import model
from .resnet50_100e import optimizer
from .resnet50_100e import train

model.backbone.name = "ResNet-18"

train.output_dir = "./output/resnet18_100e_imagenet_1k_classification"
