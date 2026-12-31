from .cascade_mask_rcnn_resnet50_fpn_1x import dataloader
from .cascade_mask_rcnn_resnet50_fpn_1x import lr_multiplier
from .cascade_mask_rcnn_resnet50_fpn_1x import model
from .cascade_mask_rcnn_resnet50_fpn_1x import optimizer
from .cascade_mask_rcnn_resnet50_fpn_1x import train

model.backbone.name = "ResNet-18"
model.neck.input_shape["res2"].channels = 64
model.neck.input_shape["res3"].channels = 128
model.neck.input_shape["res4"].channels = 256
model.neck.input_shape["res5"].channels = 512

train.init_checkpoint = "torchvision://ImageNet/ResNet-18"
train.output_dir = "./output/cascade_mask_rcnn_resnet18_fpn_1x_coco_instance_segmentation"
