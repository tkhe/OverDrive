from mask2former.model_zoo import get_config

model = get_config("common/models/mask2former.py").model

dataloader = get_config("common/data/coco_instance_segmentation.py").dataloader

optimizer = get_config("common/optim.py").AdamW

lr_multiplier = get_config("common/scheduler/coco_scheduler.py").lr_multiplier_50e

train = get_config("common/train.py").train
train.max_epoch = 50
train.output_dir = "./output/mask2former_resnet50_50e_coco_instance_segmentation"
train.init_checkpoint = "torchvision://ImageNet/ResNet-50"
