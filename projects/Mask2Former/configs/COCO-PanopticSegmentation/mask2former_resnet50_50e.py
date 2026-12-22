from overdrive.data.catalog import MetadataCatalog

from mask2former.model_zoo import get_config

model = get_config("common/models/mask2former.py").model
model.mask_head.num_classes = 133
model.mask_head.loss_cls.weight = [1.0] * model.mask_head.num_classes + [0.1]
model.mask_head.instance_on = False
model.mask_head.panoptic_on = True

dataloader = get_config("common/data/coco_panoptic_segmentation.py").dataloader
model.mask_head.thing_class_ids = list(MetadataCatalog.get(dataloader.train.dataset.names[0]).thing_dataset_id_to_contiguous_id.values())

optimizer = get_config("common/optim.py").AdamW

lr_multiplier = get_config("common/scheduler/coco_scheduler.py").lr_multiplier_50e

train = get_config("common/train.py").train
train.max_epoch = 50
train.best_checkpointer.val_metric = "panoptic_seg/PQ"
train.output_dir = "./output/mask2former_resnet50_50e_coco_panoptic_segmentation"
train.init_checkpoint = "torchvision://ImageNet/ResNet-50"
