from mask2former.model_zoo import get_config

model = get_config("common/models/mask2former.py").model
model.mask_head.num_classes = 150
model.mask_head.loss_cls.weight = [1.0] * model.mask_head.num_classes + [0.1]
model.mask_head.instance_on = False
model.mask_head.semantic_on = True

dataloader = get_config("common/data/ade20k_semantic_segmentation.py").dataloader

optimizer = get_config("common/optim.py").AdamW

lr_multiplier = get_config("common/scheduler/ade20k_scheduler.py").lr_multiplier_160k

train = get_config("common/train.py").train
train.mode = "iteration"
train.max_iter = 160000
train.eval_period = 5000
train.best_checkpointer.val_metric = "sem_seg/mIoU"
train.output_dir = "./output/mask2former_resnet50_160k_ade20k_sem_seg"
train.init_checkpoint = "torchvision://ImageNet/ResNet-50"
