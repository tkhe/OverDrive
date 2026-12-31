from overdrive.config import LazyCall as L
from overdrive.model_zoo import get_config
from overdrive.modeling.backbone import ResNeXt
from overdrive.modeling.loss import CrossEntropyLoss
from overdrive.modeling.meta_arch import ImageClassifier

constants = get_config("common/data/constants.py").constants

model = L(ImageClassifier)(
    backbone=L(ResNeXt.build)(
        name="ResNeXt-50-32x4d",
        out_features=["res5"],
        num_classes=1000,
    ),
    loss_cls=L(CrossEntropyLoss)(loss_weight=1.0),
    pixel_mean=constants.imagenet_rgb256_mean,
    pixel_std=constants.imagenet_rgb256_std,
)

dataloader = get_config("common/data/imagenet_1k_classification.py").dataloader

optimizer = get_config("common/optim.py").SGD
optimizer.lr = 0.1
optimizer.params.weight_decay_norm = None

lr_multiplier = get_config("common/scheduler/imagenet_scheduler.py").lr_multiplier_100e

train = get_config("common/train.py").train_epoch
train.max_epoch = lr_multiplier.end
train.log_period = 100
train.best_checkpointer.val_metric = "classification/top1"
train.output_dir = "./output/resnext50_32x4d_100e_imagenet_1k_classification"
