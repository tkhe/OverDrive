from overdrive.config import LazyCall as L
from overdrive.model_zoo import get_config
from overdrive.modeling.backbone import MobileNetV2
from overdrive.modeling.loss import CrossEntropyLoss
from overdrive.modeling.meta_arch import ImageClassifier
from overdrive.solver.param_scheduler import MultiStepParamScheduler

constants = get_config("common/data/constants.py").constants

model = L(ImageClassifier)(
    backbone=L(MobileNetV2.build)(
        name="MobileNet-V2-x1.0",
        out_features=["conv5"],
        num_classes=1000,
        dropout=0.0,
    ),
    loss_cls=L(CrossEntropyLoss)(loss_weight=1.0),
    pixel_mean=constants.imagenet_rgb256_mean,
    pixel_std=constants.imagenet_rgb256_std,
)

dataloader = get_config("common/data/imagenet_1k_classification.py").dataloader

optimizer = get_config("common/optim.py").SGD
optimizer.lr = 0.045
optimizer.weight_decay = 4e-5
optimizer.params.weight_decay_norm = None

lr_multiplier = L(MultiStepParamScheduler)(
    values=[0.98**epoch for epoch in range(300)],
    milestones=list(range(1, 300)),
    begin=0,
    end=300,
    by="epoch",
)

train = get_config("common/train.py").train_epoch
train.max_epoch = lr_multiplier.end
train.log_period = 100
train.best_checkpointer.val_metric = "classification/top1"
train.output_dir = "./output/mobilenetv2_x1_0_300e_imagenet_1k_classification"
