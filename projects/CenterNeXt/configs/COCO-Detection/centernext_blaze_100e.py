from functools import partial

from overdrive.config import LazyCall as L
from overdrive.config import instantiate
from overdrive.engine.hook import SwitchDataloaderHook

from centernext.model_zoo import get_config

model = get_config("common/models/centernext_blaze.py").model

dataloader = get_config("common/data/coco_detection.py").dataloader

optimizer = get_config("common/optim.py").AdamW

lr_multiplier = get_config("common/scheduler/coco_scheduler.py").lr_multiplier_100e

train = get_config("common/train.py").train
train.init_checkpoint = "third_party://DINOv3/ConvNeXt-Base"
train.output_dir = "./output/centernext_blaze_100e_coco_detection"
train.custom_hooks = [
    L(SwitchDataloaderHook)(
        switch_step=train.max_epoch - 20,
        dataloader_builder=partial(instantiate, dataloader.train2),
        by="epoch",
    ),
]
