from .segformer_mit_b0_160k import dataloader
from .segformer_mit_b0_160k import lr_multiplier
from .segformer_mit_b0_160k import model
from .segformer_mit_b0_160k import optimizer
from .segformer_mit_b0_160k import train

model.backbone.name = "MiT-B1"
model.sem_seg_head.input_shape["stage2"].channels = 64
model.sem_seg_head.input_shape["stage3"].channels = 128
model.sem_seg_head.input_shape["stage4"].channels = 320
model.sem_seg_head.input_shape["stage5"].channels = 512

train.output_dir = "./output/segformer_mit_b1_160k_ade20k_sem_seg"
train.init_checkpoint = "openmmlab://mmseg/ImageNet/MiT-B1"
