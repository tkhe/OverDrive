from .segformer_mit_b1_160k import dataloader
from .segformer_mit_b1_160k import lr_multiplier
from .segformer_mit_b1_160k import model
from .segformer_mit_b1_160k import optimizer
from .segformer_mit_b1_160k import train

model.backbone.name = "MiT-B2"

train.output_dir = "./output/segformer_mit_b2_160k_ade20k_sem_seg"
train.init_checkpoint = "openmmlab://mmseg/ImageNet/MiT-B2"
