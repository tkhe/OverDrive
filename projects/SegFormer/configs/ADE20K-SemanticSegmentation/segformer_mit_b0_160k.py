from segformer.model_zoo import get_config

model = get_config("common/models/segformer.py").model

dataloader = get_config("common/data/ade20k_semantic_segmentation.py").dataloader

optimizer = get_config("common/optim.py").AdamW

lr_multiplier = get_config("common/scheduler/ade20k_scheduler.py").lr_multiplier_160k

train = get_config("common/train.py").train
train.output_dir = "./output/segformer_mit_b0_160k_ade20k_sem_seg"
train.init_checkpoint = "openmmlab://mmseg/ImageNet/MiT-B0"
