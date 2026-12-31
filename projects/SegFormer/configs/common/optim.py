import torch
from overdrive.config import LazyCall as L

from segformer.solver import get_segformer_optimizer_params

AdamW = L(torch.optim.AdamW)(
    params=L(get_segformer_optimizer_params)(
        base_lr="${..lr}",
        head_multiplier=10.0,
        weight_decay_norm=0.0,
    ),
    lr=6e-5,
    betas=(0.9, 0.999),
    weight_decay=0.01,
)
