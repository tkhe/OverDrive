import torch
from overdrive.config import LazyCall as L
from overdrive.solver import MuSGD as MuSGDOptimizer
from overdrive.solver import get_default_optimizer_params
from overdrive.solver import get_musgd_optimizer_params

AdamW = L(torch.optim.AdamW)(
    params=L(get_default_optimizer_params)(
        base_lr="${..lr}",
    ),
    lr=1e-4,
    betas=(0.9, 0.999),
    weight_decay=1e-4,
)

MuSGD = L(MuSGDOptimizer)(
    params=L(get_musgd_optimizer_params)(
        base_lr="${..lr}",
        weight_decay_norm=0,
    ),
    lr=0.02,
    momentum=0.9,
    weight_decay=1e-4,
    muon=0.5,
    sgd=0.5,
)
