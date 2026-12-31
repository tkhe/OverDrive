import torch.nn as nn
from overdrive.solver import get_default_optimizer_params

__all__ = ["get_segformer_optimizer_params"]


def get_segformer_optimizer_params(
    model: nn.Module,
    base_lr: float,
    head_multiplier: float,
    weight_decay_norm: float,
):
    """
    Apply the segmentation head learning rate multiplier and separate decay for norms.
    """
    return get_default_optimizer_params(
        model,
        base_lr=base_lr,
        weight_decay_norm=weight_decay_norm,
        lr_factor_func=lambda name: head_multiplier if name.startswith("sem_seg_head.") else 1.0,
    )
