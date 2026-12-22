import torch
import torch.nn as nn
from overdrive.config import LazyCall as L
from overdrive.solver import get_default_optimizer_params
from overdrive.solver.optimizer.build import reduce_param_groups


def get_mask2former_optimizer_params(
    model: nn.Module,
    base_lr: float,
    backbone_multiplier: float,
    weight_decay_norm: float,
    weight_decay_embed: float,
):
    """
    Apply the backbone learning rate multiplier and separate decay for norms and embeddings.
    """
    params = get_default_optimizer_params(
        model,
        base_lr=base_lr,
        weight_decay_norm=weight_decay_norm,
        lr_factor_func=lambda name: backbone_multiplier if name.startswith("backbone.") else 1.0,
    )
    embeddings = [module.weight for module in model.modules() if isinstance(module, nn.Embedding) and module.weight.requires_grad]
    # Later groups override only the specified hyperparameters of matching tensors.
    params.append({"params": embeddings, "weight_decay": weight_decay_embed})
    return reduce_param_groups(params)


AdamW = L(torch.optim.AdamW)(
    params=L(get_mask2former_optimizer_params)(
        base_lr="${..lr}",
        backbone_multiplier=0.1,
        weight_decay_norm=0.0,
        weight_decay_embed=0.0,
    ),
    lr=1e-4,
    betas=(0.9, 0.999),
    weight_decay=0.05,
)
