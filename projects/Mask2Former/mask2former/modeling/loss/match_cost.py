import torch
import torch.nn.functional as F
from overdrive.modeling.matcher import MatchCost
from overdrive.structures import Instances

__all__ = [
    "MaskBCECost",
    "MaskDiceCost",
]


class MaskBCECost(MatchCost):
    """
    Pairwise mean BCE between query logits (Q, P) and sampled mask targets (G, P).
    """

    def __call__(self, pred_instances: Instances, gt_instances: Instances) -> torch.Tensor:
        with torch.autocast(device_type=pred_instances.pred_masks.device.type, enabled=False):
            logits = pred_instances.pred_masks.float()
            targets = gt_instances.gt_masks.float()
            # Factor the pointwise BCE into two matrix products to avoid a (Q, G, P) tensor.
            positive = F.binary_cross_entropy_with_logits(logits, torch.ones_like(logits), reduction="none")
            negative = F.binary_cross_entropy_with_logits(logits, torch.zeros_like(logits), reduction="none")
            cost = positive @ targets.t() + negative @ (1 - targets).t()
            return self.weight * (cost / logits.shape[1])


class MaskDiceCost(MatchCost):
    """
    Pairwise sigmoid Dice cost on points shared by all queries and targets in one image.
    """

    def __init__(self, weight: float = 1.0, eps: float = 1.0):
        super().__init__(weight)

        self.eps = eps

    def __call__(self, pred_instances: Instances, gt_instances: Instances) -> torch.Tensor:
        with torch.autocast(device_type=pred_instances.pred_masks.device.type, enabled=False):
            masks = pred_instances.pred_masks.float().sigmoid()
            targets = gt_instances.gt_masks.float()
            intersection = masks @ targets.t()
            total = masks.sum(1)[:, None] + targets.sum(1)[None, :]
            return self.weight * (1 - (2 * intersection + self.eps) / (total + self.eps))
