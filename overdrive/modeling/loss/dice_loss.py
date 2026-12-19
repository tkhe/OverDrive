import math

import torch
import torch.nn as nn

__all__ = [
    "SigmoidDiceLoss",
    "SoftmaxDiceLoss",
]


class SigmoidDiceLoss(nn.Module):
    """
    Compute one Dice loss per sample over all non-batch dimensions.

    Logits and binary or soft targets must have the same shape (N, *),
    e.g. (N, P), (N, H, W) or (N, C, H, W). With reduction="none" the
    result has shape (N,).
    """

    def __init__(self, reduction: str = "mean", loss_weight: float = 1.0, eps: float = 1e-3):
        super().__init__()

        if reduction not in ("none", "mean", "sum"):
            raise ValueError(f"Expected reduction to be 'none', 'mean' or 'sum', got {reduction!r}")

        if not math.isfinite(eps) or eps <= 0:
            raise ValueError(f"Expected a finite positive eps, got {eps}")

        self.reduction = reduction
        self.loss_weight = loss_weight
        self.eps = eps

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if inputs.ndim < 2 or inputs.shape != targets.shape:
            raise ValueError("Sigmoid Dice loss expects logits and targets of the same shape (N, *)")

        # Activate and accumulate in FP32 to avoid overflowing on large masks.
        if inputs.dtype in (torch.float16, torch.bfloat16):
            inputs = inputs.float()

        probabilities = inputs.sigmoid().flatten(1)
        targets = targets.to(dtype=probabilities.dtype).flatten(1)
        intersection = (probabilities * targets).sum(dim=1)
        total = probabilities.sum(dim=1) + targets.sum(dim=1)
        loss = 1 - (2 * intersection + self.eps) / (total + self.eps)

        if self.reduction == "mean":
            loss = loss.sum() / max(loss.numel(), 1)
        elif self.reduction == "sum":
            loss = loss.sum()
        return self.loss_weight * loss


class SoftmaxDiceLoss(nn.Module):
    """
    Compute naive Dice loss per class and average over the classes present
    in each sample's ground truth.

    Logits have shape (N, C, *) with C >= 2 and at least one dimension after C.
    Integer labels (N, *) exclude ignored positions from all sums. One-hot or
    soft targets (N, C, *) use all positions. A class is present if its target
    sum is positive. Samples with no present classes contribute zero loss and
    are excluded from the mean. With reduction="none" the result has shape (N,).

    NOTE
        With softmax and one-hot labels, summing over classes before computing
        naive Dice fixes the denominator at twice the number of valid positions
        plus eps. Up to smoothing, the loss then reduces to the mean of
        1 - p(true class). Computing Dice per class gives each present class
        equal weight regardless of how many positions it occupies.
    """

    def __init__(
        self,
        reduction: str = "mean",
        loss_weight: float = 1.0,
        ignore_index: int | None = 255,
        eps: float = 1e-3,
    ):
        super().__init__()

        if reduction not in ("none", "mean", "sum"):
            raise ValueError(f"Expected reduction to be 'none', 'mean' or 'sum', got {reduction!r}")

        if not math.isfinite(eps) or eps <= 0:
            raise ValueError(f"Expected a finite positive eps, got {eps}")

        self.reduction = reduction
        self.loss_weight = loss_weight
        self.ignore_index = ignore_index
        self.eps = eps

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        if inputs.ndim < 3 or inputs.shape[1] < 2:
            raise ValueError("Softmax Dice loss expects logits of shape (N, C, *) with at least 3 dimensions and C >= 2")

        if inputs.dtype in (torch.float16, torch.bfloat16):
            inputs = inputs.float()

        probabilities = inputs.softmax(dim=1).flatten(2)
        ignored = None
        if targets.shape == inputs.shape:
            targets = targets.to(dtype=probabilities.dtype).flatten(2)
            intersection = (probabilities * targets).sum(dim=2)
            target_sum = targets.sum(dim=2)
        else:
            if targets.shape != inputs.shape[:1] + inputs.shape[2:]:
                raise ValueError("Expected integer labels (N, *) or encoded targets (N, C, *) matching the logits")

            labels = targets.long().flatten(1).unsqueeze(1)
            one_hot = torch.zeros_like(probabilities, dtype=torch.bool)
            if self.ignore_index is None:
                one_hot.scatter_(1, labels, True)
            else:
                ignored = labels == self.ignore_index
                one_hot.scatter_(1, labels.masked_fill(ignored, 0), ~ignored)

            intersection = torch.where(one_hot, probabilities, 0.0).sum(dim=2)
            target_sum = one_hot.sum(dim=2, dtype=probabilities.dtype)

        if ignored is not None:
            # Mask the denominator after reducing the intersection to limit peak memory.
            probabilities = torch.where(ignored, 0.0, probabilities)
        total = probabilities.sum(dim=2) + target_sum
        loss = 1 - (2 * intersection + self.eps) / (total + self.eps)
        present = target_sum > 0
        num_present = present.sum(dim=1)
        loss = loss.masked_fill(~present, 0).sum(dim=1) / num_present.clamp_min(1)

        if self.reduction == "mean":
            loss = loss.sum() / (num_present > 0).sum().clamp_min(1)
        elif self.reduction == "sum":
            loss = loss.sum()
        return self.loss_weight * loss
