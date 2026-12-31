from abc import ABC
from abc import abstractmethod

import torch
import torch.nn.functional as F

from overdrive.structures import BoxMode
from overdrive.structures import Instances
from overdrive.structures import pairwise_iou
from overdrive.structures.boxes import pairwise_intersection

__all__ = [
    "CrossEntropyCost",
    "FocalLossCost",
    "GIoUCost",
    "IoUCost",
    "L1Cost",
    "MatchCost",
]


class MatchCost(ABC):
    def __init__(self, weight: float = 1.0):
        self.weight = weight

    @abstractmethod
    def __call__(
        self,
        pred_instances: Instances,
        gt_instances: Instances,
    ):
        raise NotImplementedError


class L1Cost(MatchCost):
    def __init__(self, box_format: str = "xywh", weight: float = 1.0):
        super().__init__(weight)

        if box_format not in {"xyxy", "xywh"}:
            raise ValueError("Expected box_format in {'xyxy', 'xywh'}")

        self.box_format = box_format

    def __call__(self, pred_instances: Instances, gt_instances: Instances):
        pred_boxes = pred_instances.pred_boxes.tensor
        gt_boxes = gt_instances.gt_boxes.tensor

        if self.box_format == "xywh":
            pred_boxes = BoxMode.convert(pred_boxes, BoxMode.XYXY_ABS, BoxMode.CXCYWH_ABS)
            gt_boxes = BoxMode.convert(gt_boxes, BoxMode.XYXY_ABS, BoxMode.CXCYWH_ABS)

        h, w = gt_instances.image_size

        scale = gt_boxes.new_tensor([w, h, w, h]).unsqueeze(0)
        gt_boxes = gt_boxes / scale
        pred_boxes = pred_boxes / scale

        cost = torch.cdist(pred_boxes, gt_boxes, p=1)
        return self.weight * cost


class IoUCost(MatchCost):
    def __init__(self, weight: float = 1):
        super().__init__(weight)

    def __call__(self, pred_instances: Instances, gt_instances: Instances):
        pred_boxes = pred_instances.pred_boxes
        gt_boxes = gt_instances.gt_boxes

        ious = pairwise_iou(pred_boxes, gt_boxes)
        # The 1 is a constant that doesn't change the matching, so omitted.
        cost = -ious
        return self.weight * cost


class GIoUCost(MatchCost):
    def __init__(self, weight: float = 1):
        super().__init__(weight)

    def __call__(self, pred_instances: Instances, gt_instances: Instances):
        pred_boxes = pred_instances.pred_boxes
        gt_boxes = gt_instances.gt_boxes

        inter = pairwise_intersection(pred_boxes, gt_boxes)
        area1 = pred_boxes.area()
        area2 = gt_boxes.area()
        union = area1[:, None] + area2 - inter
        ious = torch.where(
            inter > 0,
            inter / union,
            torch.zeros(1, dtype=inter.dtype, device=inter.device),
        )
        lt = torch.min(pred_boxes.tensor[:, None, :2], gt_boxes.tensor[:, :2])
        rb = torch.max(pred_boxes.tensor[:, None, 2:], gt_boxes.tensor[:, 2:])
        wh = (rb - lt).clamp(min=0)
        area = wh[:, :, 0] * wh[:, :, 1]
        gious = ious - (area - union) / (area + 1e-7)

        cost = -gious

        return self.weight * cost


class CrossEntropyCost(MatchCost):
    def __init__(self, weight: float = 1):
        super().__init__(weight)

    def __call__(self, pred_instances: Instances, gt_instances: Instances):
        pred_scores = pred_instances.pred_scores
        gt_classes = gt_instances.gt_classes

        pred_scores = pred_scores.softmax(-1)
        cost = -pred_scores[:, gt_classes]

        return self.weight * cost


class FocalLossCost(MatchCost):
    def __init__(
        self,
        alpha: float = 0.25,
        gamma: float = 2.0,
        weight: float = 1,
    ):
        super().__init__(weight)

        self.alpha = alpha
        self.gamma = gamma

    def __call__(self, pred_instances: Instances, gt_instances: Instances):
        pred_scores = pred_instances.pred_scores.sigmoid()
        gt_classes = gt_instances.gt_classes

        neg_cost = (1 - self.alpha) * (pred_scores**self.gamma) * (-(1 - pred_scores + 1e-8).log())
        pos_cost = self.alpha * ((1 - pred_scores) ** self.gamma) * (-(pred_scores + 1e-8).log())
        cost = pos_cost[:, gt_classes] - neg_cost[:, gt_classes]

        return self.weight * cost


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
