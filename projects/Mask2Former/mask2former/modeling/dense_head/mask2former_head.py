import torch
import torch.nn as nn
import torch.nn.functional as F
from overdrive.data.transforms import Transform
from overdrive.layers import get_activation
from overdrive.modeling.dense_head import DenseHead
from overdrive.modeling.matcher import Matcher
from overdrive.modeling.postprocessing import sem_seg_postprocess
from overdrive.structures import BitMasks
from overdrive.structures import Boxes
from overdrive.structures import Instances
from overdrive.utils.comm import reduce_mean

__all__ = ["Mask2FormerHead"]


class FFN(nn.Module):
    """
    Three-layer mask embedding branch shared by all decoder stages.
    """

    def __init__(self, embed_dim, mask_dim, activation):
        super().__init__()

        self.fc1 = nn.Linear(embed_dim, embed_dim)
        self.fc2 = nn.Linear(embed_dim, embed_dim)
        self.fc3 = nn.Linear(embed_dim, mask_dim)
        self.activation = get_activation(activation)

    def forward(self, x):
        return self.fc3(self.activation(self.fc2(self.activation(self.fc1(x)))))


class Mask2FormerHead(DenseHead):
    """
    Shared prediction branches and point-based supervision for Mask2Former.

    Pass contiguous thing class IDs for datasets containing both things and
    stuff. By default all foreground classes are things.
    """

    def __init__(
        self,
        *,
        num_classes: int,
        embed_dim: int = 256,
        mask_dim: int = 256,
        activation: str | dict = "ReLU",
        matcher: Matcher,
        loss_cls: nn.Module,
        loss_mask: nn.Module,
        loss_dice: nn.Module,
        use_auxiliary_loss: bool = True,
        num_points: int = 12544,
        oversample_ratio: float = 3.0,
        importance_sample_ratio: float = 0.75,
        instance_on: bool = True,
        semantic_on: bool = False,
        panoptic_on: bool = False,
        thing_class_ids: list[int] | None = None,
        test_score_threshold: float = 0.0,
        max_detections_per_image: int = 100,
        object_mask_threshold: float = 0.8,
        overlap_threshold: float = 0.8,
    ):
        super().__init__()

        if num_classes < 1 or num_points < 1:
            raise ValueError("num_classes and num_points must be positive")

        if oversample_ratio < 1 or not 0 <= importance_sample_ratio <= 1:
            raise ValueError("oversample_ratio must be at least 1 and importance_sample_ratio must be in [0, 1]")

        self.num_classes = num_classes

        self.num_points = num_points
        self.use_auxiliary_loss = use_auxiliary_loss
        self.oversample_ratio = oversample_ratio
        self.importance_sample_ratio = importance_sample_ratio

        self.instance_on = instance_on
        self.semantic_on = semantic_on
        self.panoptic_on = panoptic_on
        self.test_score_threshold = test_score_threshold
        self.max_detections_per_image = max_detections_per_image
        self.object_mask_threshold = object_mask_threshold
        self.overlap_threshold = overlap_threshold

        self.cls_embed = nn.Linear(embed_dim, num_classes + 1)
        self.mask_embed = FFN(embed_dim, mask_dim, activation)

        self.matcher = matcher

        self.loss_cls = loss_cls
        self.loss_mask = loss_mask
        self.loss_dice = loss_dice

        is_thing = torch.ones(num_classes, dtype=torch.bool)
        if thing_class_ids is not None:
            if any(idx < 0 or idx >= num_classes for idx in thing_class_ids):
                raise ValueError("thing_class_ids must be foreground class indices")
            is_thing.fill_(False)
            is_thing[list(thing_class_ids)] = True

        self.register_buffer("is_thing", is_thing, persistent=False)

    def init_weights(self):
        self.cls_embed.reset_parameters()
        self.mask_embed.fc1.reset_parameters()
        self.mask_embed.fc2.reset_parameters()
        self.mask_embed.fc3.reset_parameters()

    def forward(self, hidden_states: torch.Tensor, mask_preds: list[torch.Tensor]):
        # The decoder already applied mask_embed to these same normalized queries.
        return self.cls_embed(hidden_states), mask_preds

    def loss(
        self,
        all_layers_cls_scores: torch.Tensor,
        all_layers_mask_preds: list[torch.Tensor],
        gt_instances: list[Instances],
    ):
        losses = {}

        cls_scores = all_layers_cls_scores[-1]
        mask_preds = all_layers_mask_preds[-1]
        gt_labels, point_coords, mask_targets = self.get_ground_truth(cls_scores, mask_preds, gt_instances)
        loss_cls, loss_mask, loss_dice = self.calculate_loss(cls_scores, mask_preds, gt_labels, point_coords, mask_targets)
        losses["loss_cls"] = loss_cls
        losses["loss_mask"] = loss_mask
        losses["loss_dice"] = loss_dice

        if self.use_auxiliary_loss:
            for idx in range(len(all_layers_cls_scores) - 1):
                cls_scores = all_layers_cls_scores[idx]
                mask_preds = all_layers_mask_preds[idx]
                gt_labels, point_coords, mask_targets = self.get_ground_truth(cls_scores, mask_preds, gt_instances)
                loss_cls, loss_mask, loss_dice = self.calculate_loss(cls_scores, mask_preds, gt_labels, point_coords, mask_targets)
                losses[f"aux.{idx}.loss_cls"] = loss_cls
                losses[f"aux.{idx}.loss_mask"] = loss_mask
                losses[f"aux.{idx}.loss_dice"] = loss_dice

        return losses

    def calculate_loss(self, cls_scores, mask_preds, gt_labels, point_coords, mask_targets):
        pos_mask = gt_labels < self.num_classes
        num_pos = reduce_mean(pos_mask.sum().float()).clamp(min=1)

        loss_cls = self.loss_cls(cls_scores.flatten(0, 1).float(), gt_labels.flatten())
        mask_preds = mask_preds[pos_mask].float()
        if mask_preds.shape[0] == 0:
            # Keep the mask branch in the graph even on ranks with no matches.
            return loss_cls, mask_preds.sum(), mask_preds.sum()

        point_logits = F.grid_sample(mask_preds[:, None], point_coords, align_corners=False)[:, 0, :, 0]
        loss_mask = self.loss_mask(point_logits, mask_targets) / (num_pos * self.num_points)
        loss_dice = self.loss_dice(point_logits, mask_targets) / num_pos
        return loss_cls, loss_mask, loss_dice

    @torch.no_grad()
    def get_ground_truth(
        self,
        cls_scores: torch.Tensor,
        mask_preds: torch.Tensor,
        gt_instances: list[Instances],
    ):
        """
        Match one stage against masks padded to the input batch size. Return labels
        for all queries, then grids in [-1, 1] and targets in positive query order.
        """
        gt_labels = cls_scores.new_full(cls_scores.shape[:2], self.num_classes, dtype=torch.long)
        matched_masks = []
        for i, (cls_score, mask_pred, gt_per_image) in enumerate(zip(cls_scores, mask_preds, gt_instances, strict=True)):
            if len(gt_per_image) == 0:
                continue

            gt_masks = gt_per_image.gt_masks
            if isinstance(gt_masks, BitMasks):
                gt_masks = gt_masks.tensor

            # Use masks as channels so every query and GT is evaluated on the same random grid.
            grid = torch.rand(1, self.num_points, 1, 2, device=mask_pred.device) * 2 - 1
            pred_points = F.grid_sample(mask_pred[None].float(), grid, align_corners=False)[0, :, :, 0]
            gt_points = F.grid_sample(gt_masks[None].float(), grid, align_corners=False)[0, :, :, 0]
            pred_instances = Instances(gt_per_image.image_size, pred_scores=cls_score.float(), pred_masks=pred_points)
            sampled_gt = Instances(gt_per_image.image_size, gt_classes=gt_per_image.gt_classes, gt_masks=gt_points)
            matched_idxs, matched_labels = self.matcher.match(pred_instances, sampled_gt)

            pos_mask = matched_labels > 0
            target_idxs = matched_idxs[pos_mask]
            gt_labels[i, pos_mask] = gt_per_image.gt_classes[target_idxs]
            matched_masks.append(gt_masks[target_idxs])

        pos_preds = mask_preds[gt_labels < self.num_classes].float()
        num_pos = pos_preds.shape[0]
        if num_pos == 0:
            return gt_labels, pos_preds.new_empty((0, self.num_points, 1, 2)), pos_preds.new_empty((0, self.num_points))

        # Estimate uncertainty after interpolation so that a zero crossing between pixels is sampled.
        num_candidates = int(self.num_points * self.oversample_ratio)
        num_uncertain = int(self.num_points * self.importance_sample_ratio)
        candidates = torch.rand(num_pos, num_candidates, 2, device=mask_preds.device) * 2 - 1
        logits = F.grid_sample(pos_preds[:, None], candidates.unsqueeze(2), align_corners=False)[:, 0, :, 0]
        indices = (-logits.abs()).topk(num_uncertain, dim=1).indices
        uncertain = candidates.gather(1, indices.unsqueeze(-1).expand(-1, -1, 2))
        random_points = torch.rand(num_pos, self.num_points - num_uncertain, 2, device=mask_preds.device) * 2 - 1
        point_coords = torch.cat((uncertain, random_points), dim=1).unsqueeze(2)
        targets = torch.cat(matched_masks).float()
        mask_targets = F.grid_sample(targets[:, None], point_coords, align_corners=False)[:, 0, :, 0]
        return gt_labels, point_coords, mask_targets

    @torch.no_grad()
    def inference(
        self,
        cls_scores: torch.Tensor,
        mask_preds: list[torch.Tensor],
        image_sizes: list[tuple[int, int]],
        padded_size: tuple[int, int],
        output_sizes: list[tuple[int, int]] | None = None,
        transforms: list[Transform | None] | None = None,
    ):
        """
        Restore final logits from the padded batch to each requested output size.
        image_sizes are the valid (height, width) pairs before batch padding.
        """
        if output_sizes is None:
            output_sizes = image_sizes
        if transforms is None:
            transforms = [None] * len(image_sizes)

        results = []
        for cls_score, mask_pred, image_size, output_size, transform in zip(cls_scores[-1], mask_preds[-1], image_sizes, output_sizes, transforms, strict=True):
            mask_pred = F.interpolate(mask_pred[None].float(), size=padded_size, mode="bilinear", align_corners=False)[0]
            mask_pred = sem_seg_postprocess(mask_pred, image_size, *output_size, transforms=transform)
            results.append(self.inference_single_image(cls_score, mask_pred, output_size))
        return results

    def inference_single_image(self, cls_score, mask_pred, image_size):
        results = {}
        class_probs = cls_score.float().softmax(dim=-1)
        mask_probs = mask_pred.float().sigmoid()

        if self.semantic_on:
            results["sem_seg"] = torch.einsum("qc,qhw->chw", class_probs[:, :-1], mask_probs)

        if self.instance_on:
            scores = class_probs[:, :-1].flatten()
            scores, indices = scores.topk(min(self.max_detections_per_image, scores.numel()))
            labels = indices % self.num_classes
            queries = indices // self.num_classes
            masks = mask_pred > 0
            area = masks.sum(dim=(1, 2), dtype=torch.float32)
            quality = (mask_probs * masks).sum(dim=(1, 2)) / (area + 1e-6)
            scores = scores * quality[queries]
            keep = self.is_thing[labels] & (area[queries] > 0) & (scores > self.test_score_threshold)
            masks = masks[queries[keep]]

            # Compute tight, exclusive XYXY boxes on the same device as the full-image masks.
            height, width = image_size
            x = torch.arange(width, device=masks.device)
            y = torch.arange(height, device=masks.device)
            cols, rows = masks.any(dim=1), masks.any(dim=2)
            x0, y0 = torch.where(cols, x, width).amin(1), torch.where(rows, y, height).amin(1)
            x1, y1 = torch.where(cols, x + 1, 0).amax(1), torch.where(rows, y + 1, 0).amax(1)
            instances = Instances(image_size)
            instances.pred_boxes = Boxes(torch.stack((x0, y0, x1, y1), dim=1))
            instances.pred_masks = masks
            instances.scores = scores[keep]
            instances.pred_classes = labels[keep]
            results["instances"] = instances

        if self.panoptic_on:
            scores, labels = class_probs.max(dim=-1)
            keep = (labels != self.num_classes) & (scores > self.object_mask_threshold)
            scores, labels, masks = scores[keep], labels[keep], mask_probs[keep]
            panoptic_seg = mask_pred.new_zeros(image_size, dtype=torch.int32)
            segments_info = []
            stuff_ids = {}
            if len(scores):
                winners = (scores[:, None, None] * masks).argmax(dim=0)
                for idx, label in enumerate(labels.tolist()):
                    assigned = winners == idx
                    foreground = masks[idx] >= 0.5
                    segment = assigned & foreground
                    if not segment.any() or assigned.sum() < self.overlap_threshold * foreground.sum():
                        continue
                    is_thing = self.is_thing[label].item()
                    if not is_thing and label in stuff_ids:
                        panoptic_seg[segment] = stuff_ids[label]
                        continue

                    segment_id = len(segments_info) + 1
                    if not is_thing:
                        stuff_ids[label] = segment_id
                    panoptic_seg[segment] = segment_id
                    segments_info.append({"id": segment_id, "category_id": label, "isthing": is_thing})

            results["panoptic_seg"] = (panoptic_seg, segments_info)

        return results
