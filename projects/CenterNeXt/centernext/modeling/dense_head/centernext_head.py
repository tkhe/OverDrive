import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from overdrive.layers import Conv2d
from overdrive.layers import DepthwiseSeparableConv2d
from overdrive.layers import ShapeSpec
from overdrive.layers import batched_nms
from overdrive.layers import permute_to_N_HWA_K
from overdrive.layers import weight_init
from overdrive.modeling.dense_head import DenseHead
from overdrive.modeling.matcher import MatchCost
from overdrive.structures import Boxes
from overdrive.structures import Instances
from overdrive.structures import matched_pairwise_iou
from overdrive.utils.comm import reduce_mean
from scipy.optimize import linear_sum_assignment

__all__ = ["CenterNeXtHead"]


class CenterNeXtHead(DenseHead):
    def __init__(
        self,
        input_shape: dict[str, ShapeSpec],
        in_features: list[str],
        *,
        num_classes: int,
        conv_dims: list[int],
        use_depthwise: bool = False,
        kernel_size: int = 3,
        norm: str | dict = "",
        activation: str | dict = "ReLU",
        match_costs: list[MatchCost],
        loss_heatmap: nn.Module,
        loss_wh: nn.Module,
        loss_offset: nn.Module,
        loss_iou: nn.Module,
        reg_max: int = 16,
        test_score_threshold: float = 0.05,
        test_topk: int = 1000,
        nms_cfg: dict | None = {
            "nms_threshold": 0.5,
            "class_agnostic": False,
        },
        max_detections_per_image: int = 100,
    ):
        super().__init__()

        if not in_features:
            raise ValueError("in_features must contain at least one feature level")

        if not match_costs:
            raise ValueError("match_costs must contain at least one matching cost")

        self.num_classes = num_classes
        self.reg_max = reg_max
        self.in_features = in_features
        self.strides = [input_shape[name].stride for name in in_features]

        self.test_score_threshold = test_score_threshold
        self.test_topk = test_topk
        self.nms_cfg = dict(nms_cfg) if nms_cfg is not None else None
        self.max_detections_per_image = max_detections_per_image

        # Each matching cost applies its own weight. Training losses are
        # normalized separately by the number of matched centers in loss().
        self.match_costs = match_costs
        self.loss_heatmap = torch.compile(loss_heatmap)
        self.loss_wh = loss_wh
        self.loss_offset = loss_offset
        self.loss_iou = loss_iou

        # Only the tower convolutions are configurable. Each prediction layer uses a standard 3x3 convolution.
        conv = DepthwiseSeparableConv2d if use_depthwise else Conv2d
        self.heatmap_heads = nn.ModuleList()
        self.wh_heads = nn.ModuleList()
        self.offset_heads = nn.ModuleList()
        for name in in_features:
            in_channels = input_shape[name].channels
            heatmap_head = []
            wh_head = []
            offset_head = []
            for out_channels in conv_dims:
                heatmap_head.append(conv(in_channels, out_channels, kernel_size=kernel_size, stride=1, norm=norm, activation=activation))
                wh_head.append(conv(in_channels, out_channels, kernel_size=kernel_size, stride=1, norm=norm, activation=activation))
                offset_head.append(conv(in_channels, out_channels, kernel_size=kernel_size, stride=1, norm=norm, activation=activation))
                in_channels = out_channels

            heatmap_head.append(nn.Conv2d(in_channels, num_classes, kernel_size=3, padding=1))
            wh_head.append(nn.Conv2d(in_channels, 2 * reg_max, kernel_size=3, padding=1))
            offset_head.append(nn.Conv2d(in_channels, 2, kernel_size=3, padding=1))

            self.heatmap_heads.append(nn.Sequential(*heatmap_head))
            self.wh_heads.append(nn.Sequential(*wh_head))
            self.offset_heads.append(nn.Sequential(*offset_head))

        self.register_buffer("proj", torch.arange(reg_max, dtype=torch.float32), persistent=False)

        prior_prob = 0.01
        bias_value = -math.log((1 - prior_prob) / prior_prob)
        for head in self.heatmap_heads:
            weight_init.bias_fill(head[-1], bias_value)

        # Keep the initial regression outputs close to their biases while
        # preserving the feature variance through each regression tower.
        for heads in [self.wh_heads, self.offset_heads]:
            for head in heads:
                for layer in head[:-1]:
                    weight_init.kaiming_normal_fill(layer, nonlinearity="relu")
                weight_init.normal_fill(head[-1], std=0.001)

        # Offsets are relative to the cell's top-left corner. Start at its center.
        for head in self.offset_heads:
            weight_init.bias_fill(head[-1], 0.5)

    def forward(self, features: dict[str, torch.Tensor]):
        """
        Return three lists in feature level order. At each spatial location,
        the first reg_max size logits encode width and the next reg_max encode
        height. The two offsets are measured in feature cells along x and y.

        Both FocalLossCost and QualityFocalLoss apply sigmoid to the raw
        heatmap logits internally.
        """
        heatmaps = []
        whs = []
        offsets = []
        for index, name in enumerate(self.in_features):
            feature = features[name]
            heatmaps.append(self.heatmap_heads[index](feature))
            whs.append(self.wh_heads[index](feature))
            offsets.append(self.offset_heads[index](feature))
        return heatmaps, whs, offsets

    def loss(self, heatmaps, whs, offsets, gt_instances):
        """
        Apply QualityFocalLoss at every location and supervise box geometry
        only at matched centers. All four losses should use reduction="sum".
        """
        labels, pos_indices, wh_targets, offset_targets = self.get_ground_truth(heatmaps, whs, offsets, gt_instances)

        # Concatenate levels into (batch, point, channels) in the same
        # row-major point order used by get_ground_truth().
        heatmaps = torch.cat([permute_to_N_HWA_K(h, self.num_classes) for h in heatmaps], dim=1).float()
        whs = torch.cat([permute_to_N_HWA_K(wh, 2 * self.reg_max) for wh in whs], dim=1)
        offsets = torch.cat([permute_to_N_HWA_K(offset, 2) for offset in offsets], dim=1)
        quality = heatmaps.new_zeros(labels.shape)

        # Gather from the original predictions to retain regression gradients.
        batch_ids, point_ids = pos_indices.unbind(dim=1)
        pos_whs = whs[batch_ids, point_ids].float().reshape(-1, 2, self.reg_max)
        pos_offsets = offsets[batch_ids, point_ids].float()

        # Every rank must join this reduction, including ranks with no matches.
        num_pos = reduce_mean(heatmaps.new_tensor(len(pos_indices), dtype=torch.float32)).clamp(min=1)
        if len(pos_indices) > 0:
            # Each pair shares a cell origin and stride. IoU is invariant to
            # this common translation and scale, so use local cell coordinates.
            pred_wh = (F.softmax(pos_whs, dim=-1) * self.proj).sum(dim=-1)
            pred_boxes = torch.cat([pos_offsets - pred_wh / 2, pos_offsets + pred_wh / 2], dim=1)
            target_boxes = torch.cat([offset_targets - wh_targets / 2, offset_targets + wh_targets / 2], dim=1)

            # QFL uses detached IoU as the score of the matched class. The box
            # loss backpropagates through both the size distribution and offset.
            quality[batch_ids, point_ids] = matched_pairwise_iou(Boxes(pred_boxes.detach()), Boxes(target_boxes))
            loss_iou = self.loss_iou(pred_boxes, target_boxes) / num_pos

            # An exact last-bin target is eligible for matching. DFL also reads
            # floor(target) + 1, so clamp only after computing the true boxes.
            wh_targets = wh_targets.clamp(max=self.reg_max - 1 - 0.01)
            loss_wh = self.loss_wh(pos_whs.flatten(0, 1), wh_targets.flatten()) / (num_pos * 2)
            loss_offset = self.loss_offset(pos_offsets, offset_targets) / (num_pos * 2)
        else:
            # Empty sums give zero loss while keeping both branches in the graph.
            loss_wh = pos_whs.sum()
            loss_offset = pos_offsets.sum()
            loss_iou = loss_wh + loss_offset

        loss_heatmap = self.loss_heatmap(heatmaps.reshape(-1, self.num_classes), labels.flatten(), quality.flatten()) / num_pos
        return {
            "loss_heatmap": loss_heatmap,
            "loss_wh": loss_wh,
            "loss_offset": loss_offset,
            "loss_iou": loss_iou,
        }

    @torch.no_grad()
    def get_ground_truth(self, heatmaps, whs, offsets, gt_instances: list[Instances]):
        """
        Match each GT to at most one center cell across all levels of its image.

        For N GTs and L levels, deduplicating projected centers within each
        level gives M <= L * N candidates. Several GTs can share a candidate,
        but the one-to-one assignment can select it only once.

        Returns:
            labels: (B, sum(H_l * W_l)) class indices for QFL. Unmatched
                locations use num_classes as the background label.
            pos_indices: (P, 2) pairs of image index and flattened point index
                for the P matches in the batch.
            wh_targets: (P, 2) full box widths and heights in feature cells.
            offset_targets: (P, 2) fractional center offsets in (x, y) order.
                Both regression targets follow the row order of pos_indices.
        """
        device = heatmaps[0].device
        num_points = sum(h.shape[2] * h.shape[3] for h in heatmaps)
        labels = torch.full((len(gt_instances), num_points), self.num_classes, dtype=torch.long, device=device)
        pos_indices = []
        wh_targets = []
        offset_targets = []

        for image_id, gt_per_image in enumerate(gt_instances):
            if len(gt_per_image) == 0:
                continue

            gt_boxes = gt_per_image.gt_boxes.tensor
            gt_centers = gt_per_image.gt_boxes.get_centers()
            gt_wh = gt_boxes[:, 2:] - gt_boxes[:, :2]
            candidate_ids = []
            candidate_strides = []
            pred_scores = []
            pred_boxes = []
            valid_masks = []
            level_start = 0
            for heatmap, wh, offset, stride in zip(heatmaps, whs, offsets, self.strides, strict=True):
                height, width = heatmap.shape[-2:]

                # CenterNet assigns the center to the cell containing it. Check
                # both coordinates before flattening so x == width, for example,
                # cannot alias the first cell of the following row.
                gt_x, gt_y = (gt_centers / stride).floor().long().unbind(dim=1)
                inside = (gt_x >= 0) & (gt_x < width) & (gt_y >= 0) & (gt_y < height)
                gt_cells = gt_y * width + gt_x
                cells = torch.unique(gt_cells[inside])

                # Each mask row represents one cell and each column one GT.
                # Even when GTs share a cell, check each box separately. Its
                # width and height must both fit the DFL range at this stride.
                valid_size = (gt_wh <= (self.reg_max - 1) * stride).all(dim=1)
                valid_masks.append((cells[:, None] == gt_cells[None, :]) & inside & valid_size)

                # Equal local cell IDs on different levels refer to distinct
                # predictions. Advance by the full map size to match loss().
                candidate_ids.append(level_start + cells)
                candidate_strides.append(cells.new_full(cells.shape, stride, dtype=torch.float32))
                level_start += height * width

                # Index the (H, W, C) views by (y, x) to gather one row per
                # candidate. Decode only these rows in FP32, even under AMP.
                cell_x = cells % width
                cell_y = cells // width
                scores = heatmap[image_id].permute(1, 2, 0)[cell_y, cell_x].float()
                wh_logits = wh[image_id].permute(1, 2, 0)[cell_y, cell_x].float().reshape(-1, 2, self.reg_max)
                pred_offsets = offset[image_id].permute(1, 2, 0)[cell_y, cell_x].float()

                # Offsets start at the cell's top-left corner. The DFL expectation
                # gives the full size in cells. Convert both to pixels for GIoU.
                grid = torch.stack([cell_x, cell_y], dim=1)
                centers = (grid + pred_offsets) * stride
                sizes = (F.softmax(wh_logits, dim=-1) * self.proj).sum(dim=-1) * stride
                pred_scores.append(scores)
                pred_boxes.append(torch.cat([centers - sizes / 2, centers + sizes / 2], dim=1))

            candidate_ids = torch.cat(candidate_ids)
            if candidate_ids.numel() == 0:
                continue
            candidate_strides = torch.cat(candidate_strides)
            valid_mask = torch.cat(valid_masks)

            # Solve one M x N assignment across all levels so each GT receives
            # at most one positive. Mask invalid pairs after summing the costs.
            pred_instances = Instances(gt_per_image.image_size, pred_scores=torch.cat(pred_scores), pred_boxes=Boxes(torch.cat(pred_boxes)))
            costs = []
            for match_cost in self.match_costs:
                costs.append(match_cost(pred_instances, gt_per_image))
            costs = torch.stack(costs).sum(dim=0)
            costs.masked_fill_(~valid_mask, 1e8)

            # SciPy returns min(M, N) pairs even when too many GTs share cells
            # or a GT exceeds every level's size limit. Discard forced pairs
            # using the original mask before writing any positive targets.
            rows, cols = linear_sum_assignment(costs.cpu())
            rows = torch.from_numpy(rows).to(device)
            cols = torch.from_numpy(cols).to(device)
            valid = valid_mask[rows, cols]
            rows, cols = rows[valid], cols[valid]

            # Rows select candidate locations and strides. Columns select GT
            # classes and geometry. Encode each target at its matched stride.
            point_ids = candidate_ids[rows]
            strides = candidate_strides[rows, None]
            labels[image_id, point_ids] = gt_per_image.gt_classes[cols]
            pos_indices.append(torch.stack([torch.full_like(point_ids, image_id), point_ids], dim=1))
            wh_targets.append(gt_wh[cols] / strides)
            centers = gt_centers[cols] / strides
            offset_targets.append(centers - centers.floor())

        if not pos_indices:
            empty_indices = torch.empty((0, 2), dtype=torch.long, device=device)
            empty_targets = torch.empty((0, 2), dtype=torch.float32, device=device)
            return labels, empty_indices, empty_targets, empty_targets
        return labels, torch.cat(pos_indices), torch.cat(wh_targets), torch.cat(offset_targets)

    @torch.no_grad()
    def inference(self, heatmaps, whs, offsets, image_sizes) -> list[Instances]:
        """Return one Instances object per image in input order."""
        results = []
        for image_id, image_size in enumerate(image_sizes):
            results_per_image = self.inference_single_image(
                [heatmap[image_id] for heatmap in heatmaps],
                [wh[image_id] for wh in whs],
                [offset[image_id] for offset in offsets],
                image_size,
            )
            results.append(results_per_image)
        return results

    @torch.no_grad()
    def inference_single_image(
        self,
        heatmaps: list[torch.Tensor],
        whs: list[torch.Tensor],
        offsets: list[torch.Tensor],
        image_size: tuple[int, int],
    ) -> Instances:
        """Decode the top candidates on each level and run NMS across levels."""
        boxes_all = []
        scores_all = []
        class_ids_all = []
        for heatmap, wh, offset, stride in zip(heatmaps, whs, offsets, self.strides, strict=True):
            height, width = heatmap.shape[-2:]

            # Rank all class-cell pairs together within this level. Multiple
            # classes at the same cell can survive the score threshold and top-k.
            scores = heatmap.float().sigmoid().flatten()
            indices = (scores > self.test_score_threshold).nonzero(as_tuple=True)[0]
            scores, order = scores[indices].topk(min(self.test_topk, indices.numel()))
            indices = indices[order]

            # Flattening (C, H, W) puts all H * W cells of each class together.
            class_ids = indices // (height * width)
            cell_ids = indices % (height * width)
            cell_x = cell_ids % width
            cell_y = cell_ids // width

            # Decode only the selected cells with the same FP32 DFL projection
            # and top-left cell origin used for matching during training.
            wh_logits = wh.permute(1, 2, 0)[cell_y, cell_x].float().reshape(-1, 2, self.reg_max)
            pred_offsets = offset.permute(1, 2, 0)[cell_y, cell_x].float()
            grid = torch.stack([cell_x, cell_y], dim=1)
            centers = (grid + pred_offsets) * stride
            sizes = (F.softmax(wh_logits, dim=-1) * self.proj).sum(dim=-1) * stride
            boxes_all.append(torch.cat([centers - sizes / 2, centers + sizes / 2], dim=1))
            scores_all.append(scores)
            class_ids_all.append(class_ids)

        boxes_all = torch.cat(boxes_all)
        scores_all = torch.cat(scores_all)
        class_ids_all = torch.cat(class_ids_all)

        # Class offsets in batched_nms assume nonnegative coordinates. Translate
        # all boxes equally for NMS to preserve IoU and leave clipping to
        # detector_postprocess after it maps the original boxes back to the image.
        nms_boxes = boxes_all - boxes_all.amin().clamp(max=0) if boxes_all.numel() else boxes_all
        keep = batched_nms(nms_boxes, scores_all, class_ids_all, self.nms_cfg)
        keep = keep[: self.max_detections_per_image]

        result = Instances(image_size)
        result.pred_boxes = Boxes(boxes_all[keep])
        result.scores = scores_all[keep]
        result.pred_classes = class_ids_all[keep]
        return result
