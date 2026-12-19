import torch

from overdrive.data.catalog import Metadata
from overdrive.modeling.backbone import Backbone
from overdrive.modeling.dense_head import DenseHead
from overdrive.modeling.neck import Neck
from overdrive.modeling.postprocessing import detector_postprocess
from overdrive.modeling.postprocessing import sem_seg_postprocess
from overdrive.modeling.roi_head import ROIHead
from overdrive.modeling.sem_seg_head import SemSegHead
from overdrive.structures import ImageList
from .two_stage_detector import TwoStageDetector

__all__ = ["PanopticFPN"]


class PanopticFPN(TwoStageDetector):
    """
    support PanopticFPN (https://arxiv.org/abs/1901.02446).
    """

    def __init__(
        self,
        *,
        backbone: Backbone,
        neck: Neck | None = None,
        rpn_head: DenseHead,
        roi_head: ROIHead,
        sem_seg_head: SemSegHead,
        pixel_mean: list[float],
        pixel_std: list[float],
        combine_overlap_thresh: float = 0.5,
        combine_stuff_area_thresh: int = 4096,
        combine_instances_score_thresh: float = 0.5,
    ):
        super().__init__(
            backbone=backbone,
            neck=neck,
            rpn_head=rpn_head,
            roi_head=roi_head,
            pixel_mean=pixel_mean,
            pixel_std=pixel_std,
        )

        if not isinstance(sem_seg_head, SemSegHead):
            raise TypeError(f"sem_seg_head must be an instance of 'SemSegHead', got {type(sem_seg_head).__name__} instead.")

        self.sem_seg_head = sem_seg_head

        self.combine_overlap_thresh = combine_overlap_thresh
        self.combine_stuff_area_thresh = combine_stuff_area_thresh
        self.combine_instances_score_thresh = combine_instances_score_thresh

    def get_category_ids(self, metadata: Metadata, num_semantic_classes: int) -> tuple[list[int], list[int]]:
        """
        Return panoptic training IDs in the order used by each prediction head.
        """
        thing_ids = sorted(metadata.thing_dataset_id_to_contiguous_id.values())
        stuff_ids = sorted(metadata.stuff_dataset_id_to_contiguous_id.values())
        if self.roi_head.num_classes != len(thing_ids):
            raise ValueError(f"Expected {len(thing_ids)} thing classes, got {self.roi_head.num_classes} in the ROI head.")
        if num_semantic_classes != len(stuff_ids) + 1:
            raise ValueError(f"Expected {len(stuff_ids) + 1} semantic channels (stuff plus one thing channel), got {num_semantic_classes}.")
        return thing_ids, stuff_ids

    def forward(self, batched_inputs: list[dict]):
        """
        Use the metadata of each image to map between panoptic IDs and head-local classes.

        At inference, instances and panoptic segments use the dataset's training IDs.
        Semantic logits retain channel 0 for all things and channels 1 through S for stuff.
        """
        if any(x.get("metadata") is None for x in batched_inputs):
            raise ValueError("PanopticFPN requires metadata for every image")

        images = self.preprocess_image(batched_inputs)

        features = self.backbone(images.tensor)
        if self.with_neck:
            features = self.neck(features)
        sem_seg_predictions = self.sem_seg_head(features)
        pred_objectness_logits, pred_anchor_deltas = self.rpn_head(features)

        if self.training:
            if any("sem_seg" not in x or "instances" not in x for x in batched_inputs):
                raise ValueError("PanopticFPN training requires sem_seg and instances for every image")

            gt_instances = []
            gt_sem_seg = []
            for x in batched_inputs:
                metadata = x["metadata"]
                thing_ids, stuff_ids = self.get_category_ids(metadata, sem_seg_predictions.shape[1])
                num_classes = max(thing_ids + stuff_ids) + 1

                instance_map = torch.full((num_classes,), -1, dtype=torch.long, device=self.device)
                instance_map[thing_ids] = torch.arange(len(thing_ids), device=self.device)
                instances = x["instances"].to(self.device)
                instances.gt_classes = instance_map[instances.gt_classes]
                gt_instances.append(instances)

                # Reserve the last entry for void pixels, regardless of the dataset's ignore label.
                semantic_map = torch.full((num_classes + 1,), self.sem_seg_head.ignore_index, dtype=torch.long, device=self.device)
                semantic_map[thing_ids] = 0
                semantic_map[stuff_ids] = torch.arange(1, len(stuff_ids) + 1, device=self.device)
                sem_seg = x["sem_seg"].to(self.device)
                gt_sem_seg.append(semantic_map[sem_seg.masked_fill(sem_seg == metadata.ignore_label, num_classes)])

            gt_sem_seg = ImageList.from_tensors(
                gt_sem_seg,
                padding_constraints={"pad_size": images.tensor.shape[-2:]},
                pad_value=self.sem_seg_head.ignore_index,
            ).tensor
        else:
            gt_instances = None

        proposals, rpn_losses = self.rpn_head.loss_and_inference(
            images,
            pred_objectness_logits,
            pred_anchor_deltas,
            gt_instances,
        )
        results, roi_losses = self.roi_head(images, features, proposals, gt_instances)

        if self.training:
            losses = {}
            losses.update(rpn_losses)
            losses.update(roi_losses)
            losses.update(self.sem_seg_head.loss(sem_seg_predictions, gt_sem_seg))
            return losses
        else:
            sem_seg_results = self.sem_seg_head.inference(sem_seg_predictions, images.tensor.shape[-2:])

            processed_results = []
            for results_per_image, sem_seg_per_image, input_per_image, image_size in zip(results, sem_seg_results, batched_inputs, images.image_sizes, strict=True):
                thing_ids, stuff_ids = self.get_category_ids(input_per_image["metadata"], sem_seg_per_image.shape[0])
                height = input_per_image.get("height", image_size[0])
                width = input_per_image.get("width", image_size[1])
                transforms = input_per_image.get("transforms", None)
                sem_seg_per_image = sem_seg_postprocess(
                    sem_seg_per_image,
                    image_size,
                    height,
                    width,
                    transforms=transforms,
                    align_corners=self.sem_seg_head.align_corners,
                )
                results_per_image = detector_postprocess(results_per_image, height, width, transforms=transforms)
                results_per_image.pred_classes = results_per_image.pred_classes.new_tensor(thing_ids)[results_per_image.pred_classes]
                panoptic_seg = combine_semantic_and_instance_outputs(
                    results_per_image,
                    sem_seg_per_image.argmax(dim=0),
                    stuff_ids,
                    self.combine_overlap_thresh,
                    self.combine_stuff_area_thresh,
                    self.combine_instances_score_thresh,
                )
                processed_results.append({"instances": results_per_image, "sem_seg": sem_seg_per_image, "panoptic_seg": panoptic_seg})
            return processed_results


def combine_semantic_and_instance_outputs(
    instance_results,
    semantic_results,
    stuff_ids,
    overlap_threshold,
    stuff_area_thresh,
    instances_score_thresh,
):
    """
    Implement a simple combining logic following
    "combine_semantic_and_instance_predictions.py" in panopticapi
    to produce panoptic segmentation outputs.

    Args:
        instance_results: output of :func:`detector_postprocess`.
        semantic_results: an (H, W) tensor of semantic channel indices.
        stuff_ids: panoptic training IDs for semantic channels 1 through S.

    Returns:
        panoptic_seg (Tensor): of shape (height, width) where the values are ids for each segment.
        segments_info (list[dict]): Describe each segment in `panoptic_seg`.
            Each dict contains keys "id", "category_id", "isthing".
    """
    panoptic_seg = torch.zeros_like(semantic_results, dtype=torch.int32)

    # sort instance outputs by scores
    sorted_inds = torch.argsort(-instance_results.scores)

    current_segment_id = 0
    segments_info = []

    instance_masks = instance_results.pred_masks.to(dtype=torch.bool, device=panoptic_seg.device)

    # Add instances one-by-one, check for overlaps with existing ones
    for inst_id in sorted_inds:
        score = instance_results.scores[inst_id].item()
        if score < instances_score_thresh:
            break
        mask = instance_masks[inst_id]  # H,W
        mask_area = mask.sum().item()

        if mask_area == 0:
            continue

        intersect = (mask > 0) & (panoptic_seg > 0)
        intersect_area = intersect.sum().item()

        if intersect_area * 1.0 / mask_area > overlap_threshold:
            continue

        if intersect_area > 0:
            mask = mask & (panoptic_seg == 0)

        current_segment_id += 1
        panoptic_seg[mask] = current_segment_id
        segments_info.append(
            {
                "id": current_segment_id,
                "isthing": True,
                "score": score,
                "category_id": instance_results.pred_classes[inst_id].item(),
                "instance_id": inst_id.item(),
            }
        )

    # Add semantic results to remaining empty areas
    semantic_labels = torch.unique(semantic_results).cpu().tolist()
    for semantic_label in semantic_labels:
        if semantic_label == 0:  # 0 is a special "thing" class
            continue
        mask = (semantic_results == semantic_label) & (panoptic_seg == 0)
        mask_area = mask.sum().item()
        if mask_area < stuff_area_thresh:
            continue

        current_segment_id += 1
        panoptic_seg[mask] = current_segment_id
        segments_info.append(
            {
                "id": current_segment_id,
                "isthing": False,
                "category_id": stuff_ids[semantic_label - 1],
                "area": mask_area,
            }
        )

    return panoptic_seg, segments_info
