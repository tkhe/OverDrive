import math

import torch
import torch.nn as nn
from torch.nn.modules.utils import _pair as to_2tuple

from overdrive.modeling.backbone import Backbone
from overdrive.modeling.neck import Neck
from overdrive.modeling.postprocessing import sem_seg_postprocess
from overdrive.modeling.sem_seg_head import SemSegHead
from overdrive.structures import ImageList

__all__ = ["Segmentor"]


class Segmentor(nn.Module):
    def __init__(
        self,
        *,
        backbone: Backbone,
        neck: Neck | None = None,
        sem_seg_head: SemSegHead,
        pixel_mean: list[float],
        pixel_std: list[float],
    ):
        super().__init__()

        if not isinstance(backbone, Backbone):
            raise TypeError(f"backbone must be an instance of 'Backbone', got {type(backbone).__name__} instead.")

        if neck is not None and not isinstance(neck, Neck):
            raise TypeError(f"neck must be an instance of 'Neck', got {type(neck).__name__} instead.")

        if not isinstance(sem_seg_head, SemSegHead):
            raise TypeError(f"sem_seg_head must be an instance of 'SemSegHead', got {type(sem_seg_head).__name__} instead.")

        self.backbone = backbone
        self.neck = neck
        self.sem_seg_head = sem_seg_head

        self.register_buffer("pixel_mean", torch.tensor(pixel_mean).view(-1, 1, 1), False)
        self.register_buffer("pixel_std", torch.tensor(pixel_std).view(-1, 1, 1), False)

    @property
    def device(self) -> torch.device:
        return self.pixel_mean.device

    @property
    def with_neck(self) -> bool:
        return hasattr(self, "neck") and self.neck is not None

    def forward(self, batched_inputs: list[dict[str, torch.Tensor]]):
        images = self.preprocess_image(batched_inputs)

        features = self.backbone(images.tensor)
        if self.with_neck:
            features = self.neck(features)
        predictions = self.sem_seg_head(features)

        if self.training:
            if "sem_seg" not in batched_inputs[0]:
                raise ValueError("semantic segmentation annotations are missing in training!")

            targets = [x["sem_seg"].to(self.device) for x in batched_inputs]
            targets = ImageList.from_tensors(
                targets,
                padding_constraints={"pad_size": images.tensor.shape[-2:]},
                pad_value=self.sem_seg_head.ignore_index,
            ).tensor

            losses = self.sem_seg_head.loss(predictions, targets)
            return losses
        else:
            results = self.sem_seg_head.inference(predictions, images.tensor.shape[-2:])

            processed_results = []
            for results_per_image, input_per_image, image_size in zip(results, batched_inputs, images.image_sizes, strict=True):
                height = input_per_image.get("height", image_size[0])
                width = input_per_image.get("width", image_size[1])
                transforms = input_per_image.get("transforms", None)
                r = sem_seg_postprocess(
                    results_per_image,
                    image_size,
                    height,
                    width,
                    transforms=transforms,
                    align_corners=self.sem_seg_head.align_corners,
                )
                processed_results.append({"sem_seg": r})
            return processed_results

    def preprocess_image(self, batched_inputs: list[dict[str, torch.Tensor]]):
        """
        Normalize, pad and batch the input images.
        """
        images = [x["image"].to(self.device) for x in batched_inputs]
        images = [(x - self.pixel_mean) / self.pixel_std for x in images]
        padding_constraints = self.backbone.padding_constraints.copy()
        if self.with_neck:
            neck_constraints = self.neck.padding_constraints
            padding_constraints["size_divisibility"] = math.lcm(
                padding_constraints.get("size_divisibility") or 1,
                neck_constraints.get("size_divisibility") or 1,
            )

            backbone_pad_size = to_2tuple(padding_constraints.get("pad_size", 0))
            neck_pad_size = to_2tuple(neck_constraints.get("pad_size", 0))
            if min(neck_pad_size) > 0:
                if min(backbone_pad_size) <= 0:
                    padding_constraints["pad_size"] = neck_constraints["pad_size"]
                elif backbone_pad_size != neck_pad_size:
                    raise ValueError(f"Conflicting pad_size between backbone {backbone_pad_size} and neck {neck_pad_size}.")

        return ImageList.from_tensors(images, padding_constraints)

    def export_onnx(self, tensors):
        tensors = self.backbone(tensors)
        if self.with_neck:
            tensors = self.neck(tensors)
        tensors = self.sem_seg_head(tensors)
        return tensors
