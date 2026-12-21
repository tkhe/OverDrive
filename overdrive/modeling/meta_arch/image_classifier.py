from collections.abc import Mapping
from typing import Any

import torch
import torch.nn as nn

from overdrive.modeling.backbone import Backbone

__all__ = ["ImageClassifier"]


class ImageClassifier(nn.Module):
    """
    Classify equal-sized images using the backbone's built-in classification head.

    Each loss receives the same [N, C] logits and [N] category IDs. A single
    loss is reported as "loss_cls", while a mapping keeps its configured keys.
    Inference returns one "scores" vector of class probabilities per image.
    """

    def __init__(
        self,
        *,
        backbone: Backbone,
        loss_cls: nn.Module | Mapping[str, nn.Module],
        pixel_mean: list[float],
        pixel_std: list[float],
    ):
        super().__init__()

        if not isinstance(backbone, Backbone):
            raise TypeError(f"backbone must be an instance of 'Backbone', got {type(backbone).__name__} instead.")

        self.backbone = backbone

        if isinstance(loss_cls, nn.Module):
            self.loss_cls = loss_cls
        elif isinstance(loss_cls, Mapping):
            self.loss_cls = nn.ModuleDict(loss_cls)
        else:
            raise TypeError(f"loss_cls must be an nn.Module or a mapping of modules, got {type(loss_cls).__name__}.")

        self.register_buffer("pixel_mean", torch.tensor(pixel_mean, dtype=torch.float32).view(-1, 1, 1), persistent=False)
        self.register_buffer("pixel_std", torch.tensor(pixel_std, dtype=torch.float32).view(-1, 1, 1), persistent=False)

    @property
    def device(self) -> torch.device:
        return self.pixel_mean.device

    def forward(self, batched_inputs: list[dict[str, Any]]) -> dict[str, torch.Tensor] | list[dict[str, torch.Tensor]]:
        images = self.preprocess_image(batched_inputs)

        logits = self.backbone(images)["linear"]

        if self.training:
            if any("category_id" not in sample for sample in batched_inputs):
                raise ValueError("Each training image must have a 'category_id'.")

            targets = torch.stack([sample["category_id"] for sample in batched_inputs]).to(self.device)
            if isinstance(self.loss_cls, nn.ModuleDict):
                return {name: loss_module(logits, targets) for name, loss_module in self.loss_cls.items()}
            return {"loss_cls": self.loss_cls(logits, targets)}
        else:
            return [{"scores": scores} for scores in logits.softmax(dim=1)]

    def preprocess_image(self, batched_inputs: list[dict[str, Any]]) -> torch.Tensor:
        """
        Stack and normalize images after the mapper resizes or crops them.
        """
        images = [sample["image"] for sample in batched_inputs]
        if not images or any(image.shape != images[0].shape for image in images):
            raise ValueError("Expected a nonempty batch of equal-sized images. Resize or crop images in the dataset mapper.")

        batch = torch.stack(images).to(self.device)
        return (batch - self.pixel_mean) / self.pixel_std
