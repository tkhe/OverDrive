from collections.abc import Mapping

import torch
import torch.nn as nn
import torch.nn.functional as F
from overdrive.layers import Conv2d
from overdrive.layers import ShapeSpec
from overdrive.layers import weight_init
from overdrive.modeling.sem_seg_head import SemSegHead

__all__ = ["SegFormerHead"]


class SegFormerHead(SemSegHead):
    """
    SegFormer decoder that projects and fuses features at the resolution of the first input.
    """

    def __init__(
        self,
        input_shape: dict[str, ShapeSpec],
        in_features: list[str],
        *,
        num_classes: int,
        channels: int = 256,
        dropout: float = 0.1,
        ignore_index: int = 255,
        norm: str | dict = "BN",
        activation: str | dict = "ReLU",
        loss_sem_seg: nn.Module | Mapping[str, nn.Module],
        align_corners: bool = False,
    ):
        super().__init__()

        if not in_features or len(set(in_features)) != len(in_features):
            raise ValueError("in_features must be nonempty and unique")

        self.in_features = list(in_features)
        self.ignore_index = ignore_index
        self.align_corners = align_corners

        self.convs = nn.ModuleList(Conv2d(input_shape[name].channels, channels, kernel_size=1, norm=norm, activation=activation) for name in self.in_features)
        self.fusion_conv = Conv2d(len(self.in_features) * channels, channels, kernel_size=1, norm=norm, activation=activation)
        self.dropout = nn.Dropout2d(dropout)
        self.predictor = Conv2d(channels, num_classes, kernel_size=1)

        if isinstance(loss_sem_seg, nn.Module):
            self.loss_sem_seg = loss_sem_seg
        elif isinstance(loss_sem_seg, Mapping):
            self.loss_sem_seg = nn.ModuleDict(loss_sem_seg)
        else:
            raise TypeError("loss_sem_seg must be a module or mapping of modules")

        for conv in self.convs:
            weight_init.c2_msra_fill(conv)
        weight_init.c2_msra_fill(self.fusion_conv)
        weight_init.normal_fill(self.predictor, std=0.01)

    def forward(self, features: dict[str, torch.Tensor]) -> torch.Tensor:
        size = features[self.in_features[0]].shape[-2:]
        outputs = []
        for name, conv in zip(self.in_features, self.convs, strict=True):
            x = conv(features[name])
            if x.shape[-2:] != size:
                x = F.interpolate(x, size=size, mode="bilinear", align_corners=self.align_corners)
            outputs.append(x)

        x = self.fusion_conv(torch.cat(outputs, dim=1))
        return self.predictor(self.dropout(x))

    def loss(self, predictions, targets):
        losses = self.loss_sem_seg if isinstance(self.loss_sem_seg, nn.ModuleDict) else {"loss_sem_seg": self.loss_sem_seg}

        # Mean cross entropy is undefined when every pixel is ignored.
        if not (targets != self.ignore_index).any():
            zero = predictions.float().sum() * 0.0
            return {name: zero for name in losses}

        if predictions.shape[-2:] != targets.shape[-2:]:
            predictions = F.interpolate(predictions, size=targets.shape[-2:], mode="bilinear", align_corners=self.align_corners)
        return {name: loss(predictions, targets) for name, loss in losses.items()}

    def inference(self, predictions, image_size):
        return F.interpolate(predictions, size=image_size, mode="bilinear", align_corners=self.align_corners)
