from abc import ABC
from abc import abstractmethod

import torch
import torch.nn as nn

from overdrive.layers import FrozenBatchNorm2d

__all__ = ["Neck"]


class Neck(nn.Module, ABC):
    """
    Abstract base class for neck.
    """

    def __init__(self):
        super().__init__()

        self._out_features: list[str] = []
        self._out_feature_strides: dict[str, int] = {}

    @abstractmethod
    def forward(self, bottom_up_features: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """
        Subclasses must override this method, but adhere to the same return type.

        Returns:
            dict[str->Tensor]: mapping from feature name (e.g., "p5") to tensor
        """
        raise NotImplementedError

    @property
    def padding_constraints(self) -> dict[str, int | tuple[int, int]]:
        return {
            "size_divisibility": 1,
            "pad_size": 0,
        }

    def freeze(self):
        self.eval()
        for p in self.parameters():
            p.requires_grad = False
        FrozenBatchNorm2d.convert_frozen_batch_norm(self)
        return self
