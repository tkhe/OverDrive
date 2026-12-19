from .base_segmentor import Segmentor

__all__ = ["DeepLabV3Plus"]


class DeepLabV3Plus(Segmentor):
    """
    support DeepLabV3Plus (https://arxiv.org/abs/1802.02611).
    """
