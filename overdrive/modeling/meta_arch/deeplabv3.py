from .base_segmentor import Segmentor

__all__ = ["DeepLabV3"]


class DeepLabV3(Segmentor):
    """
    support DeepLabV3 (https://arxiv.org/abs/1706.05587).
    """
