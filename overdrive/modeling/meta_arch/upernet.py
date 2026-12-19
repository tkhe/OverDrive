from .base_segmentor import Segmentor

__all__ = ["UPerNet"]


class UPerNet(Segmentor):
    """
    support UPerNet (https://arxiv.org/abs/1807.10221).
    """
