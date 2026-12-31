from overdrive.modeling.meta_arch import Segmentor

__all__ = ["SegFormer"]


class SegFormer(Segmentor):
    """
    support SegFormer (https://arxiv.org/abs/2105.15203).
    """
