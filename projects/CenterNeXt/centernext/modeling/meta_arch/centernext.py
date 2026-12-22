from overdrive.modeling.meta_arch import OneStageDetector

__all__ = ["CenterNeXt"]


class CenterNeXt(OneStageDetector):
    """
    CenterNeXt detector with a multi-scale center prediction head.
    """
