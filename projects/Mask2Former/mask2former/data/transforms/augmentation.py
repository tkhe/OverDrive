import random

import numpy as np
from overdrive.data.transforms import Augmentation
from overdrive.data.transforms import TransformList

from .transform import BrightnessTransform
from .transform import ContrastTransform
from .transform import HueTransform
from .transform import SaturationTransform

__all__ = ["RandomColorJitter"]


class RandomColorJitter(Augmentation):
    """
    Sample color jitter for uint8 BGR images.

    Each operation is independently enabled with probability 0.5. Contrast
    can precede or follow the saturation and hue adjustments.
    """

    def __init__(
        self,
        brightness_delta: float = 32,
        contrast: tuple[float, float] = (0.5, 1.5),
        saturation: tuple[float, float] = (0.5, 1.5),
        hue_delta: int = 18,
    ):
        super().__init__()

        if brightness_delta < 0 or hue_delta < 0:
            raise ValueError("brightness_delta and hue_delta must be nonnegative.")

        if len(contrast) != 2 or not 0 <= contrast[0] <= contrast[1]:
            raise ValueError("contrast must contain two ordered, nonnegative factors.")

        if len(saturation) != 2 or not 0 <= saturation[0] <= saturation[1]:
            raise ValueError("saturation must contain two ordered, nonnegative factors.")

        self.brightness_delta = brightness_delta
        self.contrast = tuple(contrast)
        self.saturation = tuple(saturation)
        self.hue_delta = hue_delta

    def get_transform(self, image: np.ndarray) -> TransformList:
        if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("RandomColorJitter expects a uint8 BGR image with shape (H, W, 3).")

        transforms = []
        if random.randrange(2):
            transforms.append(BrightnessTransform(random.uniform(-self.brightness_delta, self.brightness_delta)))

        contrast_first = random.randrange(2)
        if contrast_first and random.randrange(2):
            transforms.append(ContrastTransform(random.uniform(*self.contrast)))
        if random.randrange(2):
            transforms.append(SaturationTransform(random.uniform(*self.saturation)))
        if random.randrange(2):
            transforms.append(HueTransform(random.randint(-self.hue_delta, self.hue_delta)))
        if not contrast_first and random.randrange(2):
            transforms.append(ContrastTransform(random.uniform(*self.contrast)))

        return TransformList(transforms)
