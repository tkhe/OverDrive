import numpy as np
from overdrive.data.transforms import Augmentation
from overdrive.data.transforms import NoOpTransform
from overdrive.data.transforms import ResizeTransform
from overdrive.data.transforms import Transform
from overdrive.data.transforms import TransformList

from .transform import BrightnessTransform
from .transform import ContrastTransform
from .transform import HueTransform
from .transform import SaturationTransform

__all__ = ["RandomColorJitter", "ResizeToMultiple"]


class RandomColorJitter(Augmentation):
    """
    Sample color jitter for uint8 BGR images.

    Each operation is independently enabled with probability 0.5. Contrast
    can precede or follow the saturation and hue adjustments. Hue shifts
    use OpenCV's HSV units and are sampled from [-hue_delta, hue_delta).
    """

    def __init__(
        self,
        brightness_delta: float = 32,
        contrast: tuple[float, float] = (0.5, 1.5),
        saturation: tuple[float, float] = (0.5, 1.5),
        hue_delta: int = 18,
    ):
        super().__init__()

        if brightness_delta < 0:
            raise ValueError("brightness_delta must be nonnegative.")

        if not isinstance(hue_delta, int) or hue_delta < 0:
            raise ValueError("hue_delta must be a nonnegative integer.")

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
        if np.random.randint(2):
            transforms.append(BrightnessTransform(np.random.uniform(-self.brightness_delta, self.brightness_delta)))

        contrast_first = np.random.randint(2)
        if contrast_first and np.random.randint(2):
            transforms.append(ContrastTransform(np.random.uniform(*self.contrast)))
        if np.random.randint(2):
            transforms.append(SaturationTransform(np.random.uniform(*self.saturation)))
        if self.hue_delta > 0 and np.random.randint(2):
            transforms.append(HueTransform(np.random.randint(-self.hue_delta, self.hue_delta)))
        if not contrast_first and np.random.randint(2):
            transforms.append(ContrastTransform(np.random.uniform(*self.contrast)))

        return TransformList(transforms)


class ResizeToMultiple(Augmentation):
    """
    Resize each image dimension up to the nearest multiple of size_divisibility.

    The image uses the requested interpolation method. Semantic labels always
    use nearest-neighbor interpolation.
    """

    def __init__(self, size_divisibility: int = 32, interp: str = "bilinear"):
        super().__init__()

        if not isinstance(size_divisibility, int) or isinstance(size_divisibility, bool) or size_divisibility <= 0:
            raise ValueError("size_divisibility must be a positive integer.")

        self.size_divisibility = size_divisibility
        self.interp = interp

    def get_transform(self, image: np.ndarray) -> Transform:
        h, w = image.shape[:2]
        new_h = h + (-h) % self.size_divisibility
        new_w = w + (-w) % self.size_divisibility
        if (new_h, new_w) == (h, w):
            return NoOpTransform()

        return ResizeTransform(w, h, new_w, new_h, self.interp)
