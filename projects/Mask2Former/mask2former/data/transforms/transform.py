import cv2
import numpy as np
from overdrive.data.transforms import NoOpTransform
from overdrive.data.transforms import Transform

__all__ = [
    "BrightnessTransform",
    "ContrastTransform",
    "SaturationTransform",
    "HueTransform",
]


class BrightnessTransform(Transform):
    """
    Add a fixed offset to each uint8 image channel.
    """

    def __init__(self, delta: float):
        super().__init__()

        self.delta = delta

    def apply_image(self, image: np.ndarray) -> np.ndarray:
        table = np.clip(np.arange(256, dtype=np.float32) + self.delta, 0, 255).astype(np.uint8)
        return cv2.LUT(image, table)

    def apply_coords(self, coords: np.ndarray) -> np.ndarray:
        return coords

    def apply_segmentation(self, segmentation: np.ndarray) -> np.ndarray:
        return segmentation

    def inverse(self) -> Transform:
        return NoOpTransform()


class ContrastTransform(Transform):
    """
    Multiply each uint8 image channel by a fixed factor.
    """

    def __init__(self, factor: float):
        super().__init__()

        self.factor = factor

    def apply_image(self, image: np.ndarray) -> np.ndarray:
        table = np.clip(np.arange(256, dtype=np.float32) * self.factor, 0, 255).astype(np.uint8)
        return cv2.LUT(image, table)

    def apply_coords(self, coords: np.ndarray) -> np.ndarray:
        return coords

    def apply_segmentation(self, segmentation: np.ndarray) -> np.ndarray:
        return segmentation

    def inverse(self) -> Transform:
        return NoOpTransform()


class SaturationTransform(Transform):
    """
    Scale the saturation of a uint8 BGR image in HSV space.
    """

    def __init__(self, factor: float):
        super().__init__()

        self.factor = factor

    def apply_image(self, image: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        table = np.clip(np.arange(256, dtype=np.float32) * self.factor, 0, 255).astype(np.uint8)
        hsv[..., 1] = cv2.LUT(hsv[..., 1], table)
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    def apply_coords(self, coords: np.ndarray) -> np.ndarray:
        return coords

    def apply_segmentation(self, segmentation: np.ndarray) -> np.ndarray:
        return segmentation

    def inverse(self) -> Transform:
        return NoOpTransform()


class HueTransform(Transform):
    """
    Shift hue in OpenCV's uint8 HSV units, wrapping at 180.
    """

    def __init__(self, delta: int):
        super().__init__()

        self.delta = delta

    def apply_image(self, image: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        hsv[..., 0] = (hsv[..., 0].astype(np.int32) + self.delta) % 180
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

    def apply_coords(self, coords: np.ndarray) -> np.ndarray:
        return coords

    def apply_segmentation(self, segmentation: np.ndarray) -> np.ndarray:
        return segmentation

    def inverse(self) -> Transform:
        return NoOpTransform()
