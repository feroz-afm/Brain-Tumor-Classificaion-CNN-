"""Image loading, label encoding and splitting (as in the notebook)."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .config import Config

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}


def read_image(path, image_size: int) -> np.ndarray:
    """Read an image with OpenCV (BGR) and resize it to ``image_size`` x ``image_size``."""
    import cv2

    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"cannot read image: {path}")
    return cv2.resize(img, (image_size, image_size))
