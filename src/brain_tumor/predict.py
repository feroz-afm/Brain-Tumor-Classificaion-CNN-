"""Single-image inference."""
from __future__ import annotations

import numpy as np

from .config import CLASS_NAMES, Config
from .data import read_image


def predict_image(model, path, cfg: Config | None = None) -> dict:
    """Return the predicted class and per-class probabilities for one MRI image."""
    cfg = cfg or Config()
    x = read_image(path, cfg.image_size).reshape(1, cfg.image_size, cfg.image_size, 3)
    probs = np.asarray(model.predict(x, verbose=0))[0]
    return {
        "class": CLASS_NAMES[int(probs.argmax())],
        "confidence": float(probs.max()),
        "probabilities": {n: float(p) for n, p in zip(CLASS_NAMES, probs)},
    }
