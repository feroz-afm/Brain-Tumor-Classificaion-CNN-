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


def load_folder(root, labels, image_size: int):
    """Load ``root/<label>/*`` images. Returns ``(X, y)`` with string labels."""
    X, y = [], []
    for label in labels:
        folder = Path(root) / label
        for f in sorted(folder.iterdir()):
            if f.suffix.lower() in IMAGE_EXTS:
                X.append(read_image(f, image_size))
                y.append(label)
    return np.array(X), np.array(y)


def load_dataset(cfg: Config, merge_splits: bool = True):
    """Load Training/ and Testing/ folders.

    The notebook merges both folders and re-splits them randomly
    (``merge_splits=True``). Set it to ``False`` to keep the official
    Testing folder as a held-out set instead.
    """
    X_tr, y_tr = load_folder(cfg.data_dir / "Training", cfg.labels, cfg.image_size)
    X_te, y_te = load_folder(cfg.data_dir / "Testing", cfg.labels, cfg.image_size)
    if merge_splits:
        return np.concatenate([X_tr, X_te]), np.concatenate([y_tr, y_te])
    return (X_tr, y_tr), (X_te, y_te)


def encode_labels(y, labels) -> np.ndarray:
    """Map string labels to one-hot vectors in ``labels`` order."""
    unknown = sorted(set(y) - set(labels))
    if unknown:
        raise ValueError(f"unknown labels: {unknown}")
    idx = np.array([labels.index(v) for v in y])
    return np.eye(len(labels), dtype="float32")[idx]


def split(X, y, cfg: Config):
    """Shuffle, then hold out ``cfg.test_size`` for testing (random_state 101)."""
    from sklearn.model_selection import train_test_split
    from sklearn.utils import shuffle

    X, y = shuffle(X, y, random_state=cfg.random_state)
    return train_test_split(X, y, test_size=cfg.test_size, random_state=cfg.random_state)
