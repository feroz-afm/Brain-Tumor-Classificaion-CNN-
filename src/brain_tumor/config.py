"""Settings used in the notebook run."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

LABELS = ["glioma_tumor", "meningioma_tumor", "no_tumor", "pituitary_tumor"]
CLASS_NAMES = ["glioma", "meningioma", "no_tumor", "pituitary"]


@dataclass
class Config:
    data_dir: Path = Path("data/brain-tumor-classification-mri")
    model_path: Path = Path("models/braintumor.h5")
    output_dir: Path = Path("outputs")
    labels: list = field(default_factory=lambda: list(LABELS))
    image_size: int = 150
    test_size: float = 0.1
    validation_split: float = 0.1
    random_state: int = 101
    epochs: int = 50
    batch_size: int = 32
    dropout: float = 0.3
    optimizer: str = "adam"
