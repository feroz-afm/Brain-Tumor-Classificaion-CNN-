"""CNN architecture from the notebook (1,283,716 parameters for 150x150x3 input)."""
from __future__ import annotations

from .config import Config

# (filters, pool_after, dropout_after) for each Conv2D(3x3, relu) layer
CONV_BLOCKS = [
    (64, True, True),
    (64, False, True),
    (64, True, False),
    (128, False, False),
    (128, True, True),
    (128, False, False),
    (128, True, True),
    (256, True, True),
]
