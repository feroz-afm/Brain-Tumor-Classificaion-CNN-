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


def build_model(cfg: Config | None = None, num_classes: int = 4):
    """Return the compiled Keras ``Sequential`` model."""
    from tensorflow import keras
    from tensorflow.keras import layers

    cfg = cfg or Config()
    model = keras.Sequential([keras.Input(shape=(cfg.image_size, cfg.image_size, 3))])
    for filters, pool, drop in CONV_BLOCKS:
        model.add(layers.Conv2D(filters, (3, 3), activation="relu"))
        if pool:
            model.add(layers.MaxPooling2D((2, 2)))
        if drop:
            model.add(layers.Dropout(cfg.dropout))
    model.add(layers.Flatten())
    model.add(layers.Dense(512, activation="relu"))
    model.add(layers.Dense(512, activation="relu"))
    model.add(layers.Dropout(cfg.dropout))
    model.add(layers.Dense(num_classes, activation="softmax"))
    model.compile(loss="categorical_crossentropy", optimizer=cfg.optimizer,
                  metrics=["accuracy"])
    return model
