#!/usr/bin/env python
"""Predict the tumor class of one or more MRI images.

Usage: python scripts/predict.py path/to/image.jpg [more.jpg ...]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from brain_tumor.config import load_config  # noqa: E402
from brain_tumor.predict import predict_image  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--config")
    args = ap.parse_args()
    cfg = load_config(args.config)

    from tensorflow import keras

    model = keras.models.load_model(cfg.model_path)
    for path in args.images:
        print(path, json.dumps(predict_image(model, path, cfg), indent=2))


if __name__ == "__main__":
    main()
