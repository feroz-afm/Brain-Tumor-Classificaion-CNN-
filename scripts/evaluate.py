#!/usr/bin/env python
"""Evaluate a saved model on the notebook's 10 % test split and write a report."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402

from brain_tumor.config import CLASS_NAMES, load_config  # noqa: E402
from brain_tumor.data import load_dataset, split  # noqa: E402
from brain_tumor.metrics import confusion, report_from_confusion  # noqa: E402
from brain_tumor.plots import plot_confusion  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    args = ap.parse_args()
    cfg = load_config(args.config)

    from tensorflow import keras

    model = keras.models.load_model(cfg.model_path)
    X, y = load_dataset(cfg)
    _, X_te, _, y_te = split(X, y, cfg)
    y_true = np.array([cfg.labels.index(v) for v in y_te])
    y_pred = model.predict(X_te, verbose=0).argmax(axis=1)
    cm = confusion(y_true, y_pred, len(CLASS_NAMES))
    report = report_from_confusion(cm, CLASS_NAMES)
    report["confusion_matrix"] = cm.tolist()
    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    (cfg.output_dir / "metrics.json").write_text(json.dumps(report, indent=2))
    plot_confusion(cm, CLASS_NAMES, cfg.output_dir / "confusion_matrix.png")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
