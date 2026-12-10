#!/usr/bin/env python
"""Train the CNN exactly like the notebook and save the model, history and figures.

Usage: python scripts/train.py [--config configs/default.yaml] [--keep-official-test]
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from brain_tumor.config import load_config  # noqa: E402
from brain_tumor.data import encode_labels, load_dataset, split  # noqa: E402
from brain_tumor.model import build_model  # noqa: E402
from brain_tumor.plots import plot_history  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config")
    ap.add_argument("--keep-official-test", action="store_true",
                    help="train on Training/ only and test on Testing/ (no re-split)")
    args = ap.parse_args()
    cfg = load_config(args.config)

    if args.keep_official_test:
        (X_tr, y_tr), (X_te, y_te) = load_dataset(cfg, merge_splits=False)
    else:
        X, y = load_dataset(cfg)
        X_tr, X_te, y_tr, y_te = split(X, y, cfg)
    Y_tr, Y_te = encode_labels(y_tr, cfg.labels), encode_labels(y_te, cfg.labels)
    print("train", X_tr.shape, "test", X_te.shape)

    model = build_model(cfg)
    history = model.fit(X_tr, Y_tr, epochs=cfg.epochs, batch_size=cfg.batch_size,
                        validation_split=cfg.validation_split)
    cfg.model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(cfg.model_path)

    out = cfg.output_dir
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history.history).rename_axis("epoch").to_csv(out / "training_history.csv")
    plot_history(history.history, "accuracy", out / "accuracy_curve.png")
    plot_history(history.history, "loss", out / "loss_curve.png")
    loss, acc = model.evaluate(X_te, Y_te, verbose=0)
    (out / "test_score.json").write_text(json.dumps({"loss": loss, "accuracy": acc}, indent=2))
    print(f"test accuracy: {acc:.4f}")


if __name__ == "__main__":
    main()
