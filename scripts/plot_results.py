#!/usr/bin/env python
"""Re-draw the training curves and confusion matrix from the files in results/."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import pandas as pd  # noqa: E402

from brain_tumor.plots import plot_confusion, plot_history  # noqa: E402

if __name__ == "__main__":
    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    hist = pd.read_csv(ROOT / "results" / "training_history.csv").to_dict("list")
    plot_history(hist, "accuracy", out / "accuracy_curve.png")
    plot_history(hist, "loss", out / "loss_curve.png")
    cm = json.loads((ROOT / "results" / "metrics.json").read_text())["confusion_matrix"]
    plot_confusion(cm["matrix"], cm["labels"], out / "confusion_matrix.png")
    print("saved to", out)
