"""Training curves and confusion-matrix plots."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402


def plot_history(history: dict, metric: str = "accuracy", path=None):
    """Plot train vs validation ``metric`` from a Keras ``history.history`` dict."""
    fig, ax = plt.subplots(figsize=(10, 5))
    epochs = np.arange(1, len(history[metric]) + 1)
    ax.plot(epochs, history[metric], color="#d62728", label=f"Training {metric}")
    ax.plot(epochs, history[f"val_{metric}"], color="#1f77b4", label=f"Validation {metric}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(metric.capitalize())
    ax.legend(loc="best")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=120)
    return fig
