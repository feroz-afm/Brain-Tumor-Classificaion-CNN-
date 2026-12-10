import json
from pathlib import Path

import numpy as np

from brain_tumor.metrics import confusion, report_from_confusion

RESULTS = Path(__file__).resolve().parents[1] / "results" / "metrics.json"


def test_confusion_counts():
    cm = confusion([0, 1, 1, 2], [0, 1, 2, 2], 3)
    assert cm.tolist() == [[1, 0, 0], [0, 1, 1], [0, 0, 1]]


def test_report_on_perfect_predictions():
    r = report_from_confusion(np.eye(3) * 5, ["a", "b", "c"])
    assert r["accuracy"] == 1.0 and r["macro_f1"] == 1.0


def test_recorded_results_are_consistent():
    m = json.loads(RESULTS.read_text())
    cm = m["confusion_matrix"]["matrix"]
    r = report_from_confusion(cm, m["confusion_matrix"]["labels"])
    assert np.sum(cm) == m["test_samples"] == 327
    assert round(r["accuracy"], 4) == m["test_accuracy"]
    assert round(r["macro_f1"], 4) == m["macro_f1"]
