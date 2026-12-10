from brain_tumor.plots import plot_confusion, plot_history


def test_plots_save(tmp_path):
    h = {"accuracy": [0.5, 0.7], "val_accuracy": [0.4, 0.6]}
    plot_history(h, "accuracy", tmp_path / "a.png")
    plot_confusion([[3, 1], [0, 4]], ["x", "y"], tmp_path / "c.png")
    assert (tmp_path / "a.png").exists() and (tmp_path / "c.png").exists()
