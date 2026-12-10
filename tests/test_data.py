import numpy as np
import pytest

from brain_tumor.config import LABELS, Config
from brain_tumor.data import encode_labels, load_dataset, load_folder, split

cv2 = pytest.importorskip("cv2")


def _make_dataset(root, n=3):
    for part in ("Training", "Testing"):
        for k, label in enumerate(LABELS):
            d = root / part / label
            d.mkdir(parents=True)
            for i in range(n):
                cv2.imwrite(str(d / f"{i}.jpg"), np.full((40, 60, 3), 40 * k, np.uint8))


def test_load_folder_resizes(tmp_path):
    _make_dataset(tmp_path)
    X, y = load_folder(tmp_path / "Training", LABELS, 32)
    assert X.shape == (12, 32, 32, 3) and set(y) == set(LABELS)


def test_merge_and_keep_official_split(tmp_path):
    _make_dataset(tmp_path)
    cfg = Config(data_dir=tmp_path, image_size=16)
    X, y = load_dataset(cfg)
    assert len(X) == 24
    (Xtr, _), (Xte, _) = load_dataset(cfg, merge_splits=False)
    assert len(Xtr) == len(Xte) == 12


def test_split_is_deterministic(tmp_path):
    _make_dataset(tmp_path, n=5)
    cfg = Config(data_dir=tmp_path, image_size=8)
    X, y = load_dataset(cfg)
    a = split(X, y, cfg)
    b = split(X, y, cfg)
    assert np.array_equal(a[3], b[3]) and len(a[1]) == 4


def test_encode_labels_one_hot():
    Y = encode_labels(["no_tumor", "glioma_tumor"], LABELS)
    assert Y.tolist() == [[0, 0, 1, 0], [1, 0, 0, 0]]


def test_encode_rejects_unknown():
    with pytest.raises(ValueError):
        encode_labels(["tumor"], LABELS)
