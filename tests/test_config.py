import pytest

from brain_tumor.config import CLASS_NAMES, LABELS, Config, load_config


def test_defaults_match_notebook():
    c = Config()
    assert (c.image_size, c.test_size, c.random_state, c.epochs) == (150, 0.1, 101, 50)


def test_label_order():
    assert LABELS == ["glioma_tumor", "meningioma_tumor", "no_tumor", "pituitary_tumor"]
    assert len(CLASS_NAMES) == 4


def test_yaml_override(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("epochs: 5\ndata_dir: /tmp/x\n")
    c = load_config(p)
    assert c.epochs == 5 and str(c.data_dir) == "/tmp/x"


def test_unknown_key(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("lr: 1\n")
    with pytest.raises(TypeError):
        load_config(p)
