import pytest

from brain_tumor.model import CONV_BLOCKS, count_params


def test_param_count_matches_notebook_summary():
    assert count_params(150, 4) == 1_283_716


def test_eight_conv_layers():
    assert [f for f, _, _ in CONV_BLOCKS] == [64, 64, 64, 128, 128, 128, 128, 256]


def test_keras_model_builds():
    pytest.importorskip("tensorflow")
    from brain_tumor.model import build_model

    model = build_model()
    assert model.count_params() == 1_283_716
    assert model.output_shape == (None, 4)
