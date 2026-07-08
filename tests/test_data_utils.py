import random

import numpy as np
import pytest

from pneumonia_detection import data_utils


@pytest.fixture
def image_tree(tmp_path):
    """Create a directory with two class sub-folders of image files."""
    normal = tmp_path / "Normal"
    pneumonia = tmp_path / "Pneumonia"
    normal.mkdir()
    pneumonia.mkdir()

    for i in range(5):
        (normal / f"n{i}.jpg").write_text("x")
        (pneumonia / f"p{i}.jpg").write_text("x")

    return tmp_path


def test_select_image_by_category_counts_and_membership(image_tree):
    random.seed(0)
    result = data_utils.select_image_by_category(str(image_tree), 3)

    assert set(result.keys()) == {"Normal", "Pneumonia"}
    for class_name, paths in result.items():
        assert len(paths) == 3
        # Selection is without replacement within a category.
        assert len(set(paths)) == 3
        for path in paths:
            assert class_name in path
            assert path.split("/")[-1].endswith(".jpg")


def test_select_image_by_category_zero_per_category(image_tree):
    result = data_utils.select_image_by_category(str(image_tree), 0)
    assert result == {"Normal": [], "Pneumonia": []}


def test_get_weight_balanced_two_classes():
    y = np.array([0, 0, 0, 1])  # imbalanced: class 1 is rarer
    weights = data_utils.get_weight(y)

    assert len(weights) == 2
    # The minority class must receive the larger weight.
    assert weights[1] > weights[0]


def test_get_weight_balanced_equal_classes():
    y = np.array([0, 0, 1, 1])
    weights = data_utils.get_weight(y)

    assert weights[0] == pytest.approx(1.0)
    assert weights[1] == pytest.approx(1.0)
