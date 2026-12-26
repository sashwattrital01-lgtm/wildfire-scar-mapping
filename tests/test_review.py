from io import BytesIO

import numpy as np
import pytest
from PIL import Image

from wildfire_scar_mapping.review import compare, diagnostic, mask_png, paired_interval
from wildfire_scar_mapping.visuals import MISSING_GREY

MASK = np.array([[[1, 0], [-1, 1]], [[0, 1], [1, 1]]])
A = np.array([[[1, 1], [1, 0]], [[0, 1], [1, 1]]], dtype=bool)
B = np.array([[[1, 0], [0, 1]], [[0, 1], [0, 0]]], dtype=bool)


def test_paired_scores_exclude_invalid():
    scores = compare(MASK, A, B, ["a", "b"])
    assert scores.disagree.tolist() == [2, 2]
    assert scores.missed.tolist() == [1, 0]
    assert scores.extra.tolist() == [1, 0]
    np.testing.assert_allclose(scores.delta, [-2 / 3, 2 / 3])


def test_swapping_models_reverses_gain():
    ab = compare(MASK, A, B, ["a", "b"])
    ba = compare(MASK, B, A, ["a", "b"])
    np.testing.assert_allclose(ab.delta, -ba.delta)


def test_bootstrap_is_paired_and_repeatable():
    assert paired_interval([0.32, 0.32]) == pytest.approx((0.32, 0.32))
    assert paired_interval([1, 0, -1]) == paired_interval([1, 0, -1])
    with pytest.raises(ValueError):
        paired_interval([])


def test_mask_round_trip():
    data = mask_png(A[0], MASK[0])
    np.testing.assert_array_equal(np.asarray(Image.open(BytesIO(data))), [[1, 1], [255, 0]])


def test_unscored_pixel_has_own_colour():
    rendered = diagnostic(np.zeros((2, 2, 3), dtype=np.uint8), MASK[0], A[0])
    assert tuple(rendered[1, 0]) == MISSING_GREY


def test_misaligned_inputs_rejected():
    with pytest.raises(ValueError):
        compare(MASK, A, B[:1], ["a", "b"])
    with pytest.raises(ValueError):
        compare(MASK, A, B, ["a"])
    with pytest.raises(ValueError):
        compare(MASK * 0 - 1, A, B, ["a", "b"])
