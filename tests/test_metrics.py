import numpy as np
import pytest

from cortexlocal_tracking.contours import Contour, resample_by_arc_length
from cortexlocal_tracking.metrics import (
    equal_position_distances_mm,
    percentile_95_distance_mm,
    symmetric_mean_distance_mm,
)

ISOTROPIC = (0.1, 0.1)
ANISOTROPIC = (0.1, 0.3)


def _line(n_points: int = 21) -> np.ndarray:
    return np.column_stack([np.linspace(0.0, 20.0, n_points), np.zeros(n_points)])


def _resampled_arc() -> np.ndarray:
    angles = np.linspace(0.0, np.pi / 2, 9)
    arc = Contour(np.column_stack([30.0 * np.cos(angles), 30.0 * np.sin(angles)]))
    return resample_by_arc_length(arc, ISOTROPIC)


def test_identical_contours_are_at_zero_distance() -> None:
    arc = _resampled_arc()

    assert symmetric_mean_distance_mm(arc, arc, ISOTROPIC) == pytest.approx(0.0, abs=1e-12)
    assert percentile_95_distance_mm(arc, arc, ISOTROPIC) == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_allclose(equal_position_distances_mm(arc, arc, ISOTROPIC), 0.0, atol=1e-12)


def test_equal_position_distance_of_a_shifted_curve_equals_the_shift() -> None:
    arc = _resampled_arc()
    shifted = arc + np.array([3.0, -4.0])

    distances = equal_position_distances_mm(arc, shifted, ISOTROPIC)

    np.testing.assert_allclose(distances, 0.5)


def test_equal_position_distance_uses_the_voxel_size_of_each_axis() -> None:
    arc = _resampled_arc()
    shifted = arc + np.array([0.0, 2.0])

    distances = equal_position_distances_mm(arc, shifted, ANISOTROPIC)

    np.testing.assert_allclose(distances, 0.6)


def test_nearest_distances_of_a_line_shifted_sideways_equal_the_shift() -> None:
    line = _line()
    shifted = line + np.array([0.0, 5.0])

    assert symmetric_mean_distance_mm(line, shifted, ISOTROPIC) == pytest.approx(0.5)
    assert percentile_95_distance_mm(line, shifted, ISOTROPIC) == pytest.approx(0.5)


def test_nearest_distance_ignores_a_slide_along_the_contour_except_at_the_ends() -> None:
    line = _line()
    slid = line + np.array([2.0, 0.0])

    mean_nearest = symmetric_mean_distance_mm(line, slid, ISOTROPIC)
    mean_equal_position = equal_position_distances_mm(line, slid, ISOTROPIC).mean()

    assert mean_equal_position == pytest.approx(0.2)
    assert mean_nearest < 0.1 * mean_equal_position


def test_nearest_distance_is_measured_to_the_segment_and_not_only_to_its_ends() -> None:
    dense = _line(21)
    coarse = np.array([[0.0, 0.0], [20.0, 0.0]])

    assert symmetric_mean_distance_mm(dense, coarse, ISOTROPIC) == pytest.approx(0.0, abs=1e-12)


def test_percentile_exceeds_the_mean_when_one_part_deviates() -> None:
    line = _line(101)
    bumped = line.copy()
    bumped[45:56, 1] = 6.0

    mean = symmetric_mean_distance_mm(line, bumped, ISOTROPIC)
    percentile = percentile_95_distance_mm(line, bumped, ISOTROPIC)

    assert 0.0 < mean < percentile <= 0.6 + 1e-9


def test_symmetric_distance_does_not_depend_on_the_order_of_the_contours() -> None:
    arc = _resampled_arc()
    other = arc * 1.1

    forward = symmetric_mean_distance_mm(arc, other, ISOTROPIC)
    backward = symmetric_mean_distance_mm(other, arc, ISOTROPIC)

    assert forward == pytest.approx(backward)


def test_equal_position_distance_rejects_different_point_counts() -> None:
    with pytest.raises(ValueError, match="same number of points"):
        equal_position_distances_mm(_line(21), _line(11), ISOTROPIC)
