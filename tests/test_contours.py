import numpy as np
import pytest

from cortexlocal_tracking.contours import (
    Contour,
    ContourSet,
    SliceRecord,
    evaluate_curve,
    polyline_length_mm,
    resample_by_arc_length,
)

ISOTROPIC = (0.1, 0.1)
ANISOTROPIC = (0.1, 0.3)


def _quarter_circle(radius: float = 30.0, n_points: int = 9) -> Contour:
    angles = np.linspace(0.0, np.pi / 2, n_points)
    return Contour(np.column_stack([radius * np.cos(angles), radius * np.sin(angles)]))


def _unevenly_spaced_line() -> Contour:
    return Contour(np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [10.0, 10.0]]))


def test_contour_points_cannot_be_modified() -> None:
    contour = Contour(np.array([[0.0, 0.0], [1.0, 2.0]]))

    with pytest.raises(ValueError, match="read-only"):
        contour.points[0, 0] = 5.0


def test_contour_does_not_freeze_the_array_it_was_built_from() -> None:
    source = np.array([[0.0, 0.0], [1.0, 2.0]])

    Contour(source)
    source[0, 0] = 5.0

    assert source[0, 0] == 5.0


@pytest.mark.parametrize(
    "points",
    [[[1.0, 2.0]], [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], [1.0, 2.0]],
)
def test_contour_rejects_wrong_shape(points: list) -> None:
    with pytest.raises(ValueError, match="at least two"):
        Contour(np.array(points))


def test_contour_rejects_repeated_neighbouring_points() -> None:
    with pytest.raises(ValueError, match="Control points 1 and 2 are identical"):
        Contour(np.array([[0.0, 0.0], [1.0, 1.0], [1.0, 1.0], [2.0, 0.0]]))


def test_contour_rejects_points_that_are_not_finite() -> None:
    with pytest.raises(ValueError, match="not a finite number"):
        Contour(np.array([[0.0, 0.0], [np.nan, 1.0]]))


def test_contour_accepts_a_curve_that_returns_to_an_earlier_point() -> None:
    contour = Contour(np.array([[0.0, 0.0], [1.0, 1.0], [0.0, 0.0]]))

    assert len(contour.points) == 3


def test_slice_record_rejects_unknown_status() -> None:
    with pytest.raises(ValueError, match="Unknown status"):
        SliceRecord(contours={}, status="finished")


def test_slice_record_rejects_unknown_side() -> None:
    contour = Contour(np.array([[0.0, 0.0], [1.0, 1.0]]))

    with pytest.raises(ValueError, match='Unknown contour "left/outer"'):
        SliceRecord(contours={("left", "outer"): contour}, status="drawn")


def test_contour_set_rejects_slice_outside_volume() -> None:
    record = SliceRecord(contours={}, status="drawn")

    with pytest.raises(ValueError, match=r"Slices \[4\] do not exist"):
        ContourSet(shape=(8, 8, 4), voxel_size_mm=(0.1, 0.1, 0.5), slices={4: record})


def test_contour_set_rejects_lesion_slice_outside_volume() -> None:
    with pytest.raises(ValueError, match=r"Slices \[-1\] do not exist"):
        ContourSet(shape=(8, 8, 4), voxel_size_mm=(0.1, 0.1, 0.5), lesion_slices=frozenset({-1}))


def test_evaluate_curve_passes_through_every_control_point() -> None:
    contour = _quarter_circle()

    curve = evaluate_curve(contour, ISOTROPIC)

    for point in contour.points:
        assert np.linalg.norm(curve - point, axis=1).min() < 1e-9


def test_evaluate_curve_stays_close_to_the_circle_it_samples() -> None:
    curve = evaluate_curve(_quarter_circle(radius=30.0), ISOTROPIC)

    assert np.abs(np.linalg.norm(curve, axis=1) - 30.0).max() < 0.05


def test_evaluate_curve_rejects_fewer_than_two_points() -> None:
    with pytest.raises(ValueError, match="at least 2 points"):
        evaluate_curve(_quarter_circle(), ISOTROPIC, n_points=1)


def test_resample_keeps_both_ends() -> None:
    contour = _quarter_circle()

    samples = resample_by_arc_length(contour, ISOTROPIC)

    assert samples.shape == (101, 2)
    np.testing.assert_allclose(samples[0], contour.points[0], atol=1e-12)
    np.testing.assert_allclose(samples[-1], contour.points[-1], atol=1e-12)


def test_resample_spaces_points_equally_on_a_line_with_uneven_control_points() -> None:
    samples = resample_by_arc_length(_unevenly_spaced_line(), ISOTROPIC, n_samples=11)

    np.testing.assert_allclose(samples[:, 0], np.linspace(0.0, 10.0, 11), atol=1e-9)
    np.testing.assert_allclose(samples[:, 1], np.linspace(0.0, 10.0, 11), atol=1e-9)


def test_resample_spaces_points_equally_in_millimetres_on_a_curve() -> None:
    samples = resample_by_arc_length(_quarter_circle(), ISOTROPIC)

    steps_mm = np.linalg.norm(np.diff(samples, axis=0) * np.asarray(ISOTROPIC), axis=1)

    np.testing.assert_allclose(steps_mm, steps_mm.mean(), rtol=1e-3)
    assert steps_mm.sum() == pytest.approx(0.1 * 30.0 * np.pi / 2, rel=1e-3)


def test_resample_spaces_points_equally_in_millimetres_with_unequal_voxels() -> None:
    samples = resample_by_arc_length(_quarter_circle(), ANISOTROPIC)

    steps_mm = np.linalg.norm(np.diff(samples, axis=0) * np.asarray(ANISOTROPIC), axis=1)
    steps_voxels = np.linalg.norm(np.diff(samples, axis=0), axis=1)

    np.testing.assert_allclose(steps_mm, steps_mm.mean(), rtol=1e-3)
    assert steps_voxels.max() > 2 * steps_voxels.min()


def test_resample_rejects_fewer_than_two_samples() -> None:
    with pytest.raises(ValueError, match="at least 2 points"):
        resample_by_arc_length(_quarter_circle(), ISOTROPIC, n_samples=1)


def test_polyline_length_uses_the_voxel_size() -> None:
    points = np.array([[0.0, 0.0], [3.0, 0.0], [3.0, 4.0]])

    assert polyline_length_mm(points, ANISOTROPIC) == pytest.approx(0.3 + 1.2)
