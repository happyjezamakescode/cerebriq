import numpy as np
import pytest
from scipy.ndimage import map_coordinates

from cortexlocal_tracking.contours import BOUNDARIES, SIDES, evaluate_curve, resample_by_arc_length
from cortexlocal_tracking.metrics import equal_position_distances_mm, symmetric_mean_distance_mm
from cortexlocal_tracking.phantom import (
    BAND_INTENSITY,
    GAP_INTENSITY,
    INTERIOR_INTENSITY,
    PhantomSpec,
    make_phantom,
    true_boundary_points,
)

SMALL = {"shape": (120, 96, 12), "voxel_size_mm": (0.2, 0.2, 0.6)}
IN_PLANE = (0.2, 0.2)
THIN = (4, 8)


def _clean(**changes: object) -> PhantomSpec:
    return PhantomSpec(**(SMALL | {"noise_sd": 0.0} | changes))


def _thickness_mm(phantom_truth, slice_index: int, side: str) -> np.ndarray:
    record = phantom_truth.slices[slice_index]
    outer = resample_by_arc_length(record.contours[(side, "outer")], IN_PLANE)
    inner = resample_by_arc_length(record.contours[(side, "inner")], IN_PLANE)
    return equal_position_distances_mm(outer, inner, IN_PLANE)


def test_phantom_has_the_shape_and_voxel_size_of_the_toy_scan_by_default() -> None:
    phantom = make_phantom()

    assert phantom.volume.data.shape == (240, 192, 36)
    assert phantom.volume.voxel_size_mm == (0.1, 0.1, 0.6)
    assert phantom.truth.shape == (240, 192, 36)


def test_every_slice_has_the_four_true_contours() -> None:
    truth = make_phantom(_clean()).truth

    assert sorted(truth.slices) == list(range(12))
    for record in truth.slices.values():
        assert record.status == "drawn"
        assert set(record.contours) == {
            (side, boundary) for side in SIDES for boundary in BOUNDARIES
        }


def test_true_contours_stay_inside_the_image() -> None:
    truth = make_phantom(_clean()).truth

    for record in truth.slices.values():
        for contour in record.contours.values():
            assert (contour.points >= 0).all()
            assert (contour.points[:, 0] <= 119).all()
            assert (contour.points[:, 1] <= 95).all()


def test_curve_through_the_truth_matches_the_formula() -> None:
    spec = _clean(thin_slices=THIN)
    truth = make_phantom(spec).truth

    for side in SIDES:
        for boundary in BOUNDARIES:
            curve = evaluate_curve(truth.slices[6].contours[(side, boundary)], IN_PLANE)
            exact = true_boundary_points(spec, 6, side, boundary, 2001)
            assert symmetric_mean_distance_mm(curve, exact, (1.0, 1.0)) < 0.01


@pytest.mark.parametrize("slice_index", [0, 5, 11])
def test_image_edges_sit_on_the_true_boundaries(slice_index: int) -> None:
    spec = _clean()
    image = make_phantom(spec).volume.data[:, :, slice_index]

    for side in SIDES:
        outer = true_boundary_points(spec, slice_index, side, "outer", 50)
        inner = true_boundary_points(spec, slice_index, side, "inner", 50)
        at_outer = map_coordinates(image, outer.T, order=3)
        at_inner = map_coordinates(image, inner.T, order=3)
        np.testing.assert_allclose(at_outer, (GAP_INTENSITY + BAND_INTENSITY) / 2, atol=0.03)
        np.testing.assert_allclose(at_inner, (BAND_INTENSITY + INTERIOR_INTENSITY) / 2, atol=0.03)


def test_the_two_sides_mirror_each_other_without_a_thin_spot() -> None:
    truth = make_phantom(_clean()).truth

    np.testing.assert_allclose(
        _thickness_mm(truth, 6, "image_left"), _thickness_mm(truth, 6, "image_right")
    )


def test_thin_spot_thins_one_side_on_the_marked_slices_only() -> None:
    truth = make_phantom(_clean(thin_slices=THIN, thin_side="image_left", thin_depth=0.6)).truth

    left = _thickness_mm(truth, 6, "image_left")
    right = _thickness_mm(truth, 6, "image_right")

    assert truth.lesion_slices == frozenset({4, 5, 6, 7, 8})
    assert left.min() < 0.5 * right.min()
    np.testing.assert_allclose(
        _thickness_mm(truth, 2, "image_left"), _thickness_mm(truth, 2, "image_right")
    )
    np.testing.assert_allclose(
        _thickness_mm(truth, 10, "image_left"), _thickness_mm(truth, 10, "image_right")
    )


def test_thin_spot_leaves_both_ends_of_the_contour_almost_untouched() -> None:
    plain = make_phantom(_clean()).truth
    thinned = make_phantom(_clean(thin_slices=THIN)).truth

    plain_inner = plain.slices[6].contours[("image_left", "inner")].points
    thinned_inner = thinned.slices[6].contours[("image_left", "inner")].points

    assert np.linalg.norm(plain_inner[0] - thinned_inner[0]) < 0.05
    assert np.linalg.norm(plain_inner[-1] - thinned_inner[-1]) < 0.05
    assert np.linalg.norm(plain_inner - thinned_inner, axis=1).max() > 2.0


def test_thin_spot_is_deepest_in_the_middle_of_its_stretch() -> None:
    truth = make_phantom(_clean(thin_slices=THIN)).truth

    thinnest = {k: _thickness_mm(truth, k, "image_left").min() for k in (4, 6, 8)}

    assert thinnest[6] < thinnest[4]
    assert thinnest[6] < thinnest[8]


def test_neighbouring_slices_differ_by_a_small_step() -> None:
    truth = make_phantom(_clean()).truth

    for k in range(11):
        here = resample_by_arc_length(truth.slices[k].contours[("image_left", "outer")], IN_PLANE)
        there = resample_by_arc_length(
            truth.slices[k + 1].contours[("image_left", "outer")], IN_PLANE
        )
        step_voxels = equal_position_distances_mm(here, there, (1.0, 1.0)).max()
        assert 0.0 < step_voxels < 4.0


def test_shape_does_not_change_linearly_along_the_stack() -> None:
    truth = make_phantom(_clean()).truth
    first, middle, last = (
        resample_by_arc_length(truth.slices[k].contours[("image_left", "outer")], IN_PLANE)
        for k in (2, 5, 8)
    )

    interpolated = 0.5 * (first + last)

    assert equal_position_distances_mm(interpolated, middle, (1.0, 1.0)).mean() > 0.5


def test_noise_is_reproducible_and_depends_on_the_seed() -> None:
    noisy = PhantomSpec(**SMALL, noise_sd=0.05, seed=3)

    first = make_phantom(noisy).volume.data
    again = make_phantom(noisy).volume.data
    other = make_phantom(PhantomSpec(**SMALL, noise_sd=0.05, seed=4)).volume.data

    np.testing.assert_array_equal(first, again)
    assert not np.array_equal(first, other)


def test_noise_has_the_requested_level() -> None:
    clean = make_phantom(_clean()).volume.data
    noisy = make_phantom(PhantomSpec(**SMALL, noise_sd=0.05)).volume.data

    bright = clean > 0.3

    assert (noisy - clean)[bright].std() == pytest.approx(0.05, rel=0.1)
    assert (noisy >= 0).all()


def test_noise_does_not_change_the_truth() -> None:
    clean = make_phantom(_clean()).truth
    noisy = make_phantom(PhantomSpec(**SMALL, noise_sd=0.05)).truth

    np.testing.assert_array_equal(
        clean.slices[3].contours[("image_right", "inner")].points,
        noisy.slices[3].contours[("image_right", "inner")].points,
    )


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"thin_slices": (8, 12)}, "slices 0 to 11"),
        ({"thin_slices": (6, 4)}, "slices 0 to 11"),
        ({"thin_side": "left"}, "Unknown side"),
        ({"thin_depth": 1.0}, "not including, 1"),
        ({"noise_sd": -0.1}, "zero or a positive value"),
    ],
)
def test_spec_rejects_values_that_make_no_phantom(changes: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        PhantomSpec(**(SMALL | changes))


def test_true_boundary_points_rejects_unknown_names_and_slices() -> None:
    spec = _clean()

    with pytest.raises(ValueError, match="Unknown contour"):
        true_boundary_points(spec, 0, "image_left", "middle", 5)
    with pytest.raises(IndexError, match="slices 0 to 11"):
        true_boundary_points(spec, 12, "image_left", "outer", 5)
