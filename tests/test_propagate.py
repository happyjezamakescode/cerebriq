import numpy as np
import pytest

from cortexlocal_tracking import propagate as propagate_module
from cortexlocal_tracking.checks import (
    CARRY_DISAGREEMENT,
    CROSSING,
    LARGE_GAP,
    LESION,
    OUTSIDE_KEY_RANGE,
    POOR_LOCAL_FIT,
)
from cortexlocal_tracking.contours import (
    BOUNDARIES,
    SIDES,
    Contour,
    ContourSet,
    SliceRecord,
    evaluate_curve,
    resample_by_arc_length,
)
from cortexlocal_tracking.io import Volume
from cortexlocal_tracking.metrics import nearest_distances_mm, symmetric_mean_distance_mm
from cortexlocal_tracking.phantom import PhantomSpec, make_phantom
from cortexlocal_tracking.propagate import (
    PropagationSettings,
    correct_slice,
    fit_control_points,
    interpolate_samples,
    propagate,
)

SHAPE = (80, 60, 13)
VOXEL_SIZE_MM = (0.1, 0.1, 0.5)
IN_PLANE = (0.1, 0.1)
LEFT_OUTER = ("image_left", "outer")
LEFT_INNER = ("image_left", "inner")
BASELINE = PropagationSettings(method="interpolate")
# Carried points are spread again along a polyline, which moves them by a few millionths.
CARRY_ATOL = 1e-3


def _arc(radius: float, center: tuple[float, float] = (40.0, 40.0)) -> Contour:
    angles = np.linspace(0.2, 1.6, 7)
    return Contour(
        np.column_stack([center[0] - radius * np.sin(angles), center[1] - radius * np.cos(angles)])
    )


def _moved(
    contour: Contour, shift: tuple[float, float] = (0.0, 0.0), scale: float = 1.0
) -> Contour:
    center = np.array([40.0, 40.0])
    return Contour((contour.points - center) * scale + center + np.asarray(shift))


def _band(shift: tuple[float, float] = (0.0, 0.0), scale: float = 1.0) -> SliceRecord:
    """A drawn slice with an outer and an inner contour on the left side."""
    return SliceRecord(
        {
            LEFT_OUTER: _moved(_arc(30.0), shift, scale),
            LEFT_INNER: _moved(_arc(22.0), shift, scale),
        },
        "drawn",
    )


def _contour_set(
    slices: dict[int, SliceRecord], lesion: frozenset[int] = frozenset()
) -> ContourSet:
    return ContourSet(SHAPE, VOXEL_SIZE_MM, slices, lesion)


def _samples(record: SliceRecord, key: tuple[str, str] = LEFT_OUTER) -> np.ndarray:
    return resample_by_arc_length(record.contours[key], IN_PLANE)


class _DriftingFlow:
    """Stands in for the image: every step moves the points by the same amount."""

    step = np.array([0.0, 0.0])
    moves: list[tuple[int, int]] = []

    def __init__(self, *_args: object, **_kwargs: object) -> None:
        type(self).moves = []

    def move(self, points: np.ndarray, from_slice: int, to_slice: int) -> np.ndarray:
        type(self).moves.append((from_slice, to_slice))
        return points + type(self).step


@pytest.fixture
def drifting_flow(monkeypatch: pytest.MonkeyPatch) -> type[_DriftingFlow]:
    monkeypatch.setattr(propagate_module, "SliceFlow", _DriftingFlow)
    _DriftingFlow.step = np.array([0.0, 0.0])
    return _DriftingFlow


def _blank_volume() -> Volume:
    return Volume(np.zeros(SHAPE), VOXEL_SIZE_MM)


def test_interpolation_is_exact_for_a_shift_that_is_linear_along_the_stack() -> None:
    start, end = _band(), _band(shift=(8.0, -4.0))

    result = propagate(_contour_set({2: start, 10: end}), settings=BASELINE)

    for k in range(3, 10):
        expected = _samples(start) + (k - 2) / 8 * np.array([8.0, -4.0])
        np.testing.assert_allclose(result.samples[k][LEFT_OUTER], expected, atol=1e-9)


def test_interpolation_is_exact_for_a_scaling_that_is_linear_along_the_stack() -> None:
    start, end = _band(), _band(scale=1.4)

    result = propagate(_contour_set({2: start, 10: end}), settings=BASELINE)

    for k in range(3, 10):
        expected = _samples(_band(scale=1.0 + 0.4 * (k - 2) / 8))
        np.testing.assert_allclose(result.samples[k][LEFT_OUTER], expected, atol=1e-9)


def test_interpolate_samples_returns_the_ends_at_fractions_zero_and_one() -> None:
    first, second = _samples(_band()), _samples(_band(shift=(3.0, 1.0)))

    np.testing.assert_array_equal(interpolate_samples(first, second, 0.0), first)
    np.testing.assert_array_equal(interpolate_samples(first, second, 1.0), second)


def test_slices_beyond_the_drawn_ones_copy_the_nearest_and_ask_for_a_check() -> None:
    start, end = _band(), _band(shift=(4.0, 0.0))

    result = propagate(_contour_set({4: start, 8: end}), settings=BASELINE)

    np.testing.assert_allclose(result.samples[1][LEFT_OUTER], _samples(start))
    np.testing.assert_allclose(result.samples[11][LEFT_OUTER], _samples(end))
    for k in (0, 3, 9, 12):
        assert result.contour_set.slices[k].status == "to_check"
        assert OUTSIDE_KEY_RANGE in result.contour_set.slices[k].check_reasons


def test_a_slice_between_two_close_drawn_slices_is_proposed_without_reasons() -> None:
    result = propagate(_contour_set({4: _band(), 8: _band(shift=(2.0, 0.0))}), settings=BASELINE)

    for k in (5, 6, 7):
        assert result.contour_set.slices[k].status == "proposed"
        assert result.contour_set.slices[k].check_reasons == ()


def test_drawn_slices_are_returned_untouched() -> None:
    start, end = _band(), _band(shift=(4.0, 0.0))

    result = propagate(_contour_set({4: start, 8: end}), settings=BASELINE)

    assert result.contour_set.slices[4] is start
    assert result.contour_set.slices[8] is end


def test_earlier_proposals_are_computed_again() -> None:
    stale = SliceRecord({LEFT_OUTER: _arc(5.0)}, "proposed")

    result = propagate(
        _contour_set({4: _band(), 6: stale, 8: _band(shift=(4.0, 0.0))}), settings=BASELINE
    )

    np.testing.assert_allclose(
        result.samples[6][LEFT_OUTER], _samples(_band(shift=(2.0, 0.0))), atol=1e-9
    )
    assert set(result.contour_set.slices[6].contours) == {LEFT_OUTER, LEFT_INNER}


def test_slice_range_limits_the_slices_that_are_filled() -> None:
    result = propagate(
        _contour_set({4: _band(), 8: _band()}), settings=BASELINE, slice_range=(3, 9)
    )

    assert sorted(result.contour_set.slices) == [3, 4, 5, 6, 7, 8, 9]


def test_lesion_slices_always_ask_for_a_check() -> None:
    result = propagate(
        _contour_set({4: _band(), 8: _band()}, lesion=frozenset({6})), settings=BASELINE
    )

    assert result.contour_set.slices[6].check_reasons == (LESION,)
    assert result.contour_set.slices[5].status == "proposed"
    assert result.contour_set.lesion_slices == frozenset({6})


def test_contours_that_come_too_close_are_reported_as_crossing() -> None:
    wide = SliceRecord({LEFT_OUTER: _arc(30.0), LEFT_INNER: _arc(22.0)}, "drawn")
    swapped = SliceRecord({LEFT_OUTER: _arc(22.0), LEFT_INNER: _arc(30.0)}, "drawn")

    result = propagate(_contour_set({4: wide, 8: swapped}), settings=BASELINE)

    assert CROSSING in result.contour_set.slices[6].check_reasons
    assert CROSSING not in result.contour_set.slices[5].check_reasons


def test_a_slice_far_from_every_drawn_slice_is_reported_as_a_large_gap() -> None:
    result = propagate(_contour_set({0: _band(), 12: _band()}), settings=BASELINE)

    flagged = [k for k, r in result.contour_set.slices.items() if LARGE_GAP in r.check_reasons]

    assert flagged == [5, 6, 7]


def test_a_drawn_slice_that_its_neighbours_predict_badly_marks_the_proposals_beside_it() -> None:
    surprising = _contour_set({2: _band(), 6: _band(shift=(0.0, 8.0)), 10: _band()})
    expected = _contour_set({2: _band(), 6: _band(), 10: _band()})

    flagged = propagate(surprising, settings=BASELINE).contour_set
    quiet = propagate(expected, settings=BASELINE).contour_set

    for k in (3, 4, 5, 7, 8, 9):
        assert POOR_LOCAL_FIT in flagged.slices[k].check_reasons
        assert POOR_LOCAL_FIT not in quiet.slices[k].check_reasons


def test_carry_moves_the_contour_with_the_image(drifting_flow: type[_DriftingFlow]) -> None:
    drifting_flow.step = np.array([1.0, 0.5])

    result = propagate(_contour_set({4: _band()}), _blank_volume(), slice_range=(2, 7))

    np.testing.assert_allclose(
        result.samples[7][LEFT_OUTER], _samples(_band()) + [3.0, 1.5], atol=CARRY_ATOL
    )
    np.testing.assert_allclose(
        result.samples[2][LEFT_OUTER], _samples(_band()) + [2.0, 1.0], atol=CARRY_ATOL
    )


def test_carry_blends_the_two_sides_by_distance(drifting_flow: type[_DriftingFlow]) -> None:
    drifting_flow.step = np.array([1.0, 0.0])

    result = propagate(_contour_set({4: _band(), 8: _band()}), _blank_volume())

    # From below the contour drifts by k - 4 voxels and from above by 8 - k.
    for k, expected_shift in ((5, 1.5), (6, 2.0), (7, 1.5)):
        np.testing.assert_allclose(
            result.samples[k][LEFT_OUTER],
            _samples(_band()) + [expected_shift, 0.0],
            atol=CARRY_ATOL,
        )


def test_carried_contours_that_disagree_ask_for_a_check(
    drifting_flow: type[_DriftingFlow],
) -> None:
    # The stand-in moves the points the same way in both directions, so the two
    # carried contours agree only when the two drawn slices are alike.
    drifting_flow.step = np.array([0.0, 1.0])
    alike = _contour_set({4: _band(), 8: _band()})
    apart = _contour_set({4: _band(), 8: _band(shift=(0.0, 8.0))})

    agreeing = propagate(alike, _blank_volume()).contour_set
    disagreeing = propagate(apart, _blank_volume()).contour_set

    assert CARRY_DISAGREEMENT not in agreeing.slices[6].check_reasons
    assert CARRY_DISAGREEMENT in disagreeing.slices[6].check_reasons


def test_carry_never_uses_the_image_of_a_lesion_slice(
    drifting_flow: type[_DriftingFlow],
) -> None:
    drifting_flow.step = np.array([1.0, 0.0])
    contours = _contour_set({2: _band(), 10: _band()}, lesion=frozenset({5, 6}))

    result = propagate(contours, _blank_volume())

    assert all(5 not in pair and 6 not in pair for pair in drifting_flow.moves)
    np.testing.assert_allclose(result.samples[5][LEFT_OUTER], _samples(_band()), atol=1e-9)
    np.testing.assert_allclose(
        result.samples[4][LEFT_OUTER], _samples(_band()) + [2.0, 0.0], atol=CARRY_ATOL
    )
    np.testing.assert_allclose(
        result.samples[7][LEFT_OUTER], _samples(_band()) + [3.0, 0.0], atol=CARRY_ATOL
    )


def _corrected_band() -> dict[tuple[str, str], Contour]:
    return dict(_band(shift=(0.0, 5.0)).contours)


def test_a_correction_becomes_a_drawn_slice() -> None:
    before = propagate(_contour_set({2: _band(), 6: _band(), 10: _band()}), settings=BASELINE)

    after = correct_slice(before, 8, _corrected_band(), settings=BASELINE)

    assert after.contour_set.slices[8].status == "drawn"
    np.testing.assert_array_equal(
        after.contour_set.slices[8].contours[LEFT_OUTER].points,
        _corrected_band()[LEFT_OUTER].points,
    )
    np.testing.assert_allclose(after.samples[8][LEFT_OUTER], _samples(_band(shift=(0.0, 5.0))))


def test_a_correction_changes_only_the_two_intervals_beside_it() -> None:
    before = propagate(_contour_set({2: _band(), 6: _band(), 10: _band()}), settings=BASELINE)

    after = correct_slice(before, 8, _corrected_band(), settings=BASELINE)

    for k in (0, 1, 2, 3, 4, 5, 6, 10, 11, 12):
        assert after.contour_set.slices[k] is before.contour_set.slices[k]
        assert after.samples[k] is before.samples[k]
    for k in (7, 9):
        assert after.contour_set.slices[k] is not before.contour_set.slices[k]
        np.testing.assert_allclose(
            after.samples[k][LEFT_OUTER], _samples(_band(shift=(0.0, 2.5))), atol=1e-9
        )
    assert sorted(after.contour_set.slices) == sorted(before.contour_set.slices)


def test_a_correction_gives_the_same_neighbours_as_starting_again() -> None:
    drawn = {2: _band(), 6: _band(), 10: _band()}
    before = propagate(_contour_set(drawn), settings=BASELINE)

    after = correct_slice(before, 8, _corrected_band(), settings=BASELINE)
    afresh = propagate(
        _contour_set(drawn | {8: SliceRecord(_corrected_band(), "drawn")}), settings=BASELINE
    )

    for k in (7, 9):
        np.testing.assert_array_equal(after.samples[k][LEFT_OUTER], afresh.samples[k][LEFT_OUTER])
        assert after.contour_set.slices[k].status == afresh.contour_set.slices[k].status
        assert (
            after.contour_set.slices[k].check_reasons == afresh.contour_set.slices[k].check_reasons
        )


def test_a_correction_beyond_the_last_drawn_slice_redoes_up_to_the_end() -> None:
    before = propagate(_contour_set({4: _band(), 8: _band()}), settings=BASELINE)

    after = correct_slice(before, 11, _corrected_band(), settings=BASELINE)

    for k in range(0, 8):
        assert after.contour_set.slices[k] is before.contour_set.slices[k]
    np.testing.assert_allclose(
        after.samples[12][LEFT_OUTER], _samples(_band(shift=(0.0, 5.0))), atol=1e-9
    )
    assert OUTSIDE_KEY_RANGE not in after.contour_set.slices[9].check_reasons
    assert OUTSIDE_KEY_RANGE in after.contour_set.slices[12].check_reasons


def test_a_drawn_slice_can_be_corrected_again() -> None:
    before = propagate(_contour_set({2: _band(), 6: _band(), 10: _band()}), settings=BASELINE)

    after = correct_slice(before, 6, _corrected_band(), settings=BASELINE)

    np.testing.assert_allclose(
        after.samples[4][LEFT_OUTER], _samples(_band(shift=(0.0, 2.5))), atol=1e-9
    )
    assert after.contour_set.slices[1] is before.contour_set.slices[1]
    assert after.contour_set.slices[11] is before.contour_set.slices[11]


def test_a_correction_with_carry_blends_from_the_corrected_slice(
    drifting_flow: type[_DriftingFlow],
) -> None:
    drifting_flow.step = np.array([1.0, 0.0])
    before = propagate(_contour_set({2: _band(), 10: _band()}), _blank_volume())

    after = correct_slice(before, 6, _corrected_band(), _blank_volume())

    # Slice 4 lies two steps from slice 2 and two steps from the corrected slice 6.
    expected = _samples(_band(shift=(2.0, 2.5)))
    np.testing.assert_allclose(after.samples[4][LEFT_OUTER], expected, atol=CARRY_ATOL)
    assert after.contour_set.slices[0] is before.contour_set.slices[0]
    assert after.contour_set.slices[12] is before.contour_set.slices[12]


def test_correct_slice_rejects_a_slice_that_was_not_filled() -> None:
    before = propagate(
        _contour_set({4: _band(), 8: _band()}), settings=BASELINE, slice_range=(3, 9)
    )

    with pytest.raises(ValueError, match="Correct one of those"):
        correct_slice(before, 11, _corrected_band(), settings=BASELINE)


@pytest.fixture(scope="module")
def phantom_errors() -> dict[tuple[str, tuple[int, ...]], float]:
    """Mean distance to the truth on a small phantom, by method and drawn slices."""
    spec = PhantomSpec(shape=(120, 96, 12), voxel_size_mm=(0.2, 0.2, 0.6))
    phantom = make_phantom(spec)
    voxel = phantom.truth.in_plane_voxel_size_mm
    errors: dict[tuple[str, tuple[int, ...]], float] = {}
    for drawn in ((5,), (2, 9)):
        start = ContourSet(
            spec.shape, spec.voxel_size_mm, {k: phantom.truth.slices[k] for k in drawn}
        )
        for method in ("interpolate", "carry"):
            result = propagate(start, phantom.volume, PropagationSettings(method=method))
            distances = [
                symmetric_mean_distance_mm(
                    result.samples[k][(side, boundary)],
                    resample_by_arc_length(
                        phantom.truth.slices[k].contours[(side, boundary)], voxel
                    ),
                    voxel,
                )
                for k in range(spec.shape[2])
                if k not in drawn
                for side in SIDES
                for boundary in BOUNDARIES
            ]
            errors[(method, drawn)] = float(np.mean(distances))
    return errors


@pytest.mark.parametrize("drawn", [(5,), (2, 9)])
def test_carry_beats_interpolation_on_the_phantom(
    phantom_errors: dict[tuple[str, tuple[int, ...]], float], drawn: tuple[int, ...]
) -> None:
    assert phantom_errors[("carry", drawn)] < 0.25 * phantom_errors[("interpolate", drawn)]
    assert phantom_errors[("carry", drawn)] < 0.2


def test_fit_control_points_stays_within_the_tolerance() -> None:
    samples = _samples(_band())

    contour = fit_control_points(samples, n_start=4, tolerance_voxels=0.5, max_control_points=41)

    curve = evaluate_curve(contour, (1.0, 1.0))
    assert nearest_distances_mm(samples, curve, (1.0, 1.0))[: len(samples)].max() <= 0.5
    np.testing.assert_allclose(contour.points[0], samples[0])
    np.testing.assert_allclose(contour.points[-1], samples[-1])


def test_fit_control_points_adds_points_for_a_tighter_tolerance() -> None:
    samples = _samples(_band())

    loose = fit_control_points(samples, 3, tolerance_voxels=2.0, max_control_points=41)
    tight = fit_control_points(samples, 3, tolerance_voxels=0.05, max_control_points=41)

    assert len(loose.points) < len(tight.points)
    assert (len(tight.points) - 3) % 2 == 0


def test_fit_control_points_stops_at_the_cap() -> None:
    wiggle = np.column_stack([np.linspace(0.0, 60.0, 201), 5.0 * np.sin(np.linspace(0, 40, 201))])

    contour = fit_control_points(wiggle, 3, tolerance_voxels=0.01, max_control_points=9)

    assert len(contour.points) == 9


def test_proposals_carry_about_as_many_control_points_as_the_drawn_slices() -> None:
    result = propagate(_contour_set({4: _band(), 8: _band(shift=(2.0, 0.0))}), settings=BASELINE)

    proposed = result.contour_set.slices[6].contours[LEFT_OUTER]

    assert len(proposed.points) == 7


def test_propagate_rejects_a_set_without_a_drawn_slice() -> None:
    with pytest.raises(ValueError, match="Draw the contours of at least one slice"):
        propagate(_contour_set({}), settings=BASELINE)


def test_propagate_rejects_a_range_outside_the_volume() -> None:
    with pytest.raises(ValueError, match="does not fit the volume"):
        propagate(_contour_set({4: _band()}), settings=BASELINE, slice_range=(0, 13))


def test_carry_asks_for_the_volume() -> None:
    with pytest.raises(ValueError, match="needs the volume"):
        propagate(_contour_set({4: _band()}))


def test_carry_rejects_a_volume_of_another_shape() -> None:
    other = Volume(np.zeros((10, 10, 13)), VOXEL_SIZE_MM)

    with pytest.raises(ValueError, match="Load the scan the contours belong to"):
        propagate(_contour_set({4: _band()}), other)


def test_settings_reject_an_unknown_method() -> None:
    with pytest.raises(ValueError, match="Unknown method"):
        PropagationSettings(method="guess")
