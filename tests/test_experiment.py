import numpy as np
import pytest

from cortexlocal_tracking.experiment import (
    evenly_spread_slices,
    keep_drawn,
    simulate_corrections,
    slice_errors,
)
from cortexlocal_tracking.phantom import Phantom, PhantomSpec, make_phantom
from cortexlocal_tracking.propagate import PropagationSettings, propagate

BASELINE = PropagationSettings(method="interpolate")


@pytest.fixture(scope="module")
def phantom() -> Phantom:
    spec = PhantomSpec(
        shape=(120, 96, 12), voxel_size_mm=(0.2, 0.2, 0.6), noise_sd=0.0, thin_slices=(7, 9)
    )
    return make_phantom(spec)


@pytest.mark.parametrize(
    ("count", "expected"), [(1, (18,)), (2, (9, 27)), (3, (6, 18, 30)), (36, tuple(range(36)))]
)
def test_evenly_spread_slices_centres_each_part_of_the_range(
    count: int, expected: tuple[int, ...]
) -> None:
    assert evenly_spread_slices(0, 35, count) == expected


def test_evenly_spread_slices_respects_the_start_of_the_range() -> None:
    assert evenly_spread_slices(12, 23, 2) == (15, 21)


@pytest.mark.parametrize("count", [0, 13])
def test_evenly_spread_slices_rejects_an_impossible_count(count: int) -> None:
    with pytest.raises(ValueError, match="Use 1 to 12"):
        evenly_spread_slices(0, 11, count)


def test_keep_drawn_keeps_the_chosen_slices_and_the_lesion_marks(phantom: Phantom) -> None:
    kept = keep_drawn(phantom.truth, (2, 9))

    assert sorted(kept.slices) == [2, 9]
    assert kept.slices[2] is phantom.truth.slices[2]
    assert kept.lesion_slices == frozenset({7, 8, 9})


def test_slice_errors_cover_both_boundaries_of_every_slice_left_out(phantom: Phantom) -> None:
    result = propagate(keep_drawn(phantom.truth, (2, 9)), settings=BASELINE)

    errors = slice_errors(phantom.truth, result)

    assert len(errors) == 2 * 10
    assert {e.slice_index for e in errors} == set(range(12)) - {2, 9}
    assert {e.boundary for e in errors} == {"outer", "inner"}
    by_slice = {(e.slice_index, e.boundary): e for e in errors}
    assert by_slice[(5, "outer")].slices_to_nearest_drawn == 3
    assert by_slice[(11, "inner")].slices_to_nearest_drawn == 2
    assert by_slice[(8, "outer")].is_lesion
    assert not by_slice[(5, "outer")].is_lesion
    assert all(e.mean_distance_mm > 0 for e in errors)


def test_slice_errors_are_zero_when_the_proposal_is_the_truth(phantom: Phantom) -> None:
    flat = make_phantom(PhantomSpec(shape=(120, 96, 1), voxel_size_mm=(0.2, 0.2, 0.6)))
    stack = keep_drawn(flat.truth, (0,))
    stack = type(stack)(shape=(120, 96, 3), voxel_size_mm=stack.voxel_size_mm, slices=stack.slices)
    truth = type(stack)(
        shape=(120, 96, 3),
        voxel_size_mm=stack.voxel_size_mm,
        slices={k: flat.truth.slices[0] for k in range(3)},
    )

    errors = slice_errors(truth, propagate(stack, settings=BASELINE))

    assert len(errors) == 4
    np.testing.assert_allclose([e.mean_distance_mm for e in errors], 0.0, atol=1e-12)


def test_errors_grow_with_the_distance_from_the_drawn_slice(phantom: Phantom) -> None:
    result = propagate(keep_drawn(phantom.truth, (0,)), settings=BASELINE)

    outer = {
        e.slice_index: e.mean_distance_mm
        for e in slice_errors(phantom.truth, result)
        if e.boundary == "outer"
    }

    assert outer[1] < outer[3] < outer[5]


def test_corrections_bring_every_slice_within_the_tolerance(phantom: Phantom) -> None:
    run = simulate_corrections(phantom.truth, None, (5,), BASELINE, tolerance_mm=0.1)

    assert run.reached_tolerance
    assert run.worst_error_mm <= 0.1
    assert 1 <= len(run.corrected_slices) < 11
    assert len(set(run.corrected_slices)) == len(run.corrected_slices)
    assert 5 not in run.corrected_slices


def test_a_tighter_tolerance_needs_at_least_as_many_corrections(phantom: Phantom) -> None:
    loose = simulate_corrections(phantom.truth, None, (5,), BASELINE, tolerance_mm=0.3)
    tight = simulate_corrections(phantom.truth, None, (5,), BASELINE, tolerance_mm=0.05)

    assert len(loose.corrected_slices) <= len(tight.corrected_slices)


def test_no_correction_is_made_when_the_tolerance_is_already_met(phantom: Phantom) -> None:
    run = simulate_corrections(phantom.truth, None, (5,), BASELINE, tolerance_mm=100.0)

    assert run.corrected_slices == ()
    assert run.reached_tolerance


def test_the_loop_stops_at_the_limit_and_says_that_it_fell_short(phantom: Phantom) -> None:
    run = simulate_corrections(
        phantom.truth, None, (5,), BASELINE, tolerance_mm=1e-6, max_corrections=2
    )

    assert len(run.corrected_slices) == 2
    assert not run.reached_tolerance
    assert run.worst_error_mm > 1e-6


def test_drawing_every_slice_leaves_nothing_to_correct(phantom: Phantom) -> None:
    run = simulate_corrections(phantom.truth, None, tuple(range(12)), BASELINE)

    assert run.corrected_slices == ()
    assert run.worst_error_mm == 0.0
