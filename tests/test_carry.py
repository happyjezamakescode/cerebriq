import numpy as np
import pytest

from cortexlocal_tracking.carry import CarrySettings, SliceFlow, box_around, carry_points
from cortexlocal_tracking.io import Volume

VOXEL = (0.1, 0.1)
SHIFT_PER_SLICE = np.array([2.0, -1.0])
N_SLICES = 5


def _blob_image(center: np.ndarray) -> np.ndarray:
    x, y = np.meshgrid(np.arange(64), np.arange(48), indexing="ij")
    image = np.zeros((64, 48))
    for offset in ([0.0, 0.0], [12.0, 6.0], [-10.0, 8.0], [4.0, -11.0]):
        cx, cy = center + np.asarray(offset)
        image += np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * 4.0**2))
    return image


@pytest.fixture(scope="module")
def drifting_volume() -> Volume:
    """A pattern of blobs that moves by the same step from each slice to the next."""
    slices = [_blob_image(np.array([28.0, 26.0]) + k * SHIFT_PER_SLICE) for k in range(N_SLICES)]
    return Volume(data=np.stack(slices, axis=2), voxel_size_mm=(0.1, 0.1, 0.5))


@pytest.fixture(scope="module")
def flow(drifting_volume: Volume) -> SliceFlow:
    return SliceFlow(drifting_volume, (0, 64, 0, 48), CarrySettings(smoothing_sigma_voxels=0.0))


def _points_on_the_pattern() -> np.ndarray:
    return np.array([[28.0, 26.0], [32.0, 28.0], [36.0, 31.0], [40.0, 32.0]])


def test_move_follows_the_image_to_the_next_slice(flow: SliceFlow) -> None:
    moved = flow.move(_points_on_the_pattern(), 0, 1)

    np.testing.assert_allclose(moved - _points_on_the_pattern(), [SHIFT_PER_SLICE] * 4, atol=0.3)


def test_move_follows_the_image_to_the_previous_slice(flow: SliceFlow) -> None:
    on_slice_2 = _points_on_the_pattern() + 2 * SHIFT_PER_SLICE

    moved = flow.move(on_slice_2, 2, 1)

    np.testing.assert_allclose(moved - on_slice_2, [-SHIFT_PER_SLICE] * 4, atol=0.3)


def test_move_gives_the_same_answer_inside_a_smaller_box(drifting_volume: Volume) -> None:
    cropped = SliceFlow(drifting_volume, (8, 60, 6, 46), CarrySettings(smoothing_sigma_voxels=0.0))

    moved = cropped.move(_points_on_the_pattern(), 0, 1)

    np.testing.assert_allclose(moved - _points_on_the_pattern(), [SHIFT_PER_SLICE] * 4, atol=0.3)


def test_move_rejects_slices_that_are_not_neighbours(flow: SliceFlow) -> None:
    with pytest.raises(ValueError, match="not neighbours"):
        flow.move(_points_on_the_pattern(), 0, 2)


def test_carry_points_reaches_every_slice_up_to_the_stop(flow: SliceFlow) -> None:
    start = _points_on_the_pattern()

    carried = carry_points(start, 0, 3, flow, VOXEL)

    assert sorted(carried) == [1, 2, 3]
    np.testing.assert_allclose(carried[3][0] - start[0], 3 * SHIFT_PER_SLICE, atol=0.6)
    assert carried[3].shape == start.shape


def test_carry_points_goes_down_the_stack_as_well(flow: SliceFlow) -> None:
    start = _points_on_the_pattern() + 3 * SHIFT_PER_SLICE

    carried = carry_points(start, 3, 1, flow, VOXEL)

    assert sorted(carried) == [1, 2]
    np.testing.assert_allclose(carried[1][0] - start[0], -2 * SHIFT_PER_SLICE, atol=0.6)


def test_carry_points_stops_before_a_blocked_slice(flow: SliceFlow) -> None:
    carried = carry_points(_points_on_the_pattern(), 0, 4, flow, VOXEL, frozenset({2}))

    assert sorted(carried) == [1]


def test_carry_points_keeps_the_points_equally_spaced(flow: SliceFlow) -> None:
    carried = carry_points(_points_on_the_pattern(), 0, 2, flow, VOXEL)

    steps = np.linalg.norm(np.diff(carried[2], axis=0), axis=1)

    # Chords across the corners of a four-point polyline are slightly shorter than the path.
    np.testing.assert_allclose(steps, steps.mean(), rtol=1e-3)


def test_box_around_adds_the_margin_and_stays_inside_the_image() -> None:
    points = [np.array([[10.2, 20.0], [30.7, 25.0]]), np.array([[12.0, 44.5]])]

    assert box_around(points, (64, 48, 5), 5) == (5, 37, 15, 48)
    assert box_around(points, (64, 48, 5), 100) == (0, 64, 0, 48)


def test_box_around_rejects_an_empty_list() -> None:
    with pytest.raises(ValueError, match="no drawn contours"):
        box_around([], (64, 48, 5), 5)
