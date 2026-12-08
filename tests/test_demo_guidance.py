import numpy as np
import pytest

from cortexlocal_demo.guidance import contour_problem, slice_problems
from cortexlocal_tracking.phantom import PhantomSpec, make_phantom

LEFT_ARC = np.array([[100.0, 20.0], [80.0, 22.0], [60.0, 35.0], [50.0, 60.0]])


def _mirrored(points: np.ndarray, about_x: float = 100.0) -> np.ndarray:
    return np.column_stack([2 * about_x - points[:, 0], points[:, 1]])


def test_an_open_contour_from_the_midline_outwards_is_fine() -> None:
    assert contour_problem("image_left", LEFT_ARC) is None
    assert contour_problem("image_right", _mirrored(LEFT_ARC)) is None


def test_a_contour_still_being_started_is_not_judged() -> None:
    assert contour_problem("image_left", np.empty((0, 2))) is None
    assert contour_problem("image_left", LEFT_ARC[:1]) is None


def test_every_true_contour_of_the_phantom_is_fine() -> None:
    phantom = make_phantom(PhantomSpec(shape=(120, 96, 6), voxel_size_mm=(0.2, 0.2, 0.6)))

    for record in phantom.truth.slices.values():
        for (side, _boundary), contour in record.contours.items():
            assert contour_problem(side, contour.points) is None


def test_a_contour_drawn_on_the_wrong_side_says_where_to_start() -> None:
    problem = contour_problem("image_left", _mirrored(LEFT_ARC))

    assert "outwards to the left" in problem


def test_a_contour_that_runs_across_the_midline_is_refused() -> None:
    across = np.vstack([_mirrored(LEFT_ARC)[::-1], LEFT_ARC])

    assert "other side of the picture" in contour_problem("image_right", across)


def test_a_small_step_back_towards_the_midline_is_allowed() -> None:
    wobbly = np.array([[100.0, 20.0], [103.0, 24.0], [80.0, 30.0], [50.0, 60.0]])

    assert contour_problem("image_left", wobbly) is None


def test_a_contour_that_crosses_itself_is_refused() -> None:
    knot = np.array([[100.0, 20.0], [60.0, 40.0], [80.0, 60.0], [80.0, 10.0], [40.0, 30.0]])

    assert "crosses itself" in contour_problem("image_left", knot)


def test_a_loop_around_the_band_is_refused() -> None:
    outer = np.array([[100.0, 20.0], [80.0, 22.0], [60.0, 35.0], [50.0, 60.0]])
    inner_back = np.array([[58.0, 60.0], [66.0, 40.0], [82.0, 30.0], [97.0, 28.0]])

    assert "like a loop" in contour_problem("image_left", np.vstack([outer, inner_back]))


def test_an_unknown_side_is_reported() -> None:
    with pytest.raises(ValueError, match="Unknown side"):
        contour_problem("left", LEFT_ARC)


def test_a_slice_of_good_contours_has_no_problems() -> None:
    contours = {
        ("image_left", "outer"): LEFT_ARC,
        ("image_left", "inner"): LEFT_ARC + [0.0, 8.0],
        ("image_right", "outer"): _mirrored(LEFT_ARC),
    }

    assert slice_problems(contours) == {}


def test_a_dome_over_both_hemispheres_is_caught_once_the_other_side_is_drawn() -> None:
    dome = np.vstack([_mirrored(LEFT_ARC)[::-1], LEFT_ARC])
    assert contour_problem("image_left", dome) is None

    problems = slice_problems(
        {("image_left", "outer"): dome, ("image_right", "outer"): _mirrored(LEFT_ARC)}
    )

    assert "reach into the other hemisphere" in problems[("image_left", "outer")]


def test_slice_problems_names_the_contour_at_fault() -> None:
    knot = np.array([[100.0, 20.0], [60.0, 40.0], [80.0, 60.0], [80.0, 10.0], [40.0, 30.0]])

    problems = slice_problems({("image_left", "outer"): LEFT_ARC, ("image_left", "inner"): knot})

    assert list(problems) == [("image_left", "inner")]
