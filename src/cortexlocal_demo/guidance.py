"""Rules that tell a person when a drawn contour is not one the module can use.

The module expects four open contours on a slice, each running from the midline
outwards. These rules catch the two ways a drawing most often departs from
that: one line traced around the whole cortex, and a line that runs across to
the other hemisphere.
"""

import numpy as np

from cortexlocal_tracking.contours import SIDES

# Working defaults, not agreed with the lab. They are loose on purpose, so that
# only a drawing that is clearly of another kind is refused.
OUTWARD_TOLERANCE_VOXELS = 5.0
MIN_END_GAP_FRACTION = 0.25

# The direction along x in which a contour of each side leaves the midline.
_OUTWARD_SIGN = {"image_left": -1.0, "image_right": 1.0}
_SIDE_WORD = {"image_left": "left", "image_right": "right"}


def contour_problem(side: str, points: np.ndarray) -> str | None:
    """Say what is wrong with a drawn contour, if anything.

    Args:
        side: `"image_left"` or `"image_right"`.
        points: Control points of shape `(n, 2)`, in voxels, in drawing order.

    Returns:
        A sentence that says what is wrong and what to do, or `None` when the
        contour is usable or still has fewer than two points.

    Raises:
        ValueError: If the side is unknown.
    """
    if side not in SIDES:
        raise ValueError(f'Unknown side "{side}". Use one of {SIDES}.')
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    if len(points) < 2:
        return None
    if _runs_inwards(side, points):
        word = _SIDE_WORD[side]
        return (
            f"This contour runs towards the other side of the picture. Start at the midline "
            f"and click outwards to the {word}, and stop at the end of the {word} cortex. "
            f"The other hemisphere has its own contours."
        )
    if _crosses_itself(points):
        return (
            "This contour crosses itself. Draw one open line, and use the outer and the "
            "inner button for the two boundaries."
        )
    if _ends_almost_meet(points):
        return (
            "The two ends of this contour almost meet, like a loop. Draw the outer and the "
            "inner boundary as two separate open lines."
        )
    return None


def slice_problems(contours: dict[tuple[str, str], np.ndarray]) -> dict[tuple[str, str], str]:
    """Say what is wrong with the contours drawn on one slice.

    Each contour is judged on its own first. A contour that passes is then
    compared with the contours of the other side, because a line traced over
    both hemispheres can look like a good contour when seen alone.

    Args:
        contours: Control points keyed by `(side, boundary)`.

    Returns:
        One sentence for each contour that has a problem, keyed like the input.
    """
    problems: dict[tuple[str, str], str] = {}
    for (side, boundary), points in contours.items():
        problem = contour_problem(side, points) or _reaches_other_side(side, contours)
        if problem:
            problems[(side, boundary)] = problem
    return problems


def _reaches_other_side(side: str, contours: dict[tuple[str, str], np.ndarray]) -> str | None:
    sign = _OUTWARD_SIGN[side]
    own = [np.asarray(p, dtype=float).reshape(-1, 2) for (s, _), p in contours.items() if s == side]
    other_starts = [
        float(np.asarray(p, dtype=float).reshape(-1, 2)[0, 0])
        for (s, _), p in contours.items()
        if s != side and len(p)
    ]
    if not other_starts:
        return None
    # Where the other hemisphere begins, seen from this side.
    limit = max(sign * x for x in other_starts) - OUTWARD_TOLERANCE_VOXELS
    if all((sign * points[:, 0]).min() >= limit for points in own if len(points)):
        return None
    word = _SIDE_WORD[side]
    return (
        f"The {word} contours reach into the other hemisphere. Each contour starts at the "
        f"midline and covers the {word} cortex only."
    )


def _runs_inwards(side: str, points: np.ndarray) -> bool:
    outward = _OUTWARD_SIGN[side] * (points[:, 0] - points[0, 0])
    return bool(outward[-1] <= 0.0 or outward.min() < -OUTWARD_TOLERANCE_VOXELS)


def _ends_almost_meet(points: np.ndarray) -> bool:
    length = float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())
    gap = float(np.linalg.norm(points[-1] - points[0]))
    return gap < MIN_END_GAP_FRACTION * length


def _crosses_itself(points: np.ndarray) -> bool:
    n_segments = len(points) - 1
    for i in range(n_segments):
        # The segment next to this one shares a point with it, which is not a crossing.
        for j in range(i + 2, n_segments):
            if _segments_cross(points[i], points[i + 1], points[j], points[j + 1]):
                return True
    return False


def _segments_cross(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> bool:
    return _opposite_sides(a, b, c, d) and _opposite_sides(c, d, a, b)


def _opposite_sides(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> bool:
    return _turn(a, b, c) * _turn(a, b, d) < 0.0


def _turn(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
