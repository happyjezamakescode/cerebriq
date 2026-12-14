"""The two guide lines of a scan: a vertical one on the midline and a horizontal lower margin.

The lab draws them in CortexLocal to keep the ends of the contours consistent.
They are the same on every slice, except where a tilted brain makes a person
move them on one slice. A brain that lies tilted in the picture needs the two
lines turned, so they carry an angle. They guide the eye only: nothing is
computed from them.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

# Where the lower margin starts before a person has placed it, as a fraction of
# the height of the picture. A working default, not agreed with the lab.
DEFAULT_MARGIN_FRACTION = 0.7

# The furthest the lines may be turned to either side. Beyond this the vertical
# and the horizontal line would swap roles. A working default.
MAX_ANGLE_DEGREES = 45.0


@dataclass(frozen=True)
class LinePair:
    """Two lines at right angles: one along the midline and one for the lower margin.

    Attributes:
        vertical_x: Where the two lines cross along `x`, in voxels.
        horizontal_y: Where the two lines cross along `y`, in voxels.
        angle_degrees: How far the lines are turned about their crossing,
            clockwise in the picture as shown. At 0 they are vertical and horizontal.
    """

    vertical_x: float
    horizontal_y: float
    angle_degrees: float = 0.0


@dataclass
class GuideLines:
    """The lines of a scan and of the slices that have their own.

    Attributes:
        scan: The lines shown on every slice that has none of its own.
        slices: The lines of single slices, by slice index.
    """

    scan: LinePair
    slices: dict[int, LinePair] = field(default_factory=dict)

    def on_slice(self, slice_index: int) -> LinePair:
        """Give the lines to show on a slice.

        Args:
            slice_index: The slice.

        Returns:
            The lines of the slice if it has its own, else those of the scan.
        """
        return self.slices.get(slice_index, self.scan)


def default_lines(shape: tuple[int, int, int]) -> GuideLines:
    """Place the lines before a person has moved them.

    Args:
        shape: Shape of the scan.

    Returns:
        A vertical line through the middle of the picture and a horizontal one below it.
    """
    return GuideLines(LinePair((shape[0] - 1) / 2, round(DEFAULT_MARGIN_FRACTION * (shape[1] - 1))))


def checked_pair(pair: LinePair, shape: tuple[int, int, int]) -> LinePair:
    """Refuse lines that lie outside the picture.

    Args:
        pair: The lines.
        shape: Shape of the scan.

    Returns:
        The same lines.

    Raises:
        ValueError: If the crossing lies outside the picture or the lines are turned too far.
    """
    if abs(pair.angle_degrees) > MAX_ANGLE_DEGREES:
        raise ValueError(
            f"The lines can be turned by at most {MAX_ANGLE_DEGREES:g} degrees to either side."
        )
    if not 0 <= pair.vertical_x <= shape[0] - 1 or not 0 <= pair.horizontal_y <= shape[1] - 1:
        raise ValueError(
            f"The lines must stay inside the picture, which is {shape[0]} by {shape[1]} voxels."
        )
    return pair


def check_slice(slice_index: int, shape: tuple[int, int, int]) -> None:
    """Refuse a slice that the scan does not have.

    Args:
        slice_index: The slice.
        shape: Shape of the scan.

    Raises:
        ValueError: If the slice is outside the scan.
    """
    if not 0 <= slice_index < shape[2]:
        raise ValueError(
            f"Slice {slice_index} does not exist. The scan has slices 0 to {shape[2] - 1}."
        )


def read_lines(path: Path) -> GuideLines:
    """Read the lines saved for a scan.

    Args:
        path: A file written by `write_lines`.

    Returns:
        The lines.
    """
    content = json.loads(path.read_text(encoding="utf-8"))
    return GuideLines(
        LinePair(**content["scan"]),
        {int(k): LinePair(**pair) for k, pair in content["slices"].items()},
    )


def write_lines(lines: GuideLines, path: Path) -> None:
    """Save the lines of a scan.

    Args:
        lines: The lines.
        path: Where to write. An existing file is replaced.
    """
    path.write_text(json.dumps(lines_payload(lines), indent=2) + "\n", encoding="utf-8")


def lines_payload(lines: GuideLines) -> dict:
    """Turn the lines into plain data for a file or for the page.

    Args:
        lines: The lines.

    Returns:
        A dictionary with the lines of the scan and of the slices that have their own.
    """
    return {
        "scan": _pair_payload(lines.scan),
        "slices": {str(k): _pair_payload(lines.slices[k]) for k in sorted(lines.slices)},
    }


def _pair_payload(pair: LinePair) -> dict[str, float]:
    return {
        "vertical_x": pair.vertical_x,
        "horizontal_y": pair.horizontal_y,
        "angle_degrees": pair.angle_degrees,
    }
