"""Reading and writing of the contours in a CortexLocal project file.

What is known of the format comes from one project file sent by the lab, of
format `CortexLocal-1`. Three things are read from that file and not yet
confirmed by the lab; each is held in one place below:

- CortexLocal stores the points of a contour in the order they were clicked
  and draws them ordered along `x`.
- Its `(x, y)` are voxels along array axes 0 and 1 of a slice, as here.
- Its slice numbers count from 0, as here.
"""

import copy
import json
from pathlib import Path

import numpy as np

from cortexlocal_tracking.contours import BOUNDARIES, Contour, ContourSet, SliceRecord

PROJECT_FORMAT = "CortexLocal-1"

# The only view the points are understood in: slices along axis 2, nothing swapped or flipped.
SUPPORTED_VIEW = {"axis": 2, "swap": False, "flipx": False, "flipy": False}

# `L` is the half of the picture at low x in the file from the lab.
SIDE_OF_LETTER = {"L": "image_left", "R": "image_right"}
_LETTER_OF_SIDE = {side: letter for letter, side in SIDE_OF_LETTER.items()}

# Whether x grows from the medial start of a contour to its lateral end.
_X_GROWS_OUTWARDS = {"image_left": False, "image_right": True}

# Added to a slice number of the file to give the slice index used here.
SLICE_INDEX_OFFSET = 0


def read_project(path: Path) -> dict:
    """Read a CortexLocal project file.

    Args:
        path: The project file, usually called `project.json`.

    Returns:
        The content of the file.

    Raises:
        FileNotFoundError: If `path` does not exist.
        ValueError: If the file is not a project this code understands.
    """
    if not path.is_file():
        raise FileNotFoundError(f"No file at {path}. Check the path to the project file.")
    project = json.loads(path.read_text(encoding="utf-8"))
    check_project(project)
    return project


def write_project(project: dict, path: Path) -> None:
    """Write a CortexLocal project file.

    Args:
        project: The content, as given by `with_contours`.
        path: Where to write. An existing file is replaced.
    """
    path.write_text(json.dumps(project, indent=2) + "\n", encoding="utf-8")


def check_project(project: dict) -> None:
    """Refuse a project whose contours this code would misread.

    Args:
        project: The content of a project file.

    Raises:
        ValueError: If the format or the view is not the one this code understands.
    """
    if not isinstance(project, dict) or project.get("format") != PROJECT_FORMAT:
        raise ValueError(
            f'This is not a CortexLocal project file: its "format" field must be '
            f'"{PROJECT_FORMAT}". Pick the project.json that CortexLocal saved.'
        )
    view = project.get("view", SUPPORTED_VIEW)
    if any(view.get(name) != value for name, value in SUPPORTED_VIEW.items()):
        raise ValueError(
            f"This project was drawn in the view {view}, but only the view {SUPPORTED_VIEW} "
            "is understood so far. Ask for this view to be added before using the project."
        )
    if not isinstance(project.get("contours"), dict):
        raise ValueError('The project file has no "contours". Save it from CortexLocal again.')


def contour_set_from_project(
    project: dict,
    shape: tuple[int, int, int],
    voxel_size_mm: tuple[float, float, float],
    volume_file: str = "",
) -> ContourSet:
    """Take the contours of a CortexLocal project as drawn slices.

    Args:
        project: The content of a project file.
        shape: Shape of the scan the project was drawn on.
        voxel_size_mm: Voxel size of that scan.
        volume_file: Name of the scan file.

    Returns:
        The contours, each from its medial start to its lateral end, with every
        slice marked as drawn.

    Raises:
        ValueError: If the project is not understood, or a contour does not fit
            the scan. The message names the slice and the contour.
    """
    check_project(project)
    slices: dict[int, SliceRecord] = {}
    for number, sides in project["contours"].items():
        contours = {}
        for letter, boundaries in sides.items():
            for boundary, points in boundaries.items():
                place = f"slice {number}, {letter} {boundary}"
                if letter not in SIDE_OF_LETTER or boundary not in BOUNDARIES:
                    raise ValueError(f"The project holds an unknown contour at {place}.")
                if len(points) < 2:
                    continue
                contours[(SIDE_OF_LETTER[letter], boundary)] = _contour(
                    points, SIDE_OF_LETTER[letter], shape, place
                )
        if contours:
            slices[int(number) + SLICE_INDEX_OFFSET] = SliceRecord(contours, "drawn")
    name = project.get("project_name", "")
    return ContourSet(
        shape=shape,
        voxel_size_mm=voxel_size_mm,
        slices=dict(sorted(slices.items())),
        volume_file=volume_file,
        note=f'Taken from the CortexLocal project "{name}".',
    )


def with_contours(project: dict, contour_set: ContourSet) -> dict:
    """Put contours into a CortexLocal project, leaving its other fields as they are.

    Drawn and proposed slices are written alike, because the project file has
    no place for the difference.

    Args:
        project: The project the contours belong to. It is not changed.
        contour_set: The contours to write.

    Returns:
        A copy of the project whose contours are those of `contour_set`.

    Raises:
        ValueError: If the project is not understood.
    """
    check_project(project)
    result = copy.deepcopy(project)
    result["contours"] = {
        str(k - SLICE_INDEX_OFFSET): _sides_to_json(contour_set.slices[k])
        for k in sorted(contour_set.slices)
    }
    return result


def _contour(points: list, side: str, shape: tuple[int, int, int], place: str) -> Contour:
    array = np.asarray(points, dtype=float).reshape(-1, 2)
    inside = (array >= -0.5).all() and (array < np.asarray(shape[:2]) - 0.5).all()
    if not inside:
        raise ValueError(
            f"The contour at {place} lies outside a scan of {shape[0]} by {shape[1]} voxels. "
            "Check that the project belongs to this scan."
        )
    try:
        return Contour(_from_medial_to_lateral(array, side))
    except ValueError as error:
        raise ValueError(f"The contour at {place} could not be read. {error}") from error


def _from_medial_to_lateral(points: np.ndarray, side: str) -> np.ndarray:
    """Order clicked points along the contour, as CortexLocal does along x."""
    sign = 1.0 if _X_GROWS_OUTWARDS[side] else -1.0
    points = np.unique(points, axis=0)
    ordered: list[np.ndarray] = []
    for x in np.unique(sign * points[:, 0]):
        column = points[sign * points[:, 0] == x]
        # Points that share an x have no order along x, so each follows the one nearest to it.
        previous = ordered[-1] if ordered else column[0]
        while len(column):
            nearest = int(np.argmin(np.linalg.norm(column - previous, axis=1)))
            previous = column[nearest]
            ordered.append(previous)
            column = np.delete(column, nearest, axis=0)
    return np.array(ordered)


def _sides_to_json(record: SliceRecord) -> dict[str, dict[str, list[list[float]]]]:
    sides: dict[str, dict[str, list[list[float]]]] = {}
    for (side, boundary), contour in record.contours.items():
        # The file from the lab lists each contour from its lateral end to the midline.
        sides.setdefault(_LETTER_OF_SIDE[side], {})[boundary] = contour.points[::-1].tolist()
    return sides
