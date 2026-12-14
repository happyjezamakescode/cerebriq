"""Reading and writing of the contours in a CortexLocal project file.

The format is `CortexLocal-1`, as described by its developer in the source
handoff of December 2026:

- Slice numbers in the file count from 1. Slice `"12"` is array index 11.
- Points are `(x, y)` voxels of the displayed view, counted from 0, with `x`
  to the right and `y` downwards.
- `L` and `R` are the sides of the displayed picture, not anatomical sides.
- With `curve_order` equal to `path_v1` a contour lists its points along the
  path. A file without that marker lists them as clicked, and CortexLocal
  orders them along `x` once when it loads the file.
- `manual_profiles` holds corrections that belong to the geometry of one side
  of one slice. They are stale once its contours change.
"""

import copy
import json
from pathlib import Path

import numpy as np

from cortexlocal_tracking.contours import BOUNDARIES, Contour, ContourSet, SliceRecord

PROJECT_FORMAT = "CortexLocal-1"
PATH_ORDER = "path_v1"

# Slice numbers of the file count from 1 and slice indices here from 0.
FIRST_SLICE_NUMBER = 1

# Added to the name of a project that is written back, so that the reviewed
# original is kept beside it, as the developer of CortexLocal asks.
TRACKED_NAME_SUFFIX = "_slice_tracking"

# The identifier CortexLocal writes for its current way of building profiles.
GEOMETRY_METHOD = "parametric_normal_v5"

# What CortexLocal itself chooses for a newly opened image: thickness measured
# from the inner border on both sides, and no margin at the ends. They are
# measurement choices of the lab and can be changed in CortexLocal before exporting.
NEW_PROJECT_THICKNESS_REFERENCE = {"L": "inner", "R": "inner"}
NEW_PROJECT_MARGIN_VOX = 0

_DEFAULT_VIEW = {"axis": 2, "swap": False, "flipx": False, "flipy": False}
_OTHER_LETTER = {"L": "R", "R": "L"}
_SIDE_OF_LOW_X = {True: "image_left", False: "image_right"}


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

    The module works on slices along array axis 2 with `x` along axis 0. A view
    that is flipped is converted. A view along another axis, or with the two
    in-plane axes swapped, is refused.

    Args:
        project: The content of a project file.

    Raises:
        ValueError: If the format or the view is not one this code understands.
    """
    if not isinstance(project, dict) or project.get("format") != PROJECT_FORMAT:
        raise ValueError(
            f'This is not a CortexLocal project file: its "format" field must be '
            f'"{PROJECT_FORMAT}". Pick the project.json that CortexLocal saved.'
        )
    view = _view(project)
    if view["axis"] != 2 or view["swap"]:
        raise ValueError(
            f"This project was drawn in the view {view}. Only views along axis 2 without "
            "swapped axes are understood so far. Ask for this view to be added."
        )
    if not isinstance(project.get("contours"), dict):
        raise ValueError('The project file has no "contours". Save it from CortexLocal again.')


def new_project(project_name: str, source_file: str, source_sha256: str) -> dict:
    """Start a CortexLocal project for a scan that was drawn outside CortexLocal.

    The project holds no contours yet: `with_contours` puts them in. Its
    measurement settings are those CortexLocal gives a newly opened image.

    Args:
        project_name: The name of the project.
        source_file: The scan file the contours belong to.
        source_sha256: The SHA-256 of the bytes of that file. CortexLocal opens
            the project only together with a file of this fingerprint.

    Returns:
        The content of a project file in the default view.
    """
    return {
        "format": PROJECT_FORMAT,
        "geometry_method": GEOMETRY_METHOD,
        "curve_order": PATH_ORDER,
        "project_name": project_name,
        "source_file": source_file,
        "source_sha256": source_sha256,
        "view": dict(_DEFAULT_VIEW),
        "contours": {},
        "current_slice": FIRST_SLICE_NUMBER,
        "margin_vox": NEW_PROJECT_MARGIN_VOX,
        "thickness_reference": dict(NEW_PROJECT_THICKNESS_REFERENCE),
        "references": [],
        "reference_types": [],
        "manual_profiles": {},
        "normalization": {},
    }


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
    view = _view(project)
    slices: dict[int, SliceRecord] = {}
    for number, sides in project["contours"].items():
        contours = {}
        for letter, boundaries in sides.items():
            for boundary, points in boundaries.items():
                place = f"slice {number}, {letter} {boundary}"
                if letter not in _OTHER_LETTER or boundary not in BOUNDARIES:
                    raise ValueError(f"The project holds an unknown contour at {place}.")
                if len(points) < 2:
                    continue
                side = _side(letter, view)
                array = _along_the_path(points, project)
                contours[(side, boundary)] = _contour(array, side, view, shape, place)
        if contours:
            slices[int(number) - FIRST_SLICE_NUMBER] = SliceRecord(contours, "drawn")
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
    no place for the difference. The points are written along the path and the
    project is marked so. Manual profile corrections are kept only for the
    sides of slices whose contours did not change. The project gets a new name,
    so that the original is kept.

    Args:
        project: The project the contours belong to. It is not changed.
        contour_set: The contours to write.

    Returns:
        A copy of the project whose contours are those of `contour_set`.

    Raises:
        ValueError: If the project is not understood.
    """
    check_project(project)
    view = _view(project)
    shape = contour_set.shape
    before = _contours_to_json(
        contour_set_from_project(project, shape, contour_set.voxel_size_mm), view
    )
    after = _contours_to_json(contour_set, view)
    result = copy.deepcopy(project)
    result["contours"] = after
    result["curve_order"] = PATH_ORDER
    if "manual_profiles" in result:
        result["manual_profiles"] = _profiles_still_valid(result["manual_profiles"], before, after)
    name = str(project.get("project_name", "project"))
    if not name.endswith(TRACKED_NAME_SUFFIX):
        result["project_name"] = name + TRACKED_NAME_SUFFIX
    return result


def _view(project: dict) -> dict:
    return {**_DEFAULT_VIEW, **project.get("view", {})}


def _side(letter: str, view: dict) -> str:
    """Give the side of the picture here for a side of the displayed view."""
    low_x_in_view = letter == "L"
    return _SIDE_OF_LOW_X[low_x_in_view != bool(view["flipx"])]


def _letter(side: str, view: dict) -> str:
    low_x_here = side == "image_left"
    return "L" if low_x_here != bool(view["flipx"]) else "R"


def _between_views(points: np.ndarray, view: dict, shape: tuple[int, int, int]) -> np.ndarray:
    """Convert points between the displayed view and the array. A flip is its own inverse."""
    converted = np.array(points, dtype=float)
    if view["flipx"]:
        converted[:, 0] = shape[0] - 1 - converted[:, 0]
    if view["flipy"]:
        converted[:, 1] = shape[1] - 1 - converted[:, 1]
    return converted


def _along_the_path(points: list, project: dict) -> np.ndarray:
    array = np.asarray(points, dtype=float).reshape(-1, 2)
    if project.get("curve_order") == PATH_ORDER:
        return array
    # A file without the marker lists points as clicked. CortexLocal orders
    # them along x when it loads such a file, so the same is done here.
    return array[np.argsort(array[:, 0], kind="stable")]


def _contour(
    in_view: np.ndarray, side: str, view: dict, shape: tuple[int, int, int], place: str
) -> Contour:
    points = _between_views(in_view, view, shape)
    inside = (points >= -0.5).all() and (points < np.asarray(shape[:2]) - 0.5).all()
    if not inside:
        raise ValueError(
            f"The contour at {place} lies outside a scan of {shape[0]} by {shape[1]} voxels. "
            "Check that the project belongs to this scan."
        )
    try:
        return Contour(_from_medial_to_lateral(points, side))
    except ValueError as error:
        raise ValueError(f"The contour at {place} could not be read. {error}") from error


def _from_medial_to_lateral(points: np.ndarray, side: str) -> np.ndarray:
    """Turn a path round if it starts at its lateral end."""
    x_grows_outwards = side == "image_right"
    starts_at_low_x = points[0, 0] <= points[-1, 0]
    return points if starts_at_low_x == x_grows_outwards else points[::-1]


def _contours_to_json(contour_set: ContourSet, view: dict) -> dict:
    content: dict[str, dict[str, dict[str, list[list[float]]]]] = {}
    for k in sorted(contour_set.slices):
        sides: dict[str, dict[str, list[list[float]]]] = {}
        for (side, boundary), contour in contour_set.slices[k].contours.items():
            in_view = _between_views(contour.points, view, contour_set.shape)
            # A path is written from its end at low x, as CortexLocal leaves a
            # file that it ordered along x.
            if in_view[0, 0] > in_view[-1, 0]:
                in_view = in_view[::-1]
            sides.setdefault(_letter(side, view), {})[boundary] = in_view.tolist()
        content[str(k + FIRST_SLICE_NUMBER)] = sides
    return content


def _profiles_still_valid(profiles: dict, before: dict, after: dict) -> dict:
    """Keep the manual profiles of the sides of slices whose contours are unchanged."""
    kept: dict = {}
    for number, sides in profiles.items():
        unchanged = {
            letter: edits
            for letter, edits in sides.items()
            if _same_borders(after.get(number, {}).get(letter), before.get(number, {}).get(letter))
        }
        if unchanged:
            kept[number] = unchanged
    return kept


def _same_borders(first: dict | None, second: dict | None) -> bool:
    if not first or not second or first.keys() != second.keys():
        return False
    return all(
        np.shape(first[boundary]) == np.shape(second[boundary])
        and np.allclose(first[boundary], second[boundary])
        for boundary in first
    )
