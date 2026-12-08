import copy
from pathlib import Path

import numpy as np
import pytest

from cortexlocal_tracking.contours import Contour, ContourSet, SliceRecord
from cortexlocal_tracking.cortexlocal_project import (
    contour_set_from_project,
    read_project,
    with_contours,
    write_project,
)

SHAPE = (256, 192, 30)
VOXEL = (0.1, 0.1, 0.5)

# Shaped like the project file from the lab: points in clicked order, with a
# point added later at the end of the left outer contour.
PROJECT = {
    "format": "CortexLocal-1",
    "geometry_method": "parametric_normal_v4",
    "project_name": "example",
    "view": {"axis": 2, "swap": False, "flipx": False, "flipy": False},
    "contours": {
        "11": {
            "L": {
                "outer": [
                    [72.0, 134.0],
                    [72.0, 129.0],
                    [100.0, 99.0],
                    [125.0, 93.0],
                    [86.0, 108.0],
                ],
                "inner": [[88.0, 131.0], [103.0, 113.0], [123.0, 101.0]],
            },
            "R": {
                "outer": [[191.0, 130.0], [160.0, 97.0], [136.0, 95.0]],
                "inner": [[175.0, 132.0], [156.0, 107.0], [137.0, 100.0]],
            },
        }
    },
    "current_slice": 11,
    "margin_vox": 0,
    "thickness_reference": "inner",
    "references": [],
}


def _read(project: dict = PROJECT) -> ContourSet:
    return contour_set_from_project(project, SHAPE, VOXEL, "volume.nii.gz")


def test_every_contour_runs_from_the_midline_outwards() -> None:
    record = _read().slices[11]

    assert record.status == "drawn"
    assert record.contours[("image_right", "outer")].points[:, 0].tolist() == [136.0, 160.0, 191.0]
    assert record.contours[("image_left", "inner")].points[:, 0].tolist() == [123.0, 103.0, 88.0]


def test_a_point_added_later_takes_its_place_along_the_contour() -> None:
    points = _read().slices[11].contours[("image_left", "outer")].points

    assert points.tolist() == [
        [125.0, 93.0],
        [100.0, 99.0],
        [86.0, 108.0],
        [72.0, 129.0],
        [72.0, 134.0],
    ]


def test_a_contour_with_fewer_than_two_points_is_left_out() -> None:
    project = copy.deepcopy(PROJECT)
    project["contours"]["11"]["R"]["inner"] = [[150.0, 100.0]]
    project["contours"]["12"] = {"L": {"outer": []}}

    contour_set = _read(project)

    assert ("image_right", "inner") not in contour_set.slices[11].contours
    assert 12 not in contour_set.slices


def test_a_file_of_another_kind_is_refused() -> None:
    with pytest.raises(ValueError, match="not a CortexLocal project file"):
        _read({"format": "cortexlocal-tracking-contours"})


def test_a_flipped_view_is_refused() -> None:
    project = copy.deepcopy(PROJECT)
    project["view"]["flipx"] = True

    with pytest.raises(ValueError, match="only the view"):
        _read(project)


def test_a_project_of_another_scan_is_refused() -> None:
    with pytest.raises(ValueError, match="slice 11, R outer lies outside"):
        contour_set_from_project(PROJECT, (150, 192, 30), VOXEL)


def test_writing_keeps_the_other_fields_and_does_not_change_the_project() -> None:
    before = copy.deepcopy(PROJECT)

    written = with_contours(PROJECT, _read())

    assert before == PROJECT
    assert {k: v for k, v in written.items() if k != "contours"} == {
        k: v for k, v in PROJECT.items() if k != "contours"
    }


def test_contours_are_written_from_the_lateral_end_and_read_back_unchanged() -> None:
    contours = {
        ("image_left", "outer"): Contour(np.array([[120.0, 90.0], [100.0, 95.0], [80.0, 120.0]])),
        ("image_right", "inner"): Contour(np.array([[136.0, 100.0], [150.0, 104.0]])),
    }
    contour_set = ContourSet(
        SHAPE, VOXEL, {4: SliceRecord(contours, "drawn"), 5: SliceRecord(contours, "to_check")}
    )

    written = with_contours(PROJECT, contour_set)
    back = contour_set_from_project(written, SHAPE, VOXEL)

    assert sorted(written["contours"]) == ["4", "5"]
    assert written["contours"]["4"]["L"]["outer"][0] == [80.0, 120.0]
    for k in (4, 5):
        for key, contour in contours.items():
            np.testing.assert_array_equal(back.slices[k].contours[key].points, contour.points)


def test_a_project_file_is_read_and_written(tmp_path: Path) -> None:
    path = tmp_path / "project.json"

    write_project(PROJECT, path)

    assert read_project(path) == PROJECT


def test_a_missing_project_file_is_reported(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Check the path"):
        read_project(tmp_path / "project.json")
