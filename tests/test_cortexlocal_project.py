import copy
from pathlib import Path

import numpy as np
import pytest

from cortexlocal_tracking.contours import Contour, ContourSet, SliceRecord
from cortexlocal_tracking.cortexlocal_project import (
    contour_set_from_project,
    new_project,
    read_project,
    with_contours,
    write_project,
)

SHAPE = (256, 192, 30)
VOXEL = (0.1, 0.1, 0.5)

# Shaped like a project of the current CortexLocal: points along the path, and
# a left outer contour whose x turns back at its lateral end.
PROJECT = {
    "format": "CortexLocal-1",
    "geometry_method": "parametric_normal_v5",
    "curve_order": "path_v1",
    "project_name": "example",
    "view": {"axis": 2, "swap": False, "flipx": False, "flipy": False},
    "contours": {
        "12": {
            "L": {
                "outer": [[74, 134], [70, 120], [86, 108], [100, 99], [125, 93]],
                "inner": [[88, 131], [103, 113], [123, 101]],
            },
            "R": {
                "outer": [[136, 95], [160, 97], [191, 130]],
                "inner": [[137, 100], [156, 107], [175, 132]],
            },
        }
    },
    "current_slice": 12,
    "margin_vox": 0,
    "thickness_reference": "inner",
    "references": [],
    "manual_profiles": {"12": {"L": {"3": {"signature": "a"}}, "R": {"1": {"signature": "b"}}}},
}


def _read(project: dict = PROJECT, shape: tuple[int, int, int] = SHAPE) -> ContourSet:
    return contour_set_from_project(project, shape, VOXEL, "volume.nii.gz")


def _legacy(project: dict = PROJECT) -> dict:
    legacy = copy.deepcopy(project)
    del legacy["curve_order"]
    return legacy


def test_slice_numbers_of_the_file_count_from_one() -> None:
    assert list(_read().slices) == [11]


def test_every_contour_runs_from_the_midline_outwards() -> None:
    record = _read().slices[11]

    assert record.status == "drawn"
    assert record.contours[("image_right", "outer")].points[:, 0].tolist() == [136.0, 160.0, 191.0]
    assert record.contours[("image_left", "inner")].points[:, 0].tolist() == [123.0, 103.0, 88.0]


def test_a_path_keeps_its_order_where_x_turns_back() -> None:
    points = _read().slices[11].contours[("image_left", "outer")].points

    assert points[:, 0].tolist() == [125.0, 100.0, 86.0, 70.0, 74.0]


def test_a_file_without_the_path_marker_is_ordered_along_x() -> None:
    legacy = _legacy()
    legacy["contours"]["12"]["R"]["outer"] = [[191, 130], [136, 95], [160, 97]]

    record = _read(legacy).slices[11]

    assert record.contours[("image_right", "outer")].points[:, 0].tolist() == [136.0, 160.0, 191.0]
    assert record.contours[("image_left", "outer")].points[:, 0].tolist() == [
        125.0,
        100.0,
        86.0,
        74.0,
        70.0,
    ]


def test_a_view_flipped_along_x_swaps_the_sides_and_mirrors_the_points() -> None:
    flipped = copy.deepcopy(PROJECT)
    flipped["view"]["flipx"] = True

    record = _read(flipped).slices[11]

    points = record.contours[("image_right", "inner")].points
    assert points[:, 0].tolist() == [255 - 123.0, 255 - 103.0, 255 - 88.0]
    assert points[:, 1].tolist() == [101.0, 113.0, 131.0]


def test_a_view_flipped_along_y_mirrors_y() -> None:
    flipped = copy.deepcopy(PROJECT)
    flipped["view"]["flipy"] = True

    points = _read(flipped).slices[11].contours[("image_left", "inner")].points

    assert points[:, 1].tolist() == [191 - 101.0, 191 - 113.0, 191 - 131.0]


@pytest.mark.parametrize("change", [{"axis": 0}, {"swap": True}])
def test_a_view_along_another_axis_or_with_swapped_axes_is_refused(change: dict) -> None:
    project = copy.deepcopy(PROJECT)
    project["view"].update(change)

    with pytest.raises(ValueError, match="Only views along axis 2"):
        _read(project)


def test_a_contour_with_fewer_than_two_points_is_left_out() -> None:
    project = copy.deepcopy(PROJECT)
    project["contours"]["12"]["R"]["inner"] = [[150.0, 100.0]]
    project["contours"]["13"] = {"L": {"outer": []}}

    contour_set = _read(project)

    assert ("image_right", "inner") not in contour_set.slices[11].contours
    assert 12 not in contour_set.slices


def test_a_file_of_another_kind_is_refused() -> None:
    with pytest.raises(ValueError, match="not a CortexLocal project file"):
        _read({"format": "cortexlocal-tracking-contours"})


def test_a_project_of_another_scan_is_refused() -> None:
    with pytest.raises(ValueError, match="slice 12, R outer lies outside"):
        _read(shape=(150, 192, 30))


def test_writing_keeps_the_other_fields_and_does_not_change_the_project() -> None:
    before = copy.deepcopy(PROJECT)
    changed = ("contours", "project_name")

    written = with_contours(PROJECT, _read())

    assert before == PROJECT
    assert {k: v for k, v in written.items() if k not in changed} == {
        k: v for k, v in PROJECT.items() if k not in changed
    }
    assert written["contours"] == {
        number: {
            letter: {name: np.asarray(points, dtype=float).tolist() for name, points in b.items()}
            for letter, b in sides.items()
        }
        for number, sides in PROJECT["contours"].items()
    }


def test_the_written_project_gets_a_new_name_once() -> None:
    written = with_contours(PROJECT, _read())

    assert written["project_name"] == "example_slice_tracking"
    assert with_contours(written, _read(written))["project_name"] == "example_slice_tracking"


def test_a_written_project_is_marked_as_listing_points_along_the_path() -> None:
    written = with_contours(_legacy(), _read(_legacy()))

    assert written["curve_order"] == "path_v1"


def _moved(contour_set: ContourSet, key: tuple[str, str]) -> ContourSet:
    record = contour_set.slices[11]
    contours = dict(record.contours)
    contours[key] = Contour(contours[key].points + [0.0, 2.0])
    return ContourSet(SHAPE, VOXEL, {11: SliceRecord(contours, "drawn")})


def test_manual_profiles_are_kept_only_where_the_contours_did_not_change() -> None:
    written = with_contours(PROJECT, _moved(_read(), ("image_left", "outer")))

    assert written["manual_profiles"] == {"12": {"R": {"1": {"signature": "b"}}}}


def test_manual_profiles_of_a_slice_that_is_gone_are_dropped() -> None:
    written = with_contours(PROJECT, ContourSet(SHAPE, VOXEL))

    assert written["manual_profiles"] == {}


def test_new_slices_are_written_with_numbers_from_one_and_read_back_unchanged() -> None:
    contours = {
        ("image_left", "outer"): Contour(np.array([[120.0, 90.0], [100.0, 95.0], [80.0, 120.0]])),
        ("image_right", "inner"): Contour(np.array([[136.0, 100.0], [150.0, 104.0]])),
    }
    contour_set = ContourSet(
        SHAPE, VOXEL, {4: SliceRecord(contours, "drawn"), 5: SliceRecord(contours, "to_check")}
    )

    written = with_contours(PROJECT, contour_set)
    back = contour_set_from_project(written, SHAPE, VOXEL)

    assert sorted(written["contours"]) == ["5", "6"]
    assert written["contours"]["5"]["L"]["outer"][0] == [80.0, 120.0]
    assert written["contours"]["5"]["R"]["inner"][0] == [136.0, 100.0]
    for k in (4, 5):
        for key, contour in contours.items():
            np.testing.assert_array_equal(back.slices[k].contours[key].points, contour.points)


def test_a_flipped_project_is_read_and_written_back_to_the_same_points() -> None:
    flipped = copy.deepcopy(PROJECT)
    flipped["view"].update({"flipx": True, "flipy": True})

    written = with_contours(flipped, _read(flipped))

    for letter in ("L", "R"):
        for boundary in ("outer", "inner"):
            np.testing.assert_allclose(
                written["contours"]["12"][letter][boundary],
                flipped["contours"]["12"][letter][boundary],
            )
    assert written["manual_profiles"] == flipped["manual_profiles"]


def test_a_project_file_is_read_and_written(tmp_path: Path) -> None:
    path = tmp_path / "project.json"

    write_project(PROJECT, path)

    assert read_project(path) == PROJECT


def test_a_missing_project_file_is_reported(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Check the path"):
        read_project(tmp_path / "project.json")


def test_a_new_project_is_understood_and_takes_contours() -> None:
    project = new_project("236_Day7", "C:/scans/236_Day7.nii.gz", "abc")

    written = with_contours(project, _read())

    assert project["contours"] == {}
    assert project["view"] == PROJECT["view"]
    assert project["source_sha256"] == "abc"
    assert written["project_name"] == "236_Day7_slice_tracking"
    assert list(written["contours"]) == ["12"]
