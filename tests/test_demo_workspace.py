import hashlib
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from cortexlocal_demo.lines import LinePair
from cortexlocal_demo.workspace import (
    PAGE_MAX_CONTROL_POINTS,
    ScanSource,
    UnknownScanError,
    Workspace,
    find_scan_sources,
    phantom_source,
    scan_id_for,
)
from cortexlocal_tracking.io import read_contour_set
from cortexlocal_tracking.phantom import Phantom, PhantomSpec, make_phantom

SPEC = PhantomSpec(shape=(120, 96, 12), voxel_size_mm=(0.2, 0.2, 0.6))


@pytest.fixture(scope="module")
def phantom() -> Phantom:
    return make_phantom(SPEC)


@pytest.fixture
def workspace(phantom: Phantom, tmp_path: Path) -> Workspace:
    source = ScanSource("small", "small phantom", lambda: phantom.volume)
    return Workspace([source], drawings_folder=tmp_path / "drawings")


def _true_points(phantom: Phantom, slice_index: int, shift: float = 0.0) -> dict[str, list]:
    return {
        f"{side}/{boundary}": (contour.points[::4] + shift).tolist()
        for (side, boundary), contour in phantom.truth.slices[slice_index].contours.items()
    }


def test_scan_id_is_safe_in_an_address() -> None:
    assert scan_id_for("sub-M295_ses-01 acq.T2high.nii.gz") == "sub-m295_ses-01-acq-t2high-nii-gz"
    assert scan_id_for("236_Day7") == "236_day7"


def test_find_scan_sources_lists_each_scan_once_and_skips_side_files(tmp_path: Path) -> None:
    image = nib.Nifti1Image(np.zeros((4, 4, 2), dtype=np.int16), np.eye(4)).to_bytes()
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "a" / "236_Day7").write_bytes(image)
    (tmp_path / "a" / "notes.json").write_text("{}")
    (tmp_path / "a" / ".hidden").write_bytes(image)
    (tmp_path / "b" / "236_Day7").write_bytes(image)

    sources = find_scan_sources([tmp_path / "a", tmp_path / "b", tmp_path / "missing"])

    assert [s.scan_id for s in sources] == ["236_day7"]
    assert sources[0].load().data.shape == (4, 4, 2)


def test_phantom_source_builds_the_default_phantom() -> None:
    assert phantom_source().load().data.shape == (240, 192, 36)


def test_a_new_scan_starts_empty_with_the_whole_stack_as_its_range(workspace: Workspace) -> None:
    state = workspace.state("small")

    assert state.contour_set.slices == {}
    assert state.contour_set.shape == (120, 96, 12)
    assert state.slice_range == (0, 11)
    assert not state.has_proposals


def test_an_unknown_scan_is_reported(workspace: Workspace) -> None:
    with pytest.raises(UnknownScanError, match="Pick one from the list"):
        workspace.state("other")


def test_a_saved_slice_is_drawn_and_written_to_the_drawings_folder(
    workspace: Workspace, phantom: Phantom
) -> None:
    state = workspace.save_slice("small", 5, _true_points(phantom, 5))

    assert state.contour_set.slices[5].status == "drawn"
    assert len(state.contour_set.slices[5].contours) == 4
    saved = read_contour_set(workspace.drawings_folder / "small.json")
    assert list(saved.slices) == [5]
    assert saved.volume_file == "small phantom"


def test_drawings_are_read_back_by_a_new_workspace(workspace: Workspace, phantom: Phantom) -> None:
    workspace.save_slice("small", 5, _true_points(phantom, 5))
    again = Workspace(workspace.sources, workspace.drawings_folder)

    assert list(again.state("small").contour_set.slices) == [5]


def test_a_drawing_of_another_scan_is_refused(workspace: Workspace, phantom: Phantom) -> None:
    workspace.save_slice("small", 5, _true_points(phantom, 5))
    other = ScanSource(
        "small", "other", lambda: make_phantom(PhantomSpec(shape=(60, 48, 6))).volume
    )

    with pytest.raises(ValueError, match="Move the file away"):
        Workspace([other], workspace.drawings_folder).state("small")


@pytest.mark.parametrize(
    ("points", "message"),
    [
        ({}, "Draw at least one contour"),
        ({"left/outer": [[1, 2], [3, 4]]}, "Unknown contour"),
        ({"image_left/outer": [[1, 2]]}, "at least two"),
    ],
)
def test_a_slice_that_cannot_be_saved_says_why(
    workspace: Workspace, points: dict, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        workspace.save_slice("small", 5, points)


def test_a_slice_outside_the_scan_is_refused(workspace: Workspace, phantom: Phantom) -> None:
    with pytest.raises(ValueError, match="slices 0 to 11"):
        workspace.save_slice("small", 12, _true_points(phantom, 5))


def test_propose_fills_the_range_and_keeps_the_drawn_slices(
    workspace: Workspace, phantom: Phantom
) -> None:
    workspace.save_slice("small", 3, _true_points(phantom, 3))
    workspace.save_slice("small", 8, _true_points(phantom, 8))
    workspace.update_settings("small", [], (2, 10), "interpolate")

    state = workspace.propose("small")

    assert sorted(state.contour_set.slices) == list(range(2, 11))
    assert state.contour_set.slices[3].status == "drawn"
    assert state.contour_set.slices[5].status in ("proposed", "to_check")
    assert state.has_proposals
    saved = read_contour_set(workspace.drawings_folder / "small.json")
    assert sorted(saved.slices) == list(range(2, 11))


def test_propose_follows_the_image_with_the_carry_method(
    workspace: Workspace, phantom: Phantom
) -> None:
    workspace.save_slice("small", 5, _true_points(phantom, 5))

    state = workspace.propose("small")

    assert state.method == "carry"
    assert sorted(state.contour_set.slices) == list(range(12))
    carried = state.contour_set.slices[8].contours[("image_left", "outer")].points
    drawn = state.contour_set.slices[5].contours[("image_left", "outer")].points
    assert np.abs(carried[0] - drawn[0]).max() > 0.2


def test_propose_without_a_drawn_slice_says_what_to_do(workspace: Workspace) -> None:
    with pytest.raises(ValueError, match="Draw the contours of at least one slice"):
        workspace.propose("small")


def test_saving_a_proposed_slice_is_a_correction_of_its_neighbours_only(
    workspace: Workspace, phantom: Phantom
) -> None:
    for k in (2, 6, 10):
        workspace.save_slice("small", k, _true_points(phantom, k))
    workspace.update_settings("small", [], (0, 11), "interpolate")
    before = dict(workspace.propose("small").contour_set.slices)

    after = workspace.save_slice("small", 8, _true_points(phantom, 8, shift=3.0)).contour_set

    assert after.slices[8].status == "drawn"
    for k in (0, 1, 2, 3, 4, 5, 6, 10, 11):
        assert after.slices[k] is before[k]
    for k in (7, 9):
        assert after.slices[k] is not before[k]


def test_drawing_a_new_slice_outside_the_filled_range_proposes_again(
    workspace: Workspace, phantom: Phantom
) -> None:
    workspace.save_slice("small", 5, _true_points(phantom, 5))
    workspace.update_settings("small", [], (4, 7), "interpolate")
    workspace.propose("small")

    state = workspace.save_slice("small", 10, _true_points(phantom, 10))

    assert sorted(state.contour_set.slices) == [4, 5, 6, 7, 8, 9, 10]
    assert state.contour_set.slices[10].status == "drawn"


def test_removing_a_drawn_slice_clears_the_proposals(
    workspace: Workspace, phantom: Phantom
) -> None:
    workspace.save_slice("small", 3, _true_points(phantom, 3))
    workspace.save_slice("small", 8, _true_points(phantom, 8))
    workspace.update_settings("small", [], (0, 11), "interpolate")
    workspace.propose("small")

    state = workspace.remove_slice("small", 8)

    assert list(state.contour_set.slices) == [3]
    assert not state.has_proposals


def test_changing_the_settings_clears_the_proposals_and_keeps_the_drawings(
    workspace: Workspace, phantom: Phantom
) -> None:
    workspace.save_slice("small", 3, _true_points(phantom, 3))
    workspace.update_settings("small", [], (0, 11), "interpolate")
    workspace.propose("small")

    state = workspace.update_settings("small", [6, 7], (1, 9), "carry")

    assert list(state.contour_set.slices) == [3]
    assert state.contour_set.lesion_slices == frozenset({6, 7})
    assert state.slice_range == (1, 9)
    assert state.method == "carry"


@pytest.mark.parametrize(
    ("slice_range", "method", "message"),
    [
        ((0, 12), "carry", "does not fit the scan"),
        ((5, 2), "carry", "does not fit the scan"),
        ((0, 11), "guess", "Unknown method"),
    ],
)
def test_settings_that_make_no_sense_are_refused(
    workspace: Workspace, slice_range: tuple[int, int], method: str, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        workspace.update_settings("small", [], slice_range, method)


def test_lesion_slices_are_marked_for_a_check_in_the_proposal(
    workspace: Workspace, phantom: Phantom
) -> None:
    workspace.save_slice("small", 3, _true_points(phantom, 3))
    workspace.save_slice("small", 8, _true_points(phantom, 8))
    workspace.update_settings("small", [5], (0, 11), "interpolate")

    state = workspace.propose("small")

    assert "lesion" in state.contour_set.slices[5].check_reasons


def test_reset_forgets_everything_and_removes_the_file(
    workspace: Workspace, phantom: Phantom
) -> None:
    workspace.save_slice("small", 5, _true_points(phantom, 5))

    state = workspace.reset("small")

    assert state.contour_set.slices == {}
    assert not (workspace.drawings_folder / "small.json").exists()


def test_without_a_drawings_folder_nothing_is_written(phantom: Phantom, tmp_path: Path) -> None:
    workspace = Workspace([ScanSource("small", "small phantom", lambda: phantom.volume)])

    workspace.save_slice("small", 5, _true_points(phantom, 5))

    assert list(tmp_path.iterdir()) == []


def test_contour_file_text_is_a_contour_file(
    workspace: Workspace, phantom: Phantom, tmp_path: Path
) -> None:
    workspace.save_slice("small", 5, _true_points(phantom, 5))
    path = tmp_path / "download.json"

    path.write_text(workspace.contour_file_text("small"), encoding="utf-8")

    assert list(read_contour_set(path).slices) == [5]


def test_proposals_have_few_enough_control_points_to_correct_by_hand(
    workspace: Workspace, phantom: Phantom
) -> None:
    workspace.save_slice("small", 5, _true_points(phantom, 5))

    state = workspace.propose("small")

    counts = [
        len(contour.points)
        for record in state.contour_set.slices.values()
        if record.status != "drawn"
        for contour in record.contours.values()
    ]
    assert max(counts) <= PAGE_MAX_CONTROL_POINTS


def test_a_contour_drawn_as_a_loop_is_refused_by_name(workspace: Workspace) -> None:
    loop = [[60, 20], [40, 22], [25, 40], [30, 44], [42, 30], [58, 27]]

    with pytest.raises(ValueError, match="Left, outer: .*like a loop"):
        workspace.save_slice("small", 5, {"image_left/outer": loop})

    assert workspace.state("small").contour_set.slices == {}


def test_lines_start_at_a_default_and_are_kept_between_starts(
    workspace: Workspace, phantom: Phantom
) -> None:
    assert workspace.lines("small").scan.vertical_x == 59.5

    workspace.move_lines("small", LinePair(62.0, 70.0), None)
    workspace.move_lines("small", LinePair(64.0, 70.0), 3)
    again = Workspace(workspace.sources, drawings_folder=workspace.drawings_folder)

    assert again.lines("small").on_slice(2) == LinePair(62.0, 70.0)
    assert again.lines("small").on_slice(3) == LinePair(64.0, 70.0)


def test_a_slice_can_follow_the_lines_of_the_scan_again(workspace: Workspace) -> None:
    workspace.move_lines("small", LinePair(64.0, 70.0), 3)

    lines = workspace.follow_scan_lines("small", 3)

    assert lines.slices == {}


def test_lines_outside_the_scan_are_refused(workspace: Workspace) -> None:
    with pytest.raises(ValueError, match="inside the picture"):
        workspace.move_lines("small", LinePair(500.0, 70.0), None)
    with pytest.raises(ValueError, match="does not exist"):
        workspace.move_lines("small", LinePair(60.0, 70.0), 40)


def _project(phantom: Phantom, slice_index: int) -> dict:
    sides: dict = {"L": {}, "R": {}}
    for (side, boundary), contour in phantom.truth.slices[slice_index].contours.items():
        letter = "L" if side == "image_left" else "R"
        sides[letter][boundary] = contour.points[::-4].tolist()
    return {
        "format": "CortexLocal-1",
        "project_name": "small",
        "view": {"axis": 2, "swap": False, "flipx": False, "flipy": False},
        "contours": {str(slice_index + 1): sides},
        "margin_vox": 0,
    }


def test_a_cortexlocal_project_becomes_drawn_slices(workspace: Workspace, phantom: Phantom) -> None:
    workspace.save_slice("small", 2, _true_points(phantom, 2))

    state = workspace.import_cortexlocal("small", _project(phantom, 5))

    assert list(state.contour_set.slices) == [5]
    assert state.contour_set.slices[5].status == "drawn"
    assert len(state.contour_set.slices[5].contours) == 4


def test_proposals_go_back_into_the_project_that_was_opened(
    workspace: Workspace, phantom: Phantom
) -> None:
    workspace.import_cortexlocal("small", _project(phantom, 5))
    workspace.update_settings("small", [], (4, 6), "interpolate")
    workspace.propose("small")
    again = Workspace(workspace.sources, drawings_folder=workspace.drawings_folder)

    project = again.cortexlocal_project("small")

    assert sorted(project["contours"]) == ["5", "6", "7"]
    assert project["margin_vox"] == 0
    assert project["project_name"] == "small_slice_tracking"


def test_a_scan_drawn_on_the_page_gets_a_new_project_for_its_file(
    phantom: Phantom, tmp_path: Path
) -> None:
    scan = tmp_path / "236_Day7.nii.gz"
    scan.write_bytes(b"the bytes of a scan file")
    source = ScanSource("small", scan.name, lambda: phantom.volume, scan)
    workspace = Workspace([source])
    workspace.save_slice("small", 5, _true_points(phantom, 5))

    project = workspace.cortexlocal_project("small")

    assert project["format"] == "CortexLocal-1"
    assert project["curve_order"] == "path_v1"
    assert project["project_name"] == "236_Day7_slice_tracking"
    assert project["source_sha256"] == hashlib.sha256(scan.read_bytes()).hexdigest()
    assert project["source_file"] == str(scan)
    assert list(project["contours"]) == ["6"]
    assert sorted(project["contours"]["6"]) == ["L", "R"]
    assert project["manual_profiles"] == {}


def test_a_project_needs_something_drawn_and_a_scan_file(
    workspace: Workspace, phantom: Phantom
) -> None:
    with pytest.raises(ValueError, match="Nothing is drawn on this scan yet"):
        workspace.cortexlocal_project("small")

    workspace.save_slice("small", 5, _true_points(phantom, 5))

    with pytest.raises(ValueError, match="is not a scan file"):
        workspace.cortexlocal_project("small")


def test_a_project_of_another_kind_leaves_the_scan_as_it_was(
    workspace: Workspace, phantom: Phantom
) -> None:
    workspace.save_slice("small", 2, _true_points(phantom, 2))

    with pytest.raises(ValueError, match="not a CortexLocal project"):
        workspace.import_cortexlocal("small", {"format": "other"})

    assert list(workspace.state("small").contour_set.slices) == [2]


def _lost_cortex_points(phantom: Phantom, slice_index: int) -> dict[str, list]:
    points = _true_points(phantom, slice_index)
    points["image_left/outer"] = points["image_left/inner"]
    return points


def test_a_slice_with_lost_cortex_is_saved_and_proposed_around(
    workspace: Workspace, phantom: Phantom
) -> None:
    workspace.save_slice("small", 2, _true_points(phantom, 2))
    workspace.save_slice("small", 6, _lost_cortex_points(phantom, 6))
    workspace.save_slice("small", 10, _true_points(phantom, 10))

    slices = workspace.propose("small").contour_set.slices

    lost = slices[6].contours
    np.testing.assert_array_equal(
        lost[("image_left", "outer")].points, lost[("image_left", "inner")].points
    )
    assert slices[6].status == "drawn"
    assert slices[5].status == "to_check"
    assert slices[7].status == "to_check"


def _proposed(workspace: Workspace, phantom: Phantom) -> None:
    workspace.save_slice("small", 2, _true_points(phantom, 2))
    workspace.save_slice("small", 8, _true_points(phantom, 8))
    workspace.update_settings("small", [], (2, 8), "interpolate")
    workspace.propose("small")


def test_a_verified_proposal_keeps_its_contours_and_can_be_taken_back(
    workspace: Workspace, phantom: Phantom
) -> None:
    _proposed(workspace, phantom)
    before = workspace.state("small").contour_set.slices[4]
    status, points = before.status, before.contours[("image_left", "outer")].points

    workspace.verify_slice("small", 4)
    again = Workspace(workspace.sources, drawings_folder=workspace.drawings_folder)

    record = again.state("small").contour_set.slices[4]
    assert record.status == "verified"
    np.testing.assert_array_equal(record.contours[("image_left", "outer")].points, points)
    assert again.unverify_slice("small", 4).contour_set.slices[4].status == status


def test_a_drawn_or_empty_slice_cannot_be_verified(workspace: Workspace, phantom: Phantom) -> None:
    _proposed(workspace, phantom)

    with pytest.raises(ValueError, match="holds no proposal"):
        workspace.verify_slice("small", 2)
    with pytest.raises(ValueError, match="holds no proposal"):
        workspace.verify_slice("small", 11)
    with pytest.raises(ValueError, match="not marked as verified"):
        workspace.unverify_slice("small", 4)


def test_a_correction_takes_the_mark_from_the_slices_beside_it_only(
    workspace: Workspace, phantom: Phantom
) -> None:
    workspace.save_slice("small", 2, _true_points(phantom, 2))
    workspace.save_slice("small", 6, _true_points(phantom, 6))
    workspace.save_slice("small", 10, _true_points(phantom, 10))
    workspace.update_settings("small", [], (2, 10), "interpolate")
    workspace.propose("small")
    workspace.verify_slice("small", 3)
    workspace.verify_slice("small", 8)

    slices = workspace.save_slice("small", 4, _true_points(phantom, 4)).contour_set.slices

    assert slices[3].status != "verified"
    assert slices[8].status == "verified"


def test_a_project_saved_on_another_scan_file_gives_a_notice(
    phantom: Phantom, tmp_path: Path
) -> None:
    scan = tmp_path / "236_Day7"
    scan.write_bytes(b"the bytes of a scan file")
    matching = hashlib.sha256(scan.read_bytes()).hexdigest()
    with_file = Workspace([ScanSource("small", "236_Day7", lambda: phantom.volume, scan)])
    without_file = Workspace([ScanSource("small", "phantom", lambda: phantom.volume)])

    assert with_file.project_file_notice("small", {"source_sha256": matching}) is None
    assert "not the exact file" in with_file.project_file_notice("small", {"source_sha256": "0"})
    assert with_file.project_file_notice("small", {}) is None
    assert without_file.project_file_notice("small", {"source_sha256": "0"}) is None
