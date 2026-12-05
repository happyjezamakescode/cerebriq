import gzip
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from cortexlocal_tracking.contours import Contour, ContourSet, SliceRecord
from cortexlocal_tracking.io import (
    CONTOUR_FILE_FORMAT,
    load_volume,
    read_contour_set,
    write_contour_set,
)

SHAPE = (6, 5, 4)
VOXEL_SIZE_MM = (0.1, 0.2, 0.5)
EXAMPLE_FILE = (
    Path(__file__).parent.parent / "examples" / "illustrative_contours_M295_T2high_slice18.json"
)


def _nifti_bytes(data: np.ndarray, voxel_size_mm: tuple[float, ...] = VOXEL_SIZE_MM) -> bytes:
    affine = np.diag([*voxel_size_mm[:3], 1.0])
    return nib.Nifti1Image(data, affine).to_bytes()


def _ramp() -> np.ndarray:
    return np.arange(np.prod(SHAPE), dtype=np.int16).reshape(SHAPE)


@pytest.mark.parametrize("name", ["scan.nii", "236_Day7"])
def test_load_volume_reads_plain_file_with_or_without_extension(tmp_path: Path, name: str) -> None:
    path = tmp_path / name
    path.write_bytes(_nifti_bytes(_ramp()))

    volume = load_volume(path)

    np.testing.assert_array_equal(volume.data, _ramp())
    assert volume.voxel_size_mm == pytest.approx(VOXEL_SIZE_MM)


@pytest.mark.parametrize("name", ["scan.nii.gz", "scan_without_extension"])
def test_load_volume_reads_gzip_file_with_or_without_extension(tmp_path: Path, name: str) -> None:
    path = tmp_path / name
    path.write_bytes(gzip.compress(_nifti_bytes(_ramp())))

    volume = load_volume(path)

    np.testing.assert_array_equal(volume.data, _ramp())
    assert volume.voxel_size_mm == pytest.approx(VOXEL_SIZE_MM)


def test_load_volume_applies_intensity_scaling(tmp_path: Path) -> None:
    image = nib.Nifti1Image(_ramp(), np.eye(4))
    image.header.set_slope_inter(2.0, 1.0)
    path = tmp_path / "scaled"
    path.write_bytes(image.to_bytes())

    volume = load_volume(path)

    np.testing.assert_allclose(volume.data, 2.0 * _ramp() + 1.0)


def test_load_volume_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Check the path"):
        load_volume(tmp_path / "absent.nii")


def test_load_volume_rejects_file_that_is_not_nifti(tmp_path: Path) -> None:
    path = tmp_path / "notes.txt"
    path.write_bytes(b"not an image" * 100)

    with pytest.raises(ValueError, match="not a single-file NIfTI-1 image"):
        load_volume(path)


def test_load_volume_rejects_volume_that_is_not_3d(tmp_path: Path) -> None:
    path = tmp_path / "series.nii"
    path.write_bytes(_nifti_bytes(np.zeros((4, 4, 3, 2), dtype=np.int16)))

    with pytest.raises(ValueError, match="Only 3D volumes"):
        load_volume(path)


def _valid_content() -> dict:
    return {
        "format": CONTOUR_FILE_FORMAT,
        "version": 1,
        "volume": {"file": "scan", "shape": [8, 8, 4], "voxel_size_mm": [0.1, 0.1, 0.5]},
        "slices": {
            "2": {
                "status": "drawn",
                "contours": {"image_left": {"outer": [[1.0, 2.0], [3.0, 4.0]]}},
            }
        },
    }


def _write_json(path: Path, content: dict) -> Path:
    path.write_text(json.dumps(content), encoding="utf-8")
    return path


def test_read_contour_set_reads_the_example_file() -> None:
    contour_set = read_contour_set(EXAMPLE_FILE)

    assert contour_set.shape == (240, 192, 36)
    assert contour_set.voxel_size_mm == (0.1, 0.1, 0.6)
    assert contour_set.volume_file == "sub-M295_ses-01_acq-T2high_T2w.nii.gz"
    assert contour_set.lesion_slices == frozenset()
    assert list(contour_set.slices) == [18]
    record = contour_set.slices[18]
    assert record.status == "drawn"
    assert set(record.contours) == {
        ("image_left", "outer"),
        ("image_left", "inner"),
        ("image_right", "outer"),
        ("image_right", "inner"),
    }
    np.testing.assert_array_equal(record.contours[("image_left", "outer")].points[0], [128.0, 55.0])


def test_example_file_survives_a_round_trip(tmp_path: Path) -> None:
    copy = tmp_path / "copy.json"

    write_contour_set(read_contour_set(EXAMPLE_FILE), copy)

    original = json.loads(EXAMPLE_FILE.read_text(encoding="utf-8"))
    assert json.loads(copy.read_text(encoding="utf-8")) == original


def test_statuses_reasons_and_lesion_slices_survive_a_round_trip(tmp_path: Path) -> None:
    contour = Contour(np.array([[1.25, 2.5], [3.0, 4.125], [5.5, 4.0]]))
    contour_set = ContourSet(
        shape=(8, 8, 6),
        voxel_size_mm=(0.078, 0.078, 0.5),
        slices={
            1: SliceRecord({("image_left", "outer"): contour}, "drawn"),
            3: SliceRecord(
                {("image_right", "inner"): contour}, "to_check", ("lesion", "large_gap")
            ),
        },
        lesion_slices=frozenset({3, 4}),
        volume_file="236_Day7",
        note="test",
    )
    path = tmp_path / "set.json"

    write_contour_set(contour_set, path)
    read_back = read_contour_set(path)

    assert read_back.shape == contour_set.shape
    assert read_back.voxel_size_mm == contour_set.voxel_size_mm
    assert read_back.lesion_slices == contour_set.lesion_slices
    assert read_back.volume_file == "236_Day7"
    assert read_back.note == "test"
    assert list(read_back.slices) == [1, 3]
    assert read_back.slices[3].status == "to_check"
    assert read_back.slices[3].check_reasons == ("lesion", "large_gap")
    np.testing.assert_array_equal(
        read_back.slices[3].contours[("image_right", "inner")].points, contour.points
    )


def test_read_contour_set_rejects_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Check the path"):
        read_contour_set(tmp_path / "absent.json")


def test_read_contour_set_rejects_other_json(tmp_path: Path) -> None:
    path = _write_json(tmp_path / "other.json", {"format": "something-else"})

    with pytest.raises(ValueError, match="not a contour file"):
        read_contour_set(path)


def test_read_contour_set_rejects_unknown_version(tmp_path: Path) -> None:
    path = _write_json(tmp_path / "new.json", _valid_content() | {"version": 2})

    with pytest.raises(ValueError, match="reads version 1 only"):
        read_contour_set(path)


def test_read_contour_set_names_a_missing_field(tmp_path: Path) -> None:
    content = _valid_content()
    del content["volume"]
    path = _write_json(tmp_path / "partial.json", content)

    with pytest.raises(ValueError, match="lacks the field 'volume'"):
        read_contour_set(path)


def test_read_contour_set_rejects_single_point_contour(tmp_path: Path) -> None:
    content = _valid_content()
    content["slices"]["2"]["contours"]["image_left"]["outer"] = [[1.0, 2.0]]
    path = _write_json(tmp_path / "short.json", content)

    with pytest.raises(ValueError, match="at least two"):
        read_contour_set(path)


def test_read_contour_set_rejects_slice_outside_volume(tmp_path: Path) -> None:
    content = _valid_content()
    content["slices"]["9"] = content["slices"].pop("2")
    path = _write_json(tmp_path / "outside.json", content)

    with pytest.raises(ValueError, match="do not exist"):
        read_contour_set(path)
