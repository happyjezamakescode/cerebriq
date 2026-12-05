"""Reading of NIfTI volumes and of contour files."""

import gzip
import json
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np

from cortexlocal_tracking.contours import Contour, ContourSet, SliceRecord

CONTOUR_FILE_FORMAT = "cortexlocal-tracking-contours"
CONTOUR_FILE_VERSION = 1

# Written into every file so that it explains itself to a reader without this code.
_COORDINATES_TEXT = "x along array axis 0 and y along array axis 1, in voxels of slice vol[:, :, k]"
_SIDES_TEXT = (
    "image_left and image_right as seen with vol[:, :, k].T and origin='upper'. "
    "The anatomical side is not yet confirmed."
)

_GZIP_MAGIC = b"\x1f\x8b"
_NIFTI1_HEADER_BYTES = 348
_NIFTI1_SINGLE_FILE_MAGIC = b"n+1\x00"


@dataclass(frozen=True)
class Volume:
    """A 3D image with its voxel size.

    Attributes:
        data: Array of shape `(nx, ny, nz)`. Slice `k` is `data[:, :, k]`.
        voxel_size_mm: Voxel size along the three array axes, in millimetres.
    """

    data: np.ndarray
    voxel_size_mm: tuple[float, float, float]


def load_volume(path: Path) -> Volume:
    """Load a 3D NIfTI-1 volume, whatever the file is called.

    The lab's files carry no extension, so the type is read from the content and
    not from the name. Plain and gzip-compressed files are both accepted.

    Args:
        path: The NIfTI file.

    Returns:
        The image array, with any intensity scaling applied, and its voxel size.

    Raises:
        FileNotFoundError: If `path` does not exist.
        ValueError: If the file is not a single-file NIfTI-1 image, or is not 3D.
    """
    if not path.is_file():
        raise FileNotFoundError(f"No file at {path}. Check the path to the scan.")

    raw = path.read_bytes()
    if raw.startswith(_GZIP_MAGIC):
        raw = gzip.decompress(raw)
    if not _is_single_file_nifti1(raw):
        raise ValueError(
            f"{path} is not a single-file NIfTI-1 image. "
            "Export the scan as .nii or .nii.gz and try again."
        )

    image = nib.Nifti1Image.from_bytes(raw)
    data = np.asarray(image.get_fdata())
    if data.ndim != 3:
        raise ValueError(
            f"{path} has {data.ndim} dimensions with shape {data.shape}. "
            "Only 3D volumes are supported: pick one volume and save it on its own."
        )

    zooms = image.header.get_zooms()
    return Volume(data=data, voxel_size_mm=(float(zooms[0]), float(zooms[1]), float(zooms[2])))


def _is_single_file_nifti1(raw: bytes) -> bool:
    if len(raw) < _NIFTI1_HEADER_BYTES:
        return False
    magic = raw[_NIFTI1_HEADER_BYTES - 4 : _NIFTI1_HEADER_BYTES]
    return magic == _NIFTI1_SINGLE_FILE_MAGIC


def read_contour_set(path: Path) -> ContourSet:
    """Read a contour file.

    Args:
        path: A JSON contour file in the format shown in `examples/`.

    Returns:
        The contours, statuses and lesion slices of one volume.

    Raises:
        FileNotFoundError: If `path` does not exist.
        ValueError: If the file is not a contour file of a known version, or
            its content is malformed. The message names the place.
    """
    if not path.is_file():
        raise FileNotFoundError(f"No file at {path}. Check the path to the contour file.")

    content = json.loads(path.read_text(encoding="utf-8"))
    if content.get("format") != CONTOUR_FILE_FORMAT:
        raise ValueError(
            f'{path} is not a contour file: its "format" field must be "{CONTOUR_FILE_FORMAT}".'
        )
    if content.get("version") != CONTOUR_FILE_VERSION:
        raise ValueError(
            f"{path} has format version {content.get('version')}, "
            f"but this code reads version {CONTOUR_FILE_VERSION} only."
        )

    try:
        volume = content["volume"]
        slices = {int(key): _record_from_json(record) for key, record in content["slices"].items()}
        return ContourSet(
            shape=tuple(int(n) for n in volume["shape"]),
            voxel_size_mm=tuple(float(size) for size in volume["voxel_size_mm"]),
            slices=slices,
            lesion_slices=frozenset(int(k) for k in content.get("lesion_slices", [])),
            volume_file=volume.get("file", ""),
            note=content.get("note", ""),
        )
    except KeyError as error:
        raise ValueError(f"{path} lacks the field {error}. Compare it with the example.") from error
    except ValueError as error:
        raise ValueError(f"{path} could not be read. {error}") from error


def write_contour_set(contour_set: ContourSet, path: Path) -> None:
    """Write a contour file that `read_contour_set` reads back unchanged.

    Args:
        contour_set: The contours to save.
        path: Where to write. An existing file is replaced.
    """
    content: dict[str, object] = {
        "format": CONTOUR_FILE_FORMAT,
        "version": CONTOUR_FILE_VERSION,
        "note": contour_set.note,
        "volume": {
            "file": contour_set.volume_file,
            "shape": list(contour_set.shape),
            "voxel_size_mm": list(contour_set.voxel_size_mm),
        },
        "coordinates": _COORDINATES_TEXT,
        "sides": _SIDES_TEXT,
        "lesion_slices": sorted(contour_set.lesion_slices),
        "slices": {
            str(key): _record_to_json(contour_set.slices[key]) for key in sorted(contour_set.slices)
        },
    }
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")


def _record_from_json(record: dict) -> SliceRecord:
    contours = {
        (side, boundary): Contour(np.asarray(points, dtype=float))
        for side, boundaries in record["contours"].items()
        for boundary, points in boundaries.items()
    }
    return SliceRecord(
        contours=contours,
        status=record["status"],
        check_reasons=tuple(record.get("check_reasons", ())),
    )


def _record_to_json(record: SliceRecord) -> dict[str, object]:
    contours: dict[str, dict[str, list[list[float]]]] = {}
    for (side, boundary), contour in record.contours.items():
        contours.setdefault(side, {})[boundary] = contour.points.tolist()
    content: dict[str, object] = {"status": record.status, "contours": contours}
    if record.check_reasons:
        content["check_reasons"] = list(record.check_reasons)
    return content
