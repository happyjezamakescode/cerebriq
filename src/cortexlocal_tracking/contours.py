"""Contour data classes, the curve through control points, and resampling by arc length."""

from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import PchipInterpolator

SIDES = ("image_left", "image_right")
BOUNDARIES = ("outer", "inner")
STATUSES = ("drawn", "proposed", "to_check", "verified")

# A proposal that a person looked at and accepted without changing it.
VERIFIED = "verified"

# Number of points at equal fractions of the length. Point n on one slice
# corresponds to point n on every other slice.
DEFAULT_SAMPLE_COUNT = 101

# Density of the polyline that stands in for the curve when lengths are measured.
DENSE_POINTS_PER_SEGMENT = 200

ContourKey = tuple[str, str]
InPlaneVoxelSize = tuple[float, float]


@dataclass(frozen=True, eq=False)
class Contour:
    """An open boundary, as ordered control points.

    Attributes:
        points: Array of shape `(n, 2)` with `n` of at least 2, holding `(x, y)`
            in voxels from the medial start to the lateral end.

    Raises:
        ValueError: If the shape is wrong, a value is not finite, or two
            neighbouring control points coincide.
    """

    points: np.ndarray

    def __post_init__(self) -> None:
        """Validate the points and freeze them."""
        points = np.array(self.points, dtype=float)
        if points.ndim != 2 or points.shape[1] != 2 or points.shape[0] < 2:
            raise ValueError(
                f"A contour needs at least two (x, y) points, but the shape is {points.shape}."
            )
        if not np.isfinite(points).all():
            raise ValueError("A contour point is not a finite number. Remove or fix that point.")
        repeated = np.flatnonzero((np.diff(points, axis=0) == 0).all(axis=1))
        if repeated.size:
            raise ValueError(
                f"Control points {repeated[0]} and {repeated[0] + 1} are identical. "
                "Remove one of them: the curve needs distinct neighbouring points."
            )
        points.setflags(write=False)
        object.__setattr__(self, "points", points)


@dataclass
class SliceRecord:
    """The contours of one slice and what the module thinks of them.

    Attributes:
        contours: Contours keyed by `(side, boundary)`. A slice may hold fewer than four.
        status: One of `STATUSES`.
        check_reasons: Reason codes for a check. A verified slice keeps the ones it
            had, so that the verification can be taken back.

    Raises:
        ValueError: If a key or the status is not a known name.
    """

    contours: dict[ContourKey, Contour]
    status: str
    check_reasons: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Validate the keys and the status."""
        if self.status not in STATUSES:
            raise ValueError(f'Unknown status "{self.status}". Use one of {STATUSES}.')
        for side, boundary in self.contours:
            if side not in SIDES or boundary not in BOUNDARIES:
                raise ValueError(
                    f'Unknown contour "{side}/{boundary}". '
                    f"The side is one of {SIDES} and the boundary one of {BOUNDARIES}."
                )


@dataclass
class ContourSet:
    """Every contour of one volume.

    Attributes:
        shape: Shape of the volume, `(nx, ny, nz)`.
        voxel_size_mm: Voxel size along the three array axes, in millimetres.
        slices: Slice records by slice index.
        lesion_slices: Indices of the slices that the user marked as lesion.
        volume_file: Name of the scan file the contours were drawn on.
        note: Free text carried with the file.

    Raises:
        ValueError: If a slice index lies outside the volume.
    """

    shape: tuple[int, int, int]
    voxel_size_mm: tuple[float, float, float]
    slices: dict[int, SliceRecord] = field(default_factory=dict)
    lesion_slices: frozenset[int] = frozenset()
    volume_file: str = ""
    note: str = ""

    def __post_init__(self) -> None:
        """Validate the slice indices."""
        n_slices = self.shape[2]
        outside = sorted(k for k in {*self.slices, *self.lesion_slices} if not 0 <= k < n_slices)
        if outside:
            raise ValueError(
                f"Slices {outside} do not exist. The volume has slices 0 to {n_slices - 1}."
            )

    @property
    def in_plane_voxel_size_mm(self) -> InPlaneVoxelSize:
        """Voxel size along `x` and `y`, in millimetres."""
        return (self.voxel_size_mm[0], self.voxel_size_mm[1])


def polyline_length_mm(points: np.ndarray, voxel_size_mm: InPlaneVoxelSize) -> float:
    """Measure the length of a polyline.

    Args:
        points: Array of shape `(n, 2)`, as `(x, y)` in voxels.
        voxel_size_mm: Voxel size along `x` and `y`.

    Returns:
        The length in millimetres.
    """
    return float(_segment_lengths_mm(points, voxel_size_mm).sum())


def evaluate_curve(
    contour: Contour, voxel_size_mm: InPlaneVoxelSize, n_points: int | None = None
) -> np.ndarray:
    """Evaluate the PCHIP curve through the control points.

    The curve parameter is the cumulative chord length in millimetres. The
    parameter that CortexLocal uses is not known yet and may differ.

    Args:
        contour: The control points.
        voxel_size_mm: Voxel size along `x` and `y`.
        n_points: Number of points, evenly spread in the curve parameter. The
            default gives `DENSE_POINTS_PER_SEGMENT` for each pair of control points.

    Returns:
        Array of shape `(n_points, 2)`, as `(x, y)` in voxels. The first and
        last rows are the first and last control points.

    Raises:
        ValueError: If `n_points` is below 2.
    """
    if n_points is None:
        n_points = DENSE_POINTS_PER_SEGMENT * (len(contour.points) - 1) + 1
    if n_points < 2:
        raise ValueError(f"A curve needs at least 2 points, but {n_points} were asked for.")

    chords = _segment_lengths_mm(contour.points, voxel_size_mm)
    parameter = np.concatenate([[0.0], np.cumsum(chords)])
    curve = PchipInterpolator(parameter, contour.points, axis=0)
    return curve(np.linspace(0.0, parameter[-1], n_points))


def resample_by_arc_length(
    contour: Contour,
    voxel_size_mm: InPlaneVoxelSize,
    n_samples: int = DEFAULT_SAMPLE_COUNT,
) -> np.ndarray:
    """Place points on the curve at equal fractions of its length.

    Args:
        contour: The control points.
        voxel_size_mm: Voxel size along `x` and `y`.
        n_samples: Number of points to return.

    Returns:
        Array of shape `(n_samples, 2)`, as `(x, y)` in voxels, equally spaced
        in millimetres along the curve from its start to its end.

    Raises:
        ValueError: If `n_samples` is below 2.
    """
    return resample_polyline(evaluate_curve(contour, voxel_size_mm), voxel_size_mm, n_samples)


def resample_polyline(
    points: np.ndarray, voxel_size_mm: InPlaneVoxelSize, n_samples: int
) -> np.ndarray:
    """Place points on a polyline at equal fractions of its length.

    Args:
        points: Array of shape `(n, 2)`, as `(x, y)` in voxels.
        voxel_size_mm: Voxel size along `x` and `y`.
        n_samples: Number of points to return.

    Returns:
        Array of shape `(n_samples, 2)`, equally spaced in millimetres along
        the polyline from its first to its last point.

    Raises:
        ValueError: If `n_samples` is below 2.
    """
    if n_samples < 2:
        raise ValueError(f"Resampling needs at least 2 points, but {n_samples} were asked for.")

    travelled = np.concatenate([[0.0], np.cumsum(_segment_lengths_mm(points, voxel_size_mm))])
    targets = np.linspace(0.0, travelled[-1], n_samples)
    return np.column_stack(
        [np.interp(targets, travelled, points[:, 0]), np.interp(targets, travelled, points[:, 1])]
    )


def _segment_lengths_mm(points: np.ndarray, voxel_size_mm: InPlaneVoxelSize) -> np.ndarray:
    steps_mm = np.diff(points, axis=0) * np.asarray(voxel_size_mm)
    return np.linalg.norm(steps_mm, axis=1)
