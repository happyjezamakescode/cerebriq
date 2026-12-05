"""A synthetic volume whose cortical boundaries are known on every slice.

The phantom is an ellipse that changes smoothly along the stack. A band under
its edge stands in for the cortex. The image and the true contours come from
the same formulas, so the truth is exact and no contour is ever drawn by hand.
It is a test object and not a model of anatomy.
"""

from dataclasses import dataclass

import numpy as np

from cortexlocal_tracking.contours import BOUNDARIES, SIDES, Contour, ContourSet, SliceRecord
from cortexlocal_tracking.io import Volume

# Image intensities of the parts, with the band at about two thirds of the brightest part.
BACKGROUND_INTENSITY = 0.02
OUTER_RING_INTENSITY = 0.80
GAP_INTENSITY = 0.05
BAND_INTENSITY = 0.65
INTERIOR_INTENSITY = 0.40
BLOB_INTENSITY = 1.00

# Width over which an edge fades, in voxels, as partial volume does in a real scan.
EDGE_WIDTH_VOXELS = 1.0

# Radii of the rings outside the band, as fractions of the ellipse radius.
GAP_OUTER_RADIUS = 1.12
RING_OUTER_RADIUS = 1.22

# Angles of the two ends of every contour, measured from the top of the ellipse.
MEDIAL_ANGLE_RAD = 0.06
LATERAL_ANGLE_RAD = 1.90

# Enough control points for the curve through them to match the formula to a
# small fraction of a voxel.
TRUTH_CONTROL_POINTS = 33

_SIDE_SIGNS = {"image_left": -1.0, "image_right": 1.0}


@dataclass(frozen=True)
class PhantomSpec:
    """What the phantom looks like.

    Attributes:
        shape: Shape of the volume. The default is that of the high-resolution toy scan.
        voxel_size_mm: Voxel size along the three array axes.
        noise_sd: Standard deviation of the noise, in the units of the image
            intensities. Zero gives a clean image.
        thin_slices: First and last slice of a stretch where the band thins on
            one side, as a stand-in for a lesion. `None` gives no thin spot.
        thin_side: The side that thins.
        thin_depth: Fraction of the thickness that is lost at the centre of the thin spot.
        seed: Seed of the noise.
    """

    shape: tuple[int, int, int] = (240, 192, 36)
    voxel_size_mm: tuple[float, float, float] = (0.1, 0.1, 0.6)
    noise_sd: float = 0.03
    thin_slices: tuple[int, int] | None = None
    thin_side: str = "image_left"
    thin_depth: float = 0.6
    seed: int = 0

    def __post_init__(self) -> None:
        """Validate the thin spot and the noise."""
        if self.noise_sd < 0:
            raise ValueError(f"The noise level is {self.noise_sd}. Use zero or a positive value.")
        if self.thin_side not in SIDES:
            raise ValueError(f'Unknown side "{self.thin_side}". Use one of {SIDES}.')
        if not 0.0 <= self.thin_depth < 1.0:
            raise ValueError(
                f"The thin spot removes a fraction {self.thin_depth} of the thickness. "
                "Use a value from 0 up to, but not including, 1."
            )
        if self.thin_slices is None:
            return
        first, last = self.thin_slices
        if not 0 <= first <= last < self.shape[2]:
            raise ValueError(
                f"The thin spot runs over slices {first} to {last}, "
                f"but the volume has slices 0 to {self.shape[2] - 1}."
            )


@dataclass(frozen=True)
class Phantom:
    """A synthetic volume and its true contours.

    Attributes:
        volume: The image.
        truth: The four true contours of every slice, all with status `drawn`.
            The slices of the thin spot are listed as lesion slices.
    """

    volume: Volume
    truth: ContourSet


@dataclass(frozen=True)
class _Ellipse:
    center_x: float
    center_y: float
    radius_x: float
    radius_y: float


def make_phantom(spec: PhantomSpec | None = None) -> Phantom:
    """Build the phantom image and its true contours.

    Args:
        spec: What the phantom looks like. The default has no thin spot.

    Returns:
        The volume and the contour set that holds the truth.
    """
    spec = spec or PhantomSpec()
    n_slices = spec.shape[2]

    clean = np.stack([_clean_slice(spec, k) for k in range(n_slices)], axis=2)
    records = {k: _true_record(spec, k) for k in range(n_slices)}
    lesion = (
        frozenset(range(spec.thin_slices[0], spec.thin_slices[1] + 1))
        if spec.thin_slices
        else frozenset()
    )
    truth = ContourSet(
        shape=spec.shape,
        voxel_size_mm=spec.voxel_size_mm,
        slices=records,
        lesion_slices=lesion,
        volume_file="phantom",
        note="True boundaries of a synthetic phantom. Not anatomy.",
    )
    return Phantom(
        volume=Volume(data=_add_noise(clean, spec), voxel_size_mm=spec.voxel_size_mm),
        truth=truth,
    )


def true_boundary_points(
    spec: PhantomSpec, slice_index: int, side: str, boundary: str, n_points: int
) -> np.ndarray:
    """Compute points on a true boundary straight from the formula.

    Args:
        spec: What the phantom looks like.
        slice_index: The slice.
        side: `image_left` or `image_right`.
        boundary: `outer` or `inner`.
        n_points: Number of points, evenly spread in angle from the medial
            start to the lateral end.

    Returns:
        Array of shape `(n_points, 2)`, as `(x, y)` in voxels.

    Raises:
        ValueError: If the side or the boundary is not a known name.
        IndexError: If the slice is outside the volume.
    """
    if side not in SIDES or boundary not in BOUNDARIES:
        raise ValueError(
            f'Unknown contour "{side}/{boundary}". '
            f"The side is one of {SIDES} and the boundary one of {BOUNDARIES}."
        )
    if not 0 <= slice_index < spec.shape[2]:
        raise IndexError(
            f"Slice {slice_index} does not exist. The phantom has slices 0 to {spec.shape[2] - 1}."
        )

    ellipse = _ellipse(spec, slice_index)
    angles = _SIDE_SIGNS[side] * np.linspace(MEDIAL_ANGLE_RAD, LATERAL_ANGLE_RAD, n_points)
    scale = np.ones(n_points)
    if boundary == "inner":
        scale = 1.0 - _relative_thickness(spec, slice_index, angles)
    return np.column_stack(
        [
            ellipse.center_x + ellipse.radius_x * scale * np.sin(angles),
            ellipse.center_y - ellipse.radius_y * scale * np.cos(angles),
        ]
    )


def _stack_position(spec: PhantomSpec, slice_index: int) -> float:
    """Position along the stack, from -1 on the first slice to 1 on the last."""
    half = (spec.shape[2] - 1) / 2
    return (slice_index - half) / half if half > 0 else 0.0


def _ellipse(spec: PhantomSpec, slice_index: int) -> _Ellipse:
    # The terms in u squared make the shape change non-linearly along the stack,
    # so that straight interpolation between two slices has a real error to show.
    u = _stack_position(spec, slice_index)
    nx, ny, _ = spec.shape
    return _Ellipse(
        center_x=nx / 2 + 0.010 * nx * np.sin(np.pi * u / 2),
        center_y=0.47 * ny + 0.02 * ny * u,
        radius_x=0.20 * nx * (1.0 - 0.30 * u**2),
        radius_y=0.19 * ny * (1.0 - 0.25 * u**2 + 0.08 * u),
    )


def _relative_thickness(spec: PhantomSpec, slice_index: int, angles: np.ndarray) -> np.ndarray:
    """Band thickness as a fraction of the ellipse radius, at signed angles from the top."""
    u = _stack_position(spec, slice_index)
    thickness = 0.24 * (1.0 + 0.15 * np.cos(2 * angles)) * (1.0 + 0.10 * u)
    return thickness * (1.0 - _thinning(spec, slice_index, angles))


def _thinning(spec: PhantomSpec, slice_index: int, angles: np.ndarray) -> np.ndarray:
    if spec.thin_slices is None:
        return np.zeros_like(angles)
    first, last = spec.thin_slices
    if not first <= slice_index <= last:
        return np.zeros_like(angles)

    # Rises from the slice before the stretch to its middle and falls again,
    # so that the thin spot appears and disappears gradually.
    along_stack = np.sin(np.pi * (slice_index - first + 1) / (last - first + 2)) ** 2
    center = _SIDE_SIGNS[spec.thin_side] * 0.5 * (MEDIAL_ANGLE_RAD + LATERAL_ANGLE_RAD)
    along_contour = np.exp(-((angles - center) ** 2) / (2 * 0.25**2))
    return spec.thin_depth * along_stack * along_contour


def _true_record(spec: PhantomSpec, slice_index: int) -> SliceRecord:
    contours = {
        (side, boundary): Contour(
            true_boundary_points(spec, slice_index, side, boundary, TRUTH_CONTROL_POINTS)
        )
        for side in SIDES
        for boundary in BOUNDARIES
    }
    return SliceRecord(contours=contours, status="drawn")


def _clean_slice(spec: PhantomSpec, slice_index: int) -> np.ndarray:
    ellipse = _ellipse(spec, slice_index)
    x, y = np.meshgrid(np.arange(spec.shape[0]), np.arange(spec.shape[1]), indexing="ij")
    across = (x - ellipse.center_x) / ellipse.radius_x
    down = (y - ellipse.center_y) / ellipse.radius_y
    radius = np.hypot(across, down)
    angles = np.arctan2(across, -down)
    inner_radius = 1.0 - _relative_thickness(spec, slice_index, angles)

    # One ellipse radius in voxels, to turn a difference of radius into a distance.
    voxels_per_radius = np.sqrt(ellipse.radius_x * ellipse.radius_y)

    def inside(limit: np.ndarray | float) -> np.ndarray:
        return 0.5 * (1.0 - np.tanh((radius - limit) * voxels_per_radius / EDGE_WIDTH_VOXELS))

    image = np.full(spec.shape[:2], BACKGROUND_INTENSITY)
    image += (OUTER_RING_INTENSITY - BACKGROUND_INTENSITY) * inside(RING_OUTER_RADIUS)
    image += (GAP_INTENSITY - OUTER_RING_INTENSITY) * inside(GAP_OUTER_RADIUS)
    image += (BAND_INTENSITY - GAP_INTENSITY) * inside(1.0)
    image += (INTERIOR_INTENSITY - BAND_INTENSITY) * inside(inner_radius)
    for blob_across in (-0.28, 0.28):
        blob = np.exp(-((across - blob_across) ** 2 + (down + 0.10) ** 2) / (2 * 0.09**2))
        image += (BLOB_INTENSITY - INTERIOR_INTENSITY) * blob
    return image


def _add_noise(clean: np.ndarray, spec: PhantomSpec) -> np.ndarray:
    if spec.noise_sd == 0:
        return clean
    # A magnitude image has Rician noise: Gaussian noise on two channels, then the modulus.
    rng = np.random.default_rng(spec.seed)
    real = clean + rng.normal(0.0, spec.noise_sd, clean.shape)
    imaginary = rng.normal(0.0, spec.noise_sd, clean.shape)
    return np.hypot(real, imaginary)
