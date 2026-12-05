"""Carrying contour points from one slice to its neighbour with the image.

The image motion between two neighbouring slices is estimated by optical flow,
and the points are moved with it. This is the experimental core of the method
when only one or two slices are drawn.
"""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from skimage.registration import optical_flow_tvl1

from cortexlocal_tracking.contours import InPlaneVoxelSize, resample_polyline
from cortexlocal_tracking.io import Volume


@dataclass(frozen=True)
class CarrySettings:
    """Working defaults of the carry step. None has been tuned on real annotations.

    Attributes:
        margin_voxels: Width of the border kept around the drawn contours when
            the image is cropped. The motion is only estimated inside this box.
        smoothing_sigma_voxels: Gaussian smoothing applied before the motion is
            estimated, to keep the noise from being followed.
        display_percentiles: Intensity window used to bring every scan to the
            same range before the motion is estimated.
        attachment: How closely the flow must explain the image. See
            `skimage.registration.optical_flow_tvl1`.
        tightness: How smooth the flow must be. See the same function.
    """

    margin_voxels: int = 30
    smoothing_sigma_voxels: float = 1.0
    display_percentiles: tuple[float, float] = (1.0, 99.5)
    attachment: float = 15.0
    tightness: float = 0.3


class SliceFlow:
    """Motion between neighbouring slices of one volume, inside a box.

    Each flow field is computed on first use and kept, because a correction
    asks for the same pairs of slices again.
    """

    def __init__(
        self,
        volume: Volume,
        box: tuple[int, int, int, int],
        settings: CarrySettings | None = None,
    ) -> None:
        """Prepare the cropped, normalised and smoothed slices.

        Args:
            volume: The scan.
            box: `(x_start, x_stop, y_start, y_stop)` of the region to use, in voxels.
            settings: Working defaults of the carry step.
        """
        self._settings = settings or CarrySettings()
        x_start, x_stop, y_start, y_stop = box
        self._origin = np.array([x_start, y_start], dtype=float)
        low, high = np.percentile(volume.data, self._settings.display_percentiles)
        cropped = volume.data[x_start:x_stop, y_start:y_stop, :]
        normalised = np.clip((cropped - low) / max(high - low, 1e-12), 0.0, 1.0)
        sigma = (self._settings.smoothing_sigma_voxels,) * 2 + (0.0,)
        self._slices = gaussian_filter(normalised, sigma=sigma).astype(np.float32)
        self._flows: dict[tuple[int, int], np.ndarray] = {}

    def move(self, points: np.ndarray, from_slice: int, to_slice: int) -> np.ndarray:
        """Move points from one slice to a neighbouring slice.

        Args:
            points: Array of shape `(n, 2)`, as `(x, y)` in voxels of the volume.
            from_slice: The slice the points lie on.
            to_slice: The slice next to it, on either side.

        Returns:
            The points where the image content under them is found on `to_slice`.

        Raises:
            ValueError: If the two slices are not neighbours.
        """
        if abs(to_slice - from_slice) != 1:
            raise ValueError(
                f"Slices {from_slice} and {to_slice} are not neighbours. "
                "Move the points one slice at a time."
            )
        flow = self._flow(from_slice, to_slice)
        local = (points - self._origin).T
        shift = np.stack(
            [map_coordinates(component, local, order=1, mode="nearest") for component in flow]
        )
        return points + shift.T

    def _flow(self, from_slice: int, to_slice: int) -> np.ndarray:
        pair = (from_slice, to_slice)
        if pair not in self._flows:
            # The flow says where each pixel of the first image is found in the second.
            self._flows[pair] = optical_flow_tvl1(
                self._slices[:, :, from_slice],
                self._slices[:, :, to_slice],
                attachment=self._settings.attachment,
                tightness=self._settings.tightness,
            )
        return self._flows[pair]


def box_around(
    point_sets: list[np.ndarray], shape: tuple[int, int, int], margin_voxels: int
) -> tuple[int, int, int, int]:
    """Find the box that holds every point, with a margin, clipped to the image.

    Args:
        point_sets: Arrays of shape `(n, 2)`, as `(x, y)` in voxels.
        shape: Shape of the volume.
        margin_voxels: Border added on every side.

    Returns:
        `(x_start, x_stop, y_start, y_stop)`, usable as slice bounds.

    Raises:
        ValueError: If there are no points.
    """
    if not point_sets:
        raise ValueError("There are no drawn contours to build a box around. Draw one first.")
    points = np.concatenate(point_sets)
    lowest = np.floor(points.min(axis=0)).astype(int) - margin_voxels
    highest = np.ceil(points.max(axis=0)).astype(int) + margin_voxels + 1
    return (
        max(int(lowest[0]), 0),
        min(int(highest[0]), shape[0]),
        max(int(lowest[1]), 0),
        min(int(highest[1]), shape[1]),
    )


def carry_points(
    points: np.ndarray,
    start_slice: int,
    stop_slice: int,
    flow: SliceFlow,
    voxel_size_mm: InPlaneVoxelSize,
    blocked_slices: frozenset[int] = frozenset(),
) -> dict[int, np.ndarray]:
    """Carry points slice by slice from a drawn slice towards another slice.

    After each step the points are spread again at equal fractions of the
    length, because the flow says nothing reliable about motion along the contour.

    Args:
        points: Resampled points on `start_slice`, shape `(n, 2)`.
        start_slice: The drawn slice.
        stop_slice: The last slice to reach, on either side of `start_slice`.
        flow: The motion between neighbouring slices.
        voxel_size_mm: Voxel size along `x` and `y`.
        blocked_slices: Slices whose image must not be used. The carry stops
            before the first of them.

    Returns:
        The carried points for every slice that was reached, `start_slice` excluded.
    """
    step = 1 if stop_slice >= start_slice else -1
    carried: dict[int, np.ndarray] = {}
    current = points
    for target in range(start_slice + step, stop_slice + step, step):
        if target in blocked_slices:
            break
        moved = flow.move(current, target - step, target)
        current = resample_polyline(moved, voxel_size_mm, len(points))
        carried[target] = current
    return carried
