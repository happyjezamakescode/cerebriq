"""Distances between two contours, in millimetres.

Every function takes two arrays of points of shape `(n, 2)`, as `(x, y)` in
voxels, such as the output of `resample_by_arc_length`.
"""

import numpy as np

from cortexlocal_tracking.contours import InPlaneVoxelSize


def nearest_distances_mm(
    first: np.ndarray, second: np.ndarray, voxel_size_mm: InPlaneVoxelSize
) -> np.ndarray:
    """Measure the distance from each point to the other contour, both ways.

    Args:
        first: Points of one contour.
        second: Points of the other contour.
        voxel_size_mm: Voxel size along `x` and `y`.

    Returns:
        For every point of both contours, the distance to the nearest point on
        the other polyline. The points of `first` come before those of `second`.
    """
    return np.concatenate(
        [
            _distances_to_polyline_mm(first, second, voxel_size_mm),
            _distances_to_polyline_mm(second, first, voxel_size_mm),
        ]
    )


def symmetric_mean_distance_mm(
    first: np.ndarray, second: np.ndarray, voxel_size_mm: InPlaneVoxelSize
) -> float:
    """Average the distance from each point to the other contour, both ways.

    Args:
        first: Points of one contour.
        second: Points of the other contour.
        voxel_size_mm: Voxel size along `x` and `y`.

    Returns:
        The mean, over the points of both contours, of the distance to the
        nearest point on the other polyline.
    """
    return float(nearest_distances_mm(first, second, voxel_size_mm).mean())


def percentile_95_distance_mm(
    first: np.ndarray, second: np.ndarray, voxel_size_mm: InPlaneVoxelSize
) -> float:
    """Summarise the distances between two contours by their 95th percentile.

    Args:
        first: Points of one contour.
        second: Points of the other contour.
        voxel_size_mm: Voxel size along `x` and `y`.

    Returns:
        The 95th percentile of the same distances that
        `symmetric_mean_distance_mm` averages.
    """
    return float(np.percentile(nearest_distances_mm(first, second, voxel_size_mm), 95))


def equal_position_distances_mm(
    first: np.ndarray, second: np.ndarray, voxel_size_mm: InPlaneVoxelSize
) -> np.ndarray:
    """Measure the distance between points at the same fraction of the length.

    This is the distance that matters for the flattened map, which depends on
    the position along the boundary.

    Args:
        first: Points of one contour, resampled by arc length.
        second: Points of the other contour, resampled with the same count.
        voxel_size_mm: Voxel size along `x` and `y`.

    Returns:
        One distance for each pair of points.

    Raises:
        ValueError: If the two contours do not have the same number of points.
    """
    if first.shape != second.shape:
        raise ValueError(
            f"The contours have {len(first)} and {len(second)} points. "
            "Resample both with the same number of points first."
        )
    return np.linalg.norm((first - second) * np.asarray(voxel_size_mm), axis=1)


def _distances_to_polyline_mm(
    points: np.ndarray, polyline: np.ndarray, voxel_size_mm: InPlaneVoxelSize
) -> np.ndarray:
    scale = np.asarray(voxel_size_mm)
    targets = points * scale
    starts = polyline[:-1] * scale
    segments = polyline[1:] * scale - starts

    squared_lengths = (segments**2).sum(axis=1)
    # A segment of zero length has no direction: its start stands in for it.
    safe_lengths = np.where(squared_lengths > 0, squared_lengths, 1.0)
    offsets = targets[:, None, :] - starts[None, :, :]
    along = np.clip((offsets * segments[None, :, :]).sum(axis=2) / safe_lengths, 0.0, 1.0)
    nearest = starts[None, :, :] + along[:, :, None] * segments[None, :, :]
    return np.linalg.norm(targets[:, None, :] - nearest, axis=2).min(axis=1)
