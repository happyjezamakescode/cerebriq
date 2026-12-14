"""Display of a slice with contours on top."""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

from cortexlocal_tracking.contours import SliceRecord, evaluate_curve
from cortexlocal_tracking.io import Volume

# Display window, as percentiles of the whole volume, so that a few very bright
# voxels do not darken the brain and the grey levels stay fixed between slices.
DISPLAY_PERCENTILES = (1.0, 99.5)

# Chosen to stay distinguishable on a grey image, also for colour-blind readers.
BOUNDARY_COLORS = {"outer": "#ffb000", "inner": "#40b0ff"}

# The status shows in the line: drawn is solid and thick, proposed is solid and
# thin, and a slice to check is dashed.
STATUS_LINES = {
    "drawn": {"linestyle": "-", "linewidth": 2.0},
    "proposed": {"linestyle": "-", "linewidth": 1.0},
    "to_check": {"linestyle": "--", "linewidth": 1.5},
    "verified": {"linestyle": "-", "linewidth": 1.5},
}
REFERENCE_LINE = {"linestyle": ":", "linewidth": 1.0, "color": "#ffffff"}


def plot_slice(
    volume: Volume,
    slice_index: int,
    record: SliceRecord | None = None,
    ax: Axes | None = None,
    reference: SliceRecord | None = None,
) -> Axes:
    """Plot one slice with the dorsal side up, and contours on top if given.

    Each contour is drawn as its curve, with a dot on every control point. The
    line style follows the status of the slice.
    Axis labels are array indices, so a point `(x, y)` sits at `x` across and
    `y` down.

    Args:
        volume: The loaded volume.
        slice_index: Index along the third array axis.
        record: The contours of this slice.
        ax: Axes to draw on. A new figure is made when omitted.
        reference: Contours to compare with, such as the truth of the phantom.
            They are drawn as thin dotted white lines under the others.

    Returns:
        The axes that were drawn on.

    Raises:
        IndexError: If `slice_index` is outside the volume.
    """
    n_slices = volume.data.shape[2]
    if not 0 <= slice_index < n_slices:
        raise IndexError(
            f"Slice {slice_index} does not exist. The volume has slices 0 to {n_slices - 1}."
        )
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 7))

    vmin, vmax = np.percentile(volume.data, DISPLAY_PERCENTILES)
    # The array is transposed for display only: imshow puts the first axis down
    # the screen, whereas x (array axis 0) must run across it.
    ax.imshow(
        volume.data[:, :, slice_index].T,
        cmap="gray",
        origin="upper",
        vmin=vmin,
        vmax=vmax,
        aspect=volume.voxel_size_mm[1] / volume.voxel_size_mm[0],
    )
    in_plane = (volume.voxel_size_mm[0], volume.voxel_size_mm[1])
    for contour in (reference.contours if reference else {}).values():
        curve = evaluate_curve(contour, in_plane)
        ax.plot(curve[:, 0], curve[:, 1], **REFERENCE_LINE)
    for (_side, boundary), contour in (record.contours if record else {}).items():
        color = BOUNDARY_COLORS[boundary]
        curve = evaluate_curve(contour, in_plane)
        ax.plot(curve[:, 0], curve[:, 1], color=color, **STATUS_LINES[record.status])
        ax.plot(contour.points[:, 0], contour.points[:, 1], "o", color=color, markersize=3)

    ax.set_title(f"Slice {slice_index}")
    ax.set_xlabel("x (array axis 0, voxels)")
    ax.set_ylabel("y (array axis 1, voxels)")
    return ax
