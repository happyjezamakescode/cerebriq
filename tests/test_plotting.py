import matplotlib.pyplot as plt
import numpy as np
import pytest

from cortexlocal_tracking.contours import Contour, SliceRecord
from cortexlocal_tracking.io import Volume
from cortexlocal_tracking.plotting import BOUNDARY_COLORS, REFERENCE_LINE, plot_slice

BRIGHT_X, BRIGHT_Y, BRIGHT_K = 5, 2, 1


@pytest.fixture
def volume() -> Volume:
    data = np.zeros((8, 6, 3))
    data[BRIGHT_X, BRIGHT_Y, BRIGHT_K] = 100.0
    return Volume(data=data, voxel_size_mm=(0.1, 0.1, 0.5))


def test_plot_slice_puts_x_across_and_y_down(volume: Volume) -> None:
    ax = plot_slice(volume, BRIGHT_K)

    shown = ax.images[0].get_array()
    assert shown.shape == (6, 8)
    assert shown[BRIGHT_Y, BRIGHT_X] == 100.0
    y_bottom, y_top = ax.get_ylim()
    assert y_top < y_bottom
    plt.close(ax.figure)


def test_plot_slice_draws_each_curve_through_its_control_points(volume: Volume) -> None:
    outer = np.array([[1.0, 1.0], [3.0, 2.0], [6.0, 4.0]])
    inner = np.array([[1.0, 2.0], [3.0, 3.0]])
    record = SliceRecord(
        {("image_left", "outer"): Contour(outer), ("image_left", "inner"): Contour(inner)},
        "drawn",
    )

    ax = plot_slice(volume, 0, record)

    curves = {
        line.get_color(): line.get_xydata() for line in ax.lines if line.get_marker() == "None"
    }
    dots = {line.get_color(): line.get_xydata() for line in ax.lines if line.get_marker() == "o"}
    for boundary, points in (("outer", outer), ("inner", inner)):
        color = BOUNDARY_COLORS[boundary]
        np.testing.assert_array_equal(dots[color], points)
        np.testing.assert_allclose(curves[color][[0, -1]], points[[0, -1]])
        assert len(curves[color]) > len(points)
    plt.close(ax.figure)


@pytest.mark.parametrize(
    ("status", "linestyle"), [("drawn", "-"), ("proposed", "-"), ("to_check", "--")]
)
def test_plot_slice_shows_the_status_in_the_line(
    volume: Volume, status: str, linestyle: str
) -> None:
    contour = Contour(np.array([[1.0, 1.0], [3.0, 2.0], [6.0, 4.0]]))

    ax = plot_slice(volume, 0, SliceRecord({("image_left", "outer"): contour}, status))

    curve = next(line for line in ax.lines if line.get_marker() == "None")
    assert curve.get_linestyle() == linestyle
    plt.close(ax.figure)


def test_plot_slice_draws_drawn_contours_thicker_than_proposed_ones(volume: Volume) -> None:
    contour = Contour(np.array([[1.0, 1.0], [3.0, 2.0], [6.0, 4.0]]))
    widths = {}
    for status in ("drawn", "proposed"):
        ax = plot_slice(volume, 0, SliceRecord({("image_left", "outer"): contour}, status))
        curve = next(line for line in ax.lines if line.get_marker() == "None")
        widths[status] = curve.get_linewidth()
        plt.close(ax.figure)

    assert widths["drawn"] > widths["proposed"]


def test_plot_slice_draws_the_reference_as_a_dotted_white_line(volume: Volume) -> None:
    contour = Contour(np.array([[1.0, 1.0], [3.0, 2.0], [6.0, 4.0]]))
    reference = SliceRecord({("image_left", "outer"): contour}, "drawn")

    ax = plot_slice(volume, 0, reference=reference)

    assert len(ax.lines) == 1
    assert ax.lines[0].get_linestyle() == REFERENCE_LINE["linestyle"]
    assert ax.lines[0].get_color() == REFERENCE_LINE["color"]
    plt.close(ax.figure)


def test_plot_slice_keeps_physical_proportions() -> None:
    volume = Volume(data=np.zeros((4, 4, 2)), voxel_size_mm=(0.1, 0.3, 0.5))

    ax = plot_slice(volume, 0)

    assert ax.get_aspect() == pytest.approx(3.0)
    plt.close(ax.figure)


def test_plot_slice_rejects_slice_outside_volume(volume: Volume) -> None:
    with pytest.raises(IndexError, match="slices 0 to 2"):
        plot_slice(volume, 3)
