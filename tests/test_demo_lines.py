from pathlib import Path

import pytest

from cortexlocal_demo.lines import (
    GuideLines,
    LinePair,
    check_slice,
    checked_pair,
    default_lines,
    lines_payload,
    read_lines,
    write_lines,
)

SHAPE = (120, 96, 12)


def test_the_default_lines_cross_inside_the_picture() -> None:
    lines = default_lines(SHAPE)

    assert lines.scan.vertical_x == 59.5
    assert 0 < lines.scan.horizontal_y < SHAPE[1] - 1
    assert lines.slices == {}


def test_a_slice_shows_its_own_lines_or_those_of_the_scan() -> None:
    lines = GuideLines(LinePair(60.0, 70.0), {4: LinePair(63.0, 70.0)})

    assert lines.on_slice(4) == LinePair(63.0, 70.0)
    assert lines.on_slice(5) == LinePair(60.0, 70.0)


def test_lines_outside_the_picture_are_refused() -> None:
    assert checked_pair(LinePair(0.0, 95.0), SHAPE) == LinePair(0.0, 95.0)
    with pytest.raises(ValueError, match="inside the picture"):
        checked_pair(LinePair(120.0, 50.0), SHAPE)
    with pytest.raises(ValueError, match="inside the picture"):
        checked_pair(LinePair(60.0, -1.0), SHAPE)


def test_a_slice_outside_the_scan_is_refused() -> None:
    check_slice(11, SHAPE)
    with pytest.raises(ValueError, match="slices 0 to 11"):
        check_slice(12, SHAPE)


def test_lines_are_read_back_as_written(tmp_path: Path) -> None:
    lines = GuideLines(LinePair(60.0, 70.0), {4: LinePair(63.5, 71.0)})
    path = tmp_path / "lines.json"

    write_lines(lines, path)

    assert read_lines(path) == lines
    assert lines_payload(lines)["slices"] == {
        "4": {"vertical_x": 63.5, "horizontal_y": 71.0, "angle_degrees": 0.0}
    }


def test_turned_lines_are_kept_and_a_turn_too_far_is_refused(tmp_path: Path) -> None:
    lines = GuideLines(LinePair(60.0, 70.0, 12.5))
    path = tmp_path / "lines.json"

    write_lines(lines, path)

    assert read_lines(path).scan.angle_degrees == 12.5
    assert checked_pair(LinePair(60.0, 70.0, -45.0), SHAPE).angle_degrees == -45.0
    with pytest.raises(ValueError, match="at most 45 degrees"):
        checked_pair(LinePair(60.0, 70.0, 50.0), SHAPE)


def test_lines_saved_before_they_could_turn_are_still_read(tmp_path: Path) -> None:
    path = tmp_path / "lines.json"
    path.write_text('{"scan": {"vertical_x": 60.0, "horizontal_y": 70.0}, "slices": {}}')

    assert read_lines(path).scan == LinePair(60.0, 70.0, 0.0)
