import sys
from pathlib import Path

import pytest

from cortexlocal_demo import __main__ as start


def test_the_start_command_makes_the_folders_and_serves_this_computer_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    served = {}
    monkeypatch.setattr(start.uvicorn, "run", lambda app, **options: served.update(options))
    scans, drawings = tmp_path / "scans", tmp_path / "drawings"
    arguments = ["page", "--scans", str(scans), "--drawings", str(drawings), "--no-browser"]
    monkeypatch.setattr(sys, "argv", arguments)

    start.main()

    assert scans.is_dir() and drawings.is_dir()
    assert served["host"] == "127.0.0.1"
    assert served["port"] == start.DEFAULT_PORT
    assert "No scans found" in capsys.readouterr().out
