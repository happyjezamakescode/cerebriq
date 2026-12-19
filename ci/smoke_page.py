"""Check a freshly installed page from the outside, as a person's browser would use it.

Run `python ci/smoke_page.py make-scan <folder>` to write a practice scan, then
start the page on that folder and run `python ci/smoke_page.py check <address>`.
"""

import hashlib
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import nibabel as nib
import numpy as np

from cortexlocal_tracking.phantom import PhantomSpec, make_phantom

SCAN_NAME = "236_Day7.nii.gz"
SCAN_ID = "236_day7-nii-gz"
DRAWN_SLICE = 5
SPEC = PhantomSpec(shape=(120, 96, 12), voxel_size_mm=(0.2, 0.2, 0.6))
START_TIMEOUT_SECONDS = 90


def make_scan(folder: Path) -> Path:
    """Write the phantom as a NIfTI file named after an animal and a day.

    Args:
        folder: The scans folder of the page.

    Returns:
        The path of the scan file.
    """
    folder.mkdir(parents=True, exist_ok=True)
    volume = make_phantom(SPEC).volume
    image = nib.Nifti1Image(volume.data.astype(np.float32), np.diag([*volume.voxel_size_mm, 1.0]))
    image.header.set_xyzt_units("mm")
    path = folder / SCAN_NAME
    nib.save(image, path)
    return path


def check(address: str, scans_folder: Path) -> None:
    """Draw a slice, ask for proposals and download the CortexLocal project.

    Args:
        address: Where the page listens, such as `http://127.0.0.1:8010`.
        scans_folder: The scans folder the page was started on.

    Raises:
        AssertionError: If the page does not behave as the guide describes.
    """
    _wait_for(address)
    assert b"CortexLocal slice tracking" in _get(address + "/")
    assert b"shownNumber" in _get(address + "/static/app.js")

    scans = json.loads(_get(address + "/api/scans"))
    assert scans[0]["id"] == SCAN_ID, scans
    assert scans[0]["label"] == "Animal 236, day 7", scans

    picture = _get(f"{address}/api/scans/{SCAN_ID}/slices/{DRAWN_SLICE}.png")
    assert picture.startswith(b"\x89PNG")

    truth = make_phantom(SPEC).truth.slices[DRAWN_SLICE].contours
    contours = {f"{side}/{b}": c.points[::4].tolist() for (side, b), c in truth.items()}
    _send("PUT", f"{address}/api/scans/{SCAN_ID}/slices/{DRAWN_SLICE}", {"contours": contours})
    state = _send("POST", f"{address}/api/scans/{SCAN_ID}/propose", None)
    assert len(state["slices"]) == SPEC.shape[2], sorted(state["slices"])

    project = json.loads(_get(f"{address}/api/scans/{SCAN_ID}/cortexlocal"))
    scan = scans_folder / SCAN_NAME
    assert project["format"] == "CortexLocal-1"
    assert project["source_sha256"] == hashlib.sha256(scan.read_bytes()).hexdigest()
    assert Path(project["source_file"]).name == SCAN_NAME
    assert sorted(project["contours"], key=int) == [str(n) for n in range(1, SPEC.shape[2] + 1)]
    print(f"The page at {address} works: {len(project['contours'])} slices in the project.")


def _wait_for(address: str) -> None:
    deadline = time.monotonic() + START_TIMEOUT_SECONDS
    while True:
        try:
            _get(address + "/api/session")
            return
        except (urllib.error.URLError, ConnectionError):
            if time.monotonic() > deadline:
                raise
            time.sleep(1)


def _get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=120) as reply:
        return reply.read()


def _send(method: str, url: str, body: dict | None) -> dict:
    data = json.dumps(body).encode() if body is not None else None
    request = urllib.request.Request(url, data=data, method=method)
    request.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(request, timeout=300) as reply:
        return json.loads(reply.read())


if __name__ == "__main__":
    command, *arguments = sys.argv[1:]
    if command == "make-scan":
        print(make_scan(Path(arguments[0])))
    elif command == "check":
        check(arguments[0], Path(arguments[1]))
    else:
        sys.exit(f'Unknown command "{command}". Use "make-scan" or "check".')
