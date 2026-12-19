"""Start the page on this computer: `python -m cortexlocal_demo`.

The page is reachable from this computer only and has no password. Scans are
read from one folder and everything drawn is saved to another.
"""

import argparse
import threading
import webbrowser
from pathlib import Path

import uvicorn

from cortexlocal_demo.app import create_app
from cortexlocal_demo.workspace import Workspace, find_scan_sources, phantom_source

DEFAULT_PORT = 8010

# Long enough for the server to be listening before the browser asks for the page.
BROWSER_DELAY_SECONDS = 1.5


def main() -> None:
    """Read the folders from the command line, start the server and open the page."""
    parser = argparse.ArgumentParser(description="Start the CortexLocal slice-tracking page.")
    parser.add_argument("--scans", type=Path, default=Path("scans"), help="folder of NIfTI scans")
    parser.add_argument(
        "--drawings", type=Path, default=Path("drawings"), help="folder where drawings are saved"
    )
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="port of the page")
    parser.add_argument("--no-browser", action="store_true", help="do not open the browser")
    arguments = parser.parse_args()

    arguments.scans.mkdir(parents=True, exist_ok=True)
    arguments.drawings.mkdir(parents=True, exist_ok=True)
    scans = find_scan_sources([arguments.scans])
    address = f"http://127.0.0.1:{arguments.port}"
    print(f"Scans folder:    {arguments.scans.resolve()} ({len(scans)} found)")
    print(f"Drawings folder: {arguments.drawings.resolve()}")
    if not scans:
        print("No scans found. Copy NIfTI files into the scans folder and reload the page.")
        print("Until then the page offers a synthetic phantom to practise on.")
    print(f"The page is at {address}. Keep this window open. Press Ctrl+C to stop.")

    if not arguments.no_browser:
        threading.Timer(BROWSER_DELAY_SECONDS, webbrowser.open, [address]).start()
    workspace = Workspace(
        [*scans, phantom_source()],
        drawings_folder=arguments.drawings,
        scan_folders=[arguments.scans],
    )
    uvicorn.run(create_app(workspace), host="127.0.0.1", port=arguments.port, log_level="warning")


if __name__ == "__main__":
    main()
