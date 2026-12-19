"""The web server of the trial page: a thin layer over the workspace."""

import io
import os
from collections.abc import Awaitable, Callable
from pathlib import Path

import matplotlib.image
import numpy as np
from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from cortexlocal_demo.auth import SESSION_COOKIE, LoginGuard, TooManyAttemptsError
from cortexlocal_demo.guidance import slice_problems
from cortexlocal_demo.lines import LinePair, lines_payload
from cortexlocal_demo.scan_names import scan_label, session_order
from cortexlocal_demo.workspace import (
    ScanState,
    UnknownScanError,
    Workspace,
    find_scan_sources,
    phantom_source,
)
from cortexlocal_tracking.contours import BOUNDARIES, SIDES, Contour, evaluate_curve
from cortexlocal_tracking.io import Volume
from cortexlocal_tracking.plotting import DISPLAY_PERCENTILES
from cortexlocal_tracking.propagate import METHODS

# Points of the curve sent to the page for each pair of control points. Enough
# for a smooth line on screen without a heavy reply.
CURVE_POINTS_PER_SEGMENT = 12

STATIC_FOLDER = Path(__file__).parent / "static"

# What a visitor may fetch before logging in: the login page and its styles.
OPEN_PATHS = {"/login", "/static/style.css"}
PAGE_PATHS = {"/", "/login"}

# A request that came through a tunnel or another proxy carries one of these.
PROXY_HEADERS = ("cf-connecting-ip", "x-forwarded-for")


class SliceBody(BaseModel):
    """The contours of one slice, as control points keyed by `"<side>/<boundary>"`."""

    contours: dict[str, list[tuple[float, float]]]


class SettingsBody(BaseModel):
    """The choices a person makes before asking for proposals."""

    lesion_slices: list[int]
    slice_range: tuple[int, int]
    method: str


class LoginBody(BaseModel):
    """The password typed on the login page."""

    password: str


class CurveBody(BaseModel):
    """Control points whose curve the page wants to show while a person draws."""

    points: list[tuple[float, float]]


class CheckBody(BaseModel):
    """The contours of one slice as they stand while a person draws."""

    contours: dict[str, list[tuple[float, float]]]


class LinesBody(BaseModel):
    """The midline and the lower margin, for the scan or for one slice only."""

    vertical_x: float
    horizontal_y: float
    angle_degrees: float = 0.0
    slice_index: int | None = None


def drawing_problems(contours: dict[str, list[tuple[float, float]]]) -> dict[str, str]:
    """Say which contours being drawn on a slice the module could not use.

    Args:
        contours: Control points keyed by `"<side>/<boundary>"`.

    Returns:
        One sentence for each contour that has a problem, keyed like the input.

    Raises:
        ValueError: If a name is not a side and a boundary.
    """
    keyed = {}
    for name, points in contours.items():
        side, _, boundary = name.partition("/")
        if side not in SIDES or boundary not in BOUNDARIES:
            raise ValueError(f'Unknown contour "{name}". Use a name such as "image_left/outer".')
        keyed[(side, boundary)] = np.asarray(points, dtype=float).reshape(-1, 2)
    return {f"{side}/{boundary}": text for (side, boundary), text in slice_problems(keyed).items()}


def scan_list(workspace: Workspace) -> list[dict]:
    """List the scans on offer, with the sessions of one animal together and in time.

    Args:
        workspace: The scans on offer.

    Returns:
        One entry for each scan with its id, file name, and the animal and
        session read from the name. Scans whose name tells neither come last.
    """
    labelled = [(scan_label(s.name), s) for s in workspace.sources]
    known = sorted(
        (pair for pair in labelled if pair[0]),
        key=lambda pair: (pair[0].animal, session_order(pair[0])),
    )
    unknown = [pair for pair in labelled if not pair[0]]
    return [
        {
            "id": source.scan_id,
            "name": source.name,
            "animal": label.animal if label else None,
            "session": f"{label.session_word} {label.session}" if label else None,
            "label": label.text if label else None,
            "is_file": source.path is not None,
        }
        for label, source in [*known, *unknown]
    ]


def slice_png(volume: Volume, slice_index: int) -> bytes:
    """Render one slice as a grey PNG with the dorsal side up.

    Pixel column `x` and row `y` of the picture are voxel `(x, y)` of the slice,
    so the page can use picture coordinates as contour coordinates.

    Args:
        volume: The scan.
        slice_index: The slice.

    Returns:
        The bytes of the PNG.

    Raises:
        IndexError: If the slice is outside the volume.
    """
    n_slices = volume.data.shape[2]
    if not 0 <= slice_index < n_slices:
        raise IndexError(
            f"Slice {slice_index} does not exist. The scan has slices 0 to {n_slices - 1}."
        )
    low, high = np.percentile(volume.data, DISPLAY_PERCENTILES)
    buffer = io.BytesIO()
    matplotlib.image.imsave(
        buffer, volume.data[:, :, slice_index].T, cmap="gray", vmin=low, vmax=high, format="png"
    )
    return buffer.getvalue()


def curve_points(points: np.ndarray, voxel_size_mm: tuple[float, float]) -> list[list[float]]:
    """Evaluate the curve through some control points for display.

    Args:
        points: Control points of shape `(n, 2)`.
        voxel_size_mm: Voxel size along `x` and `y`.

    Returns:
        The points of the curve, rounded to a hundredth of a voxel.
    """
    contour = Contour(points)
    n_points = CURVE_POINTS_PER_SEGMENT * (len(contour.points) - 1) + 1
    return np.round(evaluate_curve(contour, voxel_size_mm, n_points), 2).tolist()


def state_payload(state: ScanState) -> dict:
    """Turn the state of a scan into what the page needs to draw it.

    Args:
        state: What has been drawn and proposed.

    Returns:
        A plain dictionary, ready to be sent as JSON.
    """
    contour_set = state.contour_set
    voxel = contour_set.in_plane_voxel_size_mm
    slices = {}
    for k, record in contour_set.slices.items():
        problems = slice_problems({name: c.points for name, c in record.contours.items()})
        slices[str(k)] = {
            "status": record.status,
            "check_reasons": list(record.check_reasons),
            "problems": {f"{side}/{boundary}": text for (side, boundary), text in problems.items()},
            "contours": {
                f"{side}/{boundary}": {
                    "points": np.round(contour.points, 2).tolist(),
                    "curve": curve_points(contour.points, voxel),
                }
                for (side, boundary), contour in record.contours.items()
            },
        }
    return {
        "shape": list(contour_set.shape),
        "voxel_size_mm": list(contour_set.voxel_size_mm),
        "lesion_slices": sorted(contour_set.lesion_slices),
        "slice_range": list(state.slice_range),
        "method": state.method,
        "methods": list(METHODS),
        "has_proposals": state.has_proposals,
        "slices": slices,
    }


def create_app(workspace: Workspace, password: str | None = None) -> FastAPI:
    """Build the web server around a workspace.

    Args:
        workspace: The scans on offer and the contours drawn on them.
        password: The shared password of the page. Without one there is no
            login, and the page refuses every request that arrives through a
            tunnel or another proxy, so that it cannot be shared open by mistake.

    Returns:
        The application.
    """
    app = FastAPI(title="CortexLocal slice tracking, trial page", docs_url=None, redoc_url=None)
    guard = LoginGuard(password) if password else None

    @app.middleware("http")
    async def keep_the_page_fresh(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        reply = await call_next(request)
        if request.url.path in PAGE_PATHS or request.url.path.startswith("/static/"):
            # A browser must ask again each time, or it keeps showing an old
            # page after the server has been updated.
            reply.headers["Cache-Control"] = "no-cache"
        return reply

    @app.middleware("http")
    async def require_login(
        request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        if guard is None:
            if any(header in request.headers for header in PROXY_HEADERS):
                detail = "This page has no password, so it cannot be shared. Set one and restart."
                return JSONResponse({"detail": detail}, status_code=403)
            return await call_next(request)
        if request.url.path in OPEN_PATHS or guard.is_logged_in(
            request.cookies.get(SESSION_COOKIE)
        ):
            return await call_next(request)
        if request.url.path == "/":
            return RedirectResponse("/login", status_code=303)
        return JSONResponse({"detail": "Not authenticated"}, status_code=401)

    @app.get("/login")
    def login_page() -> Response:
        if guard is None:
            return RedirectResponse("/", status_code=303)
        return FileResponse(STATIC_FOLDER / "login.html")

    @app.post("/login")
    def log_in(body: LoginBody, request: Request) -> Response:
        if guard is None:
            return JSONResponse({"detail": "This page has no login."}, status_code=404)
        try:
            token = guard.log_in(body.password)
        except TooManyAttemptsError as error:
            return JSONResponse({"detail": str(error)}, status_code=429)
        except ValueError as error:
            return JSONResponse({"detail": str(error)}, status_code=401)
        reply = JSONResponse({"detail": "Logged in."})
        reply.set_cookie(
            SESSION_COOKIE,
            token,
            httponly=True,
            samesite="strict",
            secure=request.url.scheme == "https",
        )
        return reply

    @app.post("/logout")
    def log_out(request: Request) -> Response:
        if guard is not None:
            guard.log_out(request.cookies.get(SESSION_COOKIE))
        reply = JSONResponse({"detail": "Logged out."})
        reply.delete_cookie(SESSION_COOKIE)
        return reply

    @app.get("/api/session")
    def session() -> dict:
        # Where to put scan files is said only on a page that runs on the
        # person's own computer, which is the case when it has no password.
        local_folder = workspace.scan_folders[0].resolve() if workspace.scan_folders else None
        return {
            "login_required": guard is not None,
            "scans_folder": str(local_folder) if local_folder and guard is None else None,
        }

    @app.exception_handler(UnknownScanError)
    def unknown_scan(_request: Request, error: UnknownScanError) -> JSONResponse:
        return JSONResponse({"detail": error.args[0]}, status_code=404)

    @app.exception_handler(ValueError)
    def bad_request(_request: Request, error: ValueError) -> JSONResponse:
        return JSONResponse({"detail": str(error)}, status_code=400)

    @app.get("/api/scans")
    def list_scans() -> list[dict]:
        workspace.rescan()
        return scan_list(workspace)

    @app.get("/api/scans/{scan_id}")
    def read_state(scan_id: str) -> dict:
        return state_payload(workspace.state(scan_id))

    @app.get("/api/scans/{scan_id}/slices/{slice_index}.png")
    def read_slice_image(scan_id: str, slice_index: int) -> Response:
        try:
            png = slice_png(workspace.volume(scan_id), slice_index)
        except IndexError as error:
            raise HTTPException(status_code=404, detail=str(error)) from error
        return Response(png, media_type="image/png", headers={"Cache-Control": "private"})

    @app.put("/api/scans/{scan_id}/slices/{slice_index}")
    def save_slice(scan_id: str, slice_index: int, body: SliceBody) -> dict:
        return state_payload(workspace.save_slice(scan_id, slice_index, body.contours))

    @app.delete("/api/scans/{scan_id}/slices/{slice_index}")
    def remove_slice(scan_id: str, slice_index: int) -> dict:
        return state_payload(workspace.remove_slice(scan_id, slice_index))

    @app.post("/api/scans/{scan_id}/slices/{slice_index}/verified")
    def verify_slice(scan_id: str, slice_index: int) -> dict:
        return state_payload(workspace.verify_slice(scan_id, slice_index))

    @app.delete("/api/scans/{scan_id}/slices/{slice_index}/verified")
    def unverify_slice(scan_id: str, slice_index: int) -> dict:
        return state_payload(workspace.unverify_slice(scan_id, slice_index))

    @app.put("/api/scans/{scan_id}/settings")
    def update_settings(scan_id: str, body: SettingsBody) -> dict:
        state = workspace.update_settings(
            scan_id, body.lesion_slices, body.slice_range, body.method
        )
        return state_payload(state)

    @app.post("/api/scans/{scan_id}/propose")
    def propose(scan_id: str) -> dict:
        return state_payload(workspace.propose(scan_id))

    @app.post("/api/scans/{scan_id}/reset")
    def reset(scan_id: str) -> dict:
        return state_payload(workspace.reset(scan_id))

    @app.post("/api/scans/{scan_id}/curve")
    def curve(scan_id: str, body: CurveBody) -> dict:
        voxel = workspace.state(scan_id).contour_set.in_plane_voxel_size_mm
        return {"curve": curve_points(np.asarray(body.points, dtype=float), voxel)}

    @app.post("/api/scans/{scan_id}/check")
    def check(scan_id: str, body: CheckBody) -> dict:
        workspace.source(scan_id)
        return {"problems": drawing_problems(body.contours)}

    @app.get("/api/scans/{scan_id}/lines")
    def read_lines(scan_id: str) -> dict:
        return lines_payload(workspace.lines(scan_id))

    @app.put("/api/scans/{scan_id}/lines")
    def move_lines(scan_id: str, body: LinesBody) -> dict:
        pair = LinePair(body.vertical_x, body.horizontal_y, body.angle_degrees)
        return lines_payload(workspace.move_lines(scan_id, pair, body.slice_index))

    @app.delete("/api/scans/{scan_id}/lines/{slice_index}")
    def follow_scan_lines(scan_id: str, slice_index: int) -> dict:
        return lines_payload(workspace.follow_scan_lines(scan_id, slice_index))

    @app.post("/api/scans/{scan_id}/cortexlocal")
    def import_cortexlocal(scan_id: str, project: dict = Body(...)) -> dict:  # noqa: B008
        payload = state_payload(workspace.import_cortexlocal(scan_id, project))
        return {**payload, "notice": workspace.project_file_notice(scan_id, project)}

    @app.get("/api/scans/{scan_id}/cortexlocal")
    def cortexlocal_project(scan_id: str) -> dict:
        return workspace.cortexlocal_project(scan_id)

    @app.get("/api/scans/{scan_id}/download")
    def download(scan_id: str) -> Response:
        return Response(
            workspace.contour_file_text(scan_id),
            media_type="application/json",
            headers={"Content-Disposition": f'attachment; filename="{scan_id}_contours.json"'},
        )

    @app.get("/")
    def page() -> FileResponse:
        return FileResponse(STATIC_FOLDER / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC_FOLDER), name="static")
    return app


def create_app_from_environment() -> FastAPI:
    """Build the web server from the folders named in the environment.

    `CORTEXLOCAL_SCANS` names the folder of scans, `CORTEXLOCAL_DRAWINGS` the
    folder where drawings are saved and `CORTEXLOCAL_PAGE_PASSWORD` the shared
    password. The toy scan in `data/` and the phantom are always on offer.

    Returns:
        The application.
    """
    folders = [Path("data")]
    if "CORTEXLOCAL_SCANS" in os.environ:
        folders.append(Path(os.environ["CORTEXLOCAL_SCANS"]))
    drawings = os.environ.get("CORTEXLOCAL_DRAWINGS")
    workspace = Workspace(
        sources=[*find_scan_sources(folders), phantom_source()],
        drawings_folder=Path(drawings) if drawings else None,
        scan_folders=folders,
    )
    return create_app(workspace, os.environ.get("CORTEXLOCAL_PAGE_PASSWORD") or None)
