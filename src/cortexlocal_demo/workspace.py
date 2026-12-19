"""The scans a person can open and the contours drawn on each of them."""

import hashlib
import json
import re
import tempfile
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from cortexlocal_demo.guidance import slice_problems
from cortexlocal_demo.lines import (
    GuideLines,
    LinePair,
    check_slice,
    checked_pair,
    default_lines,
    read_lines,
    write_lines,
)
from cortexlocal_tracking.contours import (
    BOUNDARIES,
    SIDES,
    VERIFIED,
    Contour,
    ContourSet,
    SliceRecord,
)
from cortexlocal_tracking.cortexlocal_project import (
    check_project,
    contour_set_from_project,
    new_project,
    with_contours,
)
from cortexlocal_tracking.io import Volume, load_volume, read_contour_set, write_contour_set
from cortexlocal_tracking.phantom import PhantomSpec, make_phantom
from cortexlocal_tracking.propagate import (
    CARRY,
    METHODS,
    Propagation,
    PropagationSettings,
    correct_slice,
    propagate,
)

NOT_A_SCAN = {".json", ".md", ".txt", ".tsv", ".csv", ".png", ".svg", ".npz", ".tmp"}
PHANTOM_THIN_SLICES = (14, 20)

# A person corrects a proposal by dragging its control points, so the page asks
# for few of them and accepts a looser fit than the module does by default.
PAGE_CONTROL_POINT_TOLERANCE_VOXELS = 1.0
PAGE_MAX_CONTROL_POINTS = 13

# The names of the four contours as the page shows them.
CONTOUR_LABELS = {
    ("image_left", "outer"): "Left, outer",
    ("image_left", "inner"): "Left, inner",
    ("image_right", "outer"): "Right, outer",
    ("image_right", "inner"): "Right, inner",
}


class UnknownScanError(KeyError):
    """Raised when a scan id does not name one of the scans on offer."""


@dataclass(frozen=True)
class ScanSource:
    """A scan on offer.

    Attributes:
        scan_id: Short name used in addresses and file names.
        name: Name shown to the person.
        load: Loads the volume. It is called once, on first use.
        path: The file of the scan, when it has one.
    """

    scan_id: str
    name: str
    load: Callable[[], Volume]
    path: Path | None = None


@dataclass
class ScanState:
    """What has been drawn and proposed on one scan.

    Attributes:
        contour_set: Drawn slices and, after a proposal, every other slice in the range.
        slice_range: First and last slice to fill, both included.
        method: The propagation method.
    """

    contour_set: ContourSet
    slice_range: tuple[int, int]
    method: str = CARRY

    @property
    def has_proposals(self) -> bool:
        """Whether any slice holds a proposal."""
        return any(r.status != "drawn" for r in self.contour_set.slices.values())


def scan_id_for(name: str) -> str:
    """Turn a file name into a short name that is safe in an address.

    Args:
        name: The file name.

    Returns:
        The name with every run of other characters replaced by a hyphen.
    """
    return re.sub(r"[^A-Za-z0-9_]+", "-", name).strip("-").lower()


def find_scan_sources(folders: list[Path]) -> list[ScanSource]:
    """List the scan files in some folders, once each.

    Args:
        folders: Folders to search, with their subfolders. Missing ones are skipped.

    Returns:
        One source for each candidate file, in the order found.
    """
    seen: set[tuple[str, int]] = set()
    sources: list[ScanSource] = []
    for folder in folders:
        for path in sorted(folder.rglob("*")) if folder.is_dir() else []:
            if not path.is_file() or path.name.startswith(".") or path.suffix in NOT_A_SCAN:
                continue
            key = (path.name, path.stat().st_size)
            if key in seen:
                continue
            seen.add(key)
            sources.append(ScanSource(scan_id_for(path.name), path.name, _loader(path), path))
    return sources


def phantom_source() -> ScanSource:
    """Offer the phantom as a scan to practise on.

    Returns:
        A source that builds the phantom with its thin spot.
    """
    spec = PhantomSpec(thin_slices=PHANTOM_THIN_SLICES)
    return ScanSource("phantom", "phantom (synthetic)", lambda: make_phantom(spec).volume)


def _project_name(file_name: str) -> str:
    """Name a new project after its scan file, without the NIfTI endings."""
    return re.sub(r"(\.nii)?(\.gz)?$", "", file_name) or file_name


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _loader(path: Path) -> Callable[[], Volume]:
    return lambda: load_volume(path)


@dataclass
class Workspace:
    """Every scan on offer, with the contours drawn on it.

    Attributes:
        sources: The scans on offer.
        drawings_folder: Where the contours of each scan are saved after every
            change. `None` keeps them in memory only.
        scan_folders: Folders that are searched again for new scan files each
            time the scans are listed, so that a file copied in while the page
            runs is offered without a restart.
    """

    sources: list[ScanSource]
    drawings_folder: Path | None = None
    scan_folders: list[Path] = field(default_factory=list)
    _volumes: dict[str, Volume] = field(default_factory=dict, repr=False)
    _states: dict[str, ScanState] = field(default_factory=dict, repr=False)
    _lines: dict[str, GuideLines] = field(default_factory=dict, repr=False)
    _projects: dict[str, dict] = field(default_factory=dict, repr=False)
    _lock: threading.RLock = field(default_factory=threading.RLock, repr=False)

    def rescan(self) -> None:
        """Offer the scan files that appeared in the scan folders since the last look.

        A scan that is already on offer stays as it is, also when its file is
        gone, because something may be drawn on it.
        """
        with self._lock:
            known = {source.scan_id for source in self.sources}
            new = [s for s in find_scan_sources(self.scan_folders) if s.scan_id not in known]
            files = [s for s in self.sources if s.path is not None]
            others = [s for s in self.sources if s.path is None]
            self.sources = [*files, *new, *others]

    def source(self, scan_id: str) -> ScanSource:
        """Find a scan on offer.

        Args:
            scan_id: The short name of the scan.

        Returns:
            The source.

        Raises:
            UnknownScanError: If no scan has that name.
        """
        for source in self.sources:
            if source.scan_id == scan_id:
                return source
        raise UnknownScanError(f'There is no scan called "{scan_id}". Pick one from the list.')

    def volume(self, scan_id: str) -> Volume:
        """Load a scan, once.

        Args:
            scan_id: The short name of the scan.

        Returns:
            The volume.
        """
        with self._lock:
            if scan_id not in self._volumes:
                self._volumes[scan_id] = self.source(scan_id).load()
            return self._volumes[scan_id]

    def state(self, scan_id: str) -> ScanState:
        """Give what has been drawn and proposed on a scan.

        Args:
            scan_id: The short name of the scan.

        Returns:
            The state, read from the drawings folder on first use if a file is there.
        """
        with self._lock:
            if scan_id not in self._states:
                self._states[scan_id] = self._read_or_start(scan_id)
            return self._states[scan_id]

    def save_slice(self, scan_id: str, slice_index: int, points: dict[str, list]) -> ScanState:
        """Take the contours a person drew or corrected on one slice.

        The slice becomes a drawn slice. If proposals exist, the proposals
        beside it are computed again.

        Args:
            scan_id: The short name of the scan.
            slice_index: The slice.
            points: Control points keyed by `"<side>/<boundary>"`.

        Returns:
            The new state.

        Raises:
            ValueError: If nothing was drawn, a name is unknown, a contour is
                malformed or is not an open line from the midline outwards, or
                the slice is outside the volume.
        """
        with self._lock:
            state = self.state(scan_id)
            contours = _contours_from(points)
            old = state.contour_set
            if not 0 <= slice_index < old.shape[2]:
                raise ValueError(
                    f"Slice {slice_index} does not exist. "
                    f"The scan has slices 0 to {old.shape[2] - 1}."
                )
            if state.has_proposals and slice_index in old.slices:
                result = correct_slice(
                    Propagation(old, {}),
                    slice_index,
                    contours,
                    self.volume(scan_id),
                    _page_settings(state.method),
                )
                state.contour_set = result.contour_set
            else:
                had_proposals = state.has_proposals
                drawn = _drawn_only(old) | {slice_index: SliceRecord(contours, "drawn")}
                state.contour_set = _with_slices(old, drawn)
                if had_proposals:
                    self._propose(scan_id, state)
            self._write(scan_id, state)
            return state

    def verify_slice(self, scan_id: str, slice_index: int) -> ScanState:
        """Record that a person looked at a proposal and accepted it as it is.

        A verified slice is still a proposal: it is proposed again, and loses
        the mark, when a slice beside it is corrected or the scan is proposed again.

        Args:
            scan_id: The short name of the scan.
            slice_index: The slice.

        Returns:
            The new state.

        Raises:
            ValueError: If the slice holds no proposal.
        """
        with self._lock:
            state = self.state(scan_id)
            record = state.contour_set.slices.get(slice_index)
            if record is None or record.status == "drawn":
                raise ValueError(
                    f"Slice {slice_index} holds no proposal to verify. "
                    "Only a proposed slice can be marked as looking right."
                )
            record.status = VERIFIED
            self._write(scan_id, state)
            return state

    def unverify_slice(self, scan_id: str, slice_index: int) -> ScanState:
        """Take back the verification of a slice.

        Args:
            scan_id: The short name of the scan.
            slice_index: The slice.

        Returns:
            The new state, in which the slice is a proposal again.

        Raises:
            ValueError: If the slice is not verified.
        """
        with self._lock:
            state = self.state(scan_id)
            record = state.contour_set.slices.get(slice_index)
            if record is None or record.status != VERIFIED:
                raise ValueError(f"Slice {slice_index} is not marked as verified.")
            record.status = "to_check" if record.check_reasons else "proposed"
            self._write(scan_id, state)
            return state

    def remove_slice(self, scan_id: str, slice_index: int) -> ScanState:
        """Forget what was drawn on one slice. Proposals are cleared, as they relied on it.

        Args:
            scan_id: The short name of the scan.
            slice_index: The slice.

        Returns:
            The new state.
        """
        with self._lock:
            state = self.state(scan_id)
            drawn = _drawn_only(state.contour_set)
            drawn.pop(slice_index, None)
            state.contour_set = _with_slices(state.contour_set, drawn)
            self._write(scan_id, state)
            return state

    def update_settings(
        self,
        scan_id: str,
        lesion_slices: list[int],
        slice_range: tuple[int, int],
        method: str,
    ) -> ScanState:
        """Change the lesion slices, the range to fill or the method. Proposals are cleared.

        Args:
            scan_id: The short name of the scan.
            lesion_slices: The slices marked as lesion.
            slice_range: First and last slice to fill, both included.
            method: The propagation method.

        Returns:
            The new state.

        Raises:
            ValueError: If the method is unknown or a slice is outside the volume.
        """
        with self._lock:
            state = self.state(scan_id)
            if method not in METHODS:
                raise ValueError(f'Unknown method "{method}". Use one of {METHODS}.')
            first, last = slice_range
            n_slices = state.contour_set.shape[2]
            if not 0 <= first <= last < n_slices:
                raise ValueError(
                    f"The range {first} to {last} does not fit the scan, "
                    f"which has slices 0 to {n_slices - 1}."
                )
            state.contour_set = _with_slices(
                state.contour_set, _drawn_only(state.contour_set), frozenset(lesion_slices)
            )
            state.slice_range = (first, last)
            state.method = method
            self._write(scan_id, state)
            return state

    def propose(self, scan_id: str) -> ScanState:
        """Propose the contours of every slice in the range that was not drawn.

        Args:
            scan_id: The short name of the scan.

        Returns:
            The new state.

        Raises:
            ValueError: If no slice is drawn.
        """
        with self._lock:
            state = self.state(scan_id)
            self._propose(scan_id, state)
            self._write(scan_id, state)
            return state

    def reset(self, scan_id: str) -> ScanState:
        """Forget everything drawn and proposed on a scan.

        Args:
            scan_id: The short name of the scan.

        Returns:
            The empty state.
        """
        with self._lock:
            state = self._start(scan_id)
            self._states[scan_id] = state
            self._write(scan_id, state)
            return state

    def contour_file_text(self, scan_id: str) -> str:
        """Give the contours of a scan as the text of a contour file.

        Args:
            scan_id: The short name of the scan.

        Returns:
            The text of the JSON contour file.
        """
        with self._lock, tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "contours.json"
            write_contour_set(self.state(scan_id).contour_set, path)
            return path.read_text(encoding="utf-8")

    def lines(self, scan_id: str) -> GuideLines:
        """Give the midline and the lower margin of a scan.

        Args:
            scan_id: The short name of the scan.

        Returns:
            The lines, read from the drawings folder on first use if a file is there.
        """
        with self._lock:
            if scan_id not in self._lines:
                path = self._side_file(scan_id, "lines")
                saved = path is not None and path.is_file()
                self._lines[scan_id] = (
                    read_lines(path) if saved else default_lines(self.volume(scan_id).data.shape)
                )
            return self._lines[scan_id]

    def move_lines(self, scan_id: str, pair: LinePair, slice_index: int | None) -> GuideLines:
        """Move the lines of a scan, or of one slice only.

        Args:
            scan_id: The short name of the scan.
            pair: The new lines.
            slice_index: The slice that gets lines of its own, or `None` to
                move the lines of the scan.

        Returns:
            The new lines.

        Raises:
            ValueError: If a line lies outside the picture or the slice does not exist.
        """
        with self._lock:
            lines = self.lines(scan_id)
            shape = self.volume(scan_id).data.shape
            checked_pair(pair, shape)
            if slice_index is None:
                lines.scan = pair
            else:
                check_slice(slice_index, shape)
                lines.slices[slice_index] = pair
            self._write_lines(scan_id, lines)
            return lines

    def follow_scan_lines(self, scan_id: str, slice_index: int) -> GuideLines:
        """Make a slice show the lines of the scan again.

        Args:
            scan_id: The short name of the scan.
            slice_index: The slice whose own lines are forgotten.

        Returns:
            The new lines.
        """
        with self._lock:
            lines = self.lines(scan_id)
            lines.slices.pop(slice_index, None)
            self._write_lines(scan_id, lines)
            return lines

    def import_cortexlocal(self, scan_id: str, project: dict) -> ScanState:
        """Replace what is on a scan with the contours of a CortexLocal project.

        The project is kept, so that the result can be put back into it.

        Args:
            scan_id: The short name of the scan.
            project: The content of the project file.

        Returns:
            The new state, with every slice of the project as a drawn slice.

        Raises:
            ValueError: If the project is not understood or does not fit the scan.
        """
        with self._lock:
            volume = self.volume(scan_id)
            contour_set = contour_set_from_project(
                project, volume.data.shape, volume.voxel_size_mm, self.source(scan_id).name
            )
            state = ScanState(contour_set, (0, volume.data.shape[2] - 1))
            self._states[scan_id] = state
            self._projects[scan_id] = project
            self._write(scan_id, state)
            path = self._side_file(scan_id, "cortexlocal")
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(project, indent=2) + "\n", encoding="utf-8")
            return state

    def project_file_notice(self, scan_id: str, project: dict) -> str | None:
        """Say so when a CortexLocal project was saved on another scan file.

        CortexLocal ties a project to the exact bytes of its scan file and
        refuses to open it on any other. The contours may still fit, for
        instance when the same image was compressed again, so this is a notice
        and not a refusal.

        Args:
            scan_id: The short name of the scan.
            project: The content of the project file.

        Returns:
            A sentence for the person, or `None` when the files match or cannot be compared.
        """
        path = self.source(scan_id).path
        expected = project.get("source_sha256")
        if path is None or not expected or _sha256(path) == expected:
            return None
        return (
            "Note: this scan file is not the exact file the project was saved on. Check that "
            "the contours sit on the cortex. CortexLocal will only open the result together "
            "with the original scan file."
        )

    def cortexlocal_project(self, scan_id: str) -> dict:
        """Give the CortexLocal project of a scan with the contours as they stand now.

        Args:
            scan_id: The short name of the scan.

        Returns:
            A project holding every drawn and proposed slice. It is the project
            that was opened on this scan, or a new one when the scan was drawn
            on the page only.

        Raises:
            ValueError: If nothing is drawn, or the scan has no file that
                CortexLocal could open.
        """
        with self._lock:
            state = self.state(scan_id)
            if not state.contour_set.slices:
                raise ValueError("Nothing is drawn on this scan yet. Draw a slice first.")
            return with_contours(self._project_of(scan_id), state.contour_set)

    def _project_of(self, scan_id: str) -> dict:
        """Give the project opened on a scan, or a new one for its scan file."""
        if scan_id in self._projects:
            return self._projects[scan_id]
        saved = self._side_file(scan_id, "cortexlocal")
        if saved is not None and saved.is_file():
            project = json.loads(saved.read_text(encoding="utf-8"))
            check_project(project)
            self._projects[scan_id] = project
            return project
        source = self.source(scan_id)
        if source.path is None:
            raise ValueError(
                f'"{source.name}" is not a scan file, so CortexLocal could not open it. '
                "A CortexLocal project can be made for scans from the scans folder only."
            )
        return new_project(_project_name(source.name), str(source.path), _sha256(source.path))

    def _propose(self, scan_id: str, state: ScanState) -> None:
        drawn = _drawn_only(state.contour_set)
        first = min([state.slice_range[0], *drawn])
        last = max([state.slice_range[1], *drawn])
        result = propagate(
            _with_slices(state.contour_set, drawn),
            self.volume(scan_id),
            _page_settings(state.method),
            slice_range=(first, last),
        )
        state.contour_set = result.contour_set

    def _start(self, scan_id: str) -> ScanState:
        volume = self.volume(scan_id)
        contour_set = ContourSet(
            shape=volume.data.shape,
            voxel_size_mm=volume.voxel_size_mm,
            volume_file=self.source(scan_id).name,
            note="Drawn on the trial page of the slice-tracking module.",
        )
        return ScanState(contour_set, (0, volume.data.shape[2] - 1))

    def _read_or_start(self, scan_id: str) -> ScanState:
        fresh = self._start(scan_id)
        path = self._file(scan_id)
        if path is None or not path.is_file():
            return fresh
        saved = read_contour_set(path)
        if saved.shape != fresh.contour_set.shape:
            raise ValueError(
                f"{path} was drawn on a scan of shape {saved.shape}, but this scan has shape "
                f"{fresh.contour_set.shape}. Move the file away to start again."
            )
        return ScanState(saved, fresh.slice_range)

    def _file(self, scan_id: str) -> Path | None:
        if self.drawings_folder is None:
            return None
        return self.drawings_folder / f"{scan_id}.json"

    def _side_file(self, scan_id: str, kind: str) -> Path | None:
        if self.drawings_folder is None:
            return None
        return self.drawings_folder / f"{scan_id}.{kind}.json"

    def _write_lines(self, scan_id: str, lines: GuideLines) -> None:
        path = self._side_file(scan_id, "lines")
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        write_lines(lines, path)

    def _write(self, scan_id: str, state: ScanState) -> None:
        path = self._file(scan_id)
        if path is None:
            return
        if not state.contour_set.slices and not state.contour_set.lesion_slices:
            path.unlink(missing_ok=True)
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        write_contour_set(state.contour_set, path)


def _page_settings(method: str) -> PropagationSettings:
    return PropagationSettings(
        method=method,
        control_point_tolerance_voxels=PAGE_CONTROL_POINT_TOLERANCE_VOXELS,
        max_control_points=PAGE_MAX_CONTROL_POINTS,
    )


def _contours_from(points: dict[str, list]) -> dict[tuple[str, str], Contour]:
    contours: dict[tuple[str, str], Contour] = {}
    for name, values in points.items():
        side, _, boundary = name.partition("/")
        if side not in SIDES or boundary not in BOUNDARIES:
            raise ValueError(
                f'Unknown contour "{name}". Use a side of {SIDES} and a boundary of '
                f'{BOUNDARIES}, such as "image_left/outer".'
            )
        contours[(side, boundary)] = Contour(np.asarray(values, dtype=float).reshape(-1, 2))
    if not contours:
        raise ValueError("Nothing was drawn on this slice. Draw at least one contour first.")
    problems = slice_problems({name: contour.points for name, contour in contours.items()})
    for (side, boundary), problem in problems.items():
        raise ValueError(f"{CONTOUR_LABELS[(side, boundary)]}: {problem}")
    return contours


def _drawn_only(contour_set: ContourSet) -> dict[int, SliceRecord]:
    return {k: r for k, r in contour_set.slices.items() if r.status == "drawn"}


def _with_slices(
    contour_set: ContourSet,
    slices: dict[int, SliceRecord],
    lesion_slices: frozenset[int] | None = None,
) -> ContourSet:
    return ContourSet(
        shape=contour_set.shape,
        voxel_size_mm=contour_set.voxel_size_mm,
        slices=dict(sorted(slices.items())),
        lesion_slices=contour_set.lesion_slices if lesion_slices is None else lesion_slices,
        volume_file=contour_set.volume_file,
        note=contour_set.note,
    )
