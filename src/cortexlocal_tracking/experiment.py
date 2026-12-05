"""The leave-out experiment: how good are the proposals, and how many corrections do they need.

A stack in which every slice is drawn serves as the truth. A few of its slices
are kept as drawn, the others are proposed, and the proposals are compared with
what was left out. Run it on the phantom with `python -m cortexlocal_tracking.experiment`.
"""

from dataclasses import dataclass

import numpy as np

from cortexlocal_tracking.contours import BOUNDARIES, ContourSet, resample_by_arc_length
from cortexlocal_tracking.io import Volume
from cortexlocal_tracking.metrics import symmetric_mean_distance_mm
from cortexlocal_tracking.phantom import PhantomSpec, make_phantom
from cortexlocal_tracking.propagate import (
    METHODS,
    Propagation,
    PropagationSettings,
    correct_slice,
    propagate,
)

# A proposal counts as good enough below this mean distance. A placeholder
# until the distance between two raters is known.
DEFAULT_TOLERANCE_MM = 0.1
DRAWN_COUNTS = (1, 2, 3)
PHANTOM_THIN_SLICES = (14, 20)


@dataclass(frozen=True)
class SliceError:
    """The error of the proposal for one boundary on one slice.

    Attributes:
        slice_index: The slice.
        boundary: `outer` or `inner`.
        slices_to_nearest_drawn: Distance to the nearest drawn slice, in slices.
        is_lesion: The slice is marked as lesion.
        mean_distance_mm: Symmetric mean distance to the truth, averaged over the sides.
    """

    slice_index: int
    boundary: str
    slices_to_nearest_drawn: int
    is_lesion: bool
    mean_distance_mm: float


@dataclass(frozen=True)
class CorrectionRun:
    """The outcome of a simulated correction loop.

    Attributes:
        corrected_slices: The slices that were corrected, in the order of correction.
        worst_error_mm: The largest slice error once the loop stopped.
        reached_tolerance: Every slice ended within the tolerance.
    """

    corrected_slices: tuple[int, ...]
    worst_error_mm: float
    reached_tolerance: bool


def evenly_spread_slices(first: int, last: int, count: int) -> tuple[int, ...]:
    """Choose which slices to draw so that no slice is far from a drawn one.

    Args:
        first: First slice of the range.
        last: Last slice of the range, included.
        count: Number of slices to draw.

    Returns:
        The slice at the middle of each of `count` equal parts of the range.

    Raises:
        ValueError: If `count` is below 1 or exceeds the number of slices.
    """
    n_slices = last - first + 1
    if not 1 <= count <= n_slices:
        raise ValueError(f"Cannot draw {count} slices out of {n_slices}. Use 1 to {n_slices}.")
    return tuple(first + int((i + 0.5) * n_slices / count) for i in range(count))


def keep_drawn(truth: ContourSet, drawn: tuple[int, ...]) -> ContourSet:
    """Reduce a fully drawn stack to the few slices a person would draw.

    Args:
        truth: A contour set with every slice drawn.
        drawn: The slices to keep.

    Returns:
        A contour set with the kept slices only, and the same lesion slices.
    """
    return ContourSet(
        shape=truth.shape,
        voxel_size_mm=truth.voxel_size_mm,
        slices={k: truth.slices[k] for k in drawn},
        lesion_slices=truth.lesion_slices,
        volume_file=truth.volume_file,
    )


def slice_errors(truth: ContourSet, result: Propagation) -> list[SliceError]:
    """Compare every proposal with the truth that was left out.

    Args:
        truth: A contour set with every slice drawn.
        result: A propagation started from some of those slices.

    Returns:
        One entry for each boundary of each slice that was not drawn.
    """
    voxel = truth.in_plane_voxel_size_mm
    drawn = [k for k, r in result.contour_set.slices.items() if r.status == "drawn"]
    errors: list[SliceError] = []
    for k, record in result.contour_set.slices.items():
        if record.status == "drawn":
            continue
        for boundary in BOUNDARIES:
            distances = [
                symmetric_mean_distance_mm(
                    points, resample_by_arc_length(truth.slices[k].contours[key], voxel), voxel
                )
                for key, points in result.samples[k].items()
                if key[1] == boundary
            ]
            errors.append(
                SliceError(
                    slice_index=k,
                    boundary=boundary,
                    slices_to_nearest_drawn=min(abs(k - d) for d in drawn),
                    is_lesion=k in truth.lesion_slices,
                    mean_distance_mm=float(np.mean(distances)),
                )
            )
    return errors


def simulate_corrections(
    truth: ContourSet,
    volume: Volume | None,
    drawn: tuple[int, ...],
    settings: PropagationSettings,
    tolerance_mm: float = DEFAULT_TOLERANCE_MM,
    max_corrections: int | None = None,
) -> CorrectionRun:
    """Count the corrections a person would make to bring every slice within a tolerance.

    The slice with the largest error is replaced by its true contours, its
    neighbours are proposed again, and this repeats. The slice is chosen with
    the truth, which a person does not have, so the count is a lower bound.

    Args:
        truth: A contour set with every slice drawn.
        volume: The scan. Needed by the `carry` method only.
        drawn: The slices drawn at the start.
        settings: Working defaults of the propagation.
        tolerance_mm: Largest acceptable error of a slice.
        max_corrections: Stop after this many corrections. The default is no limit.

    Returns:
        The slices corrected and the error that remained.
    """
    result = propagate(keep_drawn(truth, drawn), volume, settings)
    corrected: list[int] = []
    while True:
        worst_slice, worst_error = _worst_slice(slice_errors(truth, result))
        within = worst_error <= tolerance_mm
        out_of_turns = max_corrections is not None and len(corrected) >= max_corrections
        if within or out_of_turns:
            return CorrectionRun(tuple(corrected), worst_error, within)
        result = correct_slice(
            result, worst_slice, truth.slices[worst_slice].contours, volume, settings
        )
        corrected.append(worst_slice)


def _worst_slice(errors: list[SliceError]) -> tuple[int, float]:
    if not errors:
        return -1, 0.0
    worst = max(errors, key=lambda error: error.mean_distance_mm)
    return worst.slice_index, worst.mean_distance_mm


def _distance_bins(errors: list[SliceError]) -> dict[str, list[SliceError]]:
    bins = {"1": (1, 1), "2": (2, 2), "3 to 4": (3, 4), "5 to 8": (5, 8), "9 or more": (9, 10**6)}
    return {
        label: [e for e in errors if low <= e.slices_to_nearest_drawn <= high]
        for label, (low, high) in bins.items()
    }


def _mean_mm(errors: list[SliceError], boundary: str) -> str:
    values = [e.mean_distance_mm for e in errors if e.boundary == boundary]
    return f"{np.mean(values):.3f}" if values else "none"


def _report(name: str, spec: PhantomSpec, tolerance_mm: float) -> None:
    phantom = make_phantom(spec)
    last = spec.shape[2] - 1
    print(f"\n## {name}\n")
    for count in DRAWN_COUNTS:
        drawn = evenly_spread_slices(0, last, count)
        print(f"\n### {count} drawn: slices {', '.join(str(k) for k in drawn)}\n")
        print("| Method | Slices | Slices from nearest drawn | Outer, mm | Inner, mm |")
        print("| --- | --- | --- | --- | --- |")
        runs = {}
        for method in METHODS:
            settings = PropagationSettings(method=method)
            result = propagate(keep_drawn(phantom.truth, drawn), phantom.volume, settings)
            errors = slice_errors(phantom.truth, result)
            for kind, is_lesion in (("without lesion", False), ("lesion", True)):
                chosen = [e for e in errors if e.is_lesion == is_lesion]
                for label, binned in _distance_bins(chosen).items():
                    if binned:
                        outer, inner = _mean_mm(binned, "outer"), _mean_mm(binned, "inner")
                        print(f"| {method} | {kind} | {label} | {outer} | {inner} |")
            runs[method] = simulate_corrections(
                phantom.truth, phantom.volume, drawn, settings, tolerance_mm
            )
        print()
        for method, run in runs.items():
            slices = ", ".join(str(k) for k in run.corrected_slices) or "none"
            print(
                f"- {method}: {len(run.corrected_slices)} corrections to bring every slice "
                f"within {tolerance_mm} mm (slices: {slices}). "
                f"Worst slice afterwards: {run.worst_error_mm:.3f} mm."
            )


def main() -> None:
    """Run the experiment on the phantom, with and without the thin spot, and print the tables."""
    print("# Leave-out experiment on the phantom")
    print(
        "\nErrors are symmetric mean distances to the truth. The correction count is a "
        "lower bound, because the slice to correct is chosen with the truth."
    )
    _report("Phantom", PhantomSpec(), DEFAULT_TOLERANCE_MM)
    _report(
        "Phantom with a thin spot marked as lesion",
        PhantomSpec(thin_slices=PHANTOM_THIN_SLICES),
        DEFAULT_TOLERANCE_MM,
    )


if __name__ == "__main__":
    main()
