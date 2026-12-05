"""Proposing the contours of every slice from the few slices that were drawn."""

from dataclasses import dataclass, field

import numpy as np

from cortexlocal_tracking.carry import CarrySettings, SliceFlow, box_around, carry_points
from cortexlocal_tracking.checks import CheckSettings, SliceFacts, check_reasons
from cortexlocal_tracking.contours import (
    DEFAULT_SAMPLE_COUNT,
    SIDES,
    Contour,
    ContourKey,
    ContourSet,
    SliceRecord,
    evaluate_curve,
    resample_by_arc_length,
    resample_polyline,
)
from cortexlocal_tracking.io import Volume
from cortexlocal_tracking.metrics import nearest_distances_mm, symmetric_mean_distance_mm

INTERPOLATE = "interpolate"
CARRY = "carry"
METHODS = (INTERPOLATE, CARRY)

# How the error measured when a drawn slice is predicted from its two drawn
# neighbours scales down to the proposals beside it, which lie half as far from
# a drawn slice. Interpolation error grows with the square of the spacing and
# carried drift roughly in proportion to it. Design proposals, not measurements.
LOCAL_FIT_SCALING = {INTERPOLATE: 0.25, CARRY: 0.5}

_VOXEL_UNITS = (1.0, 1.0)

Samples = dict[int, np.ndarray]


@dataclass(frozen=True)
class PropagationSettings:
    """Working defaults of the propagation.

    Attributes:
        method: `carry` follows the image from slice to slice. `interpolate`
            is the baseline that uses the drawn shapes only.
        n_samples: Number of points each contour is resampled to.
        control_point_tolerance_voxels: Largest distance allowed between the
            proposed points and the curve through the returned control points.
        max_control_points: Cap on the number of control points of a proposal.
        carry: Working defaults of the carry step.
        checks: Working defaults of the rules that ask for a check.
    """

    method: str = CARRY
    n_samples: int = DEFAULT_SAMPLE_COUNT
    control_point_tolerance_voxels: float = 0.5
    max_control_points: int = 41
    carry: CarrySettings = field(default_factory=CarrySettings)
    checks: CheckSettings = field(default_factory=CheckSettings)

    def __post_init__(self) -> None:
        """Validate the method name."""
        if self.method not in METHODS:
            raise ValueError(f'Unknown method "{self.method}". Use one of {METHODS}.')


@dataclass(frozen=True)
class Propagation:
    """The outcome of a propagation.

    Attributes:
        contour_set: Drawn slices as they were, and a record with control
            points, a status and the reasons for a check on every other slice.
        samples: The resampled points behind every contour, by slice and
            contour key. Accuracy is measured on these.
    """

    contour_set: ContourSet
    samples: dict[int, dict[ContourKey, np.ndarray]]


@dataclass(frozen=True)
class _ContourProposal:
    """The proposals for one of the four contours, and the facts the rules need."""

    samples: Samples
    key_slices: tuple[int, ...]
    key_control_points: int
    disagreement_mm: dict[int, float]
    local_fit_mm: dict[int, float]


def interpolate_samples(first: np.ndarray, second: np.ndarray, fraction: float) -> np.ndarray:
    """Interpolate between the matching points of two contours.

    Args:
        first: Resampled points at fraction 0.
        second: Resampled points at fraction 1, with the same count.
        fraction: Position between the two, from 0 to 1.

    Returns:
        The weighted mean of each pair of points.
    """
    return (1.0 - fraction) * first + fraction * second


def fit_control_points(
    samples: np.ndarray,
    n_start: int,
    tolerance_voxels: float,
    max_control_points: int,
) -> Contour:
    """Turn the points of a proposal into a few control points that a person can edit.

    Control points are placed at equal fractions of the length. Two are added
    at a time until the curve through them stays within the tolerance of the
    proposal, or the cap is reached.

    Args:
        samples: The proposed points, shape `(n, 2)`.
        n_start: Number of control points to try first.
        tolerance_voxels: Largest distance allowed between the proposed points
            and the curve, in voxels.
        max_control_points: Largest number of control points to return.

    Returns:
        The contour with the fewest control points tried that meets the
        tolerance, or the one at the cap.
    """
    count = max(2, min(n_start, max_control_points))
    while True:
        contour = Contour(resample_polyline(samples, _VOXEL_UNITS, count))
        curve = evaluate_curve(contour, _VOXEL_UNITS)
        furthest = nearest_distances_mm(samples, curve, _VOXEL_UNITS)[: len(samples)].max()
        if furthest <= tolerance_voxels or count + 2 > max_control_points:
            return contour
        count += 2


def propagate(
    contour_set: ContourSet,
    volume: Volume | None = None,
    settings: PropagationSettings | None = None,
    slice_range: tuple[int, int] | None = None,
) -> Propagation:
    """Propose the contours of every slice that was not drawn.

    Drawn slices are returned unchanged. Earlier proposals in `contour_set` are
    discarded and computed again. A slice marked as lesion receives the
    interpolated shape only, and the image of a lesion slice is never used.

    Args:
        contour_set: The contours, of which at least one slice has status `drawn`.
        volume: The scan. Needed by the `carry` method only.
        settings: Working defaults of the propagation.
        slice_range: First and last slice to fill, both included. The default
            is the whole volume.

    Returns:
        The completed contour set and the resampled points behind it.

    Raises:
        ValueError: If no slice is drawn, the range lies outside the volume, or
            the method needs a volume and none, or one of another shape, is given.
    """
    settings = settings or PropagationSettings()
    first, last = slice_range or (0, contour_set.shape[2] - 1)
    if not 0 <= first <= last < contour_set.shape[2]:
        raise ValueError(
            f"The range {first} to {last} does not fit the volume, "
            f"which has slices 0 to {contour_set.shape[2] - 1}."
        )
    drawn = {k: r for k, r in contour_set.slices.items() if r.status == "drawn"}
    if not drawn:
        raise ValueError("No slice is drawn. Draw the contours of at least one slice first.")

    voxel = contour_set.in_plane_voxel_size_mm
    drawn_samples = _resample_drawn(drawn, voxel, settings.n_samples)
    flow = _prepare_flow(contour_set, volume, drawn_samples, settings)
    targets = [k for k in range(first, last + 1) if k not in drawn]

    proposals = {
        key: _propose_contour(
            {k: samples[key] for k, samples in drawn_samples.items() if key in samples},
            max(len(r.contours[key].points) for r in drawn.values() if key in r.contours),
            targets,
            contour_set.lesion_slices,
            flow,
            voxel,
            settings,
        )
        for key in sorted({key for samples in drawn_samples.values() for key in samples})
    }

    records = dict(drawn)
    samples_by_slice = {k: dict(samples) for k, samples in drawn_samples.items()}
    for k in targets:
        slice_samples = {key: p.samples[k] for key, p in proposals.items()}
        reasons = check_reasons(
            _slice_facts(k, slice_samples, proposals, contour_set.lesion_slices), settings.checks
        )
        contours = {
            key: fit_control_points(
                points,
                proposals[key].key_control_points,
                settings.control_point_tolerance_voxels,
                settings.max_control_points,
            )
            for key, points in slice_samples.items()
        }
        records[k] = SliceRecord(contours, "to_check" if reasons else "proposed", reasons)
        samples_by_slice[k] = slice_samples

    completed = ContourSet(
        shape=contour_set.shape,
        voxel_size_mm=contour_set.voxel_size_mm,
        slices=dict(sorted(records.items())),
        lesion_slices=contour_set.lesion_slices,
        volume_file=contour_set.volume_file,
        note=contour_set.note,
    )
    return Propagation(contour_set=completed, samples=samples_by_slice)


def correct_slice(
    previous: Propagation,
    slice_index: int,
    corrected: dict[ContourKey, Contour],
    volume: Volume | None = None,
    settings: PropagationSettings | None = None,
) -> Propagation:
    """Take a person's correction of one slice and propose its neighbours again.

    The corrected slice becomes a drawn slice. Proposals are computed again
    between it and the nearest drawn slice on either side, and nowhere else:
    every other slice keeps the record it had.

    Args:
        previous: The propagation that the person looked at.
        slice_index: The slice that was corrected.
        corrected: The contours of that slice after the correction.
        volume: The scan. Needed by the `carry` method only.
        settings: Working defaults of the propagation.

    Returns:
        The propagation with the correction taken in.

    Raises:
        ValueError: If the slice is not one of the slices of `previous`.
    """
    old = previous.contour_set
    if slice_index not in old.slices:
        raise ValueError(
            f"Slice {slice_index} is not among the slices that were filled, "
            f"{min(old.slices)} to {max(old.slices)}. Correct one of those."
        )

    drawn = {k: r for k, r in old.slices.items() if r.status == "drawn" and k != slice_index}
    below = max((k for k in drawn if k < slice_index), default=min(old.slices))
    above = min((k for k in drawn if k > slice_index), default=max(old.slices))
    untouched_drawn = frozenset(drawn)
    drawn[slice_index] = SliceRecord(dict(corrected), "drawn")
    start = ContourSet(
        shape=old.shape,
        voxel_size_mm=old.voxel_size_mm,
        slices=drawn,
        lesion_slices=old.lesion_slices,
        volume_file=old.volume_file,
        note=old.note,
    )
    redone = propagate(start, volume, settings, slice_range=(below, above))

    def inside(k: int) -> bool:
        return below <= k <= above and k not in untouched_drawn

    records = {k: r for k, r in old.slices.items() if not inside(k)}
    records |= {k: r for k, r in redone.contour_set.slices.items() if inside(k)}
    samples = {k: s for k, s in previous.samples.items() if not inside(k)}
    samples |= {k: s for k, s in redone.samples.items() if inside(k)}
    merged = ContourSet(
        shape=old.shape,
        voxel_size_mm=old.voxel_size_mm,
        slices=dict(sorted(records.items())),
        lesion_slices=old.lesion_slices,
        volume_file=old.volume_file,
        note=old.note,
    )
    return Propagation(contour_set=merged, samples=dict(sorted(samples.items())))


def _resample_drawn(
    drawn: dict[int, SliceRecord], voxel: tuple[float, float], n_samples: int
) -> dict[int, dict[ContourKey, np.ndarray]]:
    return {
        k: {
            key: resample_by_arc_length(contour, voxel, n_samples)
            for key, contour in record.contours.items()
        }
        for k, record in drawn.items()
    }


def _prepare_flow(
    contour_set: ContourSet,
    volume: Volume | None,
    drawn_samples: dict[int, dict[ContourKey, np.ndarray]],
    settings: PropagationSettings,
) -> SliceFlow | None:
    if settings.method != CARRY:
        return None
    if volume is None:
        raise ValueError(
            'The "carry" method follows the image and needs the volume. '
            'Pass the volume, or use the "interpolate" method.'
        )
    if volume.data.shape != contour_set.shape:
        raise ValueError(
            f"The volume has shape {volume.data.shape} but the contours were drawn on "
            f"a volume of shape {contour_set.shape}. Load the scan the contours belong to."
        )
    point_sets = [points for samples in drawn_samples.values() for points in samples.values()]
    box = box_around(point_sets, contour_set.shape, settings.carry.margin_voxels)
    return SliceFlow(volume, box, settings.carry)


def _propose_contour(
    keys: Samples,
    key_control_points: int,
    targets: list[int],
    lesion_slices: frozenset[int],
    flow: SliceFlow | None,
    voxel: tuple[float, float],
    settings: PropagationSettings,
) -> _ContourProposal:
    key_slices = tuple(sorted(keys))
    carried = _carry_from_every_key(keys, key_slices, targets, lesion_slices, flow, voxel)

    samples: Samples = {}
    disagreement: dict[int, float] = {}
    for k in targets:
        use_image = flow is not None and k not in lesion_slices
        below, above = _neighbouring_keys(key_slices, k)
        samples[k], gap = _predict(k, below, above, keys, carried if use_image else {}, voxel)
        if gap is not None:
            disagreement[k] = gap

    local_fit = _local_fit_estimates(keys, key_slices, carried, targets, voxel, settings.method)
    return _ContourProposal(samples, key_slices, key_control_points, disagreement, local_fit)


def _carry_from_every_key(
    keys: Samples,
    key_slices: tuple[int, ...],
    targets: list[int],
    lesion_slices: frozenset[int],
    flow: SliceFlow | None,
    voxel: tuple[float, float],
) -> dict[int, Samples]:
    """Carry each drawn contour outwards, as far as the next drawn slice on either side."""
    if flow is None:
        return {}
    lowest = min([*targets, *key_slices])
    highest = max([*targets, *key_slices])
    carried: dict[int, Samples] = {}
    for position, k in enumerate(key_slices):
        down_to = key_slices[position - 1] if position > 0 else lowest
        up_to = key_slices[position + 1] if position + 1 < len(key_slices) else highest
        carried[k] = {
            **carry_points(keys[k], k, down_to, flow, voxel, lesion_slices),
            **carry_points(keys[k], k, up_to, flow, voxel, lesion_slices),
        }
    return carried


def _neighbouring_keys(key_slices: tuple[int, ...], k: int) -> tuple[int | None, int | None]:
    below = max((key for key in key_slices if key < k), default=None)
    above = min((key for key in key_slices if key > k), default=None)
    return below, above


def _predict(
    k: int,
    below: int | None,
    above: int | None,
    keys: Samples,
    carried: dict[int, Samples],
    voxel: tuple[float, float],
) -> tuple[np.ndarray, float | None]:
    """Predict the points of slice `k` and, when measurable, the carry disagreement.

    With a drawn slice on both sides the two carried results are blended by
    distance. If the carry from one side was stopped, the other side is used
    alone. Without any carried result the drawn shapes are interpolated, or the
    nearest one is copied.
    """
    from_below = carried.get(below, {}).get(k) if below is not None else None
    from_above = carried.get(above, {}).get(k) if above is not None else None

    if below is None or above is None:
        nearest = below if below is not None else above
        only = from_below if from_below is not None else from_above
        return (only if only is not None else keys[nearest]), None

    fraction = (k - below) / (above - below)
    if from_below is not None and from_above is not None:
        gap = symmetric_mean_distance_mm(from_below, from_above, voxel)
        return interpolate_samples(from_below, from_above, fraction), gap
    if from_below is not None or from_above is not None:
        return (from_below if from_below is not None else from_above), None
    return interpolate_samples(keys[below], keys[above], fraction), None


def _local_fit_estimates(
    keys: Samples,
    key_slices: tuple[int, ...],
    carried: dict[int, Samples],
    targets: list[int],
    voxel: tuple[float, float],
    method: str,
) -> dict[int, float]:
    """Estimate the error of the proposals beside each inner drawn slice.

    Each drawn slice that has a drawn slice on both sides is predicted from
    those two, and the miss is scaled down to the proposals on either side.
    """
    estimates: dict[int, float] = {}
    for below, middle, above in zip(key_slices, key_slices[1:], key_slices[2:], strict=False):
        predicted, _ = _predict(middle, below, above, keys, carried, voxel)
        miss = symmetric_mean_distance_mm(predicted, keys[middle], voxel)
        estimate = LOCAL_FIT_SCALING[method] * miss
        for k in targets:
            if below < k < above:
                estimates[k] = max(estimates.get(k, 0.0), estimate)
    return estimates


def _slice_facts(
    k: int,
    slice_samples: dict[ContourKey, np.ndarray],
    proposals: dict[ContourKey, _ContourProposal],
    lesion_slices: frozenset[int],
) -> SliceFacts:
    key_slices = [p.key_slices for p in proposals.values()]
    disagreements = [p.disagreement_mm[k] for p in proposals.values() if k in p.disagreement_mm]
    local_fits = [p.local_fit_mm[k] for p in proposals.values() if k in p.local_fit_mm]
    return SliceFacts(
        is_lesion=k in lesion_slices,
        outside_key_range=any(not slices[0] < k < slices[-1] for slices in key_slices),
        slices_to_nearest_key=max(min(abs(k - key) for key in slices) for slices in key_slices),
        closest_inner_outer_voxels=_closest_inner_outer_voxels(slice_samples),
        local_fit_estimate_mm=max(local_fits, default=None),
        carry_disagreement_mm=max(disagreements, default=None),
    )


def _closest_inner_outer_voxels(slice_samples: dict[ContourKey, np.ndarray]) -> float | None:
    closest = [
        nearest_distances_mm(
            slice_samples[(side, "outer")], slice_samples[(side, "inner")], _VOXEL_UNITS
        ).min()
        for side in SIDES
        if (side, "outer") in slice_samples and (side, "inner") in slice_samples
    ]
    return float(min(closest)) if closest else None
