"""Rules that decide which proposed slices a person should check.

Every threshold here is a placeholder until the distance between two raters is
known. The rules live in this one module so that they can be replaced.
"""

from dataclasses import dataclass

OUTSIDE_KEY_RANGE = "outside_key_range"
LESION = "lesion"
CROSSING = "crossing"
LARGE_GAP = "large_gap"
POOR_LOCAL_FIT = "poor_local_fit"
CARRY_DISAGREEMENT = "carry_disagreement"


@dataclass(frozen=True)
class CheckSettings:
    """Working defaults of the rules.

    Attributes:
        crossing_floor_voxels: Inner and outer contour may not come closer than this.
        max_key_gap_slices: A proposal further than this from the nearest drawn
            slice is checked.
        local_fit_tolerance_mm: Largest acceptable estimate of the local error.
        carry_disagreement_tolerance_mm: Largest acceptable mean distance between
            the contours carried from the drawn slice on either side.
    """

    crossing_floor_voxels: float = 1.0
    max_key_gap_slices: int = 4
    local_fit_tolerance_mm: float = 0.1
    carry_disagreement_tolerance_mm: float = 0.2


@dataclass(frozen=True)
class SliceFacts:
    """What is known about one proposed slice. `None` means not measured.

    Attributes:
        is_lesion: The user marked the slice as lesion.
        outside_key_range: A contour of the slice lies beyond its first or last drawn slice.
        slices_to_nearest_key: Distance to the nearest drawn slice, in slices.
        closest_inner_outer_voxels: Smallest distance between the inner and the
            outer contour of one side, in voxels.
        local_fit_estimate_mm: Estimated error of the proposals around the
            neighbouring drawn slices.
        carry_disagreement_mm: Mean distance between the contours carried from
            the drawn slice on either side.
    """

    is_lesion: bool
    outside_key_range: bool
    slices_to_nearest_key: int
    closest_inner_outer_voxels: float | None = None
    local_fit_estimate_mm: float | None = None
    carry_disagreement_mm: float | None = None


def check_reasons(facts: SliceFacts, settings: CheckSettings | None = None) -> tuple[str, ...]:
    """List the reasons why a proposed slice should be checked.

    Args:
        facts: What is known about the slice.
        settings: Working defaults of the rules.

    Returns:
        The reason codes of every rule that fires, in a fixed order. An empty
        tuple means that no rule asks for a check.
    """
    settings = settings or CheckSettings()
    fired = {
        OUTSIDE_KEY_RANGE: facts.outside_key_range,
        LESION: facts.is_lesion,
        CROSSING: _below(facts.closest_inner_outer_voxels, settings.crossing_floor_voxels),
        LARGE_GAP: facts.slices_to_nearest_key > settings.max_key_gap_slices,
        POOR_LOCAL_FIT: _above(facts.local_fit_estimate_mm, settings.local_fit_tolerance_mm),
        CARRY_DISAGREEMENT: _above(
            facts.carry_disagreement_mm, settings.carry_disagreement_tolerance_mm
        ),
    }
    return tuple(reason for reason, is_fired in fired.items() if is_fired)


def _above(value: float | None, limit: float) -> bool:
    return value is not None and value > limit


def _below(value: float | None, limit: float) -> bool:
    return value is not None and value < limit
