import pytest

from cortexlocal_tracking.checks import (
    CARRY_DISAGREEMENT,
    CROSSING,
    LARGE_GAP,
    LESION,
    OUTSIDE_KEY_RANGE,
    POOR_LOCAL_FIT,
    CheckSettings,
    SliceFacts,
    check_reasons,
)

QUIET = {"is_lesion": False, "outside_key_range": False, "slices_to_nearest_key": 1}


def test_no_rule_fires_on_an_unremarkable_slice() -> None:
    facts = SliceFacts(
        **QUIET,
        closest_inner_outer_voxels=8.0,
        local_fit_estimate_mm=0.02,
        carry_disagreement_mm=0.05,
    )

    assert check_reasons(facts) == ()


def test_no_rule_fires_on_what_was_not_measured() -> None:
    assert check_reasons(SliceFacts(**QUIET)) == ()


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"outside_key_range": True}, OUTSIDE_KEY_RANGE),
        ({"is_lesion": True}, LESION),
        ({"closest_inner_outer_voxels": 0.9}, CROSSING),
        ({"slices_to_nearest_key": 5}, LARGE_GAP),
        ({"local_fit_estimate_mm": 0.11}, POOR_LOCAL_FIT),
        ({"carry_disagreement_mm": 0.21}, CARRY_DISAGREEMENT),
    ],
)
def test_each_rule_fires_alone(changes: dict, reason: str) -> None:
    assert check_reasons(SliceFacts(**(QUIET | changes))) == (reason,)


@pytest.mark.parametrize(
    "changes",
    [
        {"closest_inner_outer_voxels": 1.0},
        {"slices_to_nearest_key": 4},
        {"local_fit_estimate_mm": 0.1},
        {"carry_disagreement_mm": 0.2},
    ],
)
def test_a_value_exactly_at_its_limit_does_not_fire(changes: dict) -> None:
    assert check_reasons(SliceFacts(**(QUIET | changes))) == ()


def test_every_fired_rule_is_listed_in_a_fixed_order() -> None:
    facts = SliceFacts(
        is_lesion=True,
        outside_key_range=True,
        slices_to_nearest_key=9,
        closest_inner_outer_voxels=0.0,
        local_fit_estimate_mm=1.0,
        carry_disagreement_mm=1.0,
    )

    assert check_reasons(facts) == (
        OUTSIDE_KEY_RANGE,
        LESION,
        CROSSING,
        LARGE_GAP,
        POOR_LOCAL_FIT,
        CARRY_DISAGREEMENT,
    )


def test_thresholds_come_from_the_settings() -> None:
    facts = SliceFacts(**(QUIET | {"slices_to_nearest_key": 3}))

    assert check_reasons(facts, CheckSettings(max_key_gap_slices=2)) == (LARGE_GAP,)
