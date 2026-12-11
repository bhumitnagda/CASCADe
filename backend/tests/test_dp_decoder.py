import math

import pytest

from core.solver.dp_decoder import StepInput, decode_sequence


def satb(s: int, a: int, t: int, b: int) -> dict[str, int]:
    return {"S": s, "A": a, "T": t, "B": b}


@pytest.mark.parametrize(
    "mode",
    ["always_relaxed", "strict", "fixed_soft", "scheduled", "adaptive"],
)
def test_hard_guardrail_blocks_across_all_modes(mode: str) -> None:
    result = decode_sequence(
        [
            StepInput(
                candidates=[
                    (satb(82, 60, 55, 48), 0.95),
                    (satb(67, 60, 55, 48), 0.05),
                ]
            )
        ],
        mode=mode,
    )

    assert result["feasible"]
    assert result["trace"][0]["chord"] == satb(67, 60, 55, 48)
    assert result["trace"][0]["hard_blocked_count"] == 1


def test_strict_clean_path_exists_and_soft_candidate_is_rejected() -> None:
    starting = satb(67, 60, 54, 48)
    clean = satb(68, 60, 55, 50)
    violating = satb(69, 62, 57, 50)

    result = decode_sequence(
        [
            StepInput(candidates=[(starting, 1.0)]),
            StepInput(candidates=[(violating, 0.85), (clean, 0.15)]),
        ],
        mode="strict",
    )

    assert result["feasible"]
    assert result["trace"][1]["chord"] == clean
    assert result["total_soft_violations"] == 0


def test_strict_dead_end_is_infeasible() -> None:
    result = decode_sequence(
        [
            StepInput(candidates=[(satb(60, 60, 55, 48), 1.0)]),
            StepInput(
                candidates=[
                    (satb(66, 60, 55, 48), 0.85),
                    (satb(71, 60, 55, 48), 0.15),
                ]
            ),
        ],
        mode="strict",
    )

    assert not result["feasible"]
    assert result["failed_step"] == 1
    assert math.isinf(result["total_cost"])
    assert result["trace"] == []


def test_always_relaxed_selects_high_probability_parallel_motion() -> None:
    starting = satb(67, 60, 55, 48)
    violating = satb(69, 62, 57, 50)

    result = decode_sequence(
        [
            StepInput(candidates=[(starting, 1.0)]),
            StepInput(candidates=[(violating, 0.85), (satb(68, 62, 57, 48), 0.15)]),
        ],
        mode="always_relaxed",
    )

    assert result["feasible"]
    assert result["trace"][1]["chord"] == violating
    assert result["trace"][1]["active_scale"] == 0.0
    assert result["trace"][1]["rule_cost"] == 0.0
    assert result["total_rule_cost"] == 0.0
    assert "parallel_fifths" in result["trace"][1]["soft_violations"]
    assert result["total_soft_violations"] >= 1


def test_adaptive_strict_and_uncertainty_comparison() -> None:
    starting = satb(67, 60, 55, 48)
    violating = satb(61, 60, 55, 48)
    clean = satb(69, 60, 55, 48)
    steps = [
        StepInput(candidates=[(starting, 1.0)]),
        StepInput(
            candidates=[(violating, 0.85), (clean, 0.15)],
            uncertainty=0.2,
        ),
    ]

    strict = decode_sequence(steps, mode="strict")
    low_uncertainty = decode_sequence(steps, mode="adaptive",)
    steps[1].uncertainty = 1.0
    high_uncertainty = decode_sequence(steps, mode="adaptive")

    nll_advantage = -math.log(0.15) - -math.log(0.85)
    assert 0.2 * 5.0 < nll_advantage < 1.0 * 5.0

    assert strict["feasible"]
    assert strict["trace"][1]["chord"] == clean
    assert strict["total_soft_violations"] == 0

    assert low_uncertainty["feasible"]
    assert low_uncertainty["trace"][1]["chord"] == violating
    assert low_uncertainty["trace"][1]["active_scale"] == pytest.approx(0.2)
    assert "melodic_leap_limit" in low_uncertainty["trace"][1]["soft_violations"]

    assert high_uncertainty["feasible"]
    assert high_uncertainty["trace"][1]["chord"] == clean
    assert high_uncertainty["trace"][1]["active_scale"] == pytest.approx(1.0)
    assert high_uncertainty["total_soft_violations"] == 0


def test_scheduled_schedule_and_beat_choice() -> None:
    starting = satb(67, 60, 55, 48)
    strong_clean = satb(69, 60, 55, 48)
    strong_violating = satb(61, 60, 55, 48)

    steps = [
        StepInput(candidates=[(starting, 1.0)]),
        StepInput(
            candidates=[(strong_violating, 0.85), (strong_clean, 0.15)]
        ),
        StepInput(
            candidates=[
                (satb(63, 60, 55, 48), 0.85),
                (satb(71, 60, 55, 48), 0.15),
            ]
        ),
        StepInput(
            candidates=[
                (satb(64, 61, 56, 49), 0.6),
                (satb(70, 62, 57, 50), 0.4),
            ]
        ),
    ]

    result = decode_sequence(steps, mode="scheduled", beam_width=4)

    assert result["feasible"]
    assert [
        entry["active_scale"] for entry in result["trace"]
    ] == [1.0, 1.0, 0.3, 0.3]

    assert result["trace"][1]["chord"] == strong_clean
    assert result["trace"][1]["soft_violations"] == []
    assert "melodic_leap_limit" in result["trace"][2]["soft_violations"]


def test_empty_sequence_is_feasible_zero_cost() -> None:
    result = decode_sequence([], mode="adaptive")

    assert result["feasible"]
    assert result["failed_step"] is None
    assert result["total_cost"] == 0.0
    assert result["total_nll"] == 0.0
    assert result["total_rule_cost"] == 0.0
    assert result["trace"] == []


def test_beam_pruning_and_traceability_invariants() -> None:
    steps: list[StepInput] = []
    for t in range(5):
        base = 64 + t
        candidates = [
            (satb(base, 60, 55, 48), 0.40),
            (satb(base + 1, 61, 56, 49), 0.25),
            (satb(base + 2, 62, 57, 50), 0.20),
            (satb(base + 3, 63, 58, 51), 0.15),
        ]
        steps.append(StepInput(candidates=candidates))

    result = decode_sequence(steps, mode="fixed_soft", beam_width=2)

    required_keys = {
        "step",
        "chord",
        "prob",
        "nll",
        "uncertainty",
        "active_scale",
        "hard_blocked_count",
        "soft_violations",
        "rule_cost",
        "step_cost",
    }

    assert result["feasible"]
    assert len(result["trace"]) == len(steps)
    assert all(required_keys <= set(item) for item in result["trace"])
    assert [item["step"] for item in result["trace"]] == list(range(len(steps)))
    assert sum(item["step_cost"] for item in result["trace"]) == pytest.approx(
        result["total_cost"]
    )
    assert sum(item["nll"] for item in result["trace"]) == pytest.approx(
        result["total_nll"]
    )
    assert sum(item["rule_cost"] for item in result["trace"]) == pytest.approx(
        result["total_rule_cost"]
    )
    assert (
        result["total_nll"] + result["total_rule_cost"]
    ) == pytest.approx(result["total_cost"])
    assert sum(
        len(item["soft_violations"]) for item in result["trace"]
    ) == result["total_soft_violations"]


def test_penalty_weight_scales_soft_cost_without_disabling_hard_rules() -> None:
    starting = satb(67, 60, 55, 48)
    violating = satb(61, 60, 55, 48)
    steps = [
        StepInput(candidates=[(starting, 1.0)]),
        StepInput(candidates=[(violating, 1.0)]),
    ]

    baseline = decode_sequence(steps, mode="fixed_soft", penalty_weight=1.0)
    reduced = decode_sequence(steps, mode="fixed_soft", penalty_weight=0.25)
    hard_blocked = decode_sequence(
        [
            StepInput(
                candidates=[
                    (satb(82, 60, 55, 48), 0.95),
                    (starting, 0.05),
                ]
            )
        ],
        mode="always_relaxed",
        penalty_weight=0.0,
    )

    assert baseline["trace"][1]["soft_violations"] == ["melodic_leap_limit"]
    assert reduced["trace"][1]["rule_cost"] == pytest.approx(
        baseline["trace"][1]["rule_cost"] * 0.25
    )
    assert hard_blocked["trace"][0]["hard_blocked_count"] == 1
    assert hard_blocked["trace"][0]["chord"] == starting


def test_adaptive_tau_logistic_gating_changes_scale_smoothly() -> None:
    starting = satb(67, 60, 55, 48)
    chord = satb(68, 61, 56, 49)
    low_uncertainty = decode_sequence(
        [
            StepInput(candidates=[(starting, 1.0)]),
            StepInput(candidates=[(chord, 1.0)], uncertainty=0.30),
        ],
        mode="adaptive",
        adaptive_tau=0.55,
    )
    high_uncertainty = decode_sequence(
        [
            StepInput(candidates=[(starting, 1.0)]),
            StepInput(candidates=[(chord, 1.0)], uncertainty=0.80),
        ],
        mode="adaptive",
        adaptive_tau=0.55,
    )

    low_scale = low_uncertainty["trace"][1]["active_scale"]
    high_scale = high_uncertainty["trace"][1]["active_scale"]
    assert low_scale < high_scale
    assert low_scale < 0.2
    assert high_scale > 0.8
