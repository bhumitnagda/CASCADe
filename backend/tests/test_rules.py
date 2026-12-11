import math

from core.rules.state_rules import (
    check_voice_range,
    check_voice_spacing,
    check_voice_crossing,
    check_upper_spacing,
    check_chord_membership,
)
from core.rules.transition_rules import (
    check_parallel_fifths,
    check_parallel_octaves,
    check_exposed_fifths_octaves,
    check_melodic_leap_limit,
    check_dissonance_resolution,
)
from core.rules.evaluator import evaluate_step


# Voice range
def test_voice_range_passes() -> None:
    assert check_voice_range({"S": 67, "A": 60, "T": 55, "B": 48})


def test_voice_range_fails() -> None:
    assert not check_voice_range({"S": 82, "A": 60, "T": 55, "B": 48})


# Voice spacing
def test_voice_spacing_passes() -> None:
    assert check_voice_spacing({"S": 72, "A": 67, "T": 60, "B": 48})


def test_voice_spacing_fails() -> None:
    assert not check_voice_spacing({"S": 72, "A": 74, "T": 60, "B": 48})


def test_voice_crossing_passes() -> None:
    assert check_voice_crossing({"S": 76, "A": 73, "T": 56, "B": 49})


def test_voice_crossing_fails() -> None:
    assert not check_voice_crossing({"S": 71, "A": 64, "T": 68, "B": 52})


def test_upper_spacing_passes() -> None:
    assert check_upper_spacing({"S": 72, "A": 67, "T": 60, "B": 48})


def test_upper_spacing_fails() -> None:
    assert not check_upper_spacing({"S": 76, "A": 73, "T": 56, "B": 49})


# Chord membership
def test_chord_membership_passes() -> None:
    chord = {"S": 72, "A": 67, "T": 64, "B": 48}
    assert check_chord_membership(chord, {0, 4, 7}, 4)


def test_chord_membership_fails_when_seventh_is_doubled() -> None:
    chord = {"S": 71, "A": 64, "T": 59, "B": 48}
    assert not check_chord_membership(
        chord,
        {0, 4, 7, 11},
        third_pc=4,
        seventh_pc=11,
    )


# Parallel fifths
def test_parallel_fifths_passes() -> None:
    chord1 = {"S": 69, "A": 60, "T": 54, "B": 48}
    chord2 = {"S": 67, "A": 62, "T": 57, "B": 50}
    assert check_parallel_fifths(chord1, chord2)


def test_parallel_fifths_fails() -> None:
    chord1 = {"S": 67, "A": 60, "T": 55, "B": 48}
    chord2 = {"S": 69, "A": 62, "T": 57, "B": 50}
    assert not check_parallel_fifths(chord1, chord2)


# Parallel octaves
def test_parallel_octaves_passes() -> None:
    chord1 = {"S": 72, "A": 60, "T": 55, "B": 48}
    chord2 = {"S": 71, "A": 62, "T": 57, "B": 49}
    assert check_parallel_octaves(chord1, chord2)


def test_parallel_octaves_fails() -> None:
    chord1 = {"S": 72, "A": 60, "T": 55, "B": 48}
    chord2 = {"S": 74, "A": 62, "T": 57, "B": 50}
    assert not check_parallel_octaves(chord1, chord2)


def test_contrary_motion_fifth_passes() -> None:
    chord1 = {"S": 67, "A": 60, "T": 55, "B": 48}
    chord2 = {"S": 69, "A": 50, "T": 55, "B": 48}
    assert check_parallel_fifths(chord1, chord2)


def test_oblique_motion_fifth_passes() -> None:
    chord1 = {"S": 67, "A": 60, "T": 55, "B": 48}
    chord2 = {"S": 79, "A": 60, "T": 55, "B": 48}
    assert check_parallel_fifths(chord1, chord2)


def test_contrary_motion_octave_passes() -> None:
    chord1 = {"S": 72, "A": 60, "T": 55, "B": 48}
    chord2 = {"S": 74, "A": 60, "T": 55, "B": 38}
    assert check_parallel_octaves(chord1, chord2)


def test_oblique_motion_octave_passes() -> None:
    chord1 = {"S": 72, "A": 60, "T": 55, "B": 48}
    chord2 = {"S": 84, "A": 60, "T": 55, "B": 48}
    assert check_parallel_octaves(chord1, chord2)


# Exposed fifths/octaves
def test_exposed_fifths_octaves_passes_for_c_major_third() -> None:
    chord1 = {"S": 60, "A": 55, "T": 48, "B": 36}
    chord2 = {"S": 64, "A": 60, "T": 52, "B": 39}
    assert check_exposed_fifths_octaves(chord1, chord2)


def test_exposed_fifths_octaves_fails_for_c_major_octave() -> None:
    chord1 = {"S": 60, "A": 55, "T": 48, "B": 36}
    chord2 = {"S": 67, "A": 60, "T": 43, "B": 43}
    assert not check_exposed_fifths_octaves(chord1, chord2)


# Melodic leap limit
def test_melodic_leap_limit_passes() -> None:
    chord1 = {"S": 67, "A": 60, "T": 55, "B": 48}
    chord2 = {"S": 69, "A": 62, "T": 57, "B": 50}
    assert check_melodic_leap_limit(chord1, chord2)


def test_melodic_leap_limit_fails_on_tritone() -> None:
    chord1 = {"S": 60, "A": 60, "T": 55, "B": 48}
    chord2 = {"S": 66, "A": 60, "T": 55, "B": 48}
    assert not check_melodic_leap_limit(chord1, chord2)


# Dissonance resolution
def test_dissonance_resolution_passes_ii7_to_v() -> None:
    chord1 = {"S": 65, "A": 62, "T": 57, "B": 50}
    chord2 = {"S": 64, "A": 62, "T": 57, "B": 50}
    assert check_dissonance_resolution(chord1, chord2, "S")


def test_dissonance_resolution_fails_ii7_to_v() -> None:
    chord1 = {"S": 65, "A": 62, "T": 57, "B": 50}
    chord2 = {"S": 67, "A": 62, "T": 57, "B": 50}
    assert not check_dissonance_resolution(chord1, chord2, "S")


def test_evaluator_hard_state_violation() -> None:
    chord1 = {"S": 67, "A": 60, "T": 55, "B": 48}
    chord2 = {"S": 82, "A": 60, "T": 55, "B": 48}
    result = evaluate_step(chord1, chord2, "fixed_soft")
    assert result.cost == math.inf
    assert "voice_range" in result.hard_violations


def test_evaluator_routes_crossing_to_hard_violation() -> None:
    chord1 = {"S": 67, "A": 60, "T": 55, "B": 48}
    chord2 = {"S": 71, "A": 64, "T": 68, "B": 52}
    result = evaluate_step(chord1, chord2, "fixed_soft")
    assert result.cost == math.inf
    assert "voice_crossing" in result.hard_violations


def test_evaluator_routes_upper_spacing_to_soft_violation() -> None:
    chord1 = {"S": 72, "A": 69, "T": 52, "B": 40}
    chord2 = {"S": 76, "A": 73, "T": 56, "B": 49}
    result = evaluate_step(chord1, chord2, "fixed_soft")
    assert result.cost == 4.0
    assert "upper_spacing" in result.soft_violations


def test_evaluator_strict_soft_violation() -> None:
    chord1 = {"S": 67, "A": 60, "T": 55, "B": 48}
    chord2 = {"S": 69, "A": 62, "T": 55, "B": 48}
    result = evaluate_step(chord1, chord2, "strict")
    assert result.cost == math.inf
    assert result.soft_violations


def test_evaluator_adaptive_cost_is_lower_than_uncertain() -> None:
    chord1 = {"S": 67, "A": 60, "T": 55, "B": 48}
    chord2 = {"S": 61, "A": 60, "T": 55, "B": 48}

    fixed = evaluate_step(chord1, chord2, "fixed_soft")
    adaptive_low = evaluate_step(chord1, chord2, "adaptive", uncertainty=0.2)
    adaptive_high = evaluate_step(chord1, chord2, "adaptive", uncertainty=1.0)

    assert fixed.cost < math.inf
    assert fixed.cost > 0
    assert adaptive_low.cost < adaptive_high.cost


def test_evaluator_always_relaxed_ignores_soft_cost() -> None:
    chord1 = {"S": 67, "A": 60, "T": 55, "B": 48}
    chord2 = {"S": 61, "A": 60, "T": 55, "B": 48}

    result = evaluate_step(chord1, chord2, "always_relaxed")

    assert result.cost == 0.0
    assert "melodic_leap_limit" in result.soft_violations


def test_evaluator_always_relaxed_keeps_hard_violation() -> None:
    chord1 = {"S": 67, "A": 60, "T": 55, "B": 48}
    chord2 = {"S": 82, "A": 60, "T": 55, "B": 48}

    result = evaluate_step(chord1, chord2, "always_relaxed")

    assert result.cost == math.inf
    assert "voice_range" in result.hard_violations


def test_evaluator_rejects_unknown_mode() -> None:
    import pytest

    chord = {"S": 67, "A": 60, "T": 55, "B": 48}
    with pytest.raises(ValueError, match="Unrecognized mode"):
        evaluate_step(chord, chord, "unknown")