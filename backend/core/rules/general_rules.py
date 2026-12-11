"""Adapt existing counterpoint rules to two-, three-, and four-voice scores."""

from __future__ import annotations

import math

from .evaluator import (
    SOFT_WEIGHTS,
    EvalResult,
    active_scale,
    evaluate_initial_state,
    evaluate_step,
)
from .state_rules import (
    check_chord_membership,
    check_upper_spacing,
    check_voice_crossing,
    check_voice_range,
)
from .transition_rules import (
    check_dissonance_resolution,
    check_exposed_fifths_octaves,
    check_melodic_leap_limit,
    check_parallel_fifths,
    check_parallel_octaves,
)


SUPPORTED_VOICES = {
    ("S", "B"),
    ("S", "A", "B"),
    ("S", "A", "T", "B"),
}
DEFAULT_PENALTY_WEIGHT = 0.12
DEFAULT_ADAPTIVE_TAU = 0.645468188646356
KEYBOARD_MIDI_RANGE = (21, 108)
_VALID_MODES = {"always_relaxed", "strict", "fixed_soft", "scheduled", "adaptive"}
_VALID_RANGE_PROFILES = {"choir", "instrument"}


def _validate_voice_names(voice_names: tuple[str, ...]) -> None:
    if voice_names not in SUPPORTED_VOICES:
        raise ValueError(f"Unsupported voice_names: {voice_names}")


def _validate_mode(mode: str) -> None:
    if mode not in _VALID_MODES:
        raise ValueError(f"Unrecognized mode: {mode}")


def _validate_range_profile(range_profile: str) -> None:
    if range_profile not in _VALID_RANGE_PROFILES:
        raise ValueError(f"Unrecognized range_profile: {range_profile}")


def _context(chord_ctx: dict | None) -> dict:
    return chord_ctx or {}


def _uses_explicit_chord_membership(
    context: dict,
    enforce_chord_membership: bool,
) -> bool:
    return (
        enforce_chord_membership
        and "allowed_pcs" in context
        and not context.get("inferred_from_input", False)
    )


def _native_evaluator_context(
    context: dict,
    enforce_chord_membership: bool,
) -> dict:
    if _uses_explicit_chord_membership(context, enforce_chord_membership):
        return context
    return {
        key: value
        for key, value in context.items()
        if key not in {"allowed_pcs", "third_pc", "seventh_pc"}
    }


def _as_satb(chord: dict[str, int]) -> dict[str, int]:
    return {
        voice: int(chord[voice]) if voice in chord else 0
        for voice in ("S", "A", "T", "B")
    }


def _out_of_key_violations(
    chord: dict[str, int],
    voice_names: tuple[str, ...],
    chord_ctx: dict | None,
) -> list[str]:
    key_scale_pcs = _context(chord_ctx).get("key_scale_pcs")
    if key_scale_pcs is None:
        return []
    allowed_pcs = set(key_scale_pcs)
    if any(chord[voice] % 12 not in allowed_pcs for voice in voice_names):
        return ["out_of_key_accidental"]
    return []


def _hard_state_violations(
    chord: dict[str, int],
    voice_names: tuple[str, ...],
    chord_ctx: dict | None,
    enforce_chord_membership: bool,
    range_profile: str,
) -> list[str]:
    context = _context(chord_ctx)
    if len(voice_names) == 4 and range_profile == "choir":
        violations = []
        if not check_voice_range(chord):
            violations.append("voice_range")
        if not check_voice_crossing(chord):
            violations.append("voice_crossing")
    else:
        violations = []
        low, high = KEYBOARD_MIDI_RANGE
        if not all(
            voice in chord
            and low <= chord[voice] <= high
            for voice in voice_names
        ):
            violations.append("voice_range")
        if not all(
            chord[upper] >= chord[lower]
            for upper, lower in zip(voice_names, voice_names[1:])
            if upper in chord and lower in chord
        ) or any(voice not in chord for voice in voice_names):
            violations.append("voice_crossing")

    if _uses_explicit_chord_membership(context, enforce_chord_membership):
        if not check_chord_membership(
            chord,
            context["allowed_pcs"],
            context["third_pc"],
            context.get("leading_tone_pc"),
            context.get("seventh_pc"),
        ):
            violations.append("chord_membership")
    return violations


def _rule_scale(
    mode: str,
    uncertainty: float,
    adaptive_tau: float | None,
) -> float:
    _validate_mode(mode)
    return active_scale(
        mode,
        step=0,
        uncertainty=uncertainty,
        adaptive_tau=adaptive_tau,
    )


def _weighted_result(
    soft_violations: list[str],
    mode: str,
    uncertainty: float,
    penalty_weight: float,
    adaptive_tau: float | None,
) -> EvalResult:
    scale = _rule_scale(mode, uncertainty, adaptive_tau)
    if mode == "strict":
        cost = math.inf if soft_violations else 0.0
    elif mode == "always_relaxed":
        cost = 0.0
    else:
        cost = penalty_weight * sum(
            SOFT_WEIGHTS[
                "melodic_leap_limit"
                if name == "out_of_key_accidental"
                else name
            ]
            * scale
            for name in soft_violations
        )
    return EvalResult(cost=cost, hard_violations=[], soft_violations=soft_violations)


def evaluate_general_state(
    chord: dict[str, int],
    voice_names: tuple[str, ...],
    mode: str = "adaptive",
    uncertainty: float = 1.0,
    chord_ctx: dict | None = None,
    penalty_weight: float | None = None,
    enforce_chord_membership: bool = False,
    adaptive_tau: float | None = DEFAULT_ADAPTIVE_TAU,
    range_profile: str = "choir",
) -> EvalResult:
    """Evaluate hard state constraints and applicable initial-state costs."""
    _validate_voice_names(voice_names)
    _validate_mode(mode)
    _validate_range_profile(range_profile)
    effective_penalty = (
        DEFAULT_PENALTY_WEIGHT if penalty_weight is None else penalty_weight
    )
    hard_violations = _hard_state_violations(
        chord,
        voice_names,
        chord_ctx,
        enforce_chord_membership,
        range_profile,
    )
    if hard_violations:
        return EvalResult(math.inf, hard_violations, [])

    if len(voice_names) == 4 and range_profile == "choir":
        scale = _rule_scale(mode, uncertainty, adaptive_tau)
        result = evaluate_initial_state(
            chord,
            mode,
            scale,
            penalty_weight=effective_penalty,
        )
        return _weighted_result(
            [
                *result.soft_violations,
                *_out_of_key_violations(chord, voice_names, chord_ctx),
            ],
            mode,
            uncertainty,
            effective_penalty,
            adaptive_tau,
        )

    soft_violations = _out_of_key_violations(chord, voice_names, chord_ctx)
    if len(voice_names) >= 3:
        spacing_chord = {
            "S": chord["S"],
            "A": chord["A"],
            "T": chord["A"],
            "B": chord["B"],
        }
        if not check_upper_spacing(spacing_chord):
            soft_violations.append("upper_spacing")
    return _weighted_result(
        soft_violations,
        mode,
        uncertainty,
        effective_penalty,
        adaptive_tau,
    )


def evaluate_general_step(
    chord1: dict[str, int],
    chord2: dict[str, int],
    voice_names: tuple[str, ...],
    mode: str = "adaptive",
    uncertainty: float = 1.0,
    chord_ctx: dict | None = None,
    penalty_weight: float | None = None,
    enforce_chord_membership: bool = False,
    adaptive_tau: float | None = DEFAULT_ADAPTIVE_TAU,
    range_profile: str = "choir",
) -> EvalResult:
    """Evaluate a transition using the rules applicable to its voice count."""
    _validate_voice_names(voice_names)
    _validate_mode(mode)
    _validate_range_profile(range_profile)
    effective_penalty = (
        DEFAULT_PENALTY_WEIGHT if penalty_weight is None else penalty_weight
    )
    if len(voice_names) == 4 and range_profile == "choir":
        context = _context(chord_ctx)
        result = evaluate_step(
            chord1,
            chord2,
            mode,
            uncertainty=uncertainty,
            chord_ctx=_native_evaluator_context(
                context,
                enforce_chord_membership,
            ),
            penalty_weight=effective_penalty,
            adaptive_tau=adaptive_tau,
        )
        if result.hard_violations:
            return result
        return _weighted_result(
            [
                *result.soft_violations,
                *_out_of_key_violations(chord2, voice_names, chord_ctx),
            ],
            mode,
            uncertainty,
            effective_penalty,
            adaptive_tau,
        )

    hard_violations = _hard_state_violations(
        chord2,
        voice_names,
        chord_ctx,
        enforce_chord_membership,
        range_profile,
    )
    if hard_violations:
        return EvalResult(math.inf, hard_violations, [])

    previous_satb = _as_satb(chord1)
    current_satb = _as_satb(chord2)
    context = _context(chord_ctx)
    soft_violations = _out_of_key_violations(
        chord2,
        voice_names,
        chord_ctx,
    )
    if not check_parallel_fifths(previous_satb, current_satb):
        soft_violations.append("parallel_fifths")
    if not check_parallel_octaves(previous_satb, current_satb):
        soft_violations.append("parallel_octaves")
    if not check_exposed_fifths_octaves(previous_satb, current_satb):
        soft_violations.append("exposed_fifths_octaves")

    aug2_pairs = context.get("aug2_pairs")
    if aug2_pairs is not None:
        aug2_pairs = {tuple(pair) for pair in aug2_pairs}
    if not check_melodic_leap_limit(previous_satb, current_satb, aug2_pairs):
        soft_violations.append("melodic_leap_limit")

    dissonant_voice = context.get("dissonant_voice")
    if dissonant_voice not in voice_names:
        dissonant_voice = None
    if not check_dissonance_resolution(
        previous_satb,
        current_satb,
        dissonant_voice,
    ):
        soft_violations.append("dissonance_resolution")

    if len(voice_names) >= 3:
        spacing_chord = {
            "S": chord2["S"],
            "A": chord2["A"],
            "T": chord2["A"],
            "B": chord2["B"],
        }
        if not check_upper_spacing(spacing_chord):
            soft_violations.append("upper_spacing")

    return _weighted_result(
        soft_violations,
        mode,
        uncertainty,
        effective_penalty,
        adaptive_tau,
    )
