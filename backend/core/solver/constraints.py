"""User constraints for the repair solver: note pins, voice locks, rule overrides.

Constraints only ever *restrict* or *re-weight* the candidate lattice.  Hard
structural rules (range, crossing, chord membership) are always enforced by
the solver, so a pin that would break them is explained and declined instead
of being forced through.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

from ..analysis.musicology_explainer import pitch_name, voice_label
from ..rules.evaluator import SOFT_WEIGHTS
from ..rules.general_rules import evaluate_general_state

RULE_SCALE_KEYS = {
    "melodic_leap_limit": "leap_scale",
    "upper_spacing": "spacing_scale",
    "parallel_fifths": "parallel_scale",
    "parallel_octaves": "parallel_scale",
    "exposed_fifths_octaves": "parallel_scale",
}
OVERRIDE_KEYS = ("leap_scale", "spacing_scale", "parallel_scale", "fidelity_scale")
_MAX_CONSTRAINED_CANDIDATES = 40


@dataclass
class ConstraintPlan:
    """Normalized constraints keyed by solver step."""

    voice_names: tuple[str, ...]
    num_beats: int
    pins: dict[int, dict[str, int]] = field(default_factory=dict)
    locks: list[tuple[str, int, int]] = field(default_factory=list)
    overrides: list[tuple[int, int, dict[str, float]]] = field(default_factory=list)
    raw: dict = field(default_factory=dict)

    @property
    def empty(self) -> bool:
        return not (self.pins or self.locks or self.overrides)

    def locked_voices(self, step: int) -> list[str]:
        return [
            voice
            for voice, start, end in self.locks
            if start <= step <= end
        ]

    def required_for(
        self,
        step: int,
        original: dict[str, int],
    ) -> tuple[dict[str, int], dict[str, str]]:
        """Return voice->pitch requirements and the source ("pin"/"lock") of each."""
        required: dict[str, int] = {}
        source: dict[str, str] = {}
        for voice in self.locked_voices(step):
            if voice in original:
                required[voice] = int(original[voice])
                source[voice] = "lock"
        for voice, midi in self.pins.get(step, {}).items():
            required[voice] = int(midi)
            source[voice] = "pin"
        return required, source

    def override_for(self, step: int) -> dict[str, float] | None:
        merged: dict[str, float] = {}
        for start, end, scales in self.overrides:
            if start <= step <= end:
                merged.update(scales)
        return merged or None

    def constrained_steps(self) -> set[int]:
        steps = set(self.pins)
        for _, start, end in self.locks:
            steps.update(range(max(start, 0), min(end, self.num_beats - 1) + 1))
        return steps


def build_constraint_plan(
    constraints: dict | None,
    voice_names: tuple[str, ...],
    num_beats: int,
) -> ConstraintPlan:
    """Validate a ``UserConstraintPatch`` dictionary and normalize it."""
    plan = ConstraintPlan(voice_names=voice_names, num_beats=num_beats)
    if not constraints:
        return plan
    plan.raw = {
        "pinned_notes": list(constraints.get("pinned_notes") or []),
        "voice_locks": list(constraints.get("voice_locks") or []),
        "local_rule_overrides": list(constraints.get("local_rule_overrides") or []),
    }
    for pin in plan.raw["pinned_notes"]:
        voice = str(pin["voice"])
        step = int(pin["step"])
        if voice not in voice_names:
            raise ValueError(f"Cannot pin unknown voice {voice!r}.")
        if not 0 <= step < num_beats:
            raise ValueError(f"Cannot pin step {step}: the score has {num_beats} beats.")
        plan.pins.setdefault(step, {})[voice] = int(pin["midi"])
    for lock in plan.raw["voice_locks"]:
        voice = str(lock["voice"])
        if voice not in voice_names:
            raise ValueError(f"Cannot lock unknown voice {voice!r}.")
        start, end = int(lock["start_step"]), int(lock["end_step"])
        if end < start:
            start, end = end, start
        plan.locks.append((voice, max(start, 0), min(end, num_beats - 1)))
    for override in plan.raw["local_rule_overrides"]:
        start, end = int(override["start_step"]), int(override["end_step"])
        if end < start:
            start, end = end, start
        scales = {
            key: float(override[key])
            for key in OVERRIDE_KEYS
            if override.get(key) is not None
        }
        if any(value < 0 for value in scales.values()):
            raise ValueError("Rule override scales must be non-negative.")
        plan.overrides.append((max(start, 0), min(end, num_beats - 1), scales))
    return plan


def merge_constraints(base: dict | None, patch: dict | None) -> dict:
    """Combine two constraint dicts; later pins replace earlier ones per step/voice."""
    base = base or {}
    patch = patch or {}
    pins: dict[tuple[int, str], dict] = {}
    for source in (base, patch):
        for pin in source.get("pinned_notes") or []:
            pins[(int(pin["step"]), str(pin["voice"]))] = {
                "step": int(pin["step"]),
                "voice": str(pin["voice"]),
                "midi": int(pin["midi"]),
            }
    locks = {
        (str(lock["voice"]), int(lock["start_step"]), int(lock["end_step"])): {
            "voice": str(lock["voice"]),
            "start_step": int(lock["start_step"]),
            "end_step": int(lock["end_step"]),
        }
        for source in (base, patch)
        for lock in (source.get("voice_locks") or [])
    }
    overrides = {
        (int(item["start_step"]), int(item["end_step"])): dict(item)
        for source in (base, patch)
        for item in (source.get("local_rule_overrides") or [])
    }
    return {
        "pinned_notes": list(pins.values()),
        "voice_locks": list(locks.values()),
        "local_rule_overrides": list(overrides.values()),
    }


def scaled_rule_cost(
    cost: float,
    soft_violations: list[str],
    override: dict[str, float] | None,
) -> float:
    """Re-weight a step's soft-rule cost using local per-rule multipliers."""
    if not override or not soft_violations:
        return cost
    multipliers = [
        float(override.get(RULE_SCALE_KEYS.get(rule, ""), 1.0))
        for rule in soft_violations
    ]
    if math.isinf(cost):
        return 0.0 if all(m == 0.0 for m in multipliers) else cost
    weights = [SOFT_WEIGHTS.get(rule, 1.0) for rule in soft_violations]
    total = sum(weights)
    if total <= 0:
        return cost
    return cost * sum(w * m for w, m in zip(weights, multipliers)) / total


def allowed_rules(override: dict[str, float] | None) -> set[str]:
    """Soft rules the musician has fully allowed (multiplier 0) for a phrase."""
    if not override:
        return set()
    return {
        rule
        for rule, key in RULE_SCALE_KEYS.items()
        if key in override and float(override[key]) == 0.0
    }


def hard_reason(
    voice: str,
    midi: int,
    violations: list[str],
    ensemble_profile: str,
) -> str:
    who = voice_label(voice, ensemble_profile)
    note = pitch_name(midi)
    if "voice_range" in violations:
        return (
            f"{note} sits outside the comfortable range of the {who}, "
            "so it cannot be held here."
        )
    if "voice_crossing" in violations:
        return (
            f"holding {note} in the {who} would make it cross a neighbouring voice, "
            "and no way of re-voicing the other parts avoids that."
        )
    if "chord_membership" in violations:
        return (
            f"{note} is not one of the notes of the harmony on this beat, "
            "so the other voices cannot build a valid chord around it."
        )
    return (
        f"{note} in the {who} cannot be combined with the pinned notes on this beat "
        "without breaking the basic voicing rules."
    )


def constrain_pool(
    *,
    step: int,
    pool: list[dict[str, int]],
    original: dict[str, int],
    required: dict[str, int],
    sources: dict[str, str],
    voice_names: tuple[str, ...],
    chord_ctx: dict | None,
    mode: str,
    penalty_weight: float,
    adaptive_tau: float,
    range_profile: str,
    ensemble_profile: str = "choir_satb",
) -> tuple[list[dict[str, int]], dict]:
    """Restrict ``pool`` to chords holding ``required`` pitches.

    Returns ``(candidates, report)``.  When no hard-valid chord can hold every
    required pitch, the original pool is returned unchanged and the report
    explains, in musical terms, why the constraint was declined.
    """
    def is_valid(candidate: dict[str, int]) -> bool:
        result = evaluate_general_state(
            candidate,
            voice_names,
            mode=mode,
            chord_ctx=chord_ctx,
            penalty_weight=penalty_weight,
            adaptive_tau=adaptive_tau,
            range_profile=range_profile,
        )
        return not result.hard_violations

    matching = [
        chord for chord in pool if all(chord[v] == m for v, m in required.items())
    ]
    seen = {tuple(chord[v] for v in voice_names) for chord in matching}
    free = [voice for voice in voice_names if voice not in required]
    seeds = [original, *pool[:12]]
    candidates = list(matching)
    for seed in seeds:
        base = {**seed, **required}
        for offsets in itertools.product(range(-5, 6), repeat=len(free)):
            candidate = dict(base)
            for voice, offset in zip(free, offsets):
                candidate[voice] = int(base[voice]) + offset
            key = tuple(candidate[v] for v in voice_names)
            if key in seen:
                continue
            seen.add(key)
            candidates.append(candidate)
    valid = [candidate for candidate in candidates if is_valid(candidate)]
    report = {
        "step": step,
        "required": {voice: int(midi) for voice, midi in required.items()},
        "sources": dict(sources),
    }
    if not valid:
        violations: list[str] = []
        probe = {**original, **required}
        probe_result = evaluate_general_state(
            probe,
            voice_names,
            mode=mode,
            chord_ctx=chord_ctx,
            penalty_weight=penalty_weight,
            adaptive_tau=adaptive_tau,
            range_profile=range_profile,
        )
        violations = list(probe_result.hard_violations)
        voice = next(iter(required))
        pinned_voice = next(
            (v for v, s in sources.items() if s == "pin"),
            voice,
        )
        report.update(
            status="rejected",
            reason=hard_reason(
                pinned_voice,
                required[pinned_voice],
                violations,
                ensemble_profile,
            ),
            adjusted_voices=[],
        )
        return pool, report

    def distance(candidate: dict[str, int]) -> float:
        total = sum(abs(candidate[v] - original[v]) for v in voice_names)
        moved = sum(candidate[v] != original[v] for v in voice_names)
        return total + 0.5 * moved

    valid.sort(key=lambda c: (distance(c), tuple(c[v] for v in voice_names)))
    from_pool = [chord for chord in valid if chord in matching]
    extras = [chord for chord in valid if chord not in matching]
    kept = (from_pool + extras)[:_MAX_CONSTRAINED_CANDIDATES]
    report.update(status="applied", reason="")
    return kept, report


def constrain_steps(
    steps: list,
    constraints: dict | None,
    voice_names: tuple[str, ...] = ("S", "A", "T", "B"),
    ensemble_profile: str = "choir_satb",
) -> tuple[list, list[dict]]:
    """Apply pins and voice locks to generation lattices (``StepInput`` rows).

    Candidates that do not hold the required pitches are removed; if none
    remain, hard-valid chords are synthesized by re-voicing the model's own
    candidates around the pin.  A pin that cannot be made hard-valid is
    declined (the lattice is left unchanged) and reported with a musical reason.
    ``local_rule_overrides`` only apply to score audits, so they are ignored here.
    """
    from .dp_decoder import StepInput, _is_hard_valid  # local import: avoids cycles

    plan = build_constraint_plan(constraints, voice_names, len(steps))
    if plan.empty:
        return steps, []
    reports: list[dict] = []
    constrained = []
    for index, step in enumerate(steps):
        if not step.candidates:
            constrained.append(step)
            continue
        top = max(step.candidates, key=lambda item: item[1])[0]
        required, sources = plan.required_for(index, top)
        if not required:
            constrained.append(step)
            continue
        matching = [
            (chord, probability)
            for chord, probability in step.candidates
            if all(chord[v] == m for v, m in required.items())
            and _is_hard_valid(chord, step.chord_ctx)
        ]
        if not matching:
            for chord, probability in step.candidates:
                forced = {**chord, **required}
                if _is_hard_valid(forced, step.chord_ctx):
                    matching.append((forced, max(float(probability), 1e-6) * 1e-2))
        report = {
            "step": index,
            "required": dict(required),
            "sources": dict(sources),
        }
        if matching:
            constrained.append(
                StepInput(
                    candidates=matching,
                    uncertainty=step.uncertainty,
                    chord_ctx=step.chord_ctx,
                )
            )
            report.update(status="applied", reason="")
        else:
            constrained.append(step)
            pinned = next((v for v, s in sources.items() if s == "pin"), next(iter(required)))
            probe = {**top, **required}
            from ..rules.state_rules import (
                check_voice_crossing,
                check_voice_range,
            )

            violations = []
            if not check_voice_range(probe):
                violations.append("voice_range")
            if not check_voice_crossing(probe):
                violations.append("voice_crossing")
            report.update(
                status="rejected",
                reason=hard_reason(pinned, required[pinned], violations, ensemble_profile),
            )
        reports.append(report)
    return constrained, reports
