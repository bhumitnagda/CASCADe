"""Audit score plausibility and repair flagged beats with anchored Viterbi search."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from statistics import median
from typing import Protocol

import torch
from torch import Tensor

from ..data.score_adapter import AdaptedScore
from ..model.music_model import (
    SATBTransformer,
    load_satb_model,
    midi_to_token,
    token_to_midi,
)
from ..model.uncertainty import top2_margin_uncertainty
from ..rules.evaluator import EvalResult
from ..rules.general_rules import (
    DEFAULT_ADAPTIVE_TAU,
    DEFAULT_PENALTY_WEIGHT,
    KEYBOARD_MIDI_RANGE,
    SUPPORTED_VOICES,
    evaluate_general_state,
    evaluate_general_step,
)
from ..rules.state_rules import SATB_RANGES
from .constraints import (
    allowed_rules,
    build_constraint_plan,
    constrain_pool,
    scaled_rule_cost,
)


_BADGE_COLORS = {
    "clean": "#81C995",
    "expressive_liberty": "#FDD663",
    "rule_slip": "#F28B82",
    "critical_error": "#F28B82",
}
_VOICE_LABELS = {
    "S": "Soprano",
    "A": "Alto",
    "T": "Tenor",
    "B": "Bass",
}
_FRIENDLY_RULES = {
    "voice_range": "vocal range",
    "voice_crossing": "voice crossing",
    "chord_membership": "chord membership",
    "out_of_key_accidental": "an out-of-key accidental",
    "parallel_fifths": "parallel fifths",
    "parallel_octaves": "parallel octaves",
    "exposed_fifths_octaves": "exposed fifths or octaves",
    "melodic_leap_limit": "a large melodic leap",
    "dissonance_resolution": "dissonance resolution",
    "upper_spacing": "upper-voice spacing",
}
_TRANSITION_VIOLATIONS = {
    "parallel_fifths",
    "parallel_octaves",
    "exposed_fifths_octaves",
    "melodic_leap_limit",
    "dissonance_resolution",
}
_SURPRISE_COMPARISON_EPSILON = 1e-6


class ScoreProbabilityProvider(Protocol):
    """Interface for next-chord probabilities used by audit and repair."""

    def predict_next(
        self,
        history: list[dict[str, int]],
        voice_names: tuple[str, ...],
    ) -> dict[str, Tensor]: ...


ProbabilityCallable = Callable[
    [list[dict[str, int]], tuple[str, ...]],
    dict[str, Tensor],
]


def _bounded_pitch(
    midi_pitch: int,
    voice: str,
    range_profile: str = "choir",
) -> int:
    low, high = (
        KEYBOARD_MIDI_RANGE
        if range_profile == "instrument"
        else SATB_RANGES[voice]
    )
    return max(low, min(high, int(midi_pitch)))


def _score_voice_range(
    voice: str,
    voice_names: tuple[str, ...],
    range_profile: str,
) -> tuple[int, int]:
    if len(voice_names) < 4 or range_profile == "instrument":
        return KEYBOARD_MIDI_RANGE
    return SATB_RANGES[voice]


def pad_chord_to_satb(
    chord: dict[str, int],
    voice_names: tuple[str, ...],
    range_profile: str = "choir",
) -> dict[str, int]:
    """Add smoothly interpolated inner voices for a four-part model context."""
    if voice_names not in SUPPORTED_VOICES:
        raise ValueError(f"Unsupported voice_names: {voice_names}")
    result = {voice: int(chord[voice]) for voice in voice_names}
    if voice_names == ("S", "B"):
        soprano = result["S"]
        bass = result["B"]
        result["A"] = round(soprano + (bass - soprano) / 3.0)
        result["T"] = round(soprano + 2.0 * (bass - soprano) / 3.0)
    elif voice_names == ("S", "A", "B"):
        result["T"] = round((result["A"] + result["B"]) / 2.0)

    bounded = {
        voice: _bounded_pitch(result[voice], voice, range_profile)
        for voice in ("S", "A", "T", "B")
    }
    for index, voice in enumerate(("A", "T", "B"), start=1):
        upper_voice = ("S", "A", "T", "B")[index - 1]
        bounded[voice] = min(bounded[voice], bounded[upper_voice])
    return bounded


class TransformerScoreProbabilityProvider:
    """Produce next-token probabilities from the SATB Transformer."""

    def __init__(self, model: SATBTransformer | None = None) -> None:
        self.model = model if model is not None else load_satb_model()

    def predict_next(
        self,
        history: list[dict[str, int]],
        voice_names: tuple[str, ...],
        range_profile: str = "choir",
    ) -> dict[str, Tensor]:
        if voice_names not in SUPPORTED_VOICES:
            raise ValueError(f"Unsupported voice_names: {voice_names}")
        model = self.model
        device = next(model.parameters()).device
        context_limit = max(0, model.max_len - 1)
        recent_history = history[-context_limit:] if context_limit else []
        tokens = torch.zeros(
            (1, len(recent_history) + 1, 4),
            dtype=torch.long,
            device=device,
        )
        voices = ("S", "A", "T", "B")
        for time_index, historical_chord in enumerate(recent_history, start=1):
            satb_chord = pad_chord_to_satb(
                historical_chord,
                voice_names,
                range_profile,
            )
            for voice_index, voice in enumerate(voices):
                tokens[0, time_index, voice_index] = midi_to_token(satb_chord[voice])

        was_training = model.training
        model.eval()
        try:
            with torch.no_grad():
                logits, _ = model(tokens)
                return {
                    voice: torch.softmax(logits[voice][0, -1], dim=-1).detach().cpu()
                    for voice in voices
                }
        finally:
            model.train(was_training)


class _CallableScoreProbabilityProvider:
    def __init__(self, scorer: ProbabilityCallable) -> None:
        self.scorer = scorer

    def predict_next(
        self,
        history: list[dict[str, int]],
        voice_names: tuple[str, ...],
    ) -> dict[str, Tensor]:
        return self.scorer(history, voice_names)


def _probability_provider(
    model: SATBTransformer | ScoreProbabilityProvider | ProbabilityCallable | None,
) -> ScoreProbabilityProvider:
    if model is None:
        return TransformerScoreProbabilityProvider()
    if isinstance(model, SATBTransformer):
        return TransformerScoreProbabilityProvider(model)
    predict_next = getattr(model, "predict_next", None)
    if callable(predict_next):
        return model
    if callable(model):
        return _CallableScoreProbabilityProvider(model)
    raise TypeError("model must be an SATBTransformer, probability provider, or callable")


def _normalize_probabilities(
    probabilities: dict[str, Tensor],
    voice_names: tuple[str, ...],
) -> dict[str, Tensor]:
    normalized: dict[str, Tensor] = {}
    for voice in voice_names:
        if voice not in probabilities:
            raise ValueError(f"probability provider omitted active voice {voice}")
        values = (
            probabilities[voice]
            .detach()
            .to(dtype=torch.float64, device="cpu")
            .reshape(-1)
        )
        values = torch.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
        if values.numel() <= 1:
            raise ValueError(f"{voice} probability tensor must include pitch tokens")
        total = float(values.sum().item())
        if total <= 0.0:
            values = torch.full_like(values, 1.0 / values.numel())
        else:
            values = values / total
        normalized[voice] = values
    return normalized


def _predict_probabilities(
    provider: ScoreProbabilityProvider,
    history: list[dict[str, int]],
    voice_names: tuple[str, ...],
    range_profile: str,
) -> dict[str, Tensor]:
    if isinstance(provider, TransformerScoreProbabilityProvider):
        probabilities = provider.predict_next(history, voice_names, range_profile)
    else:
        probabilities = provider.predict_next(history, voice_names)
    return _normalize_probabilities(
        probabilities,
        voice_names,
    )


def _chord_nll(
    probabilities: dict[str, Tensor],
    chord: dict[str, int],
    voice_names: tuple[str, ...],
) -> tuple[float, float]:
    losses = []
    for voice in voice_names:
        token = midi_to_token(chord[voice])
        if token >= probabilities[voice].numel():
            raise ValueError(f"{voice} probability tensor does not contain MIDI {chord[voice]}")
        probability = max(float(probabilities[voice][token].item()), 1e-12)
        losses.append(-math.log(probability))
    return sum(losses), sum(losses) / len(voice_names)


def _mean_margin_uncertainty(
    probabilities: dict[str, Tensor],
    voice_names: tuple[str, ...],
) -> float:
    return sum(top2_margin_uncertainty(probabilities[voice]) for voice in voice_names) / len(
        voice_names
    )


def _chord_tuple(chord: dict[str, int], voice_names: tuple[str, ...]) -> tuple[int, ...]:
    return tuple(int(chord[voice]) for voice in voice_names)


def _pitch_fidelity_distance(
    candidate: dict[str, int],
    original: dict[str, int],
    voice_names: tuple[str, ...],
) -> float:
    distance = sum(abs(candidate[voice] - original[voice]) for voice in voice_names)
    changed_voice_count = sum(candidate[voice] != original[voice] for voice in voice_names)
    return float(distance + 0.5 * changed_voice_count)


def _clamped_chord(
    chord: dict[str, int],
    voice_names: tuple[str, ...],
    range_profile: str,
) -> dict[str, int]:
    result: dict[str, int] = {}
    for voice in voice_names:
        low, high = _score_voice_range(voice, voice_names, range_profile)
        result[voice] = max(low, min(high, int(chord[voice])))
    for index in range(1, len(voice_names)):
        upper = voice_names[index - 1]
        lower = voice_names[index]
        result[lower] = min(result[lower], result[upper])
    return result


def _joint_top_k_voicings(
    probabilities: dict[str, Tensor],
    voice_names: tuple[str, ...],
    top_k: int,
) -> list[dict[str, int]]:
    voice_options: list[list[tuple[int, float]]] = []
    for voice in voice_names:
        values = probabilities[voice][1:]
        count = min(4, values.numel())
        top_values, top_indices = torch.topk(values, k=count)
        voice_options.append(
            [
                (token_to_midi(int(index.item()) + 1), float(probability.item()))
                for probability, index in zip(top_values, top_indices)
            ]
        )

    voicings: list[tuple[float, dict[str, int]]] = []
    for choices in itertools.product(*voice_options):
        chord = {
            voice: choice[0]
            for voice, choice in zip(voice_names, choices)
        }
        probability = math.prod(choice[1] for choice in choices)
        voicings.append((probability, chord))
    voicings.sort(key=lambda item: (-item[0], _chord_tuple(item[1], voice_names)))
    return [chord for _, chord in voicings[:top_k]]


def _candidate_pool(
    original: dict[str, int],
    voice_names: tuple[str, ...],
    probabilities: dict[str, Tensor],
    chord_ctx: dict | None,
    mode: str,
    penalty_weight: float,
    adaptive_tau: float,
    top_k: int,
    range_profile: str,
) -> tuple[list[dict[str, int]], bool]:
    candidates: list[dict[str, int]] = []
    seen: set[tuple[int, ...]] = set()

    def add(candidate: dict[str, int]) -> None:
        normalized = {voice: int(candidate[voice]) for voice in voice_names}
        key_value = _chord_tuple(normalized, voice_names)
        if key_value not in seen:
            seen.add(key_value)
            candidates.append(normalized)

    add(original)
    for voice in voice_names:
        for offset in (-2, -1, 1, 2):
            changed = dict(original)
            changed[voice] += offset
            add(changed)
        low, high = _score_voice_range(voice, voice_names, range_profile)
        if original[voice] < low or original[voice] > high:
            for offset in (-12, 12):
                changed = dict(original)
                changed[voice] += offset
                add(changed)

    for upper, lower in zip(voice_names, voice_names[1:]):
        if original[upper] < original[lower]:
            swapped = dict(original)
            swapped[upper], swapped[lower] = swapped[lower], swapped[upper]
            add(swapped)

    add(_clamped_chord(original, voice_names, range_profile))
    for candidate in _joint_top_k_voicings(probabilities, voice_names, top_k):
        add(candidate)

    hard_valid: list[dict[str, int]] = []
    for candidate in candidates:
        result = evaluate_general_state(
            candidate,
            voice_names,
            mode=mode,
            chord_ctx=chord_ctx,
            penalty_weight=penalty_weight,
            adaptive_tau=adaptive_tau,
            range_profile=range_profile,
        )
        if not result.hard_violations:
            hard_valid.append(candidate)
    if hard_valid:
        return hard_valid, False
    return [_clamped_chord(original, voice_names, range_profile)], True


def _classify_beat(
    result: EvalResult,
    input_nll: float,
    surprise_threshold: float,
) -> str:
    if result.hard_violations:
        return "critical_error"
    if not result.soft_violations:
        return "clean"
    if input_nll <= surprise_threshold:
        return "expressive_liberty"
    return "rule_slip"


def _reclassify_audit(audit: _AuditRow, surprise_threshold: float) -> None:
    audit.quadrant = _classify_beat(
        EvalResult(
            cost=0.0,
            hard_violations=audit.hard_violations,
            soft_violations=audit.soft_violations,
        ),
        audit.input_nll,
        surprise_threshold,
    )


def _surprise_threshold_for_score(
    input_nlls: list[float],
    configured_threshold: float,
    voice_names: tuple[str, ...],
) -> float:
    if not input_nlls:
        return configured_threshold

    ordered = sorted(input_nlls)

    def percentile(fraction: float) -> float:
        position = (len(ordered) - 1) * fraction
        lower = math.floor(position)
        upper = math.ceil(position)
        weight = position - lower
        return ordered[lower] * (1.0 - weight) + ordered[upper] * weight

    interquartile_range = percentile(0.75) - percentile(0.25)
    median_nll = median(ordered)
    if len(voice_names) == 4 and median_nll <= 2.5:
        return configured_threshold
    relative_threshold = median_nll + 1.5 * interquartile_range
    return max(configured_threshold, relative_threshold)


def _rule_result(
    beats: list[dict],
    index: int,
    chord: dict[str, int],
    previous_chord: dict[str, int] | None,
    voice_names: tuple[str, ...],
    mode: str,
    uncertainty: float,
    penalty_weight: float,
    adaptive_tau: float,
    range_profile: str,
) -> EvalResult:
    context = beats[index].get("chord_ctx")
    if index == 0 or bool(beats[index].get("is_phrase_break", False)):
        return evaluate_general_state(
            chord,
            voice_names,
            mode=mode,
            uncertainty=uncertainty,
            chord_ctx=context,
            penalty_weight=penalty_weight,
            adaptive_tau=adaptive_tau,
            range_profile=range_profile,
        )
    if previous_chord is None:
        raise ValueError("A transition requires a previous chord")
    return evaluate_general_step(
        previous_chord,
        chord,
        voice_names,
        mode=mode,
        uncertainty=uncertainty,
        chord_ctx=context,
        penalty_weight=penalty_weight,
        adaptive_tau=adaptive_tau,
        range_profile=range_profile,
    )


@dataclass
class _AuditRow:
    input_nll: float
    uncertainty: float
    quadrant: str
    hard_violations: list[str]
    soft_violations: list[str]
    probabilities: dict[str, Tensor]
    incoming_transition_violations: list[str] = field(default_factory=list)
    outgoing_transition_violations: list[str] = field(default_factory=list)
    transition_attribution: str | None = None


@dataclass
class _BeamState:
    total_cost: float
    chords: list[dict[str, int]]
    step_nlls: list[float]
    uncertainties: list[float]
    evaluations: list[EvalResult]
    model_history: list[dict[str, int]]


def _json_safe(value: object) -> object:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _changed_voice_rows(
    original: dict[str, int],
    repaired: dict[str, int],
    voice_names: tuple[str, ...],
) -> list[dict[str, int]]:
    return [
        {
            "voice": voice,
            "from_midi": int(original[voice]),
            "to_midi": int(repaired[voice]),
            "semitone_delta": int(repaired[voice] - original[voice]),
        }
        for voice in voice_names
        if original[voice] != repaired[voice]
    ]


def _audit_explanation(
    beat: dict,
    quadrant: str,
    rules_triggered: list[str],
    changed_voices: list[dict[str, int]],
) -> str:
    location = f"Measure {beat.get('measure', 1)}, Beat {beat.get('beat', 1)}"
    if not changed_voices:
        if quadrant == "expressive_liberty":
            return f"{location}: Kept your original chord; this soft rule break was treated as expressive liberty."
        return f"{location}: Kept your original chord because no lower-impact valid repair was found."

    changes = []
    for changed in changed_voices:
        voice = _VOICE_LABELS[changed["voice"]]
        delta = changed["semitone_delta"]
        direction = "up" if delta > 0 else "down"
        changes.append(f"moved {voice} {direction} {abs(delta)} semitone{'s' if abs(delta) != 1 else ''}")
    rule_names = [_FRIENDLY_RULES.get(rule, rule.replace("_", " ")) for rule in rules_triggered]
    explanation = f"{location}: {' and '.join(changes)}"
    if rule_names:
        explanation += f" to address {', '.join(rule_names)}"
    if len(changed_voices) < len(beat["chord"]):
        retained = [
            _VOICE_LABELS[voice]
            for voice in beat["chord"]
            if voice not in {row["voice"] for row in changed_voices}
        ]
        explanation += f" while keeping your {' and '.join(retained)} intact"
    return explanation + "."


def _make_audit_card(
    beat: dict,
    audit: _AuditRow,
    original: dict[str, int],
    repaired: dict[str, int],
    voice_names: tuple[str, ...],
) -> dict:
    quadrant = audit.quadrant
    rules_triggered = list(dict.fromkeys([*audit.hard_violations, *audit.soft_violations]))
    changed_voices = _changed_voice_rows(original, repaired, voice_names)
    return {
        "step": int(beat.get("step", 0)),
        "measure": int(beat.get("measure", 1)),
        "beat": float(beat.get("beat", 1.0)),
        "quadrant": quadrant,
        "badge_color": _BADGE_COLORS[quadrant],
        "rules_triggered": rules_triggered,
        "input_nll": audit.input_nll,
        "uncertainty": audit.uncertainty,
        "incoming_transition_violations": list(
            audit.incoming_transition_violations
        ),
        "outgoing_transition_violations": list(
            audit.outgoing_transition_violations
        ),
        "transition_attribution": audit.transition_attribution,
        "original_chord": dict(original),
        "repaired_chord": dict(repaired),
        "changed_voices": changed_voices,
        "suggested_fix": quadrant in {"rule_slip", "critical_error"},
        "explanation": _audit_explanation(
            beat,
            quadrant,
            rules_triggered,
            changed_voices,
        ),
    }


def repair_score(
    adapted: AdaptedScore,
    model: SATBTransformer | ScoreProbabilityProvider | ProbabilityCallable | None = None,
    *,
    mode: str = "adaptive",
    gamma: float = 1.5,
    surprise_threshold: float = 2.6,
    beam_width: int = 16,
    top_k: int = 8,
    penalty_weight: float | None = None,
    adaptive_tau: float | None = None,
    constraints: dict | None = None,
    ensemble_profile: str = "choir_satb",
) -> dict:
    """Audit and minimally repair a score; a model/provider may be injected.

    ``constraints`` is an optional ``UserConstraintPatch`` dictionary with
    ``pinned_notes``, ``voice_locks`` and ``local_rule_overrides``.  Hard
    structural rules are always enforced; a pin that cannot satisfy them is
    declined and explained in ``constraint_report``.
    """
    voice_names = adapted.voice_names
    range_profile = adapted.range_profile
    if voice_names not in SUPPORTED_VOICES:
        raise ValueError(f"Unsupported voice_names: {voice_names}")
    if range_profile not in {"choir", "instrument"}:
        raise ValueError(f"Unsupported range_profile: {range_profile}")
    if beam_width < 1:
        raise ValueError("beam_width must be at least one")
    if top_k < 1:
        raise ValueError("top_k must be at least one")
    if gamma < 0:
        raise ValueError("gamma must be non-negative")
    if surprise_threshold < 0:
        raise ValueError("surprise_threshold must be non-negative")

    effective_penalty = (
        DEFAULT_PENALTY_WEIGHT if penalty_weight is None else penalty_weight
    )
    effective_tau = DEFAULT_ADAPTIVE_TAU if adaptive_tau is None else adaptive_tau
    provider = _probability_provider(model)
    beats = adapted.beats
    plan = build_constraint_plan(constraints, voice_names, len(beats))
    original_chords = [
        {voice: int(beat["chord"][voice]) for voice in voice_names}
        for beat in beats
    ]

    audits: list[_AuditRow] = []
    original_history: list[dict[str, int]] = []
    for index, (beat, chord) in enumerate(zip(beats, original_chords)):
        if index == 0 or bool(beat.get("is_phrase_break", False)):
            original_history = []
        probabilities = _predict_probabilities(
            provider,
            original_history,
            voice_names,
            range_profile,
        )
        _, normalized_nll = _chord_nll(probabilities, chord, voice_names)
        uncertainty = _mean_margin_uncertainty(probabilities, voice_names)
        result = _rule_result(
            beats,
            index,
            chord,
            original_chords[index - 1] if index > 0 else None,
            voice_names,
            mode,
            uncertainty,
            effective_penalty,
            effective_tau,
            range_profile,
        )
        audits.append(
            _AuditRow(
                input_nll=normalized_nll,
                uncertainty=uncertainty,
                quadrant=_classify_beat(result, normalized_nll, surprise_threshold),
                hard_violations=list(result.hard_violations),
                soft_violations=list(result.soft_violations),
                probabilities=probabilities,
                incoming_transition_violations=(
                    [
                        violation
                        for violation in result.soft_violations
                        if violation in _TRANSITION_VIOLATIONS
                    ]
                    if index > 0
                    and not bool(beat.get("is_phrase_break", False))
                    else []
                ),
            )
        )
        original_history.append(chord)

    effective_surprise_threshold = _surprise_threshold_for_score(
        [audit.input_nll for audit in audits],
        surprise_threshold,
        voice_names,
    )
    if effective_surprise_threshold != surprise_threshold:
        for audit in audits:
            _reclassify_audit(audit, effective_surprise_threshold)

    for index in range(len(beats) - 1):
        next_index = index + 1
        if bool(beats[next_index].get("is_phrase_break", False)):
            continue
        outgoing_result = evaluate_general_step(
            original_chords[index],
            original_chords[next_index],
            voice_names,
            mode=mode,
            uncertainty=audits[next_index].uncertainty,
            chord_ctx=beats[next_index].get("chord_ctx"),
            penalty_weight=effective_penalty,
            adaptive_tau=effective_tau,
            range_profile=range_profile,
        )
        outgoing_violations = [
            violation
            for violation in outgoing_result.soft_violations
            if violation in _TRANSITION_VIOLATIONS
        ]
        if not outgoing_violations:
            continue
        audits[index].outgoing_transition_violations = outgoing_violations
        if (
            audits[index].input_nll
            <= audits[next_index].input_nll + _SURPRISE_COMPARISON_EPSILON
        ):
            audits[next_index].transition_attribution = "incoming"
            continue

        audits[index].soft_violations = list(
            dict.fromkeys(
                [*audits[index].soft_violations, *outgoing_violations]
            )
        )
        audits[index].transition_attribution = "outgoing"
        _reclassify_audit(audits[index], effective_surprise_threshold)

        audits[next_index].soft_violations = [
            violation
            for violation in audits[next_index].soft_violations
            if violation not in outgoing_violations
        ]
        audits[next_index].incoming_transition_violations = [
            violation
            for violation in audits[next_index].incoming_transition_violations
            if violation not in outgoing_violations
        ]
        audits[next_index].transition_attribution = "attributed_to_predecessor"
        _reclassify_audit(audits[next_index], effective_surprise_threshold)

    for index, audit in enumerate(audits):
        permitted = allowed_rules(plan.override_for(index))
        if not permitted:
            continue
        kept = [rule for rule in audit.soft_violations if rule not in permitted]
        if len(kept) != len(audit.soft_violations):
            audit.soft_violations = kept
            audit.incoming_transition_violations = [
                rule for rule in audit.incoming_transition_violations
                if rule not in permitted
            ]
            audit.outgoing_transition_violations = [
                rule for rule in audit.outgoing_transition_violations
                if rule not in permitted
            ]
            _reclassify_audit(audit, effective_surprise_threshold)

    candidate_pools: list[list[dict[str, int]]] = []
    constraint_reports: list[dict] = []
    fallback_steps: set[int] = set()
    transition_unlocked_steps: set[int] = set()
    for index, (beat, audit) in enumerate(zip(beats, audits)):
        if audit.quadrant not in {"rule_slip", "critical_error"}:
            continue
        if not (
            audit.incoming_transition_violations
            or audit.outgoing_transition_violations
        ):
            continue
        transition_unlocked_steps.add(index)
        if index > 0 and not bool(beat.get("is_phrase_break", False)):
            transition_unlocked_steps.add(index - 1)

    constrained_steps = plan.constrained_steps()
    for index, (beat, original, audit) in enumerate(zip(beats, original_chords, audits)):
        required, sources = plan.required_for(index, original)
        needs_pool = any(original[voice] != midi for voice, midi in required.items())
        if not needs_pool and index not in transition_unlocked_steps and (
            audit.quadrant == "clean"
            or (mode == "adaptive" and audit.quadrant == "expressive_liberty")
        ):
            candidate_pools.append([original])
            if index in constrained_steps and required:
                constraint_reports.append(
                    {
                        "step": index,
                        "required": dict(required),
                        "sources": dict(sources),
                        "status": "applied",
                        "reason": "",
                    }
                )
            continue
        candidates, used_fallback = _candidate_pool(
            original,
            voice_names,
            audit.probabilities,
            beat.get("chord_ctx"),
            mode,
            effective_penalty,
            effective_tau,
            top_k,
            range_profile,
        )
        if required and not used_fallback:
            candidates, report = constrain_pool(
                step=index,
                pool=candidates,
                original=original,
                required=required,
                sources=sources,
                voice_names=voice_names,
                chord_ctx=beat.get("chord_ctx"),
                mode=mode,
                penalty_weight=effective_penalty,
                adaptive_tau=effective_tau,
                range_profile=range_profile,
                ensemble_profile=ensemble_profile,
            )
            constraint_reports.append(report)
        candidate_pools.append(candidates)
        if used_fallback:
            fallback_steps.add(index)

    beam: list[_BeamState] = []
    feasible = True
    for index, beat in enumerate(beats):
        expanded: list[_BeamState] = []
        phrase_break = index == 0 or bool(beat.get("is_phrase_break", False))
        previous_states: list[_BeamState | None] = [None] if index == 0 else beam
        for previous_state in previous_states:
            if previous_state is None:
                cumulative_cost = 0.0
                path_chords: list[dict[str, int]] = []
                path_nlls: list[float] = []
                path_uncertainties: list[float] = []
                path_evaluations: list[EvalResult] = []
                model_history: list[dict[str, int]] = []
            else:
                cumulative_cost = previous_state.total_cost
                path_chords = previous_state.chords
                path_nlls = previous_state.step_nlls
                path_uncertainties = previous_state.uncertainties
                path_evaluations = previous_state.evaluations
                model_history = (
                    []
                    if phrase_break
                    else previous_state.model_history
                )

            probabilities = _predict_probabilities(
                provider,
                model_history,
                voice_names,
                range_profile,
            )
            current_uncertainty = _mean_margin_uncertainty(probabilities, voice_names)
            previous_chord = path_chords[-1] if path_chords else None
            for candidate in candidate_pools[index]:
                result = _rule_result(
                    beats,
                    index,
                    candidate,
                    previous_chord,
                    voice_names,
                    mode,
                    current_uncertainty,
                    effective_penalty,
                    effective_tau,
                    range_profile,
                )
                if result.hard_violations and index not in fallback_steps:
                    continue
                nll_sum, normalized_nll = _chord_nll(
                    probabilities,
                    candidate,
                    voice_names,
                )
                step_override = plan.override_for(index)
                rule_cost = scaled_rule_cost(
                    result.cost,
                    result.soft_violations,
                    step_override,
                )
                if not math.isfinite(rule_cost):
                    continue
                fidelity_scale = (
                    float(step_override.get("fidelity_scale", 1.0))
                    if step_override
                    else 1.0
                )
                fidelity_cost = gamma * fidelity_scale * _pitch_fidelity_distance(
                    candidate,
                    original_chords[index],
                    voice_names,
                )
                step_cost = nll_sum + rule_cost + fidelity_cost
                expanded.append(
                    _BeamState(
                        total_cost=cumulative_cost + step_cost,
                        chords=[*path_chords, candidate],
                        step_nlls=[*path_nlls, normalized_nll],
                        uncertainties=[*path_uncertainties, current_uncertainty],
                        evaluations=[*path_evaluations, result],
                        model_history=[*model_history, candidate],
                    )
                )

        if not expanded:
            feasible = False
            source_state = beam[0] if beam else None
            prior_chords = source_state.chords if source_state else []
            fallback_chord = (
                _clamped_chord(original_chords[index], voice_names, range_profile)
                if index in fallback_steps or not candidate_pools[index]
                else min(
                    candidate_pools[index],
                    key=lambda chord: _pitch_fidelity_distance(
                        chord,
                        original_chords[index],
                        voice_names,
                    ),
                )
            )
            history = (
                []
                if phrase_break
                else (source_state.model_history if source_state else [])
            )
            probabilities = _predict_probabilities(
                provider,
                history,
                voice_names,
                range_profile,
            )
            nll_sum, normalized_nll = _chord_nll(
                probabilities,
                fallback_chord,
                voice_names,
            )
            uncertainty = _mean_margin_uncertainty(probabilities, voice_names)
            previous_chord = prior_chords[-1] if prior_chords else None
            result = _rule_result(
                beats,
                index,
                fallback_chord,
                previous_chord,
                voice_names,
                mode,
                uncertainty,
                effective_penalty,
                effective_tau,
                range_profile,
            )
            result = EvalResult(
                cost=result.cost if math.isfinite(result.cost) else 0.0,
                hard_violations=result.hard_violations,
                soft_violations=result.soft_violations,
            )
            expanded = [
                _BeamState(
                    total_cost=(source_state.total_cost if source_state else 0.0)
                    + nll_sum
                    + result.cost
                    + gamma
                    * _pitch_fidelity_distance(
                        fallback_chord,
                        original_chords[index],
                        voice_names,
                    ),
                    chords=[*prior_chords, fallback_chord],
                    step_nlls=[
                        *(source_state.step_nlls if source_state else []),
                        normalized_nll,
                    ],
                    uncertainties=[
                        *(source_state.uncertainties if source_state else []),
                        uncertainty,
                    ],
                    evaluations=[
                        *(source_state.evaluations if source_state else []),
                        result,
                    ],
                    model_history=[*history, fallback_chord],
                )
            ]

        beam = sorted(expanded, key=lambda node: node.total_cost)[:beam_width]

    best = beam[0] if beam else _BeamState(0.0, [], [], [], [], [])
    if len(best.chords) != len(beats):
        feasible = False
        repaired_chords = list(original_chords)
        repaired_nlls = [audit.input_nll for audit in audits]
    else:
        repaired_chords = best.chords
        repaired_nlls = best.step_nlls

    repaired_evaluations: list[EvalResult] = []
    repaired_history: list[dict[str, int]] = []
    for index, (beat, chord) in enumerate(zip(beats, repaired_chords)):
        if index == 0 or bool(beat.get("is_phrase_break", False)):
            repaired_history = []
        result = _rule_result(
            beats,
            index,
            chord,
            repaired_chords[index - 1] if index > 0 else None,
            voice_names,
            mode,
            best.uncertainties[index] if index < len(best.uncertainties) else audits[index].uncertainty,
            effective_penalty,
            effective_tau,
            range_profile,
        )
        repaired_evaluations.append(result)
        repaired_history.append(chord)
        if result.hard_violations:
            feasible = False

    changed_steps = [
        index
        for index, (original, repaired) in enumerate(zip(original_chords, repaired_chords))
        if original != repaired
    ]
    pitch_drifts = [
        sum(abs(repaired[voice] - original[voice]) for voice in voice_names)
        for original, repaired in zip(original_chords, repaired_chords)
    ]

    original_rows: list[dict] = []
    repaired_rows: list[dict] = []
    audit_cards: list[dict] = []
    for index, beat in enumerate(beats):
        audit = audits[index]
        original = original_chords[index]
        repaired = repaired_chords[index]
        changed = index in changed_steps
        common = {
            "step": int(beat.get("step", index)),
            "measure": int(beat.get("measure", 1)),
            "beat": float(beat.get("beat", 1.0)),
            "quadrant": audit.quadrant,
            "changed": changed,
            "uncertainty": audit.uncertainty,
            "input_nll": audit.input_nll,
            "repaired_nll": repaired_nlls[index] if index < len(repaired_nlls) else None,
            "pitch_drift": pitch_drifts[index],
            "incoming_transition_violations": list(
                audit.incoming_transition_violations
            ),
            "outgoing_transition_violations": list(
                audit.outgoing_transition_violations
            ),
            "transition_attribution": audit.transition_attribution,
        }
        original_rows.append(
            {
                **common,
                "chord": dict(original),
                "hard_violations": list(audit.hard_violations),
                "soft_violations": list(audit.soft_violations),
            }
        )
        repaired_rows.append(
            {
                **common,
                "chord": dict(repaired),
                "hard_violations": list(repaired_evaluations[index].hard_violations),
                "soft_violations": list(repaired_evaluations[index].soft_violations),
            }
        )
        if audit.quadrant != "clean" or changed:
            card = _make_audit_card(beat, audit, original, repaired, voice_names)
            if audit.quadrant == "clean":
                card["user_constraint"] = True
            audit_cards.append(card)

    summary = {
        "total_beats": len(beats),
        "clean_beats": sum(audit.quadrant == "clean" for audit in audits),
        "expressive_liberties": sum(
            audit.quadrant == "expressive_liberty" for audit in audits
        ),
        "rule_slips": sum(audit.quadrant == "rule_slip" for audit in audits),
        "critical_errors": sum(audit.quadrant == "critical_error" for audit in audits),
        "repaired_steps_count": len(changed_steps),
        "total_pitch_drift": sum(pitch_drifts),
        "original_soft_violations": sum(len(audit.soft_violations) for audit in audits),
        "repaired_soft_violations": sum(
            len(result.soft_violations) for result in repaired_evaluations
        ),
        "original_hard_violations": sum(len(audit.hard_violations) for audit in audits),
        "repaired_hard_violations": sum(
            len(result.hard_violations) for result in repaired_evaluations
        ),
    }
    result = {
        "score_id": adapted.score_id,
        "title": adapted.title,
        "voice_names": list(voice_names),
        "mode": mode,
        "gamma": gamma,
        "surprise_threshold": surprise_threshold,
        "effective_surprise_threshold": effective_surprise_threshold,
        "feasible": feasible,
        "original_beats": original_rows,
        "repaired_beats": repaired_rows,
        "changed_steps": changed_steps,
        "audit_cards": audit_cards,
        "summary": summary,
        "constraints": plan.raw,
        "constraint_report": constraint_reports,
    }
    return _json_safe(result)


def apply_accepted_repairs(
    original_beats: list[dict],
    repaired_beats: list[dict],
    accepted_steps: list[int] | None,
) -> list[dict[str, int]]:
    """Apply all repaired chords or only the user-accepted beat indices."""
    if len(original_beats) != len(repaired_beats):
        raise ValueError("original_beats and repaired_beats must have equal lengths")
    if accepted_steps is None:
        selected_steps = set(range(len(repaired_beats)))
    else:
        selected_steps = set(accepted_steps)
        invalid_steps = sorted(
            step for step in selected_steps if step < 0 or step >= len(repaired_beats)
        )
        if invalid_steps:
            raise ValueError(f"accepted_steps contains invalid indices: {invalid_steps}")
    result = []
    for index, (original, repaired) in enumerate(zip(original_beats, repaired_beats)):
        source = repaired if index in selected_steps else original
        chord = source.get("chord", source)
        result.append({str(voice): int(midi) for voice, midi in chord.items()})
    return result
