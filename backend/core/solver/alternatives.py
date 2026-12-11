"""K-best distinct harmonic alternatives from the Viterbi lattice.

For a selected beat (optionally a short phrase window around it) the solver
enumerates hard-valid voicings, searches the lattice with the same costs the
repair decoder uses, and then picks three audibly different continuations:

* **Smooth & Classical** - the least melodic motion across the phrase.
* **Contrary Motion / Open** - contrary outer-voice motion and wider spacing.
* **Original-Anchored / Expressive** - closest to what the composer wrote.

Every candidate passes the hard structural rules (range and voice crossing),
so alternatives can never introduce a hard violation.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

from ..analysis.musicology_explainer import (
    classify_motion,
    explain_beat,
    location_label,
    pitch_name,
    voice_label,
)
from music21 import key as m21key

from ..data.score_adapter import AdaptedScore
from ..rules.general_rules import (
    _hard_state_violations,
    evaluate_general_state,
)
from .repair_decoder import (
    _chord_nll,
    _mean_margin_uncertainty,
    _predict_probabilities,
    _probability_provider,
    _rule_result,
    _score_voice_range,
)

STYLES = {
    "smooth_classical": {
        "title": "Smooth & Classical",
        "character": "Stepwise · Settled",
    },
    "contrary_open": {
        "title": "Contrary Motion",
        "character": "Open · Spacious",
    },
    "original_anchored": {
        "title": "Original-Anchored",
        "character": "Faithful · Expressive",
    },
}
_BEAM_WIDTH = 48
_CANDIDATES_FOCUS = 70
_CANDIDATES_CONTEXT = 24
_HISTORY_CONTEXT = 24


@dataclass
class _Path:
    cost: float
    chords: list[dict[str, int]]


def _voice_options(
    voice: str,
    center: int,
    radius: int,
    voice_names: tuple[str, ...],
    range_profile: str,
    allowed_pcs: set[int] | None,
) -> list[int]:
    low, high = _score_voice_range(voice, voice_names, range_profile)
    options = []
    for midi in range(center - radius, center + radius + 1):
        if midi < low or midi > high:
            continue
        if allowed_pcs is not None and midi % 12 not in allowed_pcs and midi != center:
            continue
        options.append(midi)
    return options


def _enumerate_chords(
    center: dict[str, int],
    beat: dict,
    voice_names: tuple[str, ...],
    range_profile: str,
    radius: int,
    key_pcs: set[int] | None = None,
) -> list[dict[str, int]]:
    context = beat.get("chord_ctx") or {}
    pcs = context.get("key_scale_pcs") or context.get("allowed_pcs")
    if pcs:
        allowed = {int(value) % 12 for value in pcs}
    else:
        allowed = set(key_pcs) if key_pcs else None
    if allowed is not None:
        allowed |= {int(value) % 12 for value in center.values()}
    per_voice = [
        _voice_options(v, int(center[v]), radius, voice_names, range_profile, allowed)
        for v in voice_names
    ]
    chords = []
    for values in itertools.product(*per_voice):
        chord = dict(zip(voice_names, values))
        if not _hard_state_violations(chord, voice_names, None, False, range_profile):
            chords.append(chord)
    return chords


def _tuple(chord: dict[str, int], voice_names: tuple[str, ...]) -> tuple[int, ...]:
    return tuple(int(chord[v]) for v in voice_names)


def _melodic_motion(
    chords: list[dict[str, int]], voice_names: tuple[str, ...]
) -> int:
    return sum(
        abs(int(b[v]) - int(a[v]))
        for a, b in zip(chords, chords[1:])
        for v in voice_names
    )


def _contrary_outer_count(
    chords: list[dict[str, int]], voice_names: tuple[str, ...]
) -> int:
    top, bottom = voice_names[0], voice_names[-1]
    return sum(
        classify_motion(a[top], b[top], a[bottom], b[bottom]) == "contrary"
        for a, b in zip(chords, chords[1:])
    )


def _spread(chords: list[dict[str, int]], voice_names: tuple[str, ...]) -> int:
    return sum(
        int(c[voice_names[0]]) - int(c[voice_names[-1]]) for c in chords
    )


def _fidelity(
    chords: list[dict[str, int]],
    originals: list[dict[str, int]],
    voice_names: tuple[str, ...],
) -> float:
    total = 0.0
    for chord, original in zip(chords, originals):
        total += sum(abs(chord[v] - original[v]) for v in voice_names)
        total += 0.5 * sum(chord[v] != original[v] for v in voice_names)
    return total


def _search_paths(
    *,
    window: list[int],
    focus: int,
    adapted: AdaptedScore,
    provider,
    active: list[dict[str, int]],
    originals: list[dict[str, int]],
    mode: str,
    penalty_weight: float,
    adaptive_tau: float,
    fidelity_gamma: float,
    key_pcs: set[int] | None = None,
) -> list[_Path]:
    voice_names = adapted.voice_names
    range_profile = adapted.range_profile
    beats = adapted.beats
    first = window[0]
    history_start = first
    while history_start > 0 and first - history_start < _HISTORY_CONTEXT:
        if bool(beats[history_start].get("is_phrase_break", False)):
            break
        history_start -= 1
    base_history = [active[i] for i in range(history_start, first)]
    if first == 0 or bool(beats[first].get("is_phrase_break", False)):
        base_history = []
    prev_fixed = active[first - 1] if first > 0 else None

    beam: list[tuple[float, list[dict[str, int]]]] = [(0.0, [])]
    for step in window:
        pool_all = _enumerate_chords(
            active[step], beats[step], voice_names, range_profile,
            radius=6 if step == focus else 3,
            key_pcs=key_pcs,
        )
        # Rank candidates once against the model so the beam stays small.
        history = (
            []
            if step == 0 or bool(beats[step].get("is_phrase_break", False))
            else base_history
        )
        probabilities = _predict_probabilities(
            provider, history, voice_names, range_profile
        )
        scored = []
        for chord in pool_all:
            nll_sum, _ = _chord_nll(probabilities, chord, voice_names)
            drift = fidelity_gamma * sum(
                abs(chord[v] - originals[step][v]) for v in voice_names
            )
            scored.append((nll_sum + drift, chord))
        scored.sort(key=lambda item: item[0])
        limit = _CANDIDATES_FOCUS if step == focus else _CANDIDATES_CONTEXT
        pool = [chord for _, chord in scored[:limit]]
        if _tuple(active[step], voice_names) not in {_tuple(c, voice_names) for c in pool}:
            pool.append(active[step])

        expanded: list[tuple[float, list[dict[str, int]]]] = []
        for cost_so_far, chords in beam:
            previous = chords[-1] if chords else prev_fixed
            path_history = (
                base_history + chords
                if history or chords
                else []
            )
            if step != window[0] and not bool(beats[step].get("is_phrase_break", False)):
                step_probabilities = _predict_probabilities(
                    provider, path_history, voice_names, range_profile
                )
            else:
                step_probabilities = probabilities
            uncertainty = _mean_margin_uncertainty(step_probabilities, voice_names)
            for chord in pool:
                result = _rule_result(
                    beats, step, chord, previous, voice_names, mode,
                    uncertainty, penalty_weight, adaptive_tau, range_profile,
                )
                if result.hard_violations or not math.isfinite(result.cost):
                    continue
                nll_sum, _ = _chord_nll(step_probabilities, chord, voice_names)
                drift = fidelity_gamma * sum(
                    abs(chord[v] - originals[step][v]) for v in voice_names
                )
                expanded.append((cost_so_far + nll_sum + result.cost + drift, [*chords, chord]))
        expanded.sort(key=lambda item: item[0])
        beam = expanded[:_BEAM_WIDTH]
        if not beam:
            return []

    last = window[-1]
    paths: list[_Path] = []
    next_fixed = active[last + 1] if last + 1 < len(active) else None
    for cost_so_far, chords in beam:
        cost = cost_so_far
        if next_fixed is not None and not bool(beats[last + 1].get("is_phrase_break", False)):
            result = _rule_result(
                beats, last + 1, next_fixed, chords[-1], voice_names, mode,
                1.0, penalty_weight, adaptive_tau, range_profile,
            )
            if result.hard_violations or not math.isfinite(result.cost):
                continue
            cost += result.cost
        paths.append(_Path(cost=cost, chords=chords))
    return paths


def _key_pitch_classes(key_signature: str) -> set[int]:
    try:
        tonic, mode = key_signature.rsplit(" ", maxsplit=1)
        key_obj = m21key.Key(tonic, mode.lower())
        pcs = {int(p.pitchClass) for p in key_obj.pitches}
        pcs.add((key_obj.tonic.pitchClass + 11) % 12)
        return pcs
    except Exception:  # noqa: BLE001
        return set()


def _describe(style: str, changes: list[str], motion: dict, labels: dict) -> str:
    voices = " and ".join(labels[v] for v in changes) or "nothing"
    verb = "changes" if len(changes) == 1 else "change"
    if style == "smooth_classical":
        return (
            f"Every line moves as little as possible; only the {voices} "
            f"{verb}, mostly by step."
            if changes
            else "Every line stays put."
        )
    if style == "contrary_open":
        if motion.get("contrary"):
            return (
                "The outer voices pull in opposite directions, "
                "which opens the chord up and lets the inner voices breathe."
            )
        return "A wider, more open spacing that gives each voice more room."
    return (
        f"Stays closest to what you wrote; only the {voices} {verb}."
        if changes
        else "Matches what you wrote."
    )


def generate_alternatives(
    *,
    adapted: AdaptedScore,
    model,
    active_chords: list[dict[str, int]],
    original_chords: list[dict[str, int]],
    step: int,
    mode: str,
    penalty_weight: float,
    adaptive_tau: float,
    fidelity_gamma: float = 0.4,
    window_before: int = 0,
    window_after: int = 0,
    ensemble_profile: str = "choir_satb",
    tempo_bpm: float | None = None,
) -> dict:
    """Return up to three distinct, hard-valid alternative continuations."""
    voice_names = adapted.voice_names
    beats = adapted.beats
    if not 0 <= step < len(beats):
        raise ValueError(f"Step {step} is outside the score ({len(beats)} beats).")
    window_before = max(0, min(int(window_before), 2))
    window_after = max(0, min(int(window_after), 2))
    first = max(0, step - window_before)
    last = min(len(beats) - 1, step + window_after)
    window = list(range(first, last + 1))
    provider = _probability_provider(model)

    paths = _search_paths(
        window=window, focus=step, adapted=adapted, provider=provider,
        active=active_chords, originals=original_chords, mode=mode,
        penalty_weight=penalty_weight, adaptive_tau=adaptive_tau,
        fidelity_gamma=fidelity_gamma,
        key_pcs=_key_pitch_classes(adapted.key_signature),
    )
    focus_index = window.index(step)
    active_focus_chord = active_chords[step]
    paths = [
        path for path in paths
        if path.chords[focus_index] != active_focus_chord
        and max(
            abs(path.chords[focus_index][v] - active_focus_chord[v])
            for v in voice_names
        ) <= 7
        and all(
            abs(path.chords[focus_index][v] - active_focus_chord[v]) != 6
            for v in voice_names
        )
    ]
    context_before = [active_chords[first - 1]] if first > 0 else []
    context_after = [active_chords[last + 1]] if last + 1 < len(active_chords) else []

    def framed(path: _Path) -> list[dict[str, int]]:
        return [*context_before, *path.chords, *context_after]

    originals_window = [original_chords[i] for i in window]
    selectors = {
        "smooth_classical": lambda p: (
            _melodic_motion(framed(p), voice_names), p.cost,
        ),
        "contrary_open": lambda p: (
            -(2 * _contrary_outer_count(framed(p), voice_names)
              + 0.25 * _spread(p.chords, voice_names)) + 0.05 * p.cost,
        ),
        "original_anchored": lambda p: (
            _fidelity(p.chords, originals_window, voice_names), p.cost,
        ),
    }

    chosen: list[tuple[str, _Path]] = []
    used_focus: set[tuple[int, ...]] = set()
    for style, selector in selectors.items():
        ranked = sorted(paths, key=selector)
        pick = None
        for path in ranked:
            key = _tuple(path.chords[focus_index], voice_names)
            if key in used_focus:
                continue
            pick = path
            break
        if pick is None:
            continue
        used_focus.add(_tuple(pick.chords[focus_index], voice_names))
        chosen.append((style, pick))

    seconds_per_ql = 60.0 / float(tempo_bpm or adapted.tempo_bpm or 90.0)
    labels = {v: voice_label(v, ensemble_profile) for v in voice_names}
    alternatives = []
    for style, path in chosen:
        focus_chord = path.chords[focus_index]
        active_focus = active_chords[step]
        changed = [v for v in voice_names if focus_chord[v] != active_focus[v]]
        prev_chord = active_chords[step - 1] if step > 0 else None
        next_chord = active_chords[step + 1] if step + 1 < len(active_chords) else None
        beat = beats[step]
        next_beat = beats[step + 1] if step + 1 < len(beats) else None
        motion = {
            "contrary": _contrary_outer_count(framed(path), voice_names) > 0
        }
        description = _describe(style, changed, motion, labels)
        explanation = explain_beat(
            step=step,
            voice_names=voice_names,
            original_chord=active_focus,
            repaired_chord=focus_chord,
            prev_chord=prev_chord,
            next_chord=next_chord,
            key_signature=adapted.key_signature,
            rule_violations=[],
            reason_override=description,
            measure=int(beat.get("measure", 1)),
            beat=float(beat.get("beat", 1.0)),
            next_measure=int(next_beat["measure"]) if next_beat else None,
            next_beat=float(next_beat["beat"]) if next_beat else None,
            ensemble_profile=ensemble_profile,
        )
        snippet_steps = [
            *([first - 1] if first > 0 else []),
            *window,
            *([last + 1] if last + 1 < len(beats) else []),
        ]
        snippet_chords = [*context_before, *path.chords, *context_after]
        origin_ql = float(beats[snippet_steps[0]]["offset_ql"])
        events = []
        for snippet_step, snippet_chord in zip(snippet_steps, snippet_chords):
            source = beats[snippet_step]
            for voice in voice_names:
                events.append(
                    {
                        "step": snippet_step,
                        "voice": voice,
                        "midi": int(snippet_chord[voice]),
                        "note_name": pitch_name(snippet_chord[voice]),
                        "start_sec": (float(source["offset_ql"]) - origin_ql) * seconds_per_ql,
                        "duration_sec": float(source["duration_ql"]) * seconds_per_ql,
                        "context": snippet_step not in window,
                        "is_focus": snippet_step == step,
                    }
                )
        alternatives.append(
            {
                "alternative_id": f"{style}:{step}:{window[0]}-{window[-1]}",
                "style": style,
                "title": STYLES[style]["title"],
                "character": STYLES[style]["character"],
                "description": description,
                "step": step,
                "window": window,
                "location": location_label(
                    int(beat.get("measure", 1)), float(beat.get("beat", 1.0))
                ),
                "chords": {str(s): dict(c) for s, c in zip(window, path.chords)},
                "focus_chord": dict(focus_chord),
                "focus_notes": {v: pitch_name(focus_chord[v]) for v in voice_names},
                "current_notes": {v: pitch_name(active_focus[v]) for v in voice_names},
                "changed_voices": changed,
                "note_events": events,
                "musical_explanation": explanation,
                "hard_violations": 0,
            }
        )
    return {
        "step": step,
        "window": window,
        "alternatives": alternatives,
    }


def verify_hard_valid(
    chord: dict[str, int], adapted: AdaptedScore, mode: str = "adaptive"
) -> bool:
    result = evaluate_general_state(
        chord, adapted.voice_names, mode=mode, range_profile=adapted.range_profile,
    )
    return not result.hard_violations
