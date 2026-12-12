"""Co-composer studio services: explanations, constraint re-solves, chat.

These helpers operate on an uploaded-score ``record`` (the dictionary kept in
``app.state.uploaded_scores``) so the FastAPI module stays thin.
"""

from __future__ import annotations

import copy
import time
from typing import Literal

from pydantic import BaseModel, Field

from core.analysis.musicology_explainer import explain_beat, finite, pitch_name
from core.chat import harmony_coach as coach
from core.preferences.preference_store import PreferenceStore, beat_features
from core.rules.general_rules import DEFAULT_ADAPTIVE_TAU
from core.solver.alternatives import generate_alternatives
from core.solver.constraints import merge_constraints
from core.solver.repair_decoder import repair_score

VoiceName = Literal["S", "A", "T", "B"]


class PinnedNote(BaseModel):
    step: int = Field(ge=0)
    voice: VoiceName
    midi: int = Field(ge=0, le=127)


class VoiceLock(BaseModel):
    voice: VoiceName
    start_step: int = Field(ge=0)
    end_step: int = Field(ge=0)


class LocalRuleOverride(BaseModel):
    start_step: int = Field(ge=0)
    end_step: int = Field(ge=0)
    leap_scale: float | None = Field(default=None, ge=0.0, le=10.0)
    spacing_scale: float | None = Field(default=None, ge=0.0, le=10.0)
    parallel_scale: float | None = Field(default=None, ge=0.0, le=10.0)
    fidelity_scale: float | None = Field(default=None, ge=0.0, le=10.0)


class UserConstraintPatch(BaseModel):
    """Musician constraints for the solver (pins, voice locks, rule overrides)."""

    pinned_notes: list[PinnedNote] = Field(default_factory=list)
    voice_locks: list[VoiceLock] = Field(default_factory=list)
    local_rule_overrides: list[LocalRuleOverride] = Field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "pinned_notes": [item.model_dump() for item in self.pinned_notes],
            "voice_locks": [item.model_dump() for item in self.voice_locks],
            "local_rule_overrides": [
                {k: v for k, v in item.model_dump().items() if v is not None}
                for item in self.local_rule_overrides
            ],
        }


class ConstraintRequest(UserConstraintPatch):
    replace: bool = False


class AlternativesRequest(BaseModel):
    step: int = Field(ge=0)
    window_before: int = Field(default=0, ge=0, le=2)
    window_after: int = Field(default=0, ge=0, le=2)


class ApplyAlternativeRequest(BaseModel):
    alternative_id: str


class NotationRequest(BaseModel):
    layout: Literal["grand_staff", "open_score"] | None = None
    ensemble_profile: Literal["choir_satb", "piano", "string_quartet"] | None = None


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    text: str = Field(max_length=4000)


class MusicalChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=1000)
    score_id: str
    selected_step: int | None = None
    selected_measure: int | None = None
    active_voice: VoiceName | None = None
    history: list[ChatTurn] = Field(default_factory=list, max_length=20)
    include_diagnostics: bool = False


# ---------------------------------------------------------------------------
def beam_width_for(adapted) -> int:
    return max(2, min(16, 768 // max(len(adapted.beats), 1)))


def active_chords(record: dict) -> list[dict[str, int]]:
    repair = record["repair_result"]
    accepted = {int(s) for s in record.get("accepted_steps", repair["changed_steps"])}
    changed = {int(s) for s in repair["changed_steps"]}
    chords = []
    for index, (original, repaired) in enumerate(
        zip(repair["original_beats"], repair["repaired_beats"])
    ):
        use_repaired = index in accepted and index in changed
        chords.append(
            {k: int(v) for k, v in (repaired if use_repaired else original)["chord"].items()}
        )
    return chords


def original_chords(record: dict) -> list[dict[str, int]]:
    return [
        {k: int(v) for k, v in beat["chord"].items()}
        for beat in record["repair_result"]["original_beats"]
    ]


def _pinned_voices_at(record: dict, step: int) -> list[str]:
    return [
        voice
        for item in record["repair_result"].get("constraint_report", [])
        if int(item.get("step", -1)) == step and item.get("status") == "applied"
        for voice, source in item.get("sources", {}).items()
        if source in ("pin", "lock")
    ]


def explain_step(record: dict, step: int, *, chords: list[dict] | None = None) -> dict:
    """Musical explanation of one beat (original vs. proposed chord)."""
    adapted = record["adapted_score"]
    repair = record["repair_result"]
    chords = chords if chords is not None else active_chords(record)
    original_row = repair["original_beats"][step]
    repaired_row = repair["repaired_beats"][step]
    beat = adapted.beats[step]
    next_beat = adapted.beats[step + 1] if step + 1 < len(adapted.beats) else None
    rules = list(
        dict.fromkeys(
            [*original_row.get("hard_violations", []), *original_row.get("soft_violations", [])]
        )
    )
    uncertainty = finite(original_row.get("uncertainty"))
    input_nll = finite(original_row.get("input_nll"))
    repaired_nll = finite(repaired_row.get("repaired_nll"))
    diagnostics = {
        "uncertainty": uncertainty,
        "input_nll": input_nll,
        "repaired_nll": repaired_nll,
        "nll_delta": (
            repaired_nll - input_nll
            if input_nll is not None and repaired_nll is not None
            else None
        ),
        "tau_threshold": DEFAULT_ADAPTIVE_TAU,
        "top2_margin": None if uncertainty is None else 1.0 - uncertainty,
        "blocked_candidates": len(original_row.get("hard_violations", [])) or None,
    }
    return explain_beat(
        step=step,
        voice_names=adapted.voice_names,
        original_chord={k: int(v) for k, v in original_row["chord"].items()},
        repaired_chord={k: int(v) for k, v in repaired_row["chord"].items()},
        prev_chord=chords[step - 1] if step > 0 else None,
        next_chord=chords[step + 1] if step + 1 < len(chords) else None,
        key_signature=adapted.key_signature,
        rule_violations=rules,
        measure=int(beat.get("measure", 1)),
        beat=float(beat.get("beat", 1.0)),
        next_measure=int(next_beat["measure"]) if next_beat else None,
        next_beat=float(next_beat["beat"]) if next_beat else None,
        ensemble_profile=record.get("ensemble_profile", "choir_satb"),
        diagnostics=diagnostics,
        pinned_voices=_pinned_voices_at(record, step),
    )


def attach_explanations(record: dict, audit_cards: list[dict]) -> None:
    chords = active_chords(record)
    for card in audit_cards:
        step = int(card.get("step", 0))
        try:
            card["musical_explanation"] = explain_step(record, step, chords=chords)
        except Exception:  # noqa: BLE001 - an explanation must never break the audit
            card["musical_explanation"] = None


# ---------------------------------------------------------------------------
def _resolve(
    record: dict,
    model,
    constraints: dict | None,
) -> dict:
    adapted = record["adapted_score"]
    started = time.perf_counter()
    repair = repair_score(
        adapted,
        model=model,
        mode=record.get("mode", "adaptive"),
        gamma=float(record.get("fidelity_gamma", 1.5)),
        beam_width=beam_width_for(adapted),
        constraints=constraints,
        ensemble_profile=record.get("ensemble_profile", "choir_satb"),
    )
    repair["solve_ms"] = (time.perf_counter() - started) * 1000.0
    return repair


def apply_constraints(
    record: dict,
    model,
    patch: dict,
    *,
    replace: bool = False,
    store: PreferenceStore | None = None,
    log_kind: str | None = "pin_note",
) -> dict:
    """Merge ``patch`` into the record's constraints and re-solve live.

    Returns ``{"report", "diff", "applied", "hard_errors"}``.  A pin the solver
    cannot satisfy without breaking hard rules is dropped (and explained).
    """
    previous_active = active_chords(record)
    snapshot = {
        "constraints": copy.deepcopy(record.get("constraints") or {}),
        "accepted_steps": list(record.get("accepted_steps", [])),
        "rejected_steps": list(record.get("rejected_steps", [])),
        "repair": record["repair_result"],
    }
    merged = merge_constraints(None if replace else record.get("constraints"), patch)
    repair = _resolve(record, model, merged)
    report = repair.get("constraint_report", [])
    rejected_steps = {r["step"] for r in report if r.get("status") == "rejected"}
    if rejected_steps:
        merged["pinned_notes"] = [
            pin for pin in merged["pinned_notes"] if int(pin["step"]) not in rejected_steps
        ]
        # Rejected constraints were ignored by the solver, so the result stands.
    changed = {int(s) for s in repair["changed_steps"]}
    skipped = {int(s) for s in record.get("rejected_steps", [])}
    new_accepted = sorted(changed - skipped)
    applied = [r for r in report if r.get("status") == "applied"]
    if not patch_is_noop(patch) and (applied or not rejected_steps):
        record.setdefault("constraint_history", []).append(snapshot)
    record["repair_result"] = repair
    record["constraints"] = merged
    record["accepted_steps"] = new_accepted
    new_active = active_chords(record)
    diff = []
    for index, (before, after) in enumerate(zip(previous_active, new_active)):
        for voice, midi in after.items():
            if before.get(voice) != midi:
                diff.append(
                    {
                        "step": index,
                        "voice": voice,
                        "from_midi": before.get(voice),
                        "to_midi": midi,
                        "from_name": pitch_name(before[voice]),
                        "to_name": pitch_name(midi),
                    }
                )
    if store is not None and log_kind and applied:
        original = original_chords(record)
        for item in applied:
            step = int(item["step"])
            if not any(src == "pin" for src in item.get("sources", {}).values()):
                continue
            store.log_decision(
                log_kind,
                chosen=beat_features(new_active[step], new_active[step - 1] if step else None, original[step]),
                rejected=beat_features(previous_active[step], previous_active[step - 1] if step else None, original[step]),
                score_id=record["adapted_score"].score_id,
                step=step,
                uncertainty=finite(repair["original_beats"][step].get("uncertainty")),
                ensemble_profile=record.get("ensemble_profile", "choir_satb"),
            )
    return {
        "report": report,
        "diff": diff,
        "applied": applied,
        "rejected": [r for r in report if r.get("status") == "rejected"],
        "hard_errors": int(repair["summary"].get("repaired_hard_violations", 0)),
    }


def patch_is_noop(patch: dict) -> bool:
    return not (
        patch.get("pinned_notes") or patch.get("voice_locks") or patch.get("local_rule_overrides")
    )


def undo_constraints(record: dict) -> bool:
    history = record.get("constraint_history") or []
    if not history:
        return False
    snapshot = history.pop()
    record["constraints"] = snapshot["constraints"]
    record["accepted_steps"] = snapshot["accepted_steps"]
    record["rejected_steps"] = snapshot["rejected_steps"]
    record["repair_result"] = snapshot["repair"]
    record.pop("alternatives_cache", None)
    return True


# ---------------------------------------------------------------------------
def make_alternatives(record: dict, model, request: AlternativesRequest, runtime: dict) -> dict:
    adapted = record["adapted_score"]
    if request.step >= len(adapted.beats):
        raise ValueError(f"Step {request.step} is outside the score ({len(adapted.beats)} beats).")
    result = generate_alternatives(
        adapted=adapted,
        model=model,
        active_chords=active_chords(record),
        original_chords=original_chords(record),
        step=request.step,
        mode=record.get("mode", "adaptive"),
        penalty_weight=float(runtime.get("default_penalty_weight", 0.12)),
        adaptive_tau=float(runtime.get("default_tau", DEFAULT_ADAPTIVE_TAU)),
        window_before=request.window_before,
        window_after=request.window_after,
        ensemble_profile=record.get("ensemble_profile", "choir_satb"),
        tempo_bpm=adapted.tempo_bpm,
    )
    cache = record.setdefault("alternatives_cache", {})
    cache.clear()
    for alternative in result["alternatives"]:
        cache[alternative["alternative_id"]] = alternative
    return result


def apply_alternative(
    record: dict, model, alternative_id: str, store: PreferenceStore | None
) -> dict:
    cache = record.get("alternatives_cache") or {}
    alternative = cache.get(alternative_id)
    if alternative is None:
        raise KeyError(alternative_id)
    previous_active = active_chords(record)
    pins = [
        {"step": int(step), "voice": voice, "midi": int(midi)}
        for step, chord in alternative["chords"].items()
        for voice, midi in chord.items()
    ]
    outcome = apply_constraints(
        record, model, {"pinned_notes": pins}, store=None, log_kind=None
    )
    new_active = active_chords(record)
    step = int(alternative["step"])
    achieved = all(new_active[int(s)] == chord for s, chord in alternative["chords"].items())
    if store is not None and achieved:
        original = original_chords(record)
        store.log_decision(
            "pick_alternative",
            chosen=beat_features(new_active[step], new_active[step - 1] if step else None, original[step]),
            rejected=beat_features(previous_active[step], previous_active[step - 1] if step else None, original[step]),
            score_id=record["adapted_score"].score_id,
            step=step,
            uncertainty=finite(record["repair_result"]["original_beats"][step].get("uncertainty")),
            ensemble_profile=record.get("ensemble_profile", "choir_satb"),
        )
    record.pop("alternatives_cache", None)
    outcome["achieved"] = achieved
    return outcome


# ---------------------------------------------------------------------------
def coach_context(record: dict, request: MusicalChatRequest) -> coach.CoachContext:
    adapted = record["adapted_score"]
    repair = record["repair_result"]
    flagged = sorted(
        int(c["step"])
        for c in repair["audit_cards"]
        if c.get("quadrant") in {"rule_slip", "critical_error"}
    )
    return coach.CoachContext(
        voice_names=tuple(adapted.voice_names),
        key_signature=adapted.key_signature,
        time_signature=adapted.time_signature,
        beats_meta=[(int(b.get("measure", 1)), float(b.get("beat", 1.0))) for b in adapted.beats],
        active_chords=active_chords(record),
        original_chords=original_chords(record),
        flagged_steps=flagged,
        selected_step=request.selected_step,
        selected_measure=request.selected_measure,
        active_voice=request.active_voice,
        ensemble_profile=record.get("ensemble_profile", "choir_satb"),
        title=str(record.get("title", adapted.title)),
    )


def _strip_research(explanation: dict | None, include: bool) -> dict | None:
    if explanation is None or include:
        return explanation
    trimmed = dict(explanation)
    trimmed["research_diagnostics"] = None
    return trimmed


def chat_musical(
    record: dict,
    model,
    runtime: dict,
    request: MusicalChatRequest,
    store: PreferenceStore | None,
    build_payload,
) -> dict:
    context = coach_context(record, request)
    intent = coach.route_intent(request.message, context)
    response: dict = {
        "intent": intent.kind,
        "references": {
            "step": intent.step,
            "measure": intent.measure,
            "voice": intent.voice,
        },
        "score": None,
        "alternatives": None,
        "banner": None,
        "explanation": None,
        "constraint_report": None,
        "undo_available": bool(record.get("constraint_history")),
    }
    facts: dict = {}
    reply = ""

    if intent.kind == "explain":
        if intent.step is not None:
            steps = [intent.step]
        elif intent.measure is not None:
            steps = context.steps_in_measure(intent.measure)
        else:
            steps = context.flagged_steps[:1]
        explanations = []
        for step in steps:
            explanation = explain_step(record, step, chords=context.active_chords)
            if explanation["changed"] or explanation["research_diagnostics"]["rule_codes"]:
                explanations.append(explanation)
        if not explanations and intent.step is not None:
            explanations = [explain_step(record, intent.step, chords=context.active_chords)]
        reply = coach.compose_explain(explanations, context, intent)
        response["explanation"] = _strip_research(
            explanations[0] if explanations else None, request.include_diagnostics
        )
        facts = {"explanations": [_strip_research(e, False) for e in explanations[:3]]}
        if explanations:
            response["references"]["step"] = explanations[0]["step"]

    elif intent.kind == "pin":
        patch, error = _patch_from_intent(intent, context, record)
        if error:
            reply = error
        else:
            before_active = list(context.active_chords)
            outcome = apply_constraints(record, model, patch, store=store)
            adjusted = [
                d for d in outcome["diff"]
                if not any(
                    p["step"] == d["step"] and p["voice"] == d["voice"]
                    for p in patch.get("pinned_notes", [])
                )
            ]
            focus = (outcome["applied"] or outcome["rejected"] or [{"step": intent.step}])[0]["step"]
            explanation = None
            if focus is not None and 0 <= int(focus) < len(before_active):
                new_active = active_chords(record)
                adapted = record["adapted_score"]
                beat = adapted.beats[int(focus)]
                explanation = explain_beat(
                    step=int(focus),
                    voice_names=adapted.voice_names,
                    original_chord=before_active[int(focus)],
                    repaired_chord=new_active[int(focus)],
                    prev_chord=new_active[int(focus) - 1] if int(focus) > 0 else None,
                    next_chord=new_active[int(focus) + 1] if int(focus) + 1 < len(new_active) else None,
                    key_signature=adapted.key_signature,
                    measure=int(beat["measure"]),
                    beat=float(beat["beat"]),
                    ensemble_profile=context.ensemble_profile,
                    pinned_voices=_pinned_voices_at(record, int(focus)),
                )
            patch_steps = {int(p["step"]) for p in patch.get("pinned_notes", [])}
            reply, banner = coach.compose_pin_result(
                intent=intent,
                context=context,
                report=outcome["report"],
                adjusted=adjusted,
                explanation=explanation,
                hard_errors=outcome["hard_errors"],
                patch_steps=patch_steps if patch_steps else None,
            )
            if not patch_steps:
                banner["pinned"] = []
            adjusted_names = sorted({context.voice_name(d["voice"]) for d in outcome["diff"]})
            if intent.pin_action == "allow_leap":
                override = patch["local_rule_overrides"][0]
                banner["pinned"] = [
                    f"Leaps allowed {context.label(override['start_step'])}–"
                    f"{context.label(override['end_step'])}"
                ]
                banner["adjusted_voices"] = sorted({d["voice"] for d in outcome["diff"]})
            if intent.pin_action == "lock":
                lock = patch["voice_locks"][0]
                banner["pinned"] = [
                    f"{context.voice_name(lock['voice'])} locked "
                    f"{context.label(lock['start_step'])}–{context.label(lock['end_step'])}"
                ]
                banner["adjusted_voices"] = sorted(
                    {d["voice"] for d in outcome["diff"] if d["voice"] != lock["voice"]}
                )
            if intent.pin_action == "allow_leap" and not outcome["rejected"]:
                reply = (
                    f"Understood — I'll allow expressive leaps around {context.label(int(focus))} "
                    "without turning the guardrails off anywhere else."
                    + (
                        f" The {' and '.join(sorted({context.voice_name(d['voice']) for d in outcome['diff']}))} "
                        "re-voiced to take advantage of it."
                        if outcome["diff"] else ""
                    )
                )
            if intent.pin_action == "lock" and not outcome["rejected"]:
                span = patch["voice_locks"][0]
                reply = (
                    f"Locked the {context.voice_name(span['voice'])} exactly as written from "
                    f"{context.label(span['start_step'])} to {context.label(span['end_step'])}"
                    + (
                        ", and re-voiced the other parts around it."
                        if adjusted else "; the other parts already fit around it."
                    )
                )
            response.update(
                banner=banner,
                explanation=_strip_research(explanation, request.include_diagnostics),
                constraint_report=outcome["report"],
                score=build_payload(record),
                undo_available=bool(record.get("constraint_history")),
                diff=outcome["diff"],
            )
            response["references"]["step"] = int(focus) if focus is not None else None
            facts = {
                "banner": banner,
                "explanation": _strip_research(explanation, False),
            }

    elif intent.kind == "alternatives":
        step = intent.step if intent.step is not None else (
            context.flagged_steps[0] if context.flagged_steps else None
        )
        if step is None:
            reply = "Select a beat first and I'll show you three ways to voice it."
        else:
            window = intent.window
            result = make_alternatives(
                record,
                model,
                AlternativesRequest(step=step, window_before=window, window_after=window),
                runtime,
            )
            reply = coach.compose_alternatives(result["alternatives"], context, step)
            response["alternatives"] = result["alternatives"]
            response["references"]["step"] = step
            facts = {
                "alternatives": [
                    {
                        "title": a["title"],
                        "description": a["description"],
                        "notes": a["focus_notes"],
                        "summary": a["musical_explanation"]["musician_summary"],
                    }
                    for a in result["alternatives"]
                ]
            }

    elif intent.kind == "qa":
        answer = coach.answer_question(intent, context)
        reply, facts = answer["text"], answer["facts"]

    else:
        reply = coach.HELP_TEXT

    polished, source = coach.polish_reply(request.message, facts, reply) if facts else (reply, "deterministic")
    response.update(reply=polished, reply_source=source)
    return response


def _patch_from_intent(
    intent: coach.Intent, context: coach.CoachContext, record: dict
) -> tuple[dict, str | None]:
    voice = intent.voice or context.active_voice or "S"
    if voice not in context.voice_names:
        voice = context.voice_names[0]
    if intent.pin_action == "allow_leap":
        steps = (
            context.steps_in_measure(intent.measure)
            if intent.measure is not None and intent.step is None
            else ([intent.step] if intent.step is not None else [])
        )
        if not steps:
            return {}, "Tell me which beat or measure should allow the leap, or select one first."
        start, end = max(min(steps) - 1, 0), min(max(steps) + 1, len(context.beats_meta) - 1)
        return {"local_rule_overrides": [{"start_step": start, "end_step": end, "leap_scale": 0.0}]}, None
    if intent.pin_action == "lock":
        if intent.measure_range:
            measures = list(range(intent.measure_range[0], intent.measure_range[1] + 1))
        elif intent.measure is not None:
            measures = [intent.measure]
        else:
            return {}, "Tell me which measures to keep untouched (for example “measures 70–75”)."
        steps = sorted(s for m in measures for s in context.steps_in_measure(m))
        if not steps:
            return {}, "I couldn't find those measures in this score."
        return {"voice_locks": [{"voice": voice, "start_step": steps[0], "end_step": steps[-1]}]}, None
    # pin / keep_original
    step = intent.step
    if step is None:
        return {}, "Select a beat first (or say something like “keep E5 in the Soprano at M73·B3”)."
    if not 0 <= step < len(context.active_chords):
        return {}, "That beat is outside the score."
    if intent.pitches:
        midi = intent.pitches[0]
    else:
        midi = context.original_chords[step][voice]
    return {"pinned_notes": [{"step": step, "voice": voice, "midi": int(midi)}]}, None
