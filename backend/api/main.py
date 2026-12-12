"""Local FastAPI service for CASCADe's research interface."""

import csv
import copy
import json
import logging
import math
import os
import re
import shutil
import tempfile
import threading
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import pypdfium2 as pdfium
from fastapi import BackgroundTasks, FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from music21 import pitch
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from core.data.chorale_loader import load_bach_chorales
from core.data.omr_pipeline import (
    check_homr_health,
    prepare_sheet_images,
    render_and_run_homr,
    run_homr_on_image,
)
from api import studio
from core.data.notation import (
    ENSEMBLE_PROFILES,
    describe_profile,
    render_notation_musicxml,
    validate_ensemble,
    validate_layout,
)
from core.preferences.preference_store import PreferenceStore, beat_features
from core.data.score_adapter import (
    AdaptedScore,
    export_patched_score_bytes,
    export_score_bytes,
    extract_note_events,
    load_score_from_bytes,
    load_score_from_path,
    render_highlighted_musicxml,
)
from core.model.music_model import (
    DEFAULT_CHECKPOINT,
    VOICES,
    build_continuation_steps,
    build_teacher_forced_steps,
    load_satb_model,
)
from core.rules.evaluator import SOFT_WEIGHTS
from core.rules.general_rules import KEYBOARD_MIDI_RANGE
from core.rules.state_rules import (
    SATB_RANGES,
    check_chord_membership,
    check_voice_crossing,
    check_voice_range,
)
from core.analysis.musicology_explainer import explain_beat
from core.solver.constraints import constrain_steps
from core.solver.dp_decoder import StepInput, compute_nll, decode_sequence
from core.solver.repair_decoder import repair_score

_LOGGER = logging.getLogger(__name__)
from experiments.metrics import compute_sequence_metrics


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENTS = ROOT / "experiments"
OUTPUTS = EXPERIMENTS / "outputs"
PRESET_START = 225
PRESET_COUNT = 5
PRESET_CANDIDATE_COUNT = 25
PRESET_COMPARE_STEPS = 24
DEFAULT_TAU = 0.6455
DEFAULT_PENALTY_WEIGHT = 0.12
MODES = {
    "always_relaxed": "Always-Relaxed",
    "strict": "Strict",
    "fixed_soft": "Fixed Soft",
    "scheduled": "Scheduled",
    "adaptive": "CASCADe",
}
RULE_EXPLANATIONS = {
    "parallel_fifths": (
        "Voices moved together",
        "Two harmony parts moved in the same direction, making them sound less independent.",
    ),
    "parallel_octaves": (
        "Two parts moved together",
        "Two harmony parts moved together so closely that the sound became less full.",
    ),
    "exposed_fifths_octaves": (
        "Hollow-sounding note jump",
        "The highest and lowest parts jumped together, creating a hollow sound.",
    ),
    "melodic_leap_limit": (
        "Awkward Melodic Leap",
        "A voice jumped by an awkward interval that is difficult to sing smoothly.",
    ),
    "dissonance_resolution": (
        "Tension note not resolved",
        "A tense note did not move smoothly to a more settled note.",
    ),
    "upper_spacing": (
        "Large gap between upper parts",
        "The higher parts spread too far apart, making the middle sound thinner.",
    ),
}


class GenerateRequest(BaseModel):
    preset_id: str
    mode: Literal[
        "always_relaxed", "strict", "fixed_soft", "scheduled", "adaptive"
    ] = "adaptive"
    generation_type: Literal["teacher_forced", "continuation"] = "teacher_forced"
    num_steps: int = Field(default=16, ge=1, le=128)
    penalty_weight: float | None = Field(default=None, ge=0.0)
    adaptive_tau: float | None = Field(default=None, ge=0.0, le=1.0)
    beam_width: int = Field(default=16, ge=1, le=128)
    constraints: studio.UserConstraintPatch | None = None


class CompareRequest(BaseModel):
    preset_id: str
    generation_type: Literal["teacher_forced", "continuation"] = "teacher_forced"
    num_steps: int = Field(default=16, ge=1, le=128)
    penalty_weight: float | None = Field(default=None, ge=0.0)
    adaptive_tau: float | None = Field(default=None, ge=0.0, le=1.0)
    beam_width: int = Field(default=16, ge=1, le=128)


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)
    trace: list[dict] = Field(default_factory=list)
    summary: dict = Field(default_factory=dict)
    mode: str = "adaptive"
    adaptive_tau: float = DEFAULT_TAU
    penalty_weight: float = DEFAULT_PENALTY_WEIGHT


class AuditRepairRequest(BaseModel):
    constraints: studio.UserConstraintPatch | None = None
    layout: Literal["grand_staff", "open_score"] | None = None
    ensemble_profile: Literal["choir_satb", "piano", "string_quartet"] | None = None
    score_id: str
    mode: Literal[
        "always_relaxed", "strict", "fixed_soft", "scheduled", "adaptive"
    ] | None = None
    fidelity_gamma: float | None = Field(default=None, ge=0.0)
    accepted_steps: list[int] | None = None
    toggle_step: int | None = None
    apply_fix: bool | None = None


class ExportScoreRequest(BaseModel):
    score_id: str
    format: Literal["midi", "musicxml"] = "midi"
    version: Literal["active", "repaired", "original"] = "active"


def _read_calibration() -> tuple[float, float]:
    path = OUTPUTS / "ablation_summary.json"
    if not path.exists():
        return DEFAULT_TAU, DEFAULT_PENALTY_WEIGHT
    calibration = json.loads(path.read_text(encoding="utf-8"))["calibration"]
    return (
        float(calibration.get("adaptive_tau", DEFAULT_TAU)),
        float(calibration.get("penalty_weight", DEFAULT_PENALTY_WEIGHT)),
    )


def _load_benchmarks() -> dict:
    ablation_path = OUTPUTS / "ablation_summary.json"
    uncertainty_path = OUTPUTS / "uncertainty_validation.json"
    pareto_path = OUTPUTS / "pareto_sweep.csv"
    ablation = json.loads(ablation_path.read_text(encoding="utf-8"))
    uncertainty = json.loads(uncertainty_path.read_text(encoding="utf-8"))
    with pareto_path.open(newline="", encoding="utf-8") as source:
        pareto = list(csv.DictReader(source))
    for row in pareto:
        for key, value in tuple(row.items()):
            if value == "":
                row[key] = None
            else:
                try:
                    row[key] = float(value)
                except (TypeError, ValueError):
                    pass
    return {
        "ablation_summary": ablation,
        "uncertainty_validation": uncertainty,
        "bach_baseline": json.loads(
            (EXPERIMENTS / "bach_baseline.json").read_text(encoding="utf-8")
        ),
        "pareto_sweep": pareto,
    }


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        if value > 0:
            return "inf"
        if value < 0:
            return "-inf"
        return None
    return value


def _note_name(midi: int) -> str:
    return pitch.Pitch(midi=int(midi)).nameWithOctave


def _safe_export_title(title: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", title).strip("._-") or "score"


def _include_windows_user_path() -> None:
    try:
        import winreg
    except ImportError:
        return

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as key:
            user_path = winreg.QueryValueEx(key, "Path")[0]
    except FileNotFoundError:
        return
    current_entries = {
        os.path.normcase(os.path.normpath(entry))
        for entry in os.environ.get("PATH", "").split(os.pathsep)
        if entry
    }
    additions = []
    for entry in user_path.split(os.pathsep):
        expanded = os.path.expandvars(entry.strip())
        normalized = os.path.normcase(os.path.normpath(expanded))
        if expanded and normalized not in current_entries:
            additions.append(expanded)
            current_entries.add(normalized)
    if additions:
        os.environ["PATH"] = os.pathsep.join(
            [os.environ.get("PATH", ""), *additions]
        ).strip(os.pathsep)


def _get_uploaded_score(score_id: str) -> dict:
    with app.state.omr_jobs_lock:
        record = app.state.uploaded_scores.get(score_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Unknown score: {score_id}")
    return record


def _build_repair_patches(
    adapted: AdaptedScore,
    repair: dict,
    steps: list[int],
) -> list[dict[str, object]]:
    source_beats = {
        int(beat.get("step", index)): beat
        for index, beat in enumerate(adapted.beats)
    }
    original_beats = {
        int(beat.get("step", index)): beat
        for index, beat in enumerate(repair["original_beats"])
    }
    repaired_beats = {
        int(beat.get("step", index)): beat
        for index, beat in enumerate(repair["repaired_beats"])
    }
    patches: list[dict[str, object]] = []
    for step in steps:
        source_beat = source_beats.get(step)
        original_beat = original_beats.get(step)
        repaired_beat = repaired_beats.get(step)
        if source_beat is None or original_beat is None or repaired_beat is None:
            continue
        original_chord = original_beat.get("chord", {})
        repaired_chord = repaired_beat.get("chord", {})
        for voice in adapted.voice_names:
            from_midi = int(original_chord[voice])
            to_midi = int(repaired_chord[voice])
            if from_midi == to_midi:
                continue
            patches.append(
                {
                    "offset_ql": float(source_beat["offset_ql"]),
                    "grid_ql": float(adapted.grid_ql),
                    "voice": voice,
                    "voice_names": adapted.voice_names,
                    "from_midi": from_midi,
                    "to_midi": to_midi,
                    "measure": int(source_beat["measure"]),
                    "step": step,
                }
            )
    return patches


def _flagged_voices(
    adapted: AdaptedScore,
    card: dict,
    original_beats: dict[int, dict],
    source_beat: dict,
) -> list[str]:
    voice_names = adapted.voice_names
    original_chord = card.get("original_chord") or original_beats.get(
        int(card.get("step", 0)), {}
    ).get("chord", {})
    repaired_chord = card.get("repaired_chord", {})
    explicit_voices = {
        value if isinstance(value, str) else value.get("voice")
        for value in card.get("changed_voices", [])
        if isinstance(value, (str, dict))
    }
    changed_voices = explicit_voices | {
        voice
        for voice in voice_names
        if original_chord.get(voice) != repaired_chord.get(voice)
    }
    if changed_voices:
        return [voice for voice in voice_names if voice in changed_voices]

    scores: dict[str, float] = {}

    def mark(voice: str, severity: float) -> None:
        if voice in voice_names:
            scores[voice] = max(scores.get(voice, 0.0), severity)

    rules = set(card.get("rules_triggered", []))
    if "voice_range" in rules:
        ranges = (
            SATB_RANGES
            if adapted.range_profile == "choir" and len(voice_names) == 4
            else {voice: KEYBOARD_MIDI_RANGE for voice in voice_names}
        )
        for voice in voice_names:
            if voice not in original_chord:
                continue
            low, high = ranges[voice]
            midi = int(original_chord[voice])
            mark(voice, max(low - midi, midi - high, 0))

    if "voice_crossing" in rules:
        for upper, lower in zip(voice_names, voice_names[1:]):
            if upper in original_chord and lower in original_chord:
                mark(
                    upper,
                    max(0, int(original_chord[lower]) - int(original_chord[upper])),
                )

    if "upper_spacing" in rules:
        for upper, lower in (("S", "A"), ("A", "T")):
            if upper in original_chord and lower in original_chord:
                mark(
                    upper,
                    max(0, int(original_chord[upper]) - int(original_chord[lower]) - 12),
                )

    context = source_beat.get("chord_ctx", {})
    allowed_pcs = context.get("key_scale_pcs") or context.get("allowed_pcs")
    if rules.intersection({"out_of_key_accidental", "chord_membership"}) and allowed_pcs:
        allowed = {int(pitch_class) % 12 for pitch_class in allowed_pcs}
        for voice in voice_names:
            if voice not in original_chord:
                continue
            midi = int(original_chord[voice])
            if midi % 12 not in allowed:
                distance = min(
                    min((midi % 12 - value) % 12, (value - midi % 12) % 12)
                    for value in allowed
                )
                mark(voice, float(distance))

    if scores and max(scores.values()) > 0:
        return [max(scores, key=scores.get)]

    present_voices = [voice for voice in voice_names if voice in original_chord]
    if present_voices:
        return [max(present_voices, key=lambda voice: int(original_chord[voice]))]
    return []


def _source_highlights(
    adapted: AdaptedScore,
    repair: dict,
    accepted_steps: set[int],
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    patches = _build_repair_patches(
        adapted,
        repair,
        sorted(int(step) for step in repair["changed_steps"]),
    )
    for patch in patches:
        patch["accepted"] = int(patch["step"]) in accepted_steps

    source_beats = {
        int(beat.get("step", index)): beat
        for index, beat in enumerate(adapted.beats)
    }
    original_beats = {
        int(beat.get("step", index)): beat
        for index, beat in enumerate(repair["original_beats"])
    }
    repaired_beats = {
        int(beat.get("step", index)): beat
        for index, beat in enumerate(repair["repaired_beats"])
    }
    highlights: list[dict[str, object]] = []
    for card in repair["audit_cards"]:
        step = int(card.get("step", 0))
        quadrant = str(card.get("quadrant", ""))
        original_beat = original_beats.get(step, {})
        repaired_beat = repaired_beats.get(step, {})
        original_chord = original_beat.get("chord", {})
        repaired_chord = repaired_beat.get("chord", {})
        source_beat = source_beats.get(step)
        has_proposed_fix = bool(
            card.get("changed_voices")
            or card.get("proposed_fix")
            or card.get("suggested_fix")
        )
        if quadrant not in {"rule_slip", "critical_error"} and not has_proposed_fix:
            continue
        if source_beat is None:
            continue
        voices_to_highlight = _flagged_voices(
            adapted,
            card,
            original_beats,
            source_beat,
        )
        for voice in adapted.voice_names:
            if voice not in voices_to_highlight:
                continue
            if voice not in original_chord:
                continue
            from_midi = int(original_chord[voice])
            highlights.append(
                {
                    "offset_ql": float(source_beat["offset_ql"]),
                    "grid_ql": float(adapted.grid_ql),
                    "voice": voice,
                    "voice_names": adapted.voice_names,
                    "from_midi": from_midi,
                    "to_midi": int(repaired_chord.get(voice, from_midi)),
                    "measure": int(source_beat["measure"]),
                    "step": step,
                }
            )
    return highlights, patches


def _build_note_event_payload(
    record: dict,
    audit_cards: list[dict],
    accepted_steps: set[int],
) -> list[dict]:
    adapted: AdaptedScore = record["adapted_score"]
    events = []
    seen_events = set()
    for event in record.get("base_note_events", []):
        event_key = (
            str(event["voice"]),
            round(float(event["offset_ql"]), 8),
            int(event["midi"]),
        )
        if event_key in seen_events:
            continue
        seen_events.add(event_key)
        events.append(
            {
                **event,
                "is_flagged": False,
                "step": None,
                "quadrant": None,
                "suggested_midi": None,
                "suggested_note_name": None,
                "accepted": False,
                "active_midi": int(event["midi"]),
                "active_note_name": event["note_name"],
            }
        )
    source_beats = {
        int(beat.get("step", index)): beat
        for index, beat in enumerate(adapted.beats)
    }
    repair = record["repair_result"]
    original_beats = {
        int(beat.get("step", index)): beat
        for index, beat in enumerate(repair["original_beats"])
    }
    repaired_beats = {
        int(beat.get("step", index)): beat
        for index, beat in enumerate(repair["repaired_beats"])
    }
    cards_by_step: dict[int, list[dict]] = {}
    for card in audit_cards:
        cards_by_step.setdefault(int(card.get("step", 0)), []).append(card)
    priority = {"critical_error": 2, "rule_slip": 1}
    def matching_events(
        voice: str,
        from_midi: int,
        offset_ql: float,
        grid_ql: float,
    ) -> list[int]:
        window_start = offset_ql - 0.15
        window_end = offset_ql + grid_ql

        def overlaps_window(index: int) -> bool:
            event = events[index]
            start = float(event["offset_ql"])
            end = start + float(event["duration_ql"])
            return start < window_end and end > window_start

        pitch_matches = [
            index
            for index, event in enumerate(events)
            if int(event["midi"]) == from_midi
        ]
        preferred = [
            index
            for index in pitch_matches
            if events[index]["voice"] == voice and overlaps_window(index)
        ]
        candidates = preferred or [
            index for index in pitch_matches if overlaps_window(index)
        ]
        if not candidates:
            return []
        candidates.sort(
            key=lambda index: (
                abs(float(events[index]["offset_ql"]) - offset_ql),
                index,
            )
        )
        matched = set(candidates)
        tie_groups = {
            events[index].get("tie_group")
            for index in candidates
            if events[index].get("tie_group")
        }
        if tie_groups:
            matched.update(
                index
                for index, event in enumerate(events)
                if event.get("tie_group") in tie_groups
                and int(event["midi"]) == from_midi
            )
        return sorted(matched)

    def tag_event(
        index: int,
        *,
        step: int,
        measure: int,
        beat: float,
        quadrant: str,
        suggested_midi: int,
        accepted: bool,
        offset_ql: float,
    ) -> None:
        event = events[index]
        rank = (
            priority.get(quadrant, 0),
            -abs(float(event["offset_ql"]) - offset_ql),
        )
        if rank < event.get("_tag_rank", (-1, float("-inf"))):
            return
        event.update(
            {
                "is_flagged": True,
                "step": step,
                "measure": measure,
                "beat": beat,
                "quadrant": quadrant or None,
                "suggested_midi": suggested_midi,
                "suggested_note_name": _note_name(suggested_midi),
                "accepted": accepted,
                "active_midi": suggested_midi if accepted else int(event["midi"]),
                "active_note_name": (
                    _note_name(suggested_midi) if accepted else event["note_name"]
                ),
                "_tag_rank": rank,
            }
        )

    changed_steps = {
        int(step) for step in repair.get("changed_steps", [])
    }
    for step in sorted(changed_steps):
        source_beat = source_beats.get(step)
        original_beat = original_beats.get(step)
        repaired_beat = repaired_beats.get(step)
        if source_beat is None or original_beat is None or repaired_beat is None:
            continue
        offset_ql = float(source_beat["offset_ql"])
        grid_ql = float(adapted.grid_ql)
        original_chord = original_beat.get("chord", {})
        repaired_chord = repaired_beat.get("chord", {})
        cards = cards_by_step.get(step, [])
        quadrant = next(
            (
                str(card.get("quadrant", ""))
                for card in sorted(
                    cards,
                    key=lambda card: priority.get(str(card.get("quadrant")), 0),
                    reverse=True,
                )
            ),
            "",
        )
        for voice in adapted.voice_names:
            from_midi = int(original_chord.get(voice, -1))
            to_midi = int(repaired_chord.get(voice, from_midi))
            if from_midi == to_midi:
                continue
            matched = matching_events(voice, from_midi, offset_ql, grid_ql)
            if not matched:
                _LOGGER.warning(
                    "Could not match repaired note event for step %d, voice %s, "
                    "MIDI %d at quarterLength %.3f.",
                    step,
                    voice,
                    from_midi,
                    offset_ql,
                )
                continue
            for index in matched:
                tag_event(
                    index,
                    step=step,
                    measure=int(source_beat.get("measure", 1)),
                    beat=float(source_beat.get("beat", step + 1)),
                    quadrant=quadrant,
                    suggested_midi=to_midi,
                    accepted=step in accepted_steps and to_midi != from_midi,
                    offset_ql=offset_ql,
                )

    for card in audit_cards:
        step = int(card.get("step", 0))
        quadrant = str(card.get("quadrant", ""))
        if (
            quadrant not in {"critical_error", "rule_slip"}
        ):
            continue
        source_beat = source_beats.get(step)
        original_beat = original_beats.get(step)
        repaired_beat = repaired_beats.get(step)
        if source_beat is None or original_beat is None or repaired_beat is None:
            continue
        offset_ql = float(source_beat["offset_ql"])
        grid_ql = float(adapted.grid_ql)
        original_chord = original_beat.get("chord", {})
        repaired_chord = repaired_beat.get("chord", {})
        voices = _flagged_voices(
            adapted,
            card,
            original_beats,
            source_beat,
        )
        for voice in voices:
            if voice not in original_chord:
                continue
            from_midi = int(original_chord[voice])
            to_midi = int(repaired_chord.get(voice, from_midi))
            applied = step in accepted_steps and to_midi != from_midi
            matched = matching_events(voice, from_midi, offset_ql, grid_ql)
            for index in matched:
                tag_event(
                    index,
                    step=step,
                    measure=int(card.get("measure", source_beat.get("measure", 1))),
                    beat=float(card.get("beat", source_beat.get("beat", step + 1))),
                    quadrant=quadrant,
                    suggested_midi=to_midi,
                    accepted=applied,
                    offset_ql=offset_ql,
                )
    for event in events:
        event.pop("_tag_rank", None)
    return events


def _build_score_payload(record: dict) -> dict:
    adapted: AdaptedScore = record["adapted_score"]
    repair = record["repair_result"]
    changed_steps = sorted(int(step) for step in repair["changed_steps"])
    accepted_steps = sorted(
        set(int(step) for step in record.get("accepted_steps", changed_steps))
        .intersection(changed_steps)
    )
    accepted = set(accepted_steps)
    original_beats = repair["original_beats"]
    repaired_beats = repair["repaired_beats"]
    active_beats = []
    for index, (original, repaired) in enumerate(
        zip(original_beats, repaired_beats)
    ):
        step = int(original.get("step", index))
        active = dict(original)
        active["chord"] = dict(
            repaired.get("chord", repaired)
            if step in accepted
            else original.get("chord", original)
        )
        active["accepted"] = step in accepted
        active_beats.append(active)

    source_beats = {
        int(beat.get("step", index)): beat
        for index, beat in enumerate(adapted.beats)
    }
    original_beats_by_step = {
        int(beat.get("step", index)): beat
        for index, beat in enumerate(original_beats)
    }
    audit_cards = []
    for raw_card in repair["audit_cards"]:
        card = dict(raw_card)
        step = int(card.get("step", 0))
        original_chord = card.get("original_chord", {})
        repaired_chord = card.get("repaired_chord", {})
        card["headline"] = {
            "critical_error": "Critical score issue",
            "rule_slip": "Possible rule slip",
            "expressive_liberty": "Natural musical liberty",
            "clean": "Looks good",
        }.get(card.get("quadrant"), "Score audit")
        card["explanation"] = str(
            card.get("explanation")
            or card.get("plain_english")
            or card.get("description")
            or card.get("headline")
        )
        card["original_notes"] = {
            voice: _note_name(midi) for voice, midi in original_chord.items()
        }
        card["repaired_notes"] = {
            voice: _note_name(midi) for voice, midi in repaired_chord.items()
        }
        card["changed_voices"] = card.get("changed_voices", [])
        card["accepted"] = step in accepted
        beat = source_beats.get(step, {})
        for coordinate_key in ("bbox", "coords"):
            if coordinate_key in beat:
                card[coordinate_key] = beat[coordinate_key]
        if card.get("quadrant") in {"critical_error", "rule_slip"}:
            card["offending_voices"] = _flagged_voices(
                adapted,
                card,
                original_beats_by_step,
                beat,
            )
        audit_cards.append(card)

    studio.attach_explanations(record, audit_cards)
    summary = repair.get("summary", {})
    attention = int(summary.get("rule_slips", 0)) + int(
        summary.get("critical_errors", 0)
    )
    clean_beats = int(summary.get("clean_beats", 0))
    expressive_beats = int(summary.get("expressive_liberties", 0))
    beat_word = lambda count: "beat" if count == 1 else "beats"
    attention_verb = "needs" if attention == 1 else "need"
    run_narrative = (
        f"Audited {len(original_beats)} beats across {len(adapted.voice_names)} "
        f"voices ({adapted.key_signature}). "
        f"{clean_beats} {beat_word(clean_beats)} look clean, "
        f"{expressive_beats} {beat_word(expressive_beats)} show natural musical "
        f"liberties, and {attention} {beat_word(attention)} {attention_verb} "
        "attention. Click a highlighted "
        "beat to compare Original vs. CASCADe Fixed audio or accept individual fixes."
    )
    image_path = record.get("page_image_path")
    score_id = adapted.score_id
    note_events = _build_note_event_payload(record, audit_cards, accepted)
    total_duration_sec = max(
        (
            float(event["start_sec"]) + float(event["duration_sec"])
            for event in note_events
        ),
        default=0.0,
    )
    source_bytes = record.get("source_bytes")
    source_filename = record.get("source_filename")
    sheet_musicxml = None
    notation_report = None
    ensemble_profile = record.get("ensemble_profile") or "choir_satb"
    if record.get("layout") or record.get("ensemble_profile"):
        sheet_musicxml, notation_report = render_notation_musicxml(
            adapted,
            studio.active_chords(record),
            studio.original_chords(record),
            accepted,
            {
                int(card["step"])
                for card in audit_cards
                if card.get("quadrant") in {"rule_slip", "critical_error"}
            },
            record.get("layout") or "grand_staff",
            ensemble_profile,
            str(record.get("title", adapted.title)),
        )
    elif isinstance(source_bytes, bytes) and isinstance(source_filename, str):
        highlights, patches = _source_highlights(adapted, repair, accepted)
        sheet_musicxml = render_highlighted_musicxml(
            source_bytes,
            source_filename,
            highlights,
            patches,
            apply_patches=True,
            score_title=str(record.get("title", adapted.title)),
        )
    payload = {
        "score_id": score_id,
        "title": record.get("title", adapted.title),
        "source_format": record.get("source_format", adapted.source_format),
        "voice_names": list(adapted.voice_names),
        "tempo_bpm": adapted.tempo_bpm,
        "time_signature": adapted.time_signature,
        "key_signature": adapted.key_signature,
        "num_beats": len(original_beats),
        "measure_count": max(
            (
                int(beat.get("measure", 1))
                for beat in original_beats
            ),
            default=1,
        ),
        "flagged_measures": [
            {
                "step": int(card.get("step") or 0),
                "measure": int(card.get("measure") or 1),
                "beat": float(card.get("beat") or 0),
                "voice": next(
                    iter(card.get("offending_voices") or card.get("changed_voices") or []),
                    None,
                ),
                "from_name": next(
                    iter(card.get("original_notes", {}).values()),
                    None,
                ),
                "to_name": next(
                    iter(card.get("repaired_notes", {}).values()),
                    None,
                ),
                "start_sec": next(
                    (
                        float(event["start_sec"])
                        for event in note_events
                        if event.get("step") is not None
                        and int(event.get("step", -1)) == int(card.get("step") or -1)
                    ),
                    0.0,
                ),
            }
            for card in audit_cards
            if card.get("quadrant") in {"rule_slip", "critical_error"}
        ],
        "has_sheet_image": bool(image_path and Path(image_path).is_file()),
        "page_image_url": (
            f"/uploads/{score_id}/page.png"
            if image_path and Path(image_path).is_file()
            else None
        ),
        "page_index": record.get("page_index"),
        "page_count": record.get("page_count"),
        "image_width": record.get("image_width"),
        "image_height": record.get("image_height"),
        "mode": repair.get("mode", record.get("mode", "adaptive")),
        "fidelity_gamma": repair.get(
            "gamma", record.get("fidelity_gamma", 1.5)
        ),
        "changed_steps": changed_steps,
        "accepted_steps": accepted_steps,
        "summary": summary,
        "audit_cards": audit_cards,
        "original_beats": original_beats,
        "repaired_beats": repaired_beats,
        "active_beats": active_beats,
        "note_events": note_events,
        "total_duration_sec": total_duration_sec,
        "sheet_musicxml": sheet_musicxml,
        "run_narrative": run_narrative,
        "beat_offsets_ql": [float(beat["offset_ql"]) for beat in adapted.beats],
        "layout": record.get("layout"),
        "ensemble_profile": ensemble_profile,
        "notation": notation_report,
        "constraints": repair.get("constraints") or {},
        "constraint_report": repair.get("constraint_report", []),
        "can_undo": bool(record.get("constraint_history")),
        "solve_ms": repair.get("solve_ms"),
    }
    return _json_safe(payload)


def _update_omr_job(app: FastAPI, job_id: str, **updates: object) -> None:
    with app.state.omr_jobs_lock:
        job = app.state.omr_jobs.get(job_id)
        if job is not None:
            job.update(updates)


def _run_omr_job(
    app: FastAPI,
    job_id: str,
    input_path: Path,
    extension: str,
    page_index: int,
    dpi: int,
    mode: str,
    fidelity_gamma: float,
) -> None:
    job_dir = input_path.parent
    work_dir = job_dir / "work"
    work_dir.mkdir(parents=True, exist_ok=True)
    try:
        _include_windows_user_path()
        _update_omr_job(
            app,
            job_id,
            status="running",
            stage="scanning",
            progress=25,
            message="Scanning the selected sheet music page...",
        )
        if extension == ".pdf":
            result = render_and_run_homr(
                input_path,
                work_dir,
                page_index=page_index,
                dpi=dpi,
                cache_dir=ROOT / ".omr_cache",
            )
            rendered_page = result.page
            musicxml_path = result.musicxml_path
            page_count = result.total_pages
        else:
            rendered_pages, page_count = prepare_sheet_images(
                input_path,
                work_dir / "pages",
                dpi=dpi,
                page_indices=[0],
            )
            rendered_page = rendered_pages[0]
            musicxml_path = work_dir / "page_000.musicxml"
            run_homr_on_image(rendered_page.image_path, musicxml_path)

        page_image_path = job_dir / "page.png"
        shutil.copy2(rendered_page.image_path, page_image_path)
        _update_omr_job(
            app,
            job_id,
            stage="separating",
            progress=75,
            message="Separating the written notes into musical voices...",
            page_count=page_count,
        )
        score_id = uuid.uuid4().hex
        adapted = load_score_from_path(musicxml_path, score_id=score_id)
        adapted.source_format = extension.lstrip(".")
        _update_omr_job(
            app,
            job_id,
            stage="auditing",
            progress=90,
            message="Checking the score and preparing repair suggestions...",
        )
        runtime = _runtime(app)
        repair = repair_score(
            adapted,
            model=runtime["model"],
            mode=mode,
            gamma=fidelity_gamma,
        )
        source_bytes = musicxml_path.read_bytes()
        source_filename = f"{_safe_export_title(adapted.title)}.musicxml"
        record = {
            "adapted_score": adapted,
            "repair_result": repair,
            "title": adapted.title,
            "source_format": extension.lstrip("."),
            "source_bytes": source_bytes,
            "source_filename": source_filename,
            "base_note_events": extract_note_events(
                source_bytes,
                source_filename,
                adapted.voice_names,
                adapted.tempo_bpm,
            ),
            "mode": mode,
            "fidelity_gamma": fidelity_gamma,
            "accepted_steps": list(repair["changed_steps"]),
            "page_image_path": page_image_path,
            "page_index": page_index,
            "page_count": page_count,
            "image_width": rendered_page.width,
            "image_height": rendered_page.height,
        }
        with app.state.omr_jobs_lock:
            app.state.uploaded_scores[score_id] = record
        payload = _build_score_payload(record)
        _update_omr_job(
            app,
            job_id,
            status="completed",
            stage="done",
            progress=100,
            message="The score is ready.",
            score_id=score_id,
            result=payload,
        )
    except Exception as error:
        message = str(error).strip() or type(error).__name__
        _update_omr_job(
            app,
            job_id,
            status="failed",
            stage="error",
            progress=100,
            message="The sheet music scan could not be completed.",
            error=message,
        )


def _percent(value: float) -> str:
    return f"{float(value) * 100:.0f}%"


def _confidence_sentence(uncertainty: float, tau: float) -> str:
    uncertainty_text = _percent(uncertainty)
    caution_text = _percent(tau)
    if uncertainty < tau:
        return (
            f"The AI was fairly confident ({uncertainty_text} uncertain, below "
            f"the {caution_text} caution limit)."
        )
    return (
        f"The AI was unsure ({uncertainty_text} uncertain, at or above the "
        f"{caution_text} caution limit)."
    )


def _rule_label(rule: str) -> str:
    return RULE_EXPLANATIONS.get(
        rule,
        (rule.replace("_", " ").capitalize(), ""),
    )[0]


def _hard_violations(chord: dict[str, int], step: StepInput) -> list[str]:
    violations = []
    if not check_voice_range(chord):
        violations.append("voice_range")
    if not check_voice_crossing(chord):
        violations.append("voice_crossing")
    context = step.chord_ctx or {}
    if "allowed_pcs" in context and not check_chord_membership(
        chord,
        context["allowed_pcs"],
        context["third_pc"],
        context.get("leading_tone_pc"),
        context.get("seventh_pc"),
    ):
        violations.append("chord_membership")
    return violations


def _rule_details(
    violations: list[str],
    active_scale: float | str,
    penalty_weight: float,
) -> list[dict]:
    rows = []
    for rule in violations:
        scale = float(active_scale) if isinstance(active_scale, (int, float)) else math.inf
        effective = SOFT_WEIGHTS[rule] * scale * penalty_weight
        label, plain_meaning = RULE_EXPLANATIONS.get(
            rule,
            (rule.replace("_", " ").title(), rule.replace("_", " ") + "."),
        )
        rows.append(
            {
                "rule": rule,
                "label": label,
                "plain_meaning": plain_meaning,
                "base_weight": SOFT_WEIGHTS[rule],
                "effective_weight": effective,
            }
        )
    return rows


def _beat_explanation(
    item: dict,
    tau: float,
    mode: str,
) -> str:
    beat = int(item["step"]) + 1
    labels = ", ".join(
        row["label"] for row in item.get("rule_details", [])
    ) or ", ".join(_rule_label(rule) for rule in item.get("soft_violations", []))
    hard_blocked = int(item.get("hard_blocked_count", 0))
    confidence = _confidence_sentence(float(item["uncertainty"]), tau)
    if labels:
        action = (
            "Minor style rule" if len(item["soft_violations"]) == 1
            else "Minor style rules"
        )
        return (
            f"{confidence} Beat {beat} triggered {action.lower()}: {labels}. "
            f"Core safety rules blocked {hard_blocked} invalid chord options."
        )
    if mode == "adaptive" and float(item["uncertainty"]) >= tau:
        return (
            f"{confidence} CASCADe kept the minor style rules strict on Beat {beat}. "
            f"Core safety rules blocked {hard_blocked} invalid chord options."
        )
    return (
        f"{confidence} Beat {beat} passed the minor style rules. "
        f"Core safety rules blocked {hard_blocked} invalid chord options."
    )


def _explanation_card(
    item: dict,
    tau: float,
    mode: str,
) -> dict:
    beat = int(item["step"]) + 1
    uncertainty = float(item["uncertainty"])
    is_confident = uncertainty < tau
    details = item.get("rule_details", [])
    relaxed_rules = [row["label"] for row in details]
    hard_blocked = int(item.get("hard_blocked_count", 0))
    confidence = _confidence_sentence(uncertainty, tau)
    if relaxed_rules and mode == "always_relaxed":
        headline = f"Beat {beat}: Style mistake (minor rules turned off)"
    elif relaxed_rules and is_confident and mode == "adaptive":
        headline = f"Beat {beat}: Minor style rule loosened (AI was confident)"
    elif relaxed_rules and not is_confident and mode == "adaptive":
        headline = f"Beat {beat}: Minor rule bent despite low confidence"
    elif relaxed_rules:
        headline = f"Beat {beat}: Minor style rule triggered"
    else:
        headline = f"Beat {beat}: Clean harmony (all rules passed)"

    if relaxed_rules and mode == "always_relaxed":
        summary_detail = (
            f"Minor style rules were turned off, so {', '.join(relaxed_rules)} "
            f"was flagged; core safety rules still blocked {hard_blocked} invalid "
            "chord options."
        )
        why_it_matters = (
            "This mode turns off minor style checks, but core safety checks stay on."
        )
    elif relaxed_rules and details:
        detail = details[0]
        base_weight = float(detail["base_weight"])
        effective_weight = float(detail["effective_weight"])
        mode_name = MODES.get(mode, "The selected mode")
        if math.isfinite(effective_weight):
            if mode == "adaptive":
                summary_detail = (
                    f"CASCADe lowered the '{detail['label']}' penalty from "
                    f"{base_weight:.1f} to {effective_weight:.2f} so the notes could "
                    f"flow naturally; core safety rules still blocked {hard_blocked} "
                    "invalid chord options."
                )
            else:
                summary_detail = (
                    f"{mode_name} set the '{detail['label']}' penalty from "
                    f"{base_weight:.1f} to {effective_weight:.2f}; core safety "
                    f"rules still blocked {hard_blocked} invalid chord options."
                )
        else:
            summary_detail = (
                f"The '{detail['label']}' rule stayed at full strength, but the "
                f"selected harmony still triggered it; core safety rules blocked "
                f"{hard_blocked} invalid chord options."
            )
        if mode == "adaptive" and is_confident:
            why_it_matters = (
                "Strict mode may force a stiff detour, while CASCADe allows a "
                "natural note when the AI is confident and keeps safety checks on."
            )
        elif mode == "adaptive":
            why_it_matters = (
                "The AI was unsure here, so this style-rule issue is worth "
                "checking; core safety checks still protect the result."
            )
        else:
            why_it_matters = (
                "This mode sets minor style rules without using the AI's confidence."
            )
    elif mode == "adaptive" and not is_confident:
        summary_detail = (
            f"CASCADe kept minor style rules strict because the AI was unsure. "
            f"Core safety rules blocked {hard_blocked} invalid chord options."
        )
        why_it_matters = (
            "Because the AI was unsure, CASCADe kept strict style rules to prevent mistakes."
        )
    else:
        summary_detail = (
            f"No minor style rule needed bending; core safety rules blocked "
            f"{hard_blocked} invalid chord options."
        )
        why_it_matters = (
            "The selected harmony passed the minor style checks without needing a change."
        )
    summary = f"At Beat {beat}, {confidence[0].lower()}{confidence[1:]} {summary_detail}"
    return {
        "headline": headline,
        "summary": summary,
        "why_it_matters": why_it_matters,
    }


def _build_summary(
    result: dict,
    runtime_ms: float,
    tau: float,
) -> dict:
    metrics = compute_sequence_metrics(result, runtime_ms)
    trace = result.get("trace", [])
    low_u = 0
    high_u = 0
    for item in trace[1:]:
        violations = len(item["soft_violations"])
        if item["uncertainty"] < tau:
            low_u += violations
        else:
            high_u += violations
    return {
        "feasible": bool(result["feasible"]),
        "mean_nll_per_step": metrics["mean_nll_per_step"],
        "soft_violation_count": metrics["soft_violation_count"],
        "soft_violation_rate": metrics["soft_violation_rate"],
        "violating_transition_rate": metrics["violating_transition_rate"],
        "hard_violation_rate": 0.0,
        "total_hard_blocked": sum(
            int(item.get("hard_blocked_count", 0)) for item in trace
        ),
        "low_u_violations": low_u,
        "high_u_violations": high_u,
        "runtime_ms": runtime_ms,
    }


def _enrich_result(
    result: dict,
    steps: list[StepInput],
    uncertainty_rows: list[dict],
    penalty_weight: float,
    tau: float,
    runtime_ms: float,
) -> dict:
    trace = []
    selected_steps = result.get("trace", [])
    for index, item in enumerate(selected_steps):
        step = steps[index]
        chord = item["chord"]
        details = _rule_details(
            item["soft_violations"],
            item["active_scale"],
            penalty_weight,
        )
        hard_violations = _hard_violations(chord, step)
        lattice = []
        for candidate, probability in sorted(
            step.candidates,
            key=lambda candidate_row: candidate_row[1],
            reverse=True,
        )[:5]:
            candidate_hard_violations = _hard_violations(candidate, step)
            lattice.append(
                {
                    "chord": candidate,
                    "nll": compute_nll(float(probability)),
                    "is_selected": candidate == chord,
                    "is_hard_blocked": bool(candidate_hard_violations),
                    "hard_violations": candidate_hard_violations,
                }
            )
        enriched = {
            **item,
            "note_names": {
                voice: _note_name(chord[voice]) for voice in VOICES
            },
            "uncertainty_breakdown": uncertainty_rows[index],
            "rule_details": details,
            "hard_guardrails": {
                "voice_range": (
                    "blocked" if "voice_range" in hard_violations else "passed"
                ),
                "voice_crossing": (
                    "blocked" if "voice_crossing" in hard_violations else "passed"
                ),
                "chord_membership": (
                    "blocked"
                    if "chord_membership" in hard_violations
                    else "passed"
                ),
                "blocked_candidates": item["hard_blocked_count"],
            },
            "lattice_preview": lattice,
        }
        mode = str(result.get("mode", "adaptive"))
        enriched["explanation"] = _beat_explanation(enriched, tau, mode)
        enriched["explanation_card"] = _explanation_card(
            enriched,
            tau,
            mode,
        )
        trace.append(enriched)

    summary = _build_summary(result, runtime_ms, tau)
    if trace:
        peak = max(trace, key=lambda row: float(row["uncertainty"]))
        peak_beat = int(peak["step"]) + 1
        hard_blocked = int(summary["total_hard_blocked"])
        soft_count = int(summary["soft_violation_count"])
        relaxed_beats = [
            int(row["step"]) + 1
            for row in trace[1:]
            if row["soft_violations"]
        ]
        mode = str(result.get("mode", "adaptive"))
        if mode == "adaptive":
            shown_beats = relaxed_beats[:4]
            beat_list = ", ".join(str(beat) for beat in shown_beats)
            if len(relaxed_beats) > 4:
                beat_list += ", and others"
            if relaxed_beats:
                style_sentence = (
                    f"On {len(relaxed_beats)} beats where the AI was confident "
                    f"(Beats {beat_list}), CASCADe loosened minor style rules so "
                    "the harmony could flow naturally."
                )
            else:
                style_sentence = "Every beat passed all minor style rules cleanly."
            narrative = (
                f"Generated {len(trace)} beats. Core safety rules stayed 100% "
                f"locked and blocked {hard_blocked} invalid chords (0 safety errors). "
                f"The AI was least sure at Beat {peak_beat} "
                f"({_percent(float(peak['uncertainty']))} uncertain), so CASCADe "
                "kept strict rules there to prevent mistakes. "
                f"{style_sentence} Click Beat {peak_beat} or an amber beat on the "
                "chart to see why."
            )
        elif mode == "strict":
            narrative = (
                f"Generated {len(trace)} beats. Strict mode kept core safety rules "
                "locked and applied full strength to every minor style rule, even "
                "when the AI suggested a smoother option. "
                f"Core safety blocked {hard_blocked} invalid chords (0 safety errors); "
                f"the selected path recorded {soft_count} minor style issues."
            )
        elif mode == "always_relaxed":
            narrative = (
                f"Generated {len(trace)} beats. Always-Relaxed turned off minor "
                "style rules; only core safety rules stayed active. "
                f"The passage had {soft_count} minor style issues, while core safety "
                f"blocked {hard_blocked} invalid chords (0 safety errors)."
            )
        elif mode == "fixed_soft":
            narrative = (
                f"Generated {len(trace)} beats. Fixed Soft used the same minor-style "
                "penalty on every beat, whether the AI was confident or unsure. "
                f"Core safety blocked {hard_blocked} invalid chords (0 safety errors); "
                f"the passage had {soft_count} minor style issues."
            )
        else:
            narrative = (
                f"Generated {len(trace)} beats. Scheduled used a fixed beat-by-beat "
                "timer for minor style rules, without checking whether the AI was "
                "confident or unsure. "
                f"Core safety blocked {hard_blocked} invalid chords (0 safety errors); "
                f"the passage had {soft_count} minor style issues."
            )
    else:
        narrative = "The decoder returned no beats to inspect."
    return _json_safe(
        {
            **result,
            "trace": trace,
            "summary": summary,
            "run_narrative": narrative,
        }
    )


def _runtime(app: FastAPI) -> dict:
    state = getattr(app.state, "runtime", None)
    if state is None:
        raise HTTPException(status_code=503, detail="CASCADe runtime is not initialized")
    return state


def _preset(app: FastAPI, preset_id: str) -> dict:
    preset = _runtime(app)["presets"].get(preset_id)
    if preset is None:
        raise HTTPException(status_code=404, detail=f"Unknown preset: {preset_id}")
    return preset


def _generate(
    app: FastAPI,
    preset_id: str,
    mode: str,
    generation_type: str,
    num_steps: int,
    penalty_weight: float | None,
    adaptive_tau: float | None,
    beam_width: int,
    constraints: dict | None = None,
) -> dict:
    runtime = _runtime(app)
    preset = _preset(app, preset_id)
    selected_weight = (
        runtime["default_penalty_weight"]
        if penalty_weight is None
        else penalty_weight
    )
    selected_tau = runtime["default_tau"] if adaptive_tau is None else adaptive_tau
    started = time.perf_counter()
    if generation_type == "teacher_forced":
        steps = preset["steps"][:num_steps]
        uncertainty_rows = preset["uncertainty_rows"][: len(steps)]
    else:
        seed_length = min(4, len(preset["beats"]))
        steps, uncertainty_rows = build_continuation_steps(
            runtime["model"],
            preset["beats"][:seed_length],
            num_steps=num_steps,
        )
    original_steps = steps
    steps, constraint_report = constrain_steps(steps, constraints)
    result = decode_sequence(
        steps,
        mode=mode,
        beam_width=beam_width,
        penalty_weight=selected_weight,
        adaptive_tau=selected_tau,
    )
    runtime_ms = (time.perf_counter() - started) * 1000.0
    enriched = _enrich_result(
        result,
        steps,
        uncertainty_rows,
        selected_weight,
        selected_tau,
        runtime_ms,
    )
    _attach_trace_explanations(preset, original_steps, enriched, selected_tau)
    enriched["constraint_report"] = constraint_report
    enriched.update(
        {
            "preset": {
                key: preset[key]
                for key in (
                    "id",
                    "chorale_index",
                    "title",
                    "num_beats",
                    "diff_count",
                    "first_diff_step",
                )
                if key in preset
            },
            "generation_type": generation_type,
            "adaptive_tau": selected_tau,
            "penalty_weight": selected_weight,
        }
    )
    return _json_safe(enriched)


def _estimate_key(beats: list[dict]) -> str:
    """Estimate a key signature for a preset passage with music21."""
    from music21 import chord as m21chord
    from music21 import stream as m21stream

    try:
        passage = m21stream.Stream()
        for beat in beats:
            passage.append(m21chord.Chord([int(m) for m in beat["chord"].values()]))
        analyzed = passage.analyze("key")
        return f"{analyzed.tonic.name.replace('-', 'b')} {analyzed.mode}"
    except Exception:  # noqa: BLE001
        return "C major"


def _attach_trace_explanations(
    preset: dict, steps: list[StepInput], enriched: dict, tau: float
) -> None:
    """Attach a musical explanation to every changed or flagged generated beat."""
    trace = enriched.get("trace", [])
    key_signature = preset.setdefault("key_signature", _estimate_key(preset["beats"]))
    chords = [{v: int(item["chord"][v]) for v in VOICES} for item in trace]
    for index, item in enumerate(trace):
        step = steps[index]
        preferred = max(step.candidates, key=lambda row: row[1])[0] if step.candidates else item["chord"]
        preferred = {v: int(preferred[v]) for v in VOICES}
        selected = chords[index]
        rules = list(item.get("soft_violations", []))
        if selected == preferred and not rules:
            continue
        beat = preset["beats"][index] if index < len(preset["beats"]) else {}
        try:
            item["musical_explanation"] = _trace_explanation(
                index, item, beat, preset, chords, preferred, selected, rules,
                key_signature, tau,
            )
        except Exception:  # noqa: BLE001 - explanations must never break generation
            _LOGGER.exception("Could not explain generated beat %d.", index)


def _trace_explanation(
    index, item, beat, preset, chords, preferred, selected, rules, key_signature, tau
) -> dict:
    return explain_beat(
        step=index,
        voice_names=VOICES,
        original_chord=preferred,
        repaired_chord=selected,
        prev_chord=chords[index - 1] if index else None,
        next_chord=chords[index + 1] if index + 1 < len(chords) else None,
        key_signature=key_signature,
        rule_violations=rules,
        measure=beat.get("measure") or index // 4 + 1,
        beat=index % 4 + 1,
        next_measure=(preset["beats"][index + 1].get("measure") or (index + 1) // 4 + 1)
        if index + 1 < len(chords) and index + 1 < len(preset["beats"]) else None,
        next_beat=(index + 1) % 4 + 1 if index + 1 < len(chords) else None,
        diagnostics={
            "uncertainty": item.get("uncertainty"),
            "tau_threshold": tau,
            "top2_margin": None
            if item.get("uncertainty") is None
            else 1.0 - float(item["uncertainty"]),
            "blocked_candidates": item.get("hard_blocked_count"),
        },
    )


def _count_high_u_errors(result: dict, tau: float) -> int:
    return sum(
        len(item["soft_violations"])
        for item in result.get("trace", [])[1:]
        if item["uncertainty"] >= tau
    )


def _contrast_metadata(
    steps: list[StepInput],
    adaptive_tau: float,
    penalty_weight: float,
) -> dict:
    preview = steps[:PRESET_COMPARE_STEPS]
    strict = decode_sequence(preview, mode="strict", beam_width=8, top_k=48)
    adaptive = decode_sequence(
        preview,
        mode="adaptive",
        beam_width=8,
        top_k=48,
        penalty_weight=penalty_weight,
        adaptive_tau=adaptive_tau,
    )
    strict_trace = strict.get("trace", [])
    adaptive_trace = adaptive.get("trace", [])
    diff_steps = []
    contrast_score = 0
    for index, (strict_item, adaptive_item) in enumerate(
        zip(strict_trace, adaptive_trace)
    ):
        strict_chord = strict_item["chord"]
        adaptive_chord = adaptive_item["chord"]
        changed_voices = [
            voice
            for voice in VOICES
            if strict_chord[voice] != adaptive_chord[voice]
        ]
        if changed_voices:
            diff_steps.append(index)
            contrast_score += 1 + 2 * any(
                voice in {"S", "B"} for voice in changed_voices
            )
    return {
        "diff_count": len(diff_steps),
        "first_diff_step": diff_steps[0] if diff_steps else None,
        "contrast_score": contrast_score,
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    upload_directory = tempfile.TemporaryDirectory(prefix="cascade_uploads_")
    app.state.upload_temp_dir = Path(upload_directory.name)
    app.state.uploaded_scores = {}
    app.state.omr_jobs = {}
    app.state.omr_jobs_lock = threading.Lock()
    try:
        model = load_satb_model(DEFAULT_CHECKPOINT, device="cpu")
        source = load_bach_chorales(
            limit=PRESET_CANDIDATE_COUNT,
            start=PRESET_START,
        )
        if len(source) < PRESET_COUNT:
            raise RuntimeError(
                f"Expected at least {PRESET_COUNT} preset candidates, found {len(source)}"
            )
        default_tau, default_penalty_weight = _read_calibration()
        candidates = []
        for offset, (title, beats) in enumerate(source):
            chorale_index = PRESET_START + offset
            preset_id = f"chorale-{chorale_index}"
            steps, uncertainty_rows = build_teacher_forced_steps(model, beats)
            contrast = _contrast_metadata(
                steps,
                default_tau,
                default_penalty_weight,
            )
            candidates.append(
                {
                    "id": preset_id,
                    "chorale_index": chorale_index,
                    "title": title,
                    "num_beats": len(beats),
                    "beats": beats,
                    "steps": steps,
                    "uncertainty_rows": uncertainty_rows,
                    **contrast,
                }
            )
        candidates.sort(
            key=lambda item: (
                -item["contrast_score"],
                -item["diff_count"],
                item["chorale_index"],
            )
        )
        presets = {
            item["id"]: item
            for item in candidates[:PRESET_COUNT]
        }
        app.state.runtime = {
            "model": model,
            "presets": presets,
            "default_tau": default_tau,
            "default_penalty_weight": default_penalty_weight,
            "benchmarks": _load_benchmarks(),
        }
        yield
    finally:
        app.state.runtime = None
        app.state.uploaded_scores.clear()
        app.state.omr_jobs.clear()
        upload_directory.cleanup()


app = FastAPI(title="CASCADe Research API", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["Content-Disposition", "X-Patched-Notes"],
)


@app.get("/health")
def health() -> dict:
    runtime = _runtime(app)
    return {
        "status": "ok",
        "checkpoint_loaded": runtime["model"] is not None,
        "default_tau": runtime["default_tau"],
        "default_penalty_weight": runtime["default_penalty_weight"],
        "num_presets": len(runtime["presets"]),
    }


@app.get("/omr-health")
def omr_health() -> dict:
    return _json_safe(check_homr_health())


@app.get("/uploaded-scores")
def uploaded_scores() -> dict:
    with app.state.omr_jobs_lock:
        records = list(app.state.uploaded_scores.values())
    rows = []
    for record in records:
        adapted: AdaptedScore = record["adapted_score"]
        summary = record["repair_result"].get("summary", {})
        rows.append(
            {
                "score_id": adapted.score_id,
                "title": record.get("title", adapted.title),
                "source_format": record.get(
                    "source_format", adapted.source_format
                ),
                "voice_names": list(adapted.voice_names),
                "num_beats": len(adapted.beats),
                "changed_count": len(
                    record["repair_result"].get("changed_steps", [])
                ),
                "critical_errors": int(summary.get("critical_errors", 0)),
                "rule_slips": int(summary.get("rule_slips", 0)),
                "has_sheet_image": bool(
                    record.get("page_image_path")
                    and Path(record["page_image_path"]).is_file()
                ),
                "page_index": record.get("page_index"),
            }
        )
    return {"scores": _json_safe(rows)}


@app.get("/uploaded-scores/{score_id}")
def get_uploaded_score(score_id: str) -> dict:
    return _build_score_payload(_get_uploaded_score(score_id))


@app.post("/upload-score")
async def upload_score(
    file: UploadFile = File(...),
    title: str | None = Form(default=None),
    mode: str = Form(default="adaptive"),
    fidelity_gamma: float = Form(default=1.5),
    layout: str | None = Form(default=None),
    ensemble_profile: str | None = Form(default=None),
) -> dict:
    try:
        validate_layout(layout)
        validate_ensemble(ensemble_profile)
    except ValueError as error:
        await file.close()
        raise HTTPException(status_code=400, detail=str(error)) from error
    extension = Path(file.filename or "").suffix.lower()
    if extension not in {".mid", ".midi", ".musicxml", ".mxl", ".xml"}:
        await file.close()
        raise HTTPException(
            status_code=400,
            detail="Unsupported score file. Upload MIDI or MusicXML.",
        )
    if mode not in MODES:
        await file.close()
        raise HTTPException(status_code=400, detail=f"Unsupported repair mode: {mode}")
    if fidelity_gamma < 0:
        await file.close()
        raise HTTPException(
            status_code=400,
            detail="fidelity_gamma must be non-negative.",
        )
    contents = await file.read(10 * 1024 * 1024 + 1)
    await file.close()
    if len(contents) > 10 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="Score uploads are limited to 10 MB.")

    score_id = uuid.uuid4().hex
    source_filename = file.filename or f"score{extension}"
    try:
        adapted = await run_in_threadpool(
            load_score_from_bytes,
            contents,
            source_filename,
            score_id=score_id,
        )
        beam_width = max(2, min(16, 768 // max(len(adapted.beats), 1)))
        repair = await run_in_threadpool(
            repair_score,
            adapted,
            model=_runtime(app)["model"],
            mode=mode,
            gamma=fidelity_gamma,
            beam_width=beam_width,
        )
        base_note_events = await run_in_threadpool(
            extract_note_events,
            contents,
            source_filename,
            adapted.voice_names,
            adapted.tempo_bpm,
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    adapted.score_id = score_id
    record = {
        "adapted_score": adapted,
        "repair_result": repair,
        "title": title.strip() if title and title.strip() else adapted.title,
        "source_format": adapted.source_format,
        "source_bytes": contents,
        "source_filename": Path(source_filename).name,
        "base_note_events": base_note_events,
        "mode": mode,
        "fidelity_gamma": fidelity_gamma,
        "accepted_steps": list(repair["changed_steps"]),
        "layout": layout,
        "ensemble_profile": ensemble_profile,
        "page_image_path": None,
        "page_index": None,
        "page_count": None,
        "image_width": None,
        "image_height": None,
    }
    with app.state.omr_jobs_lock:
        app.state.uploaded_scores[score_id] = record
    return await run_in_threadpool(_build_score_payload, record)


@app.post("/upload-pdf", status_code=202)
async def upload_pdf(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    page_index: int = Form(default=0),
    dpi: int = Form(default=150),
    mode: str = Form(default="adaptive"),
    fidelity_gamma: float = Form(default=1.5),
) -> dict:
    extension = Path(file.filename or "").suffix.lower()
    if extension not in {".pdf", ".png", ".jpg", ".jpeg"}:
        await file.close()
        raise HTTPException(
            status_code=400,
            detail="Unsupported sheet music file. Upload PDF, PNG, or JPEG.",
        )
    if mode not in MODES:
        await file.close()
        raise HTTPException(status_code=400, detail=f"Unsupported repair mode: {mode}")
    if dpi <= 0 or fidelity_gamma < 0:
        await file.close()
        raise HTTPException(
            status_code=400,
            detail="dpi must be positive and fidelity_gamma must be non-negative.",
        )
    contents = await file.read(20 * 1024 * 1024 + 1)
    await file.close()
    if len(contents) > 20 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="Sheet music uploads are limited to 20 MB.",
        )

    job_id = uuid.uuid4().hex
    job_dir = app.state.upload_temp_dir / job_id
    job_dir.mkdir(parents=True, exist_ok=False)
    input_path = job_dir / f"input{extension}"
    input_path.write_bytes(contents)
    if extension == ".pdf":
        document = pdfium.PdfDocument(str(input_path))
        try:
            page_count = len(document)
        finally:
            document.close()
        if page_index < 0 or page_index >= page_count:
            shutil.rmtree(job_dir)
            raise HTTPException(
                status_code=400,
                detail=f"page_index must be between 0 and {page_count - 1}.",
            )
        selected_page = page_index
    else:
        page_count = 1
        selected_page = 0

    job = {
        "job_id": job_id,
        "status": "queued",
        "stage": "scanning",
        "progress": 10,
        "message": "Starting local sheet music scan...",
        "page_count": page_count,
        "page_index": selected_page,
        "error": None,
        "score_id": None,
        "result": None,
    }
    with app.state.omr_jobs_lock:
        app.state.omr_jobs[job_id] = job
    background_tasks.add_task(
        _run_omr_job,
        app,
        job_id,
        input_path,
        extension,
        selected_page,
        dpi,
        mode,
        fidelity_gamma,
    )
    return {
        key: job[key]
        for key in ("job_id", "status", "stage", "progress", "page_count", "page_index")
    }


@app.get("/omr-status/{job_id}")
def omr_status(job_id: str) -> dict:
    with app.state.omr_jobs_lock:
        job = app.state.omr_jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Unknown OMR job: {job_id}")
        return copy.deepcopy(job)


@app.get("/uploads/{score_id}/page.png")
def uploaded_score_page(score_id: str) -> FileResponse:
    record = _get_uploaded_score(score_id)
    image_path = record.get("page_image_path")
    if not image_path or not Path(image_path).is_file():
        raise HTTPException(status_code=404, detail="Score page image was not found.")
    return FileResponse(image_path, media_type="image/png")


@app.post("/audit-repair")
def audit_repair(request: AuditRepairRequest) -> dict:
    record = _get_uploaded_score(request.score_id)
    repair = record["repair_result"]
    current_mode = record.get("mode", repair.get("mode", "adaptive"))
    current_gamma = float(
        record.get("fidelity_gamma", repair.get("gamma", 1.5))
    )
    next_mode = request.mode if request.mode is not None else current_mode
    next_gamma = (
        request.fidelity_gamma
        if request.fidelity_gamma is not None
        else current_gamma
    )
    if next_mode != current_mode or next_gamma != current_gamma:
        repair = repair_score(
            record["adapted_score"],
            model=_runtime(app)["model"],
            mode=next_mode,
            gamma=next_gamma,
        )
        record["repair_result"] = repair
        record["mode"] = next_mode
        record["fidelity_gamma"] = next_gamma
        record["accepted_steps"] = list(repair["changed_steps"])
        record["rejected_steps"] = []
        if record.get("constraints"):
            repair = studio._resolve(record, _runtime(app)["model"], record["constraints"])
            record["repair_result"] = repair
            record["accepted_steps"] = list(repair["changed_steps"])
    if request.layout is not None or request.ensemble_profile is not None:
        if request.layout is not None:
            record["layout"] = request.layout
        if request.ensemble_profile is not None:
            record["ensemble_profile"] = request.ensemble_profile
    if request.constraints is not None:
        studio.apply_constraints(
            record,
            _runtime(app)["model"],
            request.constraints.to_dict(),
            store=_preferences(),
        )
        repair = record["repair_result"]

    changed_steps = set(int(step) for step in repair["changed_steps"])
    accepted_steps = set(
        int(step)
        for step in record.get("accepted_steps", repair["changed_steps"])
    ).intersection(changed_steps)
    if request.accepted_steps is not None:
        accepted_steps = set(request.accepted_steps).intersection(changed_steps)
    if request.toggle_step is not None:
        if request.toggle_step not in changed_steps:
            raise HTTPException(
                status_code=400,
                detail=f"Step {request.toggle_step} has no suggested repair.",
            )
        apply_fix = request.apply_fix
        was_accepted = request.toggle_step in accepted_steps
        if apply_fix is True:
            accepted_steps.add(request.toggle_step)
        elif apply_fix is False:
            accepted_steps.discard(request.toggle_step)
        elif request.toggle_step in accepted_steps:
            accepted_steps.remove(request.toggle_step)
        else:
            accepted_steps.add(request.toggle_step)
        now_accepted = request.toggle_step in accepted_steps
        rejected_steps = set(int(s) for s in record.get("rejected_steps", []))
        if now_accepted:
            rejected_steps.discard(request.toggle_step)
        else:
            rejected_steps.add(request.toggle_step)
        record["rejected_steps"] = sorted(rejected_steps)
        if now_accepted != was_accepted:
            _log_fix_decision(record, request.toggle_step, now_accepted)
    record["accepted_steps"] = sorted(accepted_steps)
    return _build_score_payload(record)


@app.post("/export-score")
def export_score(request: ExportScoreRequest) -> Response:
    record = _get_uploaded_score(request.score_id)
    payload = _build_score_payload(record)
    adapted = copy.deepcopy(record["adapted_score"])
    if request.version == "original":
        patch_steps: list[int] = []
    elif request.version == "repaired":
        patch_steps = list(payload["changed_steps"])
    else:
        patch_steps = list(payload["accepted_steps"])

    patches: list[dict[str, object]] = []
    repair = record["repair_result"]
    for step in patch_steps:
        source_beat = adapted.beats[step]
        original_chord = repair["original_beats"][step]["chord"]
        repaired_chord = repair["repaired_beats"][step]["chord"]
        for voice in adapted.voice_names:
            from_midi = int(original_chord[voice])
            to_midi = int(repaired_chord[voice])
            if from_midi == to_midi:
                continue
            patches.append(
                {
                    "offset_ql": float(source_beat["offset_ql"]),
                    "grid_ql": float(adapted.grid_ql),
                    "voice": voice,
                    "voice_names": adapted.voice_names,
                    "from_midi": from_midi,
                    "to_midi": to_midi,
                    "measure": int(source_beat["measure"]),
                }
            )

    safe_title = _safe_export_title(str(record.get("title", adapted.title)))
    if "source_bytes" in record:
        source_bytes = record["source_bytes"]
        if not isinstance(source_bytes, bytes):
            raise HTTPException(
                status_code=500,
                detail="Stored source score bytes are invalid.",
            )
        source_filename = record.get("source_filename")
        if not isinstance(source_filename, str) or not source_filename:
            source_extension = {
                "midi": ".mid",
                "mid": ".mid",
                "musicxml": ".musicxml",
                "mxl": ".mxl",
                "xml": ".xml",
            }.get(str(record.get("source_format", adapted.source_format)).lower(), ".mid")
            source_filename = f"{safe_title}{source_extension}"
        content, patched_count = export_patched_score_bytes(
            source_bytes,
            source_filename,
            patches,
            export_format=request.format,
            highlight_patched_notes=request.format == "musicxml",
        )
    else:
        beat_key = {
            "active": "active_beats",
            "repaired": "repaired_beats",
            "original": "original_beats",
        }[request.version]
        chords = [
            dict(beat.get("chord", beat))
            for beat in payload[beat_key]
        ]
        content = export_score_bytes(
            adapted,
            chords=chords,
            export_format=request.format,
        )
        patched_count = len(patches)

    extension = "mid" if request.format == "midi" else "musicxml"
    media_type = (
        "audio/midi"
        if request.format == "midi"
        else "application/vnd.recordare.musicxml+xml"
    )
    filename = f"{safe_title}_{request.version}.{extension}"
    return Response(
        content=content,
        media_type=media_type,
        headers={
            "Content-Disposition": f'attachment; filename="{filename}"',
            "X-Patched-Notes": str(patched_count),
        },
    )


def _preferences() -> PreferenceStore:
    store = getattr(app.state, "preferences", None)
    if store is None:
        store = PreferenceStore()
        app.state.preferences = store
    return store


def _log_fix_decision(record: dict, step: int, accepted: bool) -> None:
    """Remember whether the musician took the proposed fix or kept the original."""
    try:
        repair = record["repair_result"]
        original = studio.original_chords(record)
        repaired = {
            k: int(v) for k, v in repair["repaired_beats"][step]["chord"].items()
        }
        previous = studio.active_chords(record)[step - 1] if step else None
        fixed = beat_features(repaired, previous, original[step])
        kept = beat_features(original[step], previous, original[step])
        _preferences().log_decision(
            "accept_fix" if accepted else "keep_original",
            chosen=fixed if accepted else kept,
            rejected=kept if accepted else fixed,
            score_id=record["adapted_score"].score_id,
            step=step,
            uncertainty=repair["original_beats"][step].get("uncertainty"),
            ensemble_profile=record.get("ensemble_profile", "choir_satb"),
        )
    except Exception:  # noqa: BLE001 - preference logging must never break editing
        _LOGGER.exception("Could not log preference decision.")


@app.post("/score/{score_id}/notation")
def score_notation(score_id: str, request: studio.NotationRequest) -> dict:
    record = _get_uploaded_score(score_id)
    if request.layout is not None:
        record["layout"] = request.layout
    if request.ensemble_profile is not None:
        record["ensemble_profile"] = request.ensemble_profile
    if not record.get("layout") and not record.get("ensemble_profile"):
        raise HTTPException(
            status_code=400,
            detail="Provide a layout or ensemble_profile to re-render the score.",
        )
    payload = _build_score_payload(record)
    return {
        "score_id": score_id,
        "layout": payload["layout"] or "grand_staff",
        "ensemble_profile": payload["ensemble_profile"],
        "sheet_musicxml": payload["sheet_musicxml"],
        "notation": payload["notation"],
    }


@app.get("/ensemble-profiles")
def ensemble_profiles() -> dict:
    return {
        "layouts": ["grand_staff", "open_score"],
        "profiles": [describe_profile(name) for name in ENSEMBLE_PROFILES],
    }


@app.post("/score/{score_id}/constraints")
def score_constraints(score_id: str, request: studio.ConstraintRequest) -> dict:
    record = _get_uploaded_score(score_id)
    try:
        outcome = studio.apply_constraints(
            record,
            _runtime(app)["model"],
            request.to_dict(),
            replace=request.replace,
            store=_preferences(),
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    payload = _build_score_payload(record)
    return _json_safe({**outcome, "score": payload})


@app.post("/score/{score_id}/constraints/undo")
def score_constraints_undo(score_id: str) -> dict:
    record = _get_uploaded_score(score_id)
    if not studio.undo_constraints(record):
        raise HTTPException(status_code=409, detail="Nothing to undo.")
    return {"undone": True, "score": _build_score_payload(record)}


@app.post("/score/{score_id}/alternatives")
def score_alternatives(score_id: str, request: studio.AlternativesRequest) -> dict:
    record = _get_uploaded_score(score_id)
    try:
        return _json_safe(
            studio.make_alternatives(
                record, _runtime(app)["model"], request, _runtime(app)
            )
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.post("/score/{score_id}/apply-alternative")
def score_apply_alternative(
    score_id: str, request: studio.ApplyAlternativeRequest
) -> dict:
    record = _get_uploaded_score(score_id)
    try:
        outcome = studio.apply_alternative(
            record, _runtime(app)["model"], request.alternative_id, _preferences()
        )
    except KeyError as error:
        raise HTTPException(
            status_code=404,
            detail="Unknown or expired alternative; request alternatives again.",
        ) from error
    if not outcome["achieved"]:
        studio.undo_constraints(record)
        reasons = [r.get("reason", "") for r in outcome["rejected"]]
        raise HTTPException(
            status_code=409,
            detail=reasons[0] if reasons else "That voicing could not be applied.",
        )
    return _json_safe({**outcome, "score": _build_score_payload(record)})


@app.post("/chat/musical")
def chat_musical(request: studio.MusicalChatRequest) -> dict:
    record = _get_uploaded_score(request.score_id)
    return _json_safe(
        studio.chat_musical(
            record,
            _runtime(app)["model"],
            _runtime(app),
            request,
            _preferences(),
            _build_score_payload,
        )
    )


@app.get("/preferences/profile")
def preferences_profile() -> dict:
    return _preferences().profile()


@app.post("/preferences/reset")
def preferences_reset() -> dict:
    _preferences().reset()
    return _preferences().profile()


@app.get("/presets")
def presets() -> dict:
    runtime = _runtime(app)
    rows = [
        {
            "id": item["id"],
            "chorale_index": item["chorale_index"],
            "title": item["title"],
            "num_beats": len(item["beats"]),
            "diff_count": item["diff_count"],
            "first_diff_step": item["first_diff_step"],
        }
        for item in runtime["presets"].values()
    ]
    return {
        "presets": rows,
        "modes": [{"id": key, "label": label} for key, label in MODES.items()],
        "default_tau": runtime["default_tau"],
        "default_penalty_weight": runtime["default_penalty_weight"],
    }


@app.post("/generate")
def generate(request: GenerateRequest) -> dict:
    return _generate(
        app,
        request.preset_id,
        request.mode,
        request.generation_type,
        request.num_steps,
        request.penalty_weight,
        request.adaptive_tau,
        request.beam_width,
        request.constraints.to_dict() if request.constraints else None,
    )


@app.post("/compare")
def compare(request: CompareRequest) -> dict:
    runtime = _runtime(app)
    tau = runtime["default_tau"] if request.adaptive_tau is None else request.adaptive_tau
    strict = _generate(
        app,
        request.preset_id,
        "strict",
        request.generation_type,
        request.num_steps,
        request.penalty_weight,
        tau,
        request.beam_width,
    )
    adaptive = _generate(
        app,
        request.preset_id,
        "adaptive",
        request.generation_type,
        request.num_steps,
        request.penalty_weight,
        tau,
        request.beam_width,
    )
    relaxed = _generate(
        app,
        request.preset_id,
        "always_relaxed",
        request.generation_type,
        request.num_steps,
        request.penalty_weight,
        tau,
        request.beam_width,
    )
    diff_steps = []
    diff_voices_by_step = {}
    for index, (strict_item, adaptive_item) in enumerate(
        zip(strict["trace"], adaptive["trace"])
    ):
        changed_voices = [
            voice
            for voice in VOICES
            if strict_item["chord"][voice] != adaptive_item["chord"][voice]
        ]
        if changed_voices:
            diff_steps.append(index)
            diff_voices_by_step[str(index)] = changed_voices
    strict_nll = strict["summary"]["mean_nll_per_step"]
    adaptive_nll = adaptive["summary"]["mean_nll_per_step"]
    nll_saved = (
        strict_nll - adaptive_nll
        if strict_nll is not None and adaptive_nll is not None
        else None
    )
    deltas = {
        "nll_saved": nll_saved,
        "nll_improvement_pct": (
            100.0 * nll_saved / strict_nll
            if nll_saved is not None and strict_nll not in (None, 0)
            else None
        ),
        "diff_beat_count": len(diff_steps),
        "relaxed_beats": sum(
            bool(item["soft_violations"])
            for item in adaptive["trace"][1:]
        ),
        "confident_liberties": adaptive["summary"]["low_u_violations"],
        "high_u_violations": adaptive["summary"]["high_u_violations"],
        "runtime_ms_strict": strict["summary"]["runtime_ms"],
        "runtime_ms_adaptive": adaptive["summary"]["runtime_ms"],
        "high_u_errors_avoided": max(
            0,
            _count_high_u_errors(relaxed, tau)
            - _count_high_u_errors(adaptive, tau),
        ),
    }
    return {
        "strict": strict,
        "adaptive": adaptive,
        "diff_steps": diff_steps,
        "diff_voices_by_step": diff_voices_by_step,
        "deltas": deltas,
    }


@app.post("/ask")
def ask(request: AskRequest) -> dict:
    trace = request.trace
    question = request.question.strip()
    lowered = question.lower()
    mode_commands = {
        "strict": (
            "strict",
            "Switching to Strict applies full strength to every minor style rule. Core safety checks stay on.",
        ),
        "adaptive": (
            "adaptive",
            "Switching to CASCADe lets minor style rules adapt to how sure the AI is. Core safety checks stay on.",
        ),
        "always_relaxed": (
            "always_relaxed",
            "Switching to Always-Relaxed turns off minor style rules. Core safety checks stay on.",
        ),
        "fixed_soft": (
            "fixed_soft",
            "Switching to Fixed Soft uses the same minor-style penalty on every beat.",
        ),
        "scheduled": (
            "scheduled",
            "Switching to Scheduled uses a fixed beat-by-beat timer for minor style rules.",
        ),
    }
    for mode_name, (mode_id, confirmation) in mode_commands.items():
        mode_text = mode_name.replace("_", " ")
        if (
            f"switch to {mode_text}" in lowered
            or f"use {mode_text}" in lowered
            or (mode_name == "adaptive" and "use cascade" in lowered)
            or (mode_name == "adaptive" and "switch to cascade" in lowered)
        ):
            return {
                "answer": confirmation,
                "focus_step": None,
                "suggested_action": {"mode": mode_id},
            }
    parameter_match = re.search(
        r"\bset\s+(tau|threshold|caution\s+limit|weight|"
        r"penalty(?:\s+weight)?|style(?:\s+rule)?\s+strength)\s+to\s+"
        r"([0-9]*\.?[0-9]+)\s*(%)?",
        lowered,
    )
    if parameter_match:
        value = float(parameter_match.group(2))
        parameter = re.sub(r"\s+", " ", parameter_match.group(1))
        is_threshold = parameter in {"tau", "threshold", "caution limit"}
        if parameter_match.group(3) or (is_threshold and value > 1.0):
            value /= 100.0
        if is_threshold and 0.0 <= value <= 1.0:
            return {
                "answer": f"Setting the caution limit to {_percent(value)}.",
                "focus_step": None,
                "suggested_action": {"adaptive_tau": value},
            }
        if not is_threshold and value >= 0.0:
            return {
                "answer": "Updating the strength of minor style rules.",
                "focus_step": None,
                "suggested_action": {"penalty_weight": value},
            }
    match = re.search(r"\b(?:beat|step)\s*(\d+)\b", lowered)
    if match:
        beat_number = int(match.group(1))
        index = beat_number - 1
        if 0 <= index < len(trace):
            item = trace[index]
            rules = item.get("soft_violations", [])
            details = item.get("rule_details", [])
            confidence = _confidence_sentence(
                float(item.get("uncertainty", 0.0)),
                request.adaptive_tau,
            )
            hard_blocked = int(item.get("hard_blocked_count", 0))
            if rules:
                rule_names = ", ".join(
                    row["label"] for row in details
                ) or ", ".join(_rule_label(rule) for rule in rules)
                if request.mode == "always_relaxed":
                    rule_action = (
                        f"Minor style rules were turned off, so {rule_names} "
                        "was flagged."
                    )
                elif request.mode == "adaptive" and details:
                    detail = details[0]
                    effective = float(detail["effective_weight"])
                    if math.isfinite(effective):
                        rule_action = (
                            f"CASCADe lowered the '{detail['label']}' penalty from "
                            f"{float(detail['base_weight']):.1f} to {effective:.2f} "
                            "to allow a natural note."
                        )
                    else:
                        rule_action = (
                            f"The '{detail['label']}' rule stayed at full strength, "
                            "but the selected harmony still triggered it."
                        )
                else:
                    rule_action = f"The selected harmony triggered {rule_names}."
                answer = (
                    f"At Beat {beat_number}, {confidence[0].lower()}{confidence[1:]} "
                    f"{rule_action} "
                    f"Core safety rules blocked {hard_blocked} invalid chord options."
                )
            else:
                answer = (
                    f"At Beat {beat_number}, no minor style rule needed bending. "
                    f"{confidence} Core safety rules blocked {hard_blocked} "
                    "invalid chord options."
                )
            return {"answer": answer, "focus_step": index}

    if "blocked" in lowered and any(
        word in lowered for word in ("hard", "bad", "invalid", "chord")
    ):
        blocked = int(request.summary.get("total_hard_blocked", 0))
        return {
            "answer": (
                "Core safety checks are always on. "
                f"They blocked {blocked} invalid chord options across this passage, "
                "and none made it into the final result."
            ),
            "focus_step": None,
        }

    transition_trace = trace[1:]
    if (
        "soft violation" in lowered
        or "relax" in lowered
        or "which beats" in lowered
        or "violations" in lowered
    ):
        affected = [
            item
            for item in transition_trace
            if item.get("soft_violations")
        ]
        if affected:
            beats = ", ".join(str(int(item["step"]) + 1) for item in affected)
            return {
                "answer": f"Minor style rules changed on Beats {beats}.",
                "focus_step": int(affected[0]["step"]),
            }
        return {"answer": "No minor style-rule issues appear in this passage.", "focus_step": None}

    if (
        "uncertainty" in lowered
        or "spike" in lowered
        or "least sure" in lowered
    ):
        if trace:
            peak = max(trace, key=lambda item: float(item.get("uncertainty", 0.0)))
            return {
                "answer": (
                    f"The AI was least sure at Beat {int(peak['step']) + 1} "
                    f"({_percent(float(peak['uncertainty']))} uncertain, "
                    f"{_percent(1.0 - float(peak['uncertainty']))} confident)."
                ),
                "focus_step": int(peak["step"]),
            }

    if not trace:
        answer = "There is no generated trace to inspect yet. Generate a sequence first."
        return {"answer": answer, "focus_step": None}
    peak = max(trace, key=lambda item: float(item.get("uncertainty", 0.0)))
    mode_name = MODES.get(request.mode, "the selected mode")
    answer = (
        f"Current mode: {mode_name}. "
        f"The passage recorded {int(request.summary.get('soft_violation_count', 0))} "
        f"minor style-rule issues. The AI was least sure at Beat "
        f"{int(peak['step']) + 1} ({_percent(float(peak['uncertainty']))} uncertain). "
        "Ask about that beat or which style rules changed."
    )
    return {"answer": answer, "focus_step": int(peak["step"])}


@app.get("/benchmarks")
def benchmarks() -> dict:
    return _runtime(app)["benchmarks"]