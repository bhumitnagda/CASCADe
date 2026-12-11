"""Tests for the V2 musical studio: explainer, constraints, alternatives, coach.

These tests never need the frozen SATB checkpoint: a deterministic stand-in
probability provider (peaked on the uncorrupted chords) drives the solver.
"""

import os
import re
import threading

os.environ["CASCADE_OLLAMA_DISABLE"] = "1"

import pytest
import torch
from fastapi.testclient import TestClient

from api import main as api_main
from api.main import app
from core.analysis.musicology_explainer import (
    classify_motion,
    explain_beat,
    interval_name,
    roman_numeral,
)
from core.chat import harmony_coach as coach
from core.data.notation import render_notation_musicxml
from core.data.score_adapter import AdaptedScore, export_score_bytes
from core.model.music_model import MAX_MIDI, MIN_MIDI, midi_to_token
from core.preferences.preference_store import PreferenceStore
from core.rules.state_rules import check_voice_crossing, check_voice_range
from core.solver.alternatives import generate_alternatives
from core.solver.repair_decoder import repair_score

VOICES = ("S", "A", "T", "B")
JARGON = re.compile(r"NLL|%|uncertain|threshold|caution|tau|\d\.\d{2,}", re.IGNORECASE)

CLEAN = [
    {"S": 72, "A": 67, "T": 64, "B": 48},
    {"S": 74, "A": 65, "T": 62, "B": 43},
    {"S": 72, "A": 67, "T": 64, "B": 48},
    {"S": 71, "A": 67, "T": 62, "B": 43},
    {"S": 72, "A": 67, "T": 64, "B": 48},
    {"S": 77, "A": 69, "T": 65, "B": 53},
    {"S": 76, "A": 67, "T": 64, "B": 48},
    {"S": 72, "A": 67, "T": 64, "B": 48},
]


class PeakedProvider:
    """Deterministic provider: high probability on the clean chord for each step."""

    def __init__(self, rows=CLEAN, peak: float = 0.6) -> None:
        self.rows = rows
        self.peak = peak

    def predict_next(self, history, voice_names):
        row = self.rows[min(len(history), len(self.rows) - 1)]
        size = MAX_MIDI - MIN_MIDI + 2
        out = {}
        for voice in voice_names:
            values = torch.full((size,), 1e-8, dtype=torch.float64)
            values[midi_to_token(row[voice])] = self.peak
            out[voice] = values
        return out


def _corrupt_chords():
    chords = [dict(c) for c in CLEAN]
    chords[3] = {"S": 71, "A": 68, "T": 63, "B": 44}
    chords[4] = {"S": 73, "A": 67, "T": 64, "B": 48}
    return chords


def _adapted(chords) -> AdaptedScore:
    beats = [
        {
            "step": i,
            "measure": i // 4 + 1,
            "beat": float(i % 4 + 1),
            "offset_ql": float(i),
            "duration_ql": 1.0,
            "chord": dict(chord),
            "is_phrase_break": i == 0,
            "chord_ctx": {},
        }
        for i, chord in enumerate(chords)
    ]
    return AdaptedScore(
        score_id="studio-test",
        title="Studio Test",
        source_format="midi",
        voice_names=VOICES,
        grid_ql=1.0,
        tempo_bpm=100.0,
        time_signature="4/4",
        key_signature="C major",
        beats=beats,
    )


def _hard_valid(chord) -> bool:
    return check_voice_range(chord) and check_voice_crossing(chord)


# --------------------------------------------------------------- explainer
def test_roman_numerals_and_inversions():
    key = "C major"
    assert roman_numeral({"S": 74, "A": 71, "T": 67, "B": 55}, key)["figure"] == "V"
    assert roman_numeral({"S": 72, "A": 67, "T": 64, "B": 48}, key)["figure"] == "I"
    first_inversion_dominant = roman_numeral({"S": 74, "A": 67, "T": 65, "B": 59}, key)
    assert first_inversion_dominant["figure"].startswith("V")
    assert first_inversion_dominant["inversion"] == 1
    assert first_inversion_dominant["function"] == "dominant"
    leading = roman_numeral({"S": 74, "A": 71, "T": 65, "B": 59}, key)
    assert leading["scale_degree"] == 7


def test_motion_classification():
    assert classify_motion(60, 62, 48, 46) == "contrary"
    assert classify_motion(60, 60, 48, 50) == "oblique"
    assert classify_motion(60, 62, 48, 50) == "parallel"
    assert classify_motion(60, 62, 48, 53) == "similar"
    assert classify_motion(60, 60, 48, 48) == "static"


def test_interval_names_are_musical_not_semitones():
    assert interval_name(1)["name"] == "minor second"
    assert interval_name(1)["kind"] == "step"
    assert interval_name(5)["description"] == "perfect fourth leap up"
    assert interval_name(-9)["description"] == "major sixth leap down"
    aug = interval_name(3, "A minor", 65, 68)  # F -> G# in A minor
    assert aug["name"] == "augmented second"
    assert interval_name(3, "C major", 60, 63)["name"] == "minor third"


def test_explanation_is_ear_first_and_separates_diagnostics():
    original = {"S": 76, "A": 72, "T": 67, "B": 55}
    repaired = {"S": 74, "A": 71, "T": 67, "B": 55}
    explanation = explain_beat(
        step=3,
        voice_names=VOICES,
        original_chord=original,
        repaired_chord=repaired,
        prev_chord={"S": 72, "A": 67, "T": 64, "B": 48},
        next_chord={"S": 72, "A": 67, "T": 64, "B": 48},
        key_signature="C major",
        rule_violations=["parallel_fifths"],
        measure=73,
        beat=3,
        next_measure=74,
        next_beat=1,
        diagnostics={"uncertainty": 0.57, "nll_delta": 1.23456, "tau_threshold": 0.6455},
    )
    summary = explanation["musician_summary"]
    assert "M73·B3" in summary
    assert "E5" in summary and "D5" in summary
    assert not JARGON.search(summary), summary
    assert 2 <= len(re.findall(r"[.!?](?:\s|$)", summary)) <= 3
    assert explanation["harmony"]["repaired"]["figure"] == "V"
    assert explanation["voice_changes"][0]["interval"]["name"] == "major second"
    diagnostics = explanation["research_diagnostics"]
    assert diagnostics["uncertainty"] == 0.57
    assert diagnostics["rule_codes"] == ["parallel_fifths"]
    assert diagnostics["tau_threshold"] == 0.6455


def test_lookahead_beat_without_rule_violation_explains_phrase_impact():
    prev = {"S": 72, "A": 67, "T": 64, "B": 55}
    original = {"S": 76, "A": 67, "T": 64, "B": 55}
    repaired = {"S": 74, "A": 67, "T": 64, "B": 55}
    nxt = {"S": 72, "A": 67, "T": 62, "B": 48}
    explanation = explain_beat(
        step=2, voice_names=VOICES, original_chord=original, repaired_chord=repaired,
        prev_chord=prev, next_chord=nxt, key_signature="C major", rule_violations=[],
        measure=2, beat=1, next_measure=2, next_beat=2,
    )
    assert explanation["lookahead"]["applies"] is True
    assert "next" in explanation["musician_summary"].lower()
    assert not JARGON.search(explanation["musician_summary"])


# --------------------------------------------------------------- solver
def test_pin_holds_soprano_and_keeps_zero_hard_violations():
    chords = _corrupt_chords()
    adapted = _adapted(chords)
    plain = repair_score(adapted, model=PeakedProvider())
    pinned = repair_score(
        adapted,
        model=PeakedProvider(),
        constraints={"pinned_notes": [{"step": 3, "voice": "S", "midi": 71}]},
    )
    assert pinned["repaired_beats"][3]["chord"]["S"] == 71
    assert pinned["summary"]["repaired_hard_violations"] == 0
    assert all(_hard_valid(b["chord"]) for b in pinned["repaired_beats"])
    report = pinned["constraint_report"][0]
    assert report["status"] == "applied" and report["step"] == 3
    # The unpinned run may have moved the Soprano; the pinned run must not.
    assert plain["summary"]["repaired_hard_violations"] == 0


def test_pin_that_breaks_hard_rules_is_declined_with_musical_reason():
    adapted = _adapted(_corrupt_chords())
    result = repair_score(
        adapted,
        model=PeakedProvider(),
        constraints={"pinned_notes": [{"step": 3, "voice": "S", "midi": 100}]},
    )
    report = result["constraint_report"][0]
    assert report["status"] == "rejected"
    assert "Soprano" in report["reason"] and "range" in report["reason"]
    assert result["repaired_beats"][3]["chord"]["S"] != 100
    assert result["summary"]["repaired_hard_violations"] == 0


def test_voice_lock_and_rule_override():
    adapted = _adapted(_corrupt_chords())
    result = repair_score(
        adapted,
        model=PeakedProvider(),
        constraints={
            "voice_locks": [{"voice": "S", "start_step": 2, "end_step": 5}],
            "local_rule_overrides": [
                {"start_step": 0, "end_step": 7, "leap_scale": 0.0, "fidelity_scale": 2.0}
            ],
        },
    )
    originals = [b["chord"]["S"] for b in result["original_beats"]]
    repaired = [b["chord"]["S"] for b in result["repaired_beats"]]
    assert repaired[2:6] == originals[2:6]
    assert result["summary"]["repaired_hard_violations"] == 0


# --------------------------------------------------------------- alternatives
def test_k_best_alternatives_are_distinct_and_hard_valid():
    chords = _corrupt_chords()
    adapted = _adapted(chords)
    result = generate_alternatives(
        adapted=adapted,
        model=PeakedProvider(),
        active_chords=chords,
        original_chords=chords,
        step=3,
        mode="adaptive",
        penalty_weight=0.12,
        adaptive_tau=0.6455,
    )
    alternatives = result["alternatives"]
    assert len(alternatives) == 3
    assert {a["style"] for a in alternatives} == {
        "smooth_classical", "contrary_open", "original_anchored",
    }
    focus = [tuple(a["focus_chord"][v] for v in VOICES) for a in alternatives]
    assert len(set(focus)) == 3
    for alternative in alternatives:
        assert _hard_valid(alternative["focus_chord"])
        assert alternative["focus_chord"] != chords[3]
        assert alternative["note_events"] and alternative["character"]
        summary = alternative["musical_explanation"]["musician_summary"]
        assert not JARGON.search(summary), summary
        assert not JARGON.search(alternative["description"])


# --------------------------------------------------------------- notation
def test_string_quartet_open_score_has_authentic_clefs():
    adapted = _adapted(CLEAN)
    xml, report = render_notation_musicxml(
        adapted, CLEAN, CLEAN, set(), set(), "open_score", "string_quartet", "Quartet"
    )
    assert report["staff_count"] == 4
    parts = re.split(r"<part id=", xml)[1:]
    assert len(parts) == 4

    def first_clef(part: str) -> str:
        return re.sub(r"\s+", "", re.search(r"<clef.*?</clef>", part, re.S).group(0))

    assert first_clef(parts[0]) == "<clef><sign>G</sign><line>2</line></clef>"
    assert first_clef(parts[1]) == "<clef><sign>G</sign><line>2</line></clef>"
    assert "<sign>C</sign><line>3</line>" in re.sub(r"\s+", "", parts[2])
    assert "<sign>F</sign><line>4</line>" in re.sub(r"\s+", "", parts[3])
    assert "Viola" in xml and "Violin I" in xml and "Violoncello" in xml


def test_choir_open_score_uses_octave_treble_for_tenor_and_grand_staff_has_two_staves():
    adapted = _adapted(CLEAN)
    xml, report = render_notation_musicxml(
        adapted, CLEAN, CLEAN, set(), set(), "open_score", "choir_satb", "Choir"
    )
    assert "<clef-octave-change>-1</clef-octave-change>" in xml
    grand, grand_report = render_notation_musicxml(
        adapted, CLEAN, CLEAN, set(), set(), "grand_staff", "piano", "Piano"
    )
    assert grand_report["staff_count"] == 2
    assert grand.count("<part id=") == 2


# --------------------------------------------------------------- preferences
def test_preference_store_logs_calibrates_and_resets(tmp_path):
    store = PreferenceStore(tmp_path / "prefs.db")
    wide = {"leap_semitones": 7, "spacing_semitones": 8, "has_parallel": 0, "fidelity_semitones": 2}
    step = {"leap_semitones": 1, "spacing_semitones": 8, "has_parallel": 0, "fidelity_semitones": 2}
    for _ in range(4):
        store.log_decision("pick_alternative", chosen=wide, rejected=step)
    assert store.profile()["calibrated"] is False
    store.log_decision("accept_fix", chosen=wide, rejected=step, uncertainty=0.4,
                       ensemble_profile="piano", step=3, score_id="x")
    profile = store.profile()
    assert profile["calibrated"] and profile["decision_count"] == 5
    assert profile["weights"]["leap"] < 1.0
    assert "leap" in profile["insights"][0].lower()
    rows = store.decisions()
    assert rows[-1]["ensemble_profile"] == "piano" and rows[-1]["leap_semitones"] == 7
    with pytest.raises(ValueError):
        store.log_decision("nonsense", chosen=wide, rejected=step)
    store.reset()
    assert store.count() == 0 and store.profile()["calibrated"] is False


# --------------------------------------------------------------- coach routing
def _context() -> coach.CoachContext:
    return coach.CoachContext(
        voice_names=VOICES,
        key_signature="C major",
        time_signature="4/4",
        beats_meta=[(i // 4 + 1, float(i % 4 + 1)) for i in range(8)],
        active_chords=_corrupt_chords(),
        original_chords=_corrupt_chords(),
        flagged_steps=[3, 4],
        selected_step=3,
    )


@pytest.mark.parametrize(
    "message,kind",
    [
        ("Why D5 instead of E5?", "explain"),
        ("What's wrong with measure 2?", "explain"),
        ("Why this note change?", "explain"),
        ("Keep E5 in Soprano here and fix the other voices", "pin"),
        ("Don't touch the melody in measure 2", "pin"),
        ("Allow the big leap in Soprano", "pin"),
        ("Show 3 harmonic alternatives", "alternatives"),
        ("Give me other options here", "alternatives"),
        ("Try a more open voicing", "alternatives"),
        ("What key is this in?", "qa"),
        ("Where is the biggest leap?", "qa"),
        ("Which voices move in contrary motion?", "qa"),
    ],
)
def test_intent_router(message, kind):
    assert coach.route_intent(message, _context()).kind == kind


def test_router_extracts_pitch_voice_and_location():
    intent = coach.route_intent("Keep E5 in Soprano at M2·B1 and fix the other voices", _context())
    assert intent.kind == "pin" and intent.voice == "S"
    assert intent.pitches == [76] and intent.step == 4
    lock = coach.route_intent("Keep the Soprano untouched across measures 1–2", _context())
    assert lock.pin_action == "lock" and lock.measure_range == (1, 2)


# --------------------------------------------------------------- API (offline)
@pytest.fixture()
def studio_client(tmp_path):
    chords = _corrupt_chords()
    saved = {
        name: getattr(app.state, name, None)
        for name in ("runtime", "uploaded_scores", "omr_jobs", "omr_jobs_lock", "preferences")
    }
    app.state.runtime = {
        "model": PeakedProvider(),
        "presets": {},
        "default_tau": 0.6455,
        "default_penalty_weight": 0.12,
        "benchmarks": {},
    }
    app.state.uploaded_scores = {}
    app.state.omr_jobs = {}
    app.state.omr_jobs_lock = threading.Lock()
    app.state.preferences = PreferenceStore(tmp_path / "prefs.db")
    client = TestClient(app)
    response = client.post(
        "/upload-score",
        data={"mode": "adaptive", "fidelity_gamma": "1.5"},
        files={"file": ("studio.mid", export_score_bytes(_adapted(chords), export_format="midi"), "audio/midi")},
    )
    assert response.status_code == 200, response.text
    yield client, response.json()
    for name, value in saved.items():
        setattr(app.state, name, value)


def _active_midi(score: dict) -> dict:
    return {
        (e["step"], e["voice"]): e["active_midi"]
        for e in score["note_events"]
        if e.get("step") is not None
    }


def test_upload_payload_has_musical_explanations_without_jargon(studio_client):
    client, score = studio_client
    flagged = [c for c in score["audit_cards"] if c["quadrant"] in {"rule_slip", "critical_error"}]
    assert flagged, "the corrupted beats should be flagged"
    for card in score["audit_cards"]:
        explanation = card["musical_explanation"]
        assert explanation is not None
        assert not JARGON.search(explanation["musician_summary"]), explanation["musician_summary"]
        assert "uncertainty" in explanation["research_diagnostics"]
    assert score["ensemble_profile"] == "choir_satb" and score["layout"] is None


def test_notation_endpoint_rerenders_without_reupload(studio_client):
    client, score = studio_client
    response = client.post(
        f"/score/{score['score_id']}/notation",
        json={"layout": "open_score", "ensemble_profile": "string_quartet"},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    xml = re.sub(r"\s+", "", body["sheet_musicxml"])
    assert "<sign>C</sign><line>3</line>" in xml
    assert xml.count("<sign>G</sign><line>2</line>") >= 2
    assert body["notation"]["staff_count"] == 4
    assert client.post(
        f"/score/{score['score_id']}/notation", json={"layout": "bogus"}
    ).status_code == 422


def test_upload_accepts_layout_and_ensemble_profile(studio_client):
    client, _ = studio_client
    response = client.post(
        "/upload-score",
        data={"layout": "open_score", "ensemble_profile": "string_quartet"},
        files={"file": ("q.mid", export_score_bytes(_adapted(CLEAN), export_format="midi"), "audio/midi")},
    )
    assert response.status_code == 200, response.text
    assert response.json()["notation"]["staff_count"] == 4
    bad = client.post(
        "/upload-score",
        data={"layout": "triple"},
        files={"file": ("q.mid", export_score_bytes(_adapted(CLEAN), export_format="midi"), "audio/midi")},
    )
    assert bad.status_code == 400


def test_pin_endpoint_resolves_live_with_undo(studio_client):
    client, score = studio_client
    sid = score["score_id"]
    response = client.post(
        f"/score/{sid}/constraints",
        json={"pinned_notes": [{"step": 3, "voice": "S", "midi": 71}]},
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["hard_errors"] == 0
    assert body["applied"][0]["status"] == "applied"
    assert body["score"]["summary"]["repaired_hard_violations"] == 0
    assert body["score"]["can_undo"] is True
    assert body["score"]["repaired_beats"][3]["chord"]["S"] == 71
    undo = client.post(f"/score/{sid}/constraints/undo")
    assert undo.status_code == 200 and undo.json()["score"]["can_undo"] is False
    assert client.post(f"/score/{sid}/constraints/undo").status_code == 409
    rejected = client.post(
        f"/score/{sid}/constraints",
        json={"pinned_notes": [{"step": 3, "voice": "S", "midi": 120}]},
    ).json()
    assert rejected["rejected"][0]["status"] == "rejected"
    assert rejected["hard_errors"] == 0


def test_alternatives_endpoint_and_apply_updates_active_midi(studio_client):
    client, score = studio_client
    sid = score["score_id"]
    step = 3
    response = client.post(f"/score/{sid}/alternatives", json={"step": step})
    assert response.status_code == 200, response.text
    alternatives = response.json()["alternatives"]
    assert len(alternatives) == 3
    choice = alternatives[0]
    applied = client.post(
        f"/score/{sid}/apply-alternative", json={"alternative_id": choice["alternative_id"]}
    )
    assert applied.status_code == 200, applied.text
    body = applied.json()
    assert body["achieved"] is True
    active = {k: v for k, v in _active_midi(body["score"]).items() if k[0] == step}
    for voice, midi in choice["focus_chord"].items():
        notes = [e for e in body["score"]["note_events"] if e.get("step") == step and e["voice"] == voice]
        if int(midi) != int(score["original_beats"][step]["chord"][voice]):
            assert notes and notes[0]["active_midi"] == midi
    assert body["score"]["summary"]["repaired_hard_violations"] == 0
    assert client.post(
        f"/score/{sid}/apply-alternative", json={"alternative_id": "missing"}
    ).status_code == 404
    profile = client.get("/preferences/profile").json()
    assert profile["decision_count"] == 1 and profile["kinds"]["pick_alternative"] == 1
    assert client.post(f"/score/{sid}/alternatives", json={"step": 999}).status_code == 400


def test_chat_explain_pin_and_alternatives_work_offline(studio_client):
    client, score = studio_client
    sid = score["score_id"]
    flagged_step = next(
        c["step"] for c in score["audit_cards"] if c["quadrant"] in {"rule_slip", "critical_error"}
    )
    explain = client.post(
        "/chat/musical",
        json={"message": "Why this note change?", "score_id": sid, "selected_step": flagged_step},
    ).json()
    assert explain["intent"] == "explain" and explain["reply_source"] == "deterministic"
    assert not JARGON.search(explain["reply"]), explain["reply"]
    assert re.search(r"Soprano|Alto|Tenor|Bass", explain["reply"])
    assert explain["explanation"]["research_diagnostics"] is None

    alternatives = client.post(
        "/chat/musical",
        json={"message": "Show 3 harmonic alternatives", "score_id": sid, "selected_step": flagged_step},
    ).json()
    assert alternatives["intent"] == "alternatives" and len(alternatives["alternatives"]) == 3

    original_soprano = score["original_beats"][flagged_step]["chord"]["S"]
    pin = client.post(
        "/chat/musical",
        json={
            "message": "Keep original Soprano & re-voice inner parts",
            "score_id": sid,
            "selected_step": flagged_step,
        },
    ).json()
    assert pin["intent"] == "pin"
    assert pin["banner"]["hard_errors"] == 0
    assert pin["undo_available"] is True
    assert pin["score"]["repaired_beats"][flagged_step]["chord"]["S"] == original_soprano
    assert pin["score"]["summary"]["repaired_hard_violations"] == 0
    assert not JARGON.search(pin["reply"]), pin["reply"]

    qa = client.post(
        "/chat/musical", json={"message": "What key is this in?", "score_id": sid}
    ).json()
    assert "C major" in qa["reply"]
    leap = client.post(
        "/chat/musical", json={"message": "Where is the biggest leap?", "score_id": sid}
    ).json()
    assert "leap" in leap["reply"]
    assert client.post(
        "/chat/musical", json={"message": "hi", "score_id": "nope"}
    ).status_code == 404


def test_preferences_endpoints_reset(studio_client):
    client, score = studio_client
    sid = score["score_id"]
    changed = score["changed_steps"][0]
    client.post("/audit-repair", json={"score_id": sid, "toggle_step": changed, "apply_fix": False})
    client.post("/audit-repair", json={"score_id": sid, "toggle_step": changed, "apply_fix": True})
    profile = client.get("/preferences/profile").json()
    assert profile["decision_count"] == 2
    assert profile["kinds"]["keep_original"] == 1 and profile["kinds"]["accept_fix"] == 1
    reset = client.post("/preferences/reset").json()
    assert reset["decision_count"] == 0


# --------------------------------------------------------------- generation path
def _lattice():
    from core.solver.dp_decoder import StepInput

    rows = []
    for chord in CLEAN[:6]:
        variants = [
            (dict(chord), 0.5),
            ({**chord, "S": chord["S"] + 2}, 0.3),
            ({**chord, "S": chord["S"] - 2}, 0.2),
        ]
        rows.append(StepInput(candidates=variants, uncertainty=0.5, chord_ctx={}))
    return rows


def test_generation_pins_and_explanations():
    from core.solver.constraints import constrain_steps
    from core.solver.dp_decoder import decode_sequence

    steps = _lattice()
    constrained, report = constrain_steps(
        steps, {"pinned_notes": [{"step": 2, "voice": "S", "midi": CLEAN[2]["S"] + 2}]}
    )
    assert report[0]["status"] == "applied"
    result = decode_sequence(constrained, mode="adaptive", beam_width=8, penalty_weight=0.12,
                             adaptive_tau=0.6455)
    assert result["feasible"]
    assert result["trace"][2]["chord"]["S"] == CLEAN[2]["S"] + 2
    assert all(_hard_valid(item["chord"]) for item in result["trace"])

    _, rejected = constrain_steps(
        steps, {"pinned_notes": [{"step": 2, "voice": "S", "midi": 20}]}
    )
    assert rejected[0]["status"] == "rejected" and "range" in rejected[0]["reason"]

    uncertainty_rows = [
        {"uncertainty": 0.5, "output_entropy": 0.5, "top2_margin": 0.5, "attention_entropy": 0.5}
        for _ in steps
    ]
    enriched = api_main._enrich_result(result, constrained, uncertainty_rows, 0.12, 0.6455, 1.0)
    preset = {"beats": [{"chord": c, "measure": i // 4 + 1} for i, c in enumerate(CLEAN)]}
    api_main._attach_trace_explanations(preset, steps, enriched, 0.6455)
    explained = [b for b in enriched["trace"] if "musical_explanation" in b]
    assert any(beat["step"] == 2 for beat in explained)
    for beat in explained:
        assert not JARGON.search(beat["musical_explanation"]["musician_summary"])
