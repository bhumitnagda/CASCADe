from io import BytesIO
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from api import main as api_main
from api.main import app
from core.data.omr_pipeline import OMRPageResult, OMRTimeoutError, RenderedPage
from core.data.score_adapter import (
    AdaptedScore,
    export_score_bytes,
    load_score_from_bytes,
)


def _sample_adapted_score(corrupt_step: int = 4) -> AdaptedScore:
    voices = ("S", "A", "T", "B")
    beats = []
    for step in range(8):
        chord = {"S": 72, "A": 67, "T": 64, "B": 48}
        if step == corrupt_step:
            chord["S"] += 1
        beats.append(
            {
                "step": step,
                "measure": 1,
                "beat": float(step + 1),
                "offset_ql": float(step),
                "duration_ql": 1.0,
                "chord": chord,
                "is_phrase_break": step == 0,
                "chord_ctx": {},
            }
        )
    return AdaptedScore(
        score_id="api-test-score",
        title="API Test Score",
        source_format="midi",
        voice_names=voices,
        grid_ql=1.0,
        tempo_bpm=100.0,
        time_signature="4/4",
        key_signature="C major",
        beats=beats,
    )


def _sample_midi_bytes() -> bytes:
    return export_score_bytes(_sample_adapted_score(), export_format="midi")


def _upload_corrupt_score(client: TestClient) -> dict:
    response = client.post(
        "/upload-score",
        data={"mode": "adaptive", "fidelity_gamma": "1.5"},
        files={"file": ("api-test.mid", _sample_midi_bytes(), "audio/midi")},
    )
    assert response.status_code == 200, response.text
    return response.json()


def _sample_pdf_bytes() -> bytes:
    image = Image.new("RGB", (48, 48), "white")
    buffer = BytesIO()
    image.save(buffer, format="PDF")
    return buffer.getvalue()


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="module")
def preset_id(client: TestClient) -> str:
    return client.get("/presets").json()["presets"][0]["id"]


def test_health_and_presets_return_real_loaded_data(client: TestClient) -> None:
    health = client.get("/health")
    presets = client.get("/presets")

    assert health.status_code == 200
    assert health.json()["checkpoint_loaded"] is True
    assert health.json()["num_presets"] == 5
    assert presets.status_code == 200
    assert len(presets.json()["presets"]) == 5
    assert all(225 <= row["chorale_index"] < 250 for row in presets.json()["presets"])
    assert all(
        "diff_count" in row and "first_diff_step" in row
        for row in presets.json()["presets"]
    )
    assert {row["id"] for row in presets.json()["modes"]} == {
        "always_relaxed",
        "strict",
        "fixed_soft",
        "scheduled",
        "adaptive",
    }


def test_omr_health_reports_local_runtime_fields(client: TestClient) -> None:
    response = client.get("/omr-health")

    assert response.status_code == 200
    assert {"available", "strategy", "command", "detail"} <= response.json().keys()


def test_upload_score_rejects_extension_and_lists_uploaded_score(
    client: TestClient,
) -> None:
    unsupported = client.post(
        "/upload-score",
        files={"file": ("score.pdf", b"not a score", "application/pdf")},
    )
    assert unsupported.status_code == 400

    payload = _upload_corrupt_score(client)
    assert payload["score_id"]
    assert payload["audit_cards"]
    assert payload["changed_steps"]
    assert "Audited 8 beats across 4 voices" in payload["run_narrative"]
    assert not any(token in payload["run_narrative"] for token in ("τ", "λ", "NLL"))
    assert payload["note_events"]
    assert payload["total_duration_sec"] > 0
    assert payload["sheet_musicxml"]
    assert all(
        {
            "start_sec",
            "duration_sec",
            "velocity",
            "is_flagged",
            "active_midi",
        } <= event.keys()
        for event in payload["note_events"]
    )

    sidebar = client.get("/uploaded-scores")
    detail = client.get(f"/uploaded-scores/{payload['score_id']}")
    assert sidebar.status_code == 200
    assert any(
        row["score_id"] == payload["score_id"] for row in sidebar.json()["scores"]
    )
    assert detail.status_code == 200
    assert detail.json()["score_id"] == payload["score_id"]


def test_audit_repair_toggle_restores_original_chord(client: TestClient) -> None:
    uploaded = _upload_corrupt_score(client)
    toggled_step = uploaded["changed_steps"][0]
    assert "#1A73E8" in uploaded["sheet_musicxml"]

    response = client.post(
        "/audit-repair",
        json={
            "score_id": uploaded["score_id"],
            "toggle_step": toggled_step,
            "apply_fix": False,
        },
    )

    assert response.status_code == 200, response.text
    updated = response.json()
    original = next(
        row for row in updated["original_beats"] if row["step"] == toggled_step
    )
    active = next(
        row for row in updated["active_beats"] if row["step"] == toggled_step
    )
    assert toggled_step not in updated["accepted_steps"]
    assert active["chord"] == original["chord"]
    assert updated["note_events"]
    assert "#D93025" in updated["sheet_musicxml"]
    toggled_event = next(
        event
        for event in updated["note_events"]
        if event["is_flagged"] and event["step"] == toggled_step
    )
    assert toggled_event["accepted"] is False
    assert toggled_event["active_midi"] == original["chord"][toggled_event["voice"]]


def test_audit_repair_updates_the_matched_note_event_pitch(client: TestClient) -> None:
    uploaded = _upload_corrupt_score(client)
    repaired_event = next(
        event
        for event in uploaded["note_events"]
        if event["is_flagged"]
        and event["accepted"]
        and event["suggested_midi"] is not None
        and event["suggested_midi"] != event["midi"]
    )
    assert repaired_event["active_midi"] == repaired_event["suggested_midi"]

    response = client.post(
        "/audit-repair",
        json={
            "score_id": uploaded["score_id"],
            "toggle_step": repaired_event["step"],
            "apply_fix": False,
        },
    )

    assert response.status_code == 200, response.text
    reverted_event = next(
        event
        for event in response.json()["note_events"]
        if event["id"] == repaired_event["id"]
    )
    assert reverted_event["is_flagged"] is True
    assert reverted_event["accepted"] is False
    assert reverted_event["active_midi"] == reverted_event["midi"]


def test_score_payload_patches_all_overlapping_duplicate_voice_events() -> None:
    adapted = _sample_adapted_score(corrupt_step=4)
    source_beat = adapted.beats[4]
    source_beat["chord"]["S"] = 76
    source_beat["offset_ql"] = 6.5
    original_beats = [
        {**beat, "chord": dict(beat["chord"])}
        for beat in adapted.beats
    ]
    repaired_beats = [
        {**beat, "chord": dict(beat["chord"])}
        for beat in original_beats
    ]
    repaired_beats[4]["chord"]["S"] = 74
    record = {
        "adapted_score": adapted,
        "base_note_events": [
            {
                "id": "early-soprano-e5",
                "voice": "S",
                "offset_ql": 6.25,
                "duration_ql": 1.0,
                "midi": 76,
                "note_name": "E5",
            },
            {
                "id": "reattacked-soprano-e5",
                "voice": "S",
                "offset_ql": 7.0,
                "duration_ql": 0.5,
                "midi": 76,
                "note_name": "E5",
            },
            {
                "id": "alto-e5",
                "voice": "A",
                "offset_ql": 6.5,
                "duration_ql": 1.0,
                "midi": 76,
                "note_name": "E5",
            },
        ],
        "repair_result": {
            "original_beats": original_beats,
            "repaired_beats": repaired_beats,
            "changed_steps": [4],
        },
        "accepted_steps": [4],
    }

    note_events = api_main._build_note_event_payload(record, [], {4})
    overlapping_soprano_e5 = [
        event
        for event in note_events
        if event["voice"] == "S"
        and event["midi"] == 76
        and event["offset_ql"] < 7.5
        and event["offset_ql"] + event["duration_ql"] > 6.35
    ]

    assert {event["id"] for event in overlapping_soprano_e5} == {
        "early-soprano-e5",
        "reattacked-soprano-e5",
    }
    assert all(
        event["is_flagged"] is True
        and event["step"] == 4
        and event["midi"] == 76
        and event["suggested_midi"] == 74
        and event["accepted"] is True
        and event["active_midi"] == 74
        for event in overlapping_soprano_e5
    )
    assert not any(
        event["voice"] == "S"
        and event["midi"] == 76
        and event["active_midi"] == 76
        and event["offset_ql"] < 7.5
        and event["offset_ql"] + event["duration_ql"] > 6.5
        for event in note_events
    )
    assert not next(event for event in note_events if event["id"] == "alto-e5")["is_flagged"]


@pytest.mark.parametrize(
    ("score_format", "expected_mime", "expected_extension"),
    [
        ("midi", "audio/midi", ".mid"),
        (
            "musicxml",
            "application/vnd.recordare.musicxml+xml",
            ".musicxml",
        ),
    ],
)
def test_export_score_returns_downloadable_formats(
    client: TestClient,
    score_format: str,
    expected_mime: str,
    expected_extension: str,
) -> None:
    uploaded = _upload_corrupt_score(client)
    response = client.post(
        "/export-score",
        json={
            "score_id": uploaded["score_id"],
            "format": score_format,
            "version": "active",
        },
        headers={"Origin": "http://127.0.0.1:5173"},
    )

    assert response.status_code == 200
    assert response.content
    assert response.headers["content-type"].startswith(expected_mime)
    assert int(response.headers["x-patched-notes"]) > 0
    exposed_headers = response.headers["access-control-expose-headers"].lower()
    assert "content-disposition" in exposed_headers
    assert "x-patched-notes" in exposed_headers
    if score_format == "musicxml":
        assert b"#4A90E2" in response.content
    disposition = response.headers["content-disposition"]
    assert disposition.startswith('attachment; filename="api-test_active')
    assert disposition.endswith(f'{expected_extension}"')


def test_original_and_fixed_midi_exports_patch_only_the_repaired_pitch(
    client: TestClient,
) -> None:
    uploaded = _upload_corrupt_score(client)
    original_response = client.post(
        "/export-score",
        json={
            "score_id": uploaded["score_id"],
            "format": "midi",
            "version": "original",
        },
    )
    fixed_response = client.post(
        "/export-score",
        json={
            "score_id": uploaded["score_id"],
            "format": "midi",
            "version": "active",
        },
    )
    assert original_response.status_code == 200
    assert fixed_response.status_code == 200
    assert original_response.headers["x-patched-notes"] == "0"
    assert int(fixed_response.headers["x-patched-notes"]) > 0

    step = uploaded["changed_steps"][0]
    original_chord = uploaded["original_beats"][step]["chord"]
    repaired_chord = uploaded["repaired_beats"][step]["chord"]
    changed_voice = next(
        voice
        for voice in uploaded["voice_names"]
        if original_chord[voice] != repaired_chord[voice]
    )
    original_score = load_score_from_bytes(
        original_response.content,
        "original.mid",
        target_voices=4,
    )
    fixed_score = load_score_from_bytes(
        fixed_response.content,
        "fixed.mid",
        target_voices=4,
    )

    assert original_score.beats[step]["chord"][changed_voice] == original_chord[
        changed_voice
    ]
    assert fixed_score.beats[step]["chord"][changed_voice] == repaired_chord[
        changed_voice
    ]


def test_upload_pdf_tracks_omr_completion_failure_and_page_image(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def mock_render(
        _input_path: Path,
        work_dir: Path,
        page_index: int = 0,
        dpi: int = 150,
        **_kwargs: object,
    ) -> OMRPageResult:
        del _input_path, _kwargs
        pages_dir = work_dir / "pages"
        pages_dir.mkdir(parents=True, exist_ok=True)
        image_path = pages_dir / f"page_{page_index:03d}.png"
        Image.new("RGB", (64, 96), "white").save(image_path)
        musicxml_path = work_dir / f"page_{page_index:03d}.musicxml"
        musicxml_path.write_bytes(
            export_score_bytes(
                _sample_adapted_score(corrupt_step=-1),
                export_format="musicxml",
            )
        )
        page = RenderedPage(page_index, image_path, 64, 96, dpi)
        return OMRPageResult(page, 1, musicxml_path, [])

    monkeypatch.setattr(api_main, "render_and_run_homr", mock_render)
    completed_upload = client.post(
        "/upload-pdf",
        data={"page_index": "0", "dpi": "150"},
        files={"file": ("mock-sheet.pdf", _sample_pdf_bytes(), "application/pdf")},
    )

    assert completed_upload.status_code == 202, completed_upload.text
    completed = client.get(
        f"/omr-status/{completed_upload.json()['job_id']}"
    ).json()
    assert completed["status"] == "completed"
    assert completed["result"]["has_sheet_image"] is True
    image_response = client.get(completed["result"]["page_image_url"])
    assert image_response.status_code == 200
    assert image_response.headers["content-type"] == "image/png"
    original_download = client.post(
        "/export-score",
        json={
            "score_id": completed["score_id"],
            "format": "midi",
            "version": "original",
        },
    )
    assert original_download.status_code == 200
    assert original_download.headers["x-patched-notes"] == "0"

    def timeout_render(
        _input_path: Path,
        _work_dir: Path,
        **_kwargs: object,
    ) -> OMRPageResult:
        del _input_path, _work_dir, _kwargs
        raise OMRTimeoutError("Mock OMR timed out.")

    monkeypatch.setattr(api_main, "render_and_run_homr", timeout_render)
    failed_upload = client.post(
        "/upload-pdf",
        data={"page_index": "0"},
        files={"file": ("timeout-sheet.pdf", _sample_pdf_bytes(), "application/pdf")},
    )
    failed = client.get(f"/omr-status/{failed_upload.json()['job_id']}").json()

    assert failed_upload.status_code == 202
    assert failed["status"] == "failed"
    assert "timed out" in failed["error"]


def test_benchmarks_are_loaded_from_experiment_outputs(client: TestClient) -> None:
    response = client.get("/benchmarks")

    assert response.status_code == 200
    payload = response.json()
    assert payload["ablation_summary"]["test_split"]["chorales_evaluated"] == 50
    assert payload["uncertainty_validation"]["sample_counts"]["beats"] > 0
    assert payload["bach_baseline"]["soft_violation_rate"] > 0
    assert len(payload["pareto_sweep"]) >= 20


@pytest.mark.parametrize(
    "mode",
    ["always_relaxed", "strict", "fixed_soft", "scheduled", "adaptive"],
)
def test_generate_returns_enriched_trace_for_each_mode(
    client: TestClient,
    mode: str,
    preset_id: str,
) -> None:
    response = client.post(
        "/generate",
        json={
            "preset_id": preset_id,
            "mode": mode,
            "generation_type": "teacher_forced",
            "num_steps": 4,
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["mode"] == mode
    assert payload["trace"]
    assert payload["trace"][0]["note_names"]["S"]
    assert payload["trace"][0]["lattice_preview"]
    assert payload["trace"][0]["explanation_card"]["headline"]
    assert "hard_guardrails" in payload["trace"][0]
    narrative = payload["run_narrative"]
    assert narrative
    assert not any(token in narrative for token in ("U_t", "τ", "λ", "NLL"))
    assert not any(
        token in payload["trace"][0]["explanation_card"]["summary"]
        for token in ("U_t", "τ", "λ", "NLL")
    )
    if mode == "adaptive":
        assert "%" in narrative
        assert "Core safety rules stayed 100% locked" in narrative
    elif mode == "strict":
        assert "full strength" in narrative
    elif mode == "always_relaxed":
        assert "turned off minor style rules" in narrative
    elif mode == "fixed_soft":
        assert "same minor-style penalty" in narrative
    elif mode == "scheduled":
        assert "fixed beat-by-beat timer" in narrative
    if mode == "strict":
        assert payload["trace"][0]["active_scale"] == "inf"


def test_generate_supports_continuation(
    client: TestClient,
    preset_id: str,
) -> None:
    response = client.post(
        "/generate",
        json={
            "preset_id": preset_id,
            "mode": "adaptive",
            "generation_type": "continuation",
            "num_steps": 3,
        },
    )

    assert response.status_code == 200
    assert len(response.json()["trace"]) == 3


def test_compare_returns_strict_adaptive_traces_and_deltas(
    client: TestClient,
    preset_id: str,
) -> None:
    response = client.post(
        "/compare",
        json={"preset_id": preset_id, "num_steps": 4},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["strict"]["mode"] == "strict"
    assert payload["adaptive"]["mode"] == "adaptive"
    assert payload["strict"]["trace"]
    assert payload["adaptive"]["trace"]
    assert "diff_steps" in payload
    assert "diff_voices_by_step" in payload
    assert {
        "nll_saved",
        "diff_beat_count",
        "runtime_ms_strict",
        "runtime_ms_adaptive",
        "relaxed_beats",
        "confident_liberties",
        "high_u_errors_avoided",
    } <= payload["deltas"].keys()


def test_ask_answers_with_a_grounded_beat_and_focus_index(
    client: TestClient,
    preset_id: str,
) -> None:
    generated = client.post(
        "/generate",
        json={
            "preset_id": preset_id,
            "mode": "adaptive",
            "num_steps": 4,
        },
    ).json()
    response = client.post(
        "/ask",
        json={
            "question": "Why did beat 2 relax?",
            "trace": generated["trace"],
            "summary": generated["summary"],
            "mode": "adaptive",
            "adaptive_tau": 0.6455,
            "penalty_weight": 0.12,
        },
    )

    assert response.status_code == 200
    payload = response.json()
    assert "Beat 2" in payload["answer"]
    assert "% uncertain" in payload["answer"]
    assert not any(token in payload["answer"] for token in ("U_t", "τ", "λ", "NLL"))
    assert payload["focus_step"] == 1


def test_ask_answers_teacher_friendly_prompts(
    client: TestClient,
    preset_id: str,
) -> None:
    generated = client.post(
        "/generate",
        json={"preset_id": preset_id, "mode": "adaptive", "num_steps": 4},
    ).json()
    request_base = {
        "trace": generated["trace"],
        "summary": generated["summary"],
        "mode": "adaptive",
        "adaptive_tau": 0.6455,
        "penalty_weight": 0.12,
    }

    least_sure = client.post(
        "/ask",
        json={**request_base, "question": "Where was the AI least sure?"},
    ).json()
    blocked = client.post(
        "/ask",
        json={**request_base, "question": "How many bad chords were blocked?"},
    ).json()

    assert "least sure at Beat" in least_sure["answer"]
    assert "% uncertain" in least_sure["answer"]
    assert "invalid chord options" in blocked["answer"]


def test_ask_returns_parameter_action(client: TestClient) -> None:
    mode_response = client.post(
        "/ask",
        json={"question": "Switch to strict"},
    )
    threshold_response = client.post(
        "/ask",
        json={"question": "Set caution limit to 65%"},
    )

    assert mode_response.status_code == 200
    assert mode_response.json()["suggested_action"] == {"mode": "strict"}
    assert threshold_response.status_code == 200
    assert threshold_response.json()["suggested_action"] == {"adaptive_tau": 0.65}
    assert "65%" in threshold_response.json()["answer"]
