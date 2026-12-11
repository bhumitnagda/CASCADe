"""Tests for normalized score parsing, voice tracking, and export."""

import json
import math
from pathlib import Path

import pytest
import torch
from music21 import chord, converter, instrument, key, metadata, meter, note, pitch, stream, tempo, tie

from core.data import score_adapter
from core.data.score_adapter import (
    AdaptedScore,
    export_patched_score_bytes,
    export_score_bytes,
    load_score_from_bytes,
    load_score_from_path,
)
from core.model.music_model import MAX_MIDI, MIN_MIDI, SATBTransformer, midi_to_token
from core.rules.general_rules import evaluate_general_state, evaluate_general_step
from core.solver.repair_decoder import (
    TransformerScoreProbabilityProvider,
    apply_accepted_repairs,
    pad_chord_to_satb,
    repair_score,
)


def _score_from_part_events(
    part_events: list[list[tuple[float, list[int], float]]],
) -> stream.Score:
    score = stream.Score()
    score.metadata = metadata.Metadata()
    score.metadata.title = "Adapter test"
    score.insert(0, key.KeySignature(0))
    score.insert(0, meter.TimeSignature("4/4"))
    for part_index, events in enumerate(part_events):
        part = stream.Part(id=f"Part {part_index}")
        part.insert(0, instrument.Piano())
        part.insert(0, tempo.MetronomeMark(number=120))
        for offset, midi_pitches, duration_ql in events:
            if len(midi_pitches) == 1:
                element = note.Note(pitch.Pitch(midi=midi_pitches[0]))
            else:
                element = chord.Chord(
                    [pitch.Pitch(midi=midi_pitch) for midi_pitch in midi_pitches]
                )
            element.duration.quarterLength = duration_ql
            part.insert(offset, element)
        score.insert(0, part)
    return score


def _write_musicxml(score: stream.Score, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    score.write("musicxml", fp=str(path))


@pytest.mark.parametrize(
    ("voice_pitches", "expected_names"),
    [
        (
            {
                "S": [72, 74, 76],
                "B": [48, 50, 52],
            },
            ("S", "B"),
        ),
        (
            {
                "S": [76, 77, 74],
                "A": [64, 65, 62],
                "B": [48, 50, 52],
            },
            ("S", "A", "B"),
        ),
        (
            {
                "S": [72, 74, 76],
                "A": [64, 65, 64],
                "T": [60, 62, 60],
                "B": [48, 50, 48],
            },
            ("S", "A", "T", "B"),
        ),
    ],
)
def test_adapts_clean_two_three_and_four_voice_parts(
    tmp_path: Path,
    voice_pitches: dict[str, list[int]],
    expected_names: tuple[str, ...],
) -> None:
    part_events = [
        [(float(step), [midi_pitch], 1.0) for step, midi_pitch in enumerate(pitches)]
        for pitches in reversed(list(voice_pitches.values()))
    ]
    musicxml_path = tmp_path / f"{len(expected_names)}-voices.musicxml"
    _write_musicxml(_score_from_part_events(part_events), musicxml_path)

    adapted = load_score_from_path(musicxml_path)

    assert adapted.voice_names == expected_names
    assert len(adapted.beats) == 3
    for step, beat_data in enumerate(adapted.beats):
        expected_chord = {
            voice_name: pitches[step]
            for voice_name, pitches in voice_pitches.items()
        }
        assert beat_data["chord"] == expected_chord
        assert list(beat_data["chord"].values()) == sorted(
            beat_data["chord"].values(), reverse=True
        )
    if len(expected_names) == 4:
        assert adapted.beats[0]["chord_ctx"]["allowed_pcs"] == [
            0,
            2,
            4,
            5,
            7,
            9,
            11,
        ]
        assert adapted.beats[0]["chord_ctx"]["third_pc"] == 4
    assert adapted.tempo_bpm == 120.0
    assert adapted.time_signature == "4/4"


def test_loader_does_not_use_stream_chordify(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source_score = _score_from_part_events(
        [
            [(0.0, [72], 1.0), (1.0, [74], 1.0)],
            [(0.0, [48], 1.0), (1.0, [50], 1.0)],
        ]
    )
    musicxml_path = tmp_path / "source.musicxml"
    midi_path = tmp_path / "source.mid"
    _write_musicxml(source_score, musicxml_path)
    source_score.write("midi", fp=str(midi_path))

    def forbidden_chordify(*args: object, **kwargs: object) -> None:
        if args or kwargs:
            raise AssertionError("chordify must not be used")
        raise AssertionError("chordify must not be used")

    monkeypatch.setattr(stream.Stream, "chordify", forbidden_chordify)
    xml_score = load_score_from_path(musicxml_path)
    midi_score = load_score_from_bytes(midi_path.read_bytes(), "source.mid")

    source_text = Path(score_adapter.__file__).read_text(encoding="utf-8")
    assert len(xml_score.beats) == 2
    assert len(midi_score.beats) == 2
    assert "chordify" not in source_text


def test_in_place_midi_patch_preserves_rhythm_velocity_and_untouched_notes(
    tmp_path: Path,
) -> None:
    source_score = stream.Score()
    source_score.metadata = metadata.Metadata(title="Rhythmic patch test")
    source_score.insert(0, key.KeySignature(0))
    source_score.insert(0, meter.TimeSignature("4/4"))
    source_score.insert(0, tempo.MetronomeMark(number=108))

    soprano = stream.Part(id="S")
    soprano.partName = "Soprano"
    soprano.insert(0, instrument.Piano())
    first_note = note.Note(pitch.Pitch(midi=72), quarterLength=0.5)
    first_note.volume.velocity = 91
    soprano.insert(0.0, first_note)
    patched_note = note.Note(pitch.Pitch(midi=74), quarterLength=1.5)
    patched_note.volume.velocity = 77
    soprano.insert(0.5, patched_note)
    soprano.insert(2.0, note.Rest(quarterLength=0.5))
    soprano.insert(2.5, note.Note(pitch.Pitch(midi=76), quarterLength=0.5))
    tied_start = note.Note(pitch.Pitch(midi=77), quarterLength=0.5)
    tied_start.tie = tie.Tie("start")
    tied_stop = note.Note(pitch.Pitch(midi=77), quarterLength=0.5)
    tied_stop.tie = tie.Tie("stop")
    soprano.insert(3.0, tied_start)
    soprano.insert(3.5, tied_stop)

    bass = stream.Part(id="B")
    bass.partName = "Bass"
    bass.insert(0, instrument.Piano())
    bass.insert(0.0, note.Note(pitch.Pitch(midi=48), quarterLength=1.5))
    bass.insert(1.5, note.Rest(quarterLength=0.5))
    bass.insert(2.0, note.Note(pitch.Pitch(midi=50), quarterLength=1.5))
    source_score.insert(0, bass)
    source_score.insert(0, soprano)

    source_midi_path = tmp_path / "rhythmic-source.mid"
    source_score.write("midi", fp=str(source_midi_path))
    source_bytes = source_midi_path.read_bytes()
    parsed_source = converter.parse(str(source_midi_path))

    def note_signatures(parsed_score: stream.Score) -> list[tuple[float, float, int, int]]:
        return sorted(
            (
                round(float(element.offset), 6),
                round(float(element.duration.quarterLength), 6),
                int(element.pitch.midi),
                int(element.volume.velocity or 0),
            )
            for part in parsed_score.parts
            for element in part.flatten().notes
            if isinstance(element, note.Note)
        )

    def rest_signatures(parsed_score: stream.Score) -> list[tuple[float, float]]:
        return sorted(
            (
                round(float(element.offset), 6),
                round(float(element.duration.quarterLength), 6),
            )
            for part in parsed_score.parts
            for element in part.flatten().notesAndRests
            if isinstance(element, note.Rest)
        )

    original_notes = note_signatures(parsed_source)
    original_rests = rest_signatures(parsed_source)
    patch = {
        "offset_ql": 0.5,
        "grid_ql": 0.5,
        "voice": "S",
        "voice_names": ("S", "B"),
        "from_midi": 74,
        "to_midi": 75,
        "measure": 1,
    }

    patched_bytes, patched_count = export_patched_score_bytes(
        source_bytes,
        "rhythmic-source.mid",
        [patch],
    )
    patched_midi_path = tmp_path / "rhythmic-patched.mid"
    patched_midi_path.write_bytes(patched_bytes)
    parsed_patched = converter.parse(str(patched_midi_path))

    expected_notes = list(original_notes)
    target_index = next(
        index
        for index, event in enumerate(expected_notes)
        if event[:3] == (0.5, 1.5, 74)
    )
    old_target = expected_notes[target_index]
    expected_notes[target_index] = (*old_target[:2], 75, old_target[3])

    assert patched_count == 1
    assert note_signatures(parsed_patched) == expected_notes
    assert rest_signatures(parsed_patched) == original_rests
    assert {event[1] for event in original_notes} >= {0.5, 1.5}
    assert next(event[3] for event in original_notes if event[:3] == (0.5, 1.5, 74)) == 77

    source_xml_path = tmp_path / "rhythmic-source.musicxml"
    source_score.write("musicxml", fp=str(source_xml_path))
    xml_bytes, xml_patched_count = export_patched_score_bytes(
        source_xml_path.read_bytes(),
        "rhythmic-source.musicxml",
        [patch],
        export_format="musicxml",
    )
    patched_xml_path = tmp_path / "rhythmic-patched.musicxml"
    patched_xml_path.write_bytes(xml_bytes)
    parsed_xml = converter.parse(str(patched_xml_path))
    tie_types = {
        element.tie.type
        for part in parsed_xml.parts
        for element in part.flatten().notes
        if isinstance(element, note.Note) and element.tie is not None
    }
    assert xml_patched_count == 1
    assert b"#4A90E2" in xml_bytes
    assert {"start", "stop"} <= tie_types


def test_in_place_patch_changes_one_tone_inside_a_piano_chord(
    tmp_path: Path,
) -> None:
    source_score = stream.Score()
    part = stream.Part(id="Piano")
    part.insert(0, instrument.Piano())
    part.insert(
        0.0,
        chord.Chord(
            [pitch.Pitch(midi=72), pitch.Pitch(midi=64), pitch.Pitch(midi=60)],
            quarterLength=1.0,
        ),
    )
    source_score.insert(0, part)
    source_path = tmp_path / "piano-chord.mid"
    source_score.write("midi", fp=str(source_path))

    patched_bytes, patched_count = export_patched_score_bytes(
        source_path.read_bytes(),
        source_path.name,
        [
            {
                "offset_ql": 0.0,
                "grid_ql": 1.0,
                "voice": "B",
                "voice_names": ("S", "B"),
                "from_midi": 64,
                "to_midi": 65,
                "measure": 1,
            }
        ],
    )
    patched_path = tmp_path / "piano-chord-patched.mid"
    patched_path.write_bytes(patched_bytes)
    reparsed = converter.parse(str(patched_path))
    patched_chord = next(
        element
        for element in reparsed.parts[0].flatten().notes
        if isinstance(element, chord.Chord)
    )

    assert patched_count == 1
    assert sorted(int(element_pitch.midi) for element_pitch in patched_chord.pitches) == [
        60,
        65,
        72,
    ]


def test_messy_note_timing_snaps_to_integer_and_half_beat_grids(
    tmp_path: Path,
) -> None:
    offsets_1ql = [0.04, 0.97, 2.03, 2.96]
    offsets_half_ql = [0.04, 0.46, 0.97, 1.46, 2.03]
    score = _score_from_part_events(
        [
            [(offset, [72 + index], 0.1) for index, offset in enumerate(offsets_1ql)],
            [(offset, [48 + index], 0.1) for index, offset in enumerate(offsets_1ql)],
        ]
    )
    musicxml_path = tmp_path / "unquantized.musicxml"
    score.write("midi", fp=str(musicxml_path.with_suffix(".mid")))
    musicxml_path = musicxml_path.with_suffix(".mid")

    integer_grid = load_score_from_path(musicxml_path, grid_ql=1.0)
    half_grid = load_score_from_path(
        musicxml_path,
        grid_ql=0.5,
    )
    auto_grid = load_score_from_path(musicxml_path, grid_ql=None)

    assert [beat["offset_ql"] for beat in integer_grid.beats] == [0.0, 1.0, 2.0, 3.0]
    assert len(integer_grid.beats) == 4
    assert [beat["offset_ql"] for beat in half_grid.beats] == [0.0, 1.0, 2.0, 3.0]
    assert [beat["offset_ql"] for beat in auto_grid.beats] == [0.0, 1.0, 2.0, 3.0]
    assert auto_grid.grid_ql == 0.5

    half_score = _score_from_part_events(
        [
            [(offset, [72 + index], 0.1) for index, offset in enumerate(offsets_half_ql)],
            [(offset, [48 + index], 0.1) for index, offset in enumerate(offsets_half_ql)],
        ]
    )
    half_midi = tmp_path / "half-unquantized.mid"
    half_score.write("midi", fp=str(half_midi))
    half_grid = load_score_from_path(half_midi, grid_ql=0.5)
    auto_half_grid = load_score_from_path(half_midi, grid_ql=None)

    expected_offsets = [0.0, 0.5, 1.0, 1.5, 2.0]
    assert [beat["offset_ql"] for beat in half_grid.beats] == expected_offsets
    assert [beat["offset_ql"] for beat in auto_half_grid.beats] == expected_offsets
    assert all(beat["duration_ql"] == 0.5 for beat in half_grid.beats)


def test_piano_grand_staff_tracks_dense_and_sparse_beats_smoothly(
    tmp_path: Path,
) -> None:
    piano_score = _score_from_part_events(
        [
            [
                (0.0, [84, 76, 64, 52], 1.0),
                (1.0, [85, 77], 1.0),
                (2.0, [83, 75], 1.0),
            ],
            [
                (0.0, [40], 1.0),
                (1.0, [52], 1.0),
                (2.0, [43], 1.0),
            ],
        ]
    )
    musicxml_path = tmp_path / "piano.musicxml"
    _write_musicxml(piano_score, musicxml_path)

    adapted = load_score_from_path(musicxml_path, target_voices=4)
    inferred = load_score_from_path(musicxml_path)

    assert adapted.voice_names == ("S", "A", "T", "B")
    assert inferred.voice_names == ("S", "A", "T", "B")
    assert len(adapted.beats) == 3
    chords = [beat_data["chord"] for beat_data in adapted.beats]
    assert chords[0] == {"S": 84, "A": 76, "T": 52, "B": 40}
    for chord_data in chords:
        pitches = list(chord_data.values())
        assert pitches == sorted(pitches, reverse=True)
    total_motion = sum(
        abs(chords[index + 1][voice] - chords[index][voice])
        for index in range(len(chords) - 1)
        for voice in adapted.voice_names
    )
    assert total_motion <= 10


def test_initializes_all_voices_when_only_one_pitch_is_available(
    tmp_path: Path,
) -> None:
    score = _score_from_part_events(
        [
            [(0.0, [60], 1.0)],
            [(0.0, [60], 1.0)],
        ]
    )
    musicxml_path = tmp_path / "single-pitch.musicxml"
    _write_musicxml(score, musicxml_path)

    adapted = load_score_from_path(musicxml_path, target_voices=4)

    assert adapted.voice_names == ("S", "A", "T", "B")
    assert adapted.beats[0]["chord"] == {
        "S": 60,
        "A": 60,
        "T": 60,
        "B": 60,
    }


def test_clean_part_chord_uses_nearest_previous_pitch_and_marks_phrase_gap(
    tmp_path: Path,
) -> None:
    score = _score_from_part_events(
        [
            [
                (0.0, [72], 1.0),
                (1.0, [73, 76], 1.0),
                (3.0, [74], 1.0),
            ],
            [
                (0.0, [48], 1.0),
                (1.0, [50], 1.0),
                (3.0, [52], 1.0),
            ],
        ]
    )
    musicxml_path = tmp_path / "phrase-gap.musicxml"
    _write_musicxml(score, musicxml_path)

    adapted = load_score_from_path(musicxml_path)

    assert [beat["offset_ql"] for beat in adapted.beats] == [0.0, 1.0, 3.0]
    assert [beat["chord"]["S"] for beat in adapted.beats] == [72, 73, 74]
    assert [beat["is_phrase_break"] for beat in adapted.beats] == [False, False, True]


def test_round_trip_exports_preserve_repaired_chord_pitches(
    tmp_path: Path,
) -> None:
    source_score = _score_from_part_events(
        [
            [(0.0, [72], 1.0), (1.0, [74], 1.0)],
            [(0.0, [67], 1.0), (1.0, [69], 1.0)],
            [(0.0, [60], 1.0), (1.0, [62], 1.0)],
            [(0.0, [48], 1.0), (1.0, [50], 1.0)],
        ]
    )
    source_path = tmp_path / "roundtrip.musicxml"
    _write_musicxml(source_score, source_path)
    adapted = load_score_from_path(source_path)
    modified_chords = [
        {"S": 74, "A": 69, "T": 62, "B": 50},
        {"S": 76, "A": 71, "T": 64, "B": 52},
    ]

    for export_format, extension in (("midi", "mid"), ("musicxml", "musicxml")):
        exported = export_score_bytes(
            adapted,
            chords=modified_chords,
            export_format=export_format,
        )
        reparsed = load_score_from_bytes(
            exported,
            f"repaired.{extension}",
            target_voices=4,
        )

        assert len(reparsed.beats) == 2
        for step, expected_chord in enumerate(modified_chords):
            assert reparsed.beats[step]["chord"] == expected_chord

    assert isinstance(adapted, AdaptedScore)
    json.dumps(adapted.to_dict())


@pytest.mark.parametrize(
    ("voice_names", "chord1", "chord2"),
    [
        (("S", "B"), {"S": 70, "B": 63}, {"S": 71, "B": 64}),
        (
            ("S", "A", "B"),
            {"S": 77, "A": 70, "B": 63},
            {"S": 78, "A": 71, "B": 64},
        ),
        (
            ("S", "A", "T", "B"),
            {"S": 79, "A": 72, "T": 65, "B": 58},
            {"S": 80, "A": 73, "T": 66, "B": 59},
        ),
    ],
)
def test_general_rules_flag_parallel_fifths_for_each_voice_count(
    voice_names: tuple[str, ...],
    chord1: dict[str, int],
    chord2: dict[str, int],
) -> None:
    result = evaluate_general_step(chord1, chord2, voice_names)

    assert "parallel_fifths" in result.soft_violations


@pytest.mark.parametrize(
    ("voice_names", "chord1", "chord2"),
    [
        (("S", "B"), {"S": 72, "B": 60}, {"S": 73, "B": 61}),
        (
            ("S", "A", "B"),
            {"S": 76, "A": 64, "B": 52},
            {"S": 77, "A": 65, "B": 53},
        ),
        (
            ("S", "A", "T", "B"),
            {"S": 78, "A": 66, "T": 54, "B": 42},
            {"S": 79, "A": 67, "T": 55, "B": 43},
        ),
    ],
)
def test_general_rules_flag_parallel_octaves_for_each_voice_count(
    voice_names: tuple[str, ...],
    chord1: dict[str, int],
    chord2: dict[str, int],
) -> None:
    result = evaluate_general_step(chord1, chord2, voice_names)

    assert "parallel_octaves" in result.soft_violations


@pytest.mark.parametrize(
    ("voice_names", "chord1", "chord2"),
    [
        (("S", "B"), {"S": 72, "B": 48}, {"S": 76, "B": 52}),
        (
            ("S", "A", "B"),
            {"S": 72, "A": 65, "B": 48},
            {"S": 76, "A": 65, "B": 52},
        ),
        (
            ("S", "A", "T", "B"),
            {"S": 72, "A": 64, "T": 58, "B": 48},
            {"S": 76, "A": 64, "T": 58, "B": 52},
        ),
    ],
)
def test_general_rules_flag_outer_voice_exposed_octaves(
    voice_names: tuple[str, ...],
    chord1: dict[str, int],
    chord2: dict[str, int],
) -> None:
    result = evaluate_general_step(chord1, chord2, voice_names)

    assert "exposed_fifths_octaves" in result.soft_violations


@pytest.mark.parametrize(
    ("voice_names", "crossed", "out_of_range"),
    [
        (("S", "B"), {"S": 60, "B": 64}, {"S": 109, "B": 48}),
        (
            ("S", "A", "B"),
            {"S": 60, "A": 70, "B": 48},
            {"S": 109, "A": 65, "B": 48},
        ),
        (
            ("S", "A", "T", "B"),
            {"S": 60, "A": 65, "T": 55, "B": 45},
            {"S": 82, "A": 65, "T": 55, "B": 45},
        ),
    ],
)
def test_general_rules_flag_crossing_and_voice_range_for_each_voice_count(
    voice_names: tuple[str, ...],
    crossed: dict[str, int],
    out_of_range: dict[str, int],
) -> None:
    crossed_result = evaluate_general_state(crossed, voice_names)
    range_result = evaluate_general_state(out_of_range, voice_names)

    assert "voice_crossing" in crossed_result.hard_violations
    assert "voice_range" in range_result.hard_violations


def test_duet_does_not_require_full_chord_membership_by_default() -> None:
    chord_data = {"S": 72, "B": 48}
    context = {
        "allowed_pcs": [0, 2, 4, 5, 7, 9, 11],
        "third_pc": 4,
    }

    result = evaluate_general_state(
        chord_data,
        ("S", "B"),
        chord_ctx=context,
    )
    explicitly_enforced = evaluate_general_state(
        chord_data,
        ("S", "B"),
        chord_ctx=context,
        enforce_chord_membership=True,
    )

    assert result.hard_violations == []
    assert "chord_membership" in explicitly_enforced.hard_violations


def _adapted_score(
    voice_names: tuple[str, ...],
    chords: list[dict[str, int]],
    phrase_breaks: set[int] | None = None,
) -> AdaptedScore:
    phrase_breaks = phrase_breaks or set()
    beats = [
        {
            "step": step,
            "measure": step // 4 + 1,
            "beat": float(step % 4 + 1),
            "offset_ql": float(step),
            "duration_ql": 1.0,
            "chord": dict(chord_data),
            "is_phrase_break": step in phrase_breaks,
            "chord_ctx": {},
        }
        for step, chord_data in enumerate(chords)
    ]
    return AdaptedScore(
        score_id="repair-test",
        title="Repair test",
        source_format="musicxml",
        voice_names=voice_names,
        grid_ql=1.0,
        tempo_bpm=100.0,
        time_signature="4/4",
        key_signature="C major",
        beats=beats,
    )


class _TableProbabilityProvider:
    def __init__(self, rows: list[dict[str, dict[int, float]]]) -> None:
        self.rows = rows

    def predict_next(
        self,
        history: list[dict[str, int]],
        voice_names: tuple[str, ...],
    ) -> dict[str, torch.Tensor]:
        row = self.rows[min(len(history), len(self.rows) - 1)]
        probabilities = {}
        vocab_size = MAX_MIDI - MIN_MIDI + 2
        for voice in voice_names:
            values = torch.full((vocab_size,), 1e-8, dtype=torch.float64)
            for midi_pitch, probability in row.get(voice, {}).items():
                values[midi_to_token(midi_pitch)] = probability
            probabilities[voice] = values
        return probabilities


def _preferred_probabilities(
    chord_data: dict[str, int],
    probability: float = 0.95,
) -> dict[str, dict[int, float]]:
    return {
        voice: {midi_pitch: probability}
        for voice, midi_pitch in chord_data.items()
    }


def test_instrumental_four_voice_midi_uses_keyboard_ranges(
    tmp_path: Path,
) -> None:
    chord_data = {"S": 79, "A": 76, "T": 64, "B": 38}
    source_score = _score_from_part_events(
        [
            [(float(step), [midi_pitch], 1.0) for step in range(4)]
            for midi_pitch in (79, 76, 64, 38)
        ]
    )
    midi_path = tmp_path / "four-voice-piano.mid"
    source_score.write("midi", fp=str(midi_path))
    adapted = load_score_from_bytes(midi_path.read_bytes(), midi_path.name)
    provider = _TableProbabilityProvider(
        [_preferred_probabilities(chord_data) for _ in adapted.beats]
    )

    assert adapted.voice_names == ("S", "A", "T", "B")
    assert adapted.range_profile == "instrument"
    assert adapted.beats[0]["chord"] == chord_data

    result = repair_score(adapted, model=provider)

    assert not any(
        card["quadrant"] == "critical_error"
        and "voice_range" in card["rules_triggered"]
        for card in result["audit_cards"]
    )
    assert result["summary"]["critical_errors"] == 0


def test_clean_score_is_locked_identically_by_fidelity_repair() -> None:
    chord_data = {"S": 72, "A": 64, "T": 60, "B": 48}
    adapted = _adapted_score(("S", "A", "T", "B"), [chord_data] * 4)
    provider = _TableProbabilityProvider(
        [_preferred_probabilities(chord_data) for _ in adapted.beats]
    )

    result = repair_score(adapted, model=provider)

    assert result["changed_steps"] == []
    assert result["summary"]["total_pitch_drift"] == 0
    assert [beat["chord"] for beat in result["repaired_beats"]] == [
        beat["chord"] for beat in adapted.beats
    ]
    assert result["summary"]["clean_beats"] == 4
    assert result["audit_cards"] == []


def test_low_surprise_parallel_fifth_is_expressive_and_preserved() -> None:
    original = [
        {"S": 72, "A": 67, "T": 60, "B": 48},
        {"S": 74, "A": 69, "T": 62, "B": 50},
    ]
    provider = _TableProbabilityProvider(
        [
            _preferred_probabilities(original[0]),
            _preferred_probabilities(original[1]),
        ]
    )

    result = repair_score(
        _adapted_score(("S", "A", "T", "B"), original),
        model=provider,
    )

    assert result["original_beats"][1]["quadrant"] == "expressive_liberty"
    assert result["audit_cards"][0]["badge_color"] == "#FDD663"
    assert result["audit_cards"][0]["suggested_fix"] is False
    assert result["changed_steps"] == []
    assert result["repaired_beats"][1]["chord"] == original[1]


def test_high_baseline_surprise_uses_relative_threshold_for_four_voices() -> None:
    original = [
        {"S": 72, "A": 67, "T": 60, "B": 48},
        {"S": 74, "A": 69, "T": 62, "B": 50},
    ]

    class UniformProbabilityProvider:
        def predict_next(
            self,
            _history: list[dict[str, int]],
            voice_names: tuple[str, ...],
        ) -> dict[str, torch.Tensor]:
            del _history
            vocab_size = MAX_MIDI - MIN_MIDI + 2
            return {
                voice: torch.ones(vocab_size, dtype=torch.float64)
                for voice in voice_names
            }

    result = repair_score(
        _adapted_score(("S", "A", "T", "B"), original),
        model=UniformProbabilityProvider(),
    )

    assert result["original_beats"][1]["input_nll"] > 2.5
    assert result["original_beats"][1]["quadrant"] == "expressive_liberty"
    assert result["summary"]["rule_slips"] == 0


def test_high_surprise_parallel_fifth_gets_single_voice_repair() -> None:
    original = [
        {"S": 72, "A": 67, "T": 60, "B": 48},
        {"S": 74, "A": 69, "T": 62, "B": 50},
    ]
    second_row = {
        "S": {74: 0.05},
        "A": {67: 0.9, 69: 1e-8},
        "T": {62: 0.05},
        "B": {50: 0.05},
    }
    provider = _TableProbabilityProvider(
        [_preferred_probabilities(original[0]), second_row]
    )
    adapted = _adapted_score(("S", "A", "T", "B"), original)

    result = repair_score(adapted, model=provider)

    assert result["original_beats"][1]["quadrant"] == "rule_slip"
    assert result["audit_cards"][0]["badge_color"] == "#F28B82"
    assert result["audit_cards"][0]["suggested_fix"] is True
    assert result["changed_steps"] == [1]
    repaired_chord = result["repaired_beats"][1]["chord"]
    assert repaired_chord["A"] == 67
    assert sum(
        repaired_chord[voice] != original[1][voice]
        for voice in adapted.voice_names
    ) == 1
    assert result["audit_cards"][0]["changed_voices"][0]["voice"] == "A"


def test_critical_out_of_range_beat_is_repaired() -> None:
    original = [{"S": 58, "A": 55, "T": 48, "B": 40}]
    repaired = {"S": 60, "A": 55, "T": 48, "B": 40}
    provider = _TableProbabilityProvider([_preferred_probabilities(repaired)])

    result = repair_score(
        _adapted_score(("S", "A", "T", "B"), original),
        model=provider,
    )

    assert result["original_beats"][0]["quadrant"] == "critical_error"
    assert result["audit_cards"][0]["badge_color"] == "#F28B82"
    assert result["changed_steps"] == [0]
    assert result["repaired_beats"][0]["chord"] == repaired
    assert result["repaired_beats"][0]["hard_violations"] == []


@pytest.mark.parametrize(
    ("voice_names", "chord"),
    [
        (("S", "B"), {"S": 72, "B": 48}),
        (("S", "A", "B"), {"S": 76, "A": 64, "B": 48}),
    ],
)
def test_variable_voice_transformer_scoring_marginalizes_active_voices(
    voice_names: tuple[str, ...],
    chord: dict[str, int],
) -> None:
    model = SATBTransformer(
        d_model=16,
        num_heads=4,
        num_layers=1,
        max_len=8,
        dropout=0.0,
    )
    provider = TransformerScoreProbabilityProvider(model)
    padded = pad_chord_to_satb(chord, voice_names)
    probabilities = provider.predict_next([chord], voice_names)
    result = repair_score(
        _adapted_score(voice_names, [chord, chord]),
        model=model,
        beam_width=2,
        top_k=2,
    )

    assert list(padded) == ["S", "A", "T", "B"]
    assert padded["S"] >= padded["A"] >= padded["T"] >= padded["B"]
    assert all(voice in probabilities for voice in voice_names)
    assert all(math.isfinite(beat["input_nll"]) for beat in result["original_beats"])
    assert all(0.0 <= beat["uncertainty"] <= 1.0 for beat in result["original_beats"])


def test_selective_repairs_and_export_round_trip() -> None:
    original = [
        {"S": 72, "A": 67, "T": 60, "B": 48},
        {"S": 74, "A": 69, "T": 62, "B": 50},
    ]
    repaired = [
        dict(original[0]),
        {"S": 74, "A": 67, "T": 62, "B": 50},
    ]
    original_beats = [{"chord": chord_data} for chord_data in original]
    repaired_beats = [{"chord": chord_data} for chord_data in repaired]
    accepted = apply_accepted_repairs(original_beats, repaired_beats, [1])
    all_repairs = apply_accepted_repairs(original_beats, repaired_beats, None)

    assert accepted == [original[0], repaired[1]]
    assert all_repairs == repaired

    adapted = _adapted_score(("S", "A", "T", "B"), original)
    for export_format, extension in (("midi", "mid"), ("musicxml", "musicxml")):
        exported = export_score_bytes(adapted, accepted, export_format=export_format)
        reparsed = load_score_from_bytes(
            exported,
            f"accepted-repairs.{extension}",
            target_voices=4,
        )
        assert [beat["chord"] for beat in reparsed.beats] == accepted


def test_out_of_key_accidental_is_soft_and_repairs_to_original_pitch() -> None:
    original = {"S": 72, "A": 69, "T": 64, "B": 57}
    adapted = _adapted_score(
        ("S", "A", "T", "B"),
        [original] * 8,
    )
    adapted.key_signature = "A minor"
    key_context = {
        "allowed_pcs": [0, 2, 4, 5, 7, 8, 9, 11],
        "key_scale_pcs": [0, 2, 4, 5, 7, 8, 9, 11],
        "third_pc": 1,
        "leading_tone_pc": 8,
        "inferred_from_input": True,
    }
    for beat in adapted.beats:
        beat["chord_ctx"] = dict(key_context)
    adapted.beats[5]["chord"]["S"] = 73
    provider = _TableProbabilityProvider(
        [_preferred_probabilities(original) for _ in adapted.beats]
    )

    result = repair_score(adapted, model=provider)

    audit = result["original_beats"][5]
    card = next(card for card in result["audit_cards"] if card["step"] == 5)
    repaired = result["repaired_beats"][5]
    assert audit["quadrant"] == "rule_slip"
    assert audit["hard_violations"] == []
    assert audit["soft_violations"] == ["out_of_key_accidental"]
    assert audit["input_nll"] > 2.6
    assert card["badge_color"] == "#F28B82"
    assert repaired["chord"]["S"] == 72
    assert repaired["pitch_drift"] == 1
    assert result["changed_steps"] == [5]


def test_outgoing_parallel_fifth_unlocks_and_repairs_corrupted_predecessor() -> None:
    base = {"S": 72, "A": 66, "T": 60, "B": 48}
    following = {"S": 75, "A": 68, "T": 60, "B": 48}
    adapted = _adapted_score(
        ("S", "A", "T", "B"),
        [base] * 6 + [following, following],
    )
    adapted.beats[5]["chord"]["S"] = 73
    probabilities = [
        _preferred_probabilities(base) for _ in range(6)
    ] + [
        _preferred_probabilities(following) for _ in range(2)
    ]
    provider = _TableProbabilityProvider(probabilities)

    result = repair_score(adapted, model=provider)

    corrupted = result["original_beats"][5]
    repaired = result["repaired_beats"][5]
    following_beat = result["repaired_beats"][6]
    card = next(card for card in result["audit_cards"] if card["step"] == 5)
    assert corrupted["quadrant"] == "rule_slip"
    assert corrupted["outgoing_transition_violations"] == ["parallel_fifths"]
    assert corrupted["transition_attribution"] == "outgoing"
    assert card["badge_color"] == "#F28B82"
    assert repaired["chord"]["S"] == 72
    assert repaired["pitch_drift"] == 1
    assert following_beat["quadrant"] == "clean"
    assert following_beat["chord"] == following
    assert result["changed_steps"] == [5]


def test_keyboard_range_preserves_clean_piano_and_repairs_accidental_only() -> None:
    original = {"S": 67, "B": 55}
    adapted = _adapted_score(("S", "B"), [original] * 5)
    key_context = {
        "key_scale_pcs": [0, 2, 4, 5, 7, 9, 11],
        "inferred_from_input": True,
    }
    for beat in adapted.beats:
        beat["chord_ctx"] = dict(key_context)
    provider = _TableProbabilityProvider(
        [_preferred_probabilities(original) for _ in adapted.beats]
    )

    clean_result = repair_score(adapted, model=provider)

    assert clean_result["summary"]["clean_beats"] == 5
    assert clean_result["changed_steps"] == []
    assert all(
        row["chord"] == original for row in clean_result["repaired_beats"]
    )

    corrupted = _adapted_score(("S", "B"), [original] * 5)
    for beat in corrupted.beats:
        beat["chord_ctx"] = dict(key_context)
    corrupted.beats[2]["chord"]["B"] = 56

    repaired_result = repair_score(corrupted, model=provider)

    assert repaired_result["original_beats"][2]["quadrant"] == "rule_slip"
    assert repaired_result["original_beats"][2]["hard_violations"] == []
    assert repaired_result["original_beats"][2]["soft_violations"] == [
        "out_of_key_accidental"
    ]
    assert repaired_result["repaired_beats"][2]["chord"] == original
    assert repaired_result["changed_steps"] == [2]
    assert sum(
        row["chord"] == original
        for index, row in enumerate(repaired_result["repaired_beats"])
        if index != 2
    ) == 4


def test_variable_voice_surprise_threshold_is_relative_to_piece_nll() -> None:
    chords = [
        {"S": 72, "B": 53},
        {"S": 74, "B": 55},
        {"S": 74, "B": 55},
    ]
    adapted = _adapted_score(("S", "B"), chords)
    provider = _TableProbabilityProvider([{}])

    result = repair_score(adapted, model=provider)

    assert result["original_beats"][1]["soft_violations"] == ["parallel_fifths"]
    assert result["original_beats"][1]["input_nll"] > 2.6
    assert result["effective_surprise_threshold"] >= result["original_beats"][1]["input_nll"]
    assert result["original_beats"][1]["quadrant"] == "expressive_liberty"
    assert result["changed_steps"] == []


def test_extract_note_events_preserves_source_rhythm_and_velocity(
    tmp_path: Path,
) -> None:
    score = stream.Score()
    score.insert(0, tempo.MetronomeMark(number=120))
    for part_name, midi_pitch in (("Soprano", 72), ("Bass", 48)):
        part = stream.Part(id=part_name)
        part.partName = part_name
        part.insert(0, instrument.Piano())
        first = note.Note(pitch.Pitch(midi=midi_pitch), quarterLength=0.5)
        first.volume.velocity = 91
        dotted = note.Note(pitch.Pitch(midi=midi_pitch + 2), quarterLength=1.5)
        dotted.volume.velocity = 77
        part.insert(0.0, first)
        part.insert(0.5, dotted)
        part.insert(2.0, note.Rest(quarterLength=0.5))
        score.insert(0, part)
    source_path = tmp_path / "source-events.mid"
    score.write("midi", fp=str(source_path))

    events = score_adapter.extract_note_events(
        source_path.read_bytes(),
        source_path.name,
        ("S", "B"),
    )
    dotted_soprano = next(
        event for event in events if event["voice"] == "S" and event["offset_ql"] == 0.5
    )

    assert dotted_soprano["midi"] == 74
    assert dotted_soprano["duration_ql"] == 1.5
    assert dotted_soprano["start_sec"] == pytest.approx(0.25)
    assert dotted_soprano["duration_sec"] == pytest.approx(0.75)
    assert dotted_soprano["velocity"] == 77
    assert all(event["duration_ql"] != 0.0 for event in events)


def test_render_highlighted_musicxml_colors_and_repairs_source_note(
    tmp_path: Path,
) -> None:
    score = _score_from_part_events(
        [
            [(0.0, [72], 1.0)],
            [(0.0, [48], 1.0)],
        ]
    )
    source_path = tmp_path / "highlight-source.musicxml"
    _write_musicxml(score, source_path)
    patch = {
        "offset_ql": 0.0,
        "grid_ql": 1.0,
        "voice": "S",
        "voice_names": ("S", "B"),
        "from_midi": 72,
        "to_midi": 73,
        "measure": 1,
        "accepted": True,
    }

    suspicious_xml = score_adapter.render_highlighted_musicxml(
        source_path.read_bytes(),
        source_path.name,
        [patch],
        [patch],
    )
    repaired_xml = score_adapter.render_highlighted_musicxml(
        source_path.read_bytes(),
        source_path.name,
        [patch],
        [patch],
        apply_patches=True,
    )
    repaired_path = tmp_path / "highlight-repaired.musicxml"
    repaired_path.write_text(repaired_xml, encoding="utf-8")
    repaired_score = converter.parse(str(repaired_path))
    repaired_pitches = sorted(
        int(element.pitch.midi)
        for part in repaired_score.parts
        for element in part.flatten().notes
        if isinstance(element, note.Note)
    )

    assert "#D93025" in suspicious_xml
    assert "#1A73E8" not in suspicious_xml
    assert "#1A73E8" in repaired_xml
    assert "#D93025" not in repaired_xml
    assert "#188038" in repaired_xml
    assert "#1E8E3E" not in repaired_xml
    assert "highlight-source" in repaired_xml
    assert "Music21 Fragment" not in repaired_xml
    assert 73 in repaired_pitches


def test_render_highlighted_musicxml_marks_flagged_note_without_applied_patch(
    tmp_path: Path,
) -> None:
    score = _score_from_part_events(
        [
            [(0.0, [72], 1.0)],
            [(0.0, [48], 1.0)],
        ]
    )
    source_path = tmp_path / "flagged-without-patch.musicxml"
    _write_musicxml(score, source_path)
    highlight = {
        "offset_ql": 0.0,
        "grid_ql": 1.0,
        "voice": "S",
        "voice_names": ("S", "B"),
        "from_midi": 72,
        "to_midi": 72,
        "measure": 1,
        "step": 0,
    }

    rendered_xml = score_adapter.render_highlighted_musicxml(
        source_path.read_bytes(),
        source_path.name,
        [highlight],
        [],
    )

    assert "#D93025" in rendered_xml
    assert "#1A73E8" not in rendered_xml


def test_render_highlighted_musicxml_skips_unmatched_source_repair(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    score = _score_from_part_events(
        [
            [(0.0, [72], 1.0)],
            [(0.0, [60], 1.0)],
        ]
    )
    source_path = tmp_path / "unmatched-source.mid"
    score.write("midi", fp=str(source_path))
    patch = {
        "offset_ql": 0.0,
        "grid_ql": 1.0,
        "voice": "B",
        "voice_names": ("S", "A", "T", "B"),
        "from_midi": 54,
        "to_midi": 55,
        "measure": 1,
        "accepted": True,
    }

    rendered_xml = score_adapter.render_highlighted_musicxml(
        source_path.read_bytes(),
        source_path.name,
        [patch],
        [patch],
        apply_patches=True,
    )
    rendered_path = tmp_path / "unmatched-rendered.musicxml"
    rendered_path.write_text(rendered_xml, encoding="utf-8")
    rendered_score = converter.parse(str(rendered_path))
    rendered_pitches = {
        int(element.pitch.midi)
        for part in rendered_score.parts
        for element in part.flatten().notes
        if isinstance(element, note.Note)
    }

    assert {60, 72} <= rendered_pitches
    assert 55 not in rendered_pitches
    assert "leaving it unchanged in the sheet" in caplog.text
