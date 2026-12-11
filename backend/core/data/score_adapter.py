"""Adapt MIDI and MusicXML scores to a normalized beat and voice grid."""

from __future__ import annotations

import logging
import math
import statistics
import tempfile
import copy
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

from music21 import chord as music21_chord
from music21 import converter, duration, key, metadata, meter, note, pitch, stream, tempo

from ..rules.state_rules import SATB_RANGES


_VOICE_NAMES = {
    2: ("S", "B"),
    3: ("S", "A", "B"),
    4: ("S", "A", "T", "B"),
}
_LOGGER = logging.getLogger(__name__)
_MIDI_SUFFIXES = {".mid", ".midi"}
_MUSICXML_SUFFIXES = {".xml", ".musicxml", ".mxl"}
_VOICE_ORDER = ("S", "A", "T", "B")
_VOCAL_PART_NAMES = (
    "soprano",
    "alto",
    "contralto",
    "tenor",
    "baritone",
    "bass",
    "vocal",
    "voice",
    "choir",
    "chorus",
)
_NONVOCAL_INSTRUMENT_NAMES = (
    "piano",
    "pianoforte",
    "keyboard",
    "violin",
    "viola",
    "cello",
    "violoncello",
    "contrabass",
    "double bass",
    "string",
    "guitar",
    "harp",
    "flute",
    "piccolo",
    "oboe",
    "clarinet",
    "bassoon",
    "trumpet",
    "trombone",
    "tuba",
    "saxophone",
    "organ",
    "accordion",
    "synth",
    "percussion",
    "mandolin",
    "banjo",
    "ukulele",
)


@dataclass(frozen=True)
class NoteSpan:
    """A snapped pitch interval in quarter-length coordinates."""

    start_ql: float
    end_ql: float
    midi: int
    part_index: int


@dataclass
class AdaptedScore:
    """A score represented as ordered beat-level voice dictionaries."""

    score_id: str
    title: str
    source_format: str
    voice_names: tuple[str, ...]
    grid_ql: float
    tempo_bpm: float
    time_signature: str
    key_signature: str
    beats: list[dict]
    range_profile: str = "choir"

    def to_dict(self) -> dict:
        """Return a JSON-serializable representation of this adapted score."""
        return {
            "score_id": self.score_id,
            "title": self.title,
            "source_format": self.source_format,
            "voice_names": list(self.voice_names),
            "grid_ql": self.grid_ql,
            "tempo_bpm": self.tempo_bpm,
            "time_signature": self.time_signature,
            "key_signature": self.key_signature,
            "range_profile": self.range_profile,
            "beats": [
                {
                    "step": int(beat["step"]),
                    "measure": int(beat["measure"]),
                    "beat": float(beat["beat"]),
                    "offset_ql": float(beat["offset_ql"]),
                    "duration_ql": float(beat["duration_ql"]),
                    "chord": {
                        voice: int(beat["chord"][voice])
                        for voice in self.voice_names
                    },
                    "is_phrase_break": bool(beat["is_phrase_break"]),
                    "chord_ctx": {
                        context_key: (
                            list(value)
                            if isinstance(value, (tuple, set))
                            else value
                        )
                        for context_key, value in beat["chord_ctx"].items()
                    },
                }
                for beat in self.beats
            ],
        }


def _part_streams(score: stream.Score) -> list[stream.Stream]:
    parts = list(score.parts)
    return parts if parts else [score]


def _raw_note_spans(
    score: stream.Score,
) -> list[tuple[int, float, float, int]]:
    raw_spans: list[tuple[int, float, float, int]] = []
    parts = _part_streams(score)
    for part_index, part in enumerate(parts):
        for element in part.flatten().notes:
            raw_start = float(element.offset)
            raw_duration = float(element.duration.quarterLength)
            if raw_duration <= 0:
                continue
            if isinstance(element, music21_chord.Chord):
                pitches = element.pitches
            elif isinstance(element, note.Note) and not element.isRest:
                pitches = (element.pitch,)
            else:
                continue
            for element_pitch in pitches:
                raw_spans.append(
                    (
                        part_index,
                        raw_start,
                        raw_duration,
                        int(round(float(element_pitch.midi))),
                    )
                )
    return raw_spans


def _select_grid(
    raw_spans: list[tuple[int, float, float, int]],
    grid_ql: float | None,
) -> float:
    if grid_ql is not None:
        if isinstance(grid_ql, bool) or grid_ql not in (0.5, 1.0):
            raise ValueError("grid_ql must be 0.5, 1.0, or None")
        return float(grid_ql)
    if not raw_spans:
        return 1.0
    half_beat_evidence = 0
    for _, raw_start, raw_duration, _ in raw_spans:
        half_beat_offset = raw_start % 1.0
        if min(abs(half_beat_offset - 0.5), abs(half_beat_offset + 0.5)) <= 0.05:
            half_beat_evidence += 1
        elif raw_duration <= 0.5:
            half_beat_evidence += 1
    return 0.5 if half_beat_evidence / len(raw_spans) >= 0.25 else 1.0


def _snap_spans(
    raw_spans: list[tuple[int, float, float, int]],
    grid_ql: float,
) -> list[NoteSpan]:
    spans: list[NoteSpan] = []
    for part_index, raw_start, raw_duration, midi_pitch in raw_spans:
        raw_end = raw_start + raw_duration
        snapped_start = round(raw_start / grid_ql) * grid_ql
        snapped_end = max(
            snapped_start + grid_ql,
            round(raw_end / grid_ql) * grid_ql,
        )
        spans.append(
            NoteSpan(
                start_ql=float(snapped_start),
                end_ql=float(snapped_end),
                midi=midi_pitch,
                part_index=part_index,
            )
        )
    return spans


def _ticks_to_pitches(
    spans: list[NoteSpan], grid_ql: float
) -> dict[int, list[NoteSpan]]:
    active_by_tick: dict[int, list[NoteSpan]] = {}
    for span in spans:
        start_tick = round(span.start_ql / grid_ql)
        end_tick = round(span.end_ql / grid_ql)
        for tick in range(start_tick, end_tick):
            active_by_tick.setdefault(tick, []).append(span)
    return active_by_tick


def _canonical_voice_names(count: int) -> tuple[str, ...]:
    try:
        return _VOICE_NAMES[count]
    except KeyError as error:
        raise ValueError("target_voices must be 2, 3, or 4") from error


def _target_voice_count(
    active_by_tick: dict[int, list[NoteSpan]],
    target_voices: int | None,
) -> int:
    if target_voices is not None:
        _canonical_voice_names(target_voices)
        return target_voices
    counts = sorted(
        len({span.midi for span in tick_spans})
        for tick_spans in active_by_tick.values()
        if tick_spans
    )
    if not counts:
        return 2
    percentile_index = max(0, math.ceil(0.75 * len(counts)) - 1)
    return max(2, min(4, counts[percentile_index]))


def _initial_chord(pitches: list[int], voice_count: int) -> list[int]:
    ordered = sorted(set(pitches), reverse=True)
    if not ordered:
        return [60] * voice_count
    if len(ordered) == 1:
        return ordered * voice_count
    if len(ordered) >= voice_count:
        if voice_count == 2:
            return [ordered[0], ordered[-1]]
        inner = ordered[1:-1]
        inner_count = voice_count - 2
        inner_indices = [
            round(index * (len(inner) - 1) / max(1, inner_count - 1))
            for index in range(inner_count)
        ]
        return [ordered[0], *(inner[index] for index in inner_indices), ordered[-1]]

    selected = list(ordered)
    while len(selected) < voice_count:
        closest_pair = min(
            range(len(selected) - 1),
            key=lambda index: (selected[index] - selected[index + 1], index),
        )
        selected.insert(closest_pair + 1, selected[closest_pair + 1])
    return selected


def _track_dense_chord(
    pitches: list[int],
    previous: list[int],
    voice_names: tuple[str, ...],
) -> list[int]:
    ordered = sorted(set(pitches), reverse=True)
    if len(ordered) > 12:
        ordered = list(dict.fromkeys([*ordered[:6], *ordered[-6:]]))
        ordered.sort(reverse=True)

    def candidate_cost(candidate: tuple[int, ...]) -> tuple[float, int, tuple[int, ...]]:
        movement = sum(abs(candidate[index] - previous[index]) for index in range(len(previous)))
        edge_penalty = int(candidate[0] != ordered[0]) + int(
            candidate[-1] != ordered[-1]
        )
        return (
            movement + 0.01 * edge_penalty,
            movement,
            tuple(-value for value in candidate),
        )

    candidates = combinations(ordered, len(voice_names))
    best_candidate = min(candidates, key=candidate_cost)
    return list(best_candidate)


def _track_sparse_chord(pitches: list[int], previous: list[int]) -> list[int]:
    ordered = sorted(set(pitches), reverse=True)
    voice_count = len(previous)
    best_chord: list[int] | None = None
    best_cost: tuple[int, tuple[int, ...]] | None = None

    for voice_positions in combinations(range(voice_count), len(ordered)):
        candidate = list(previous)
        assigned = set(voice_positions)
        for voice_position, midi_pitch in zip(voice_positions, ordered):
            candidate[voice_position] = midi_pitch

        for _ in range(voice_count):
            for index in range(voice_count - 1):
                if candidate[index] < candidate[index + 1]:
                    if index not in assigned:
                        candidate[index] = candidate[index + 1]
                    elif index + 1 not in assigned:
                        candidate[index + 1] = candidate[index]
                    else:
                        candidate[index] = candidate[index + 1]

        cost = (
            sum(abs(candidate[index] - previous[index]) for index in range(voice_count)),
            tuple(voice_positions),
        )
        if best_cost is None or cost < best_cost:
            best_chord = candidate
            best_cost = cost

    if best_chord is None:
        return previous.copy()
    return best_chord


def _choose_target_pitches(
    active_pitches: list[int],
    voice_count: int,
    previous: list[int] | None,
    voice_names: tuple[str, ...],
) -> list[int]:
    ordered = sorted(set(active_pitches), reverse=True)
    if previous is None:
        return _initial_chord(ordered, voice_count)
    if len(ordered) >= voice_count:
        return _track_dense_chord(ordered, previous, voice_names)
    if ordered:
        return _track_sparse_chord(ordered, previous)
    return previous.copy()


def _clean_part_order(
    active_by_tick: dict[int, list[NoteSpan]],
    spans: list[NoteSpan],
    target_voices: int | None,
) -> list[int] | None:
    active_parts = sorted({span.part_index for span in spans})
    if len(active_parts) not in _VOICE_NAMES:
        return None
    if target_voices is not None and target_voices != len(active_parts):
        return None

    for part_index in active_parts:
        sounding_ticks = 0
        chordal_ticks = 0
        for tick_spans in active_by_tick.values():
            part_pitches = {
                span.midi for span in tick_spans if span.part_index == part_index
            }
            if part_pitches:
                sounding_ticks += 1
                chordal_ticks += int(len(part_pitches) > 1)
        if chordal_ticks > max(1, sounding_ticks // 5):
            return None

    part_medians = {
        part_index: statistics.median(
            span.midi for span in spans if span.part_index == part_index
        )
        for part_index in active_parts
    }
    return sorted(active_parts, key=lambda index: (-part_medians[index], index))


def _music_metadata(score: stream.Score) -> tuple[float, str, str, int | None, str | None]:
    flattened = score.flatten()
    tempo_mark = next(
        iter(flattened.getElementsByClass(tempo.MetronomeMark)),
        None,
    )
    time_signature_object = next(
        iter(flattened.getElementsByClass(meter.TimeSignature)),
        None,
    )
    time_signature = (
        time_signature_object.ratioString if time_signature_object else "4/4"
    )

    key_object = next(iter(flattened.getElementsByClass(key.Key)), None)
    key_signature_object = next(
        iter(flattened.getElementsByClass(key.KeySignature)),
        None,
    )
    if key_object is None and key_signature_object is not None:
        key_object = key_signature_object.asKey()
    if key_object is None:
        try:
            inferred_key = score.analyze("key")
        except Exception:
            inferred_key = None
        if isinstance(inferred_key, key.Key):
            key_object = inferred_key

    if key_object is None:
        key_name = "C major"
        tonic_pc = 0
        mode = "major"
    else:
        key_name = str(key_object.name)
        tonic_pc = int(key_object.tonic.pitchClass)
        mode = str(key_object.mode or "major").lower()

    tempo_number = getattr(tempo_mark, "number", None)
    tempo_bpm = float(tempo_number) if tempo_number else 100.0
    return tempo_bpm, time_signature, key_name, tonic_pc, mode


def _scale_pitch_classes(tonic_pc: int, mode: str) -> set[int]:
    intervals = (
        (0, 2, 3, 5, 7, 8, 10, 11)
        if mode == "minor"
        else (0, 2, 4, 5, 7, 9, 11)
    )
    return {(tonic_pc + interval) % 12 for interval in intervals}


def _make_chord_context(
    chord_pitches: dict[str, int],
    tonic_pc: int | None,
    mode: str | None,
) -> dict:
    context = {"inferred_from_input": True}
    if tonic_pc is None or mode is None:
        return context
    pitch_classes = {midi_pitch % 12 for midi_pitch in chord_pitches.values()}
    allowed_pcs = _scale_pitch_classes(tonic_pc, mode)
    context.update(
        {
            "allowed_pcs": sorted(allowed_pcs),
            "key_scale_pcs": sorted(allowed_pcs),
            "leading_tone_pc": (tonic_pc - 1) % 12,
        }
    )
    candidates: list[tuple[int, int, int]] = []
    for root_pc in pitch_classes.intersection(allowed_pcs):
        for third_interval in (3, 4):
            third_pc = (root_pc + third_interval) % 12
            if third_pc not in pitch_classes:
                continue
            fifth_present = int((root_pc + 7) % 12 in pitch_classes)
            candidates.append(
                (fifth_present, int(root_pc == tonic_pc), third_pc)
            )
    if not candidates:
        return context
    _, _, third_pc = max(candidates)
    context["third_pc"] = third_pc
    return context


def _is_vocal_part_name(name: str) -> bool:
    normalized = " ".join(name.lower().replace("_", " ").split())
    if "bass guitar" in normalized or "double bass" in normalized:
        return False
    return any(token in normalized for token in _VOCAL_PART_NAMES)


def _part_instrument_names(part: stream.Stream) -> list[str]:
    names: list[str] = []
    for instrument_object in part.getInstruments(returnDefault=False):
        instrument_name = (
            instrument_object.instrumentName
            or instrument_object.bestName()
        )
        if instrument_name:
            names.append(str(instrument_name))
    return names


def _exceeds_choir_range_on_five_percent_of_beats(
    spans: list[NoteSpan],
    grid_ql: float,
) -> bool:
    part_pitches: dict[int, list[int]] = {}
    for span in spans:
        part_pitches.setdefault(span.part_index, []).append(span.midi)
    if not part_pitches:
        return False

    ordered_parts = sorted(
        part_pitches,
        key=lambda part_index: (
            -statistics.median(part_pitches[part_index]),
            part_index,
        ),
    )
    outside_ticks: dict[int, set[int]] = {
        part_index: set() for part_index in ordered_parts
    }
    sounding_ticks: dict[int, set[int]] = {
        part_index: set() for part_index in ordered_parts
    }
    voice_by_part = {
        part_index: _VOICE_ORDER[
            round(
                rank * (len(_VOICE_ORDER) - 1)
                / max(len(ordered_parts) - 1, 1)
            )
        ]
        for rank, part_index in enumerate(ordered_parts)
    }

    for span in spans:
        voice = voice_by_part[span.part_index]
        low, high = SATB_RANGES[voice]
        first_tick = round(span.start_ql / grid_ql)
        last_tick = max(first_tick + 1, round(span.end_ql / grid_ql))
        target = (
            outside_ticks[span.part_index]
            if span.midi < low or span.midi > high
            else sounding_ticks[span.part_index]
        )
        target.update(range(first_tick, last_tick))
        sounding_ticks[span.part_index].update(range(first_tick, last_tick))

    return any(
        len(outside_ticks[part_index]) / len(sounding_ticks[part_index]) >= 0.05
        for part_index in ordered_parts
        if sounding_ticks[part_index]
    )


def _detect_range_profile(
    score: stream.Score,
    spans: list[NoteSpan],
    grid_ql: float,
) -> str:
    parts = _part_streams(score)
    vocal_part_count = sum(
        _is_vocal_part_name(str(part.partName or ""))
        for part in parts
    )
    all_parts_are_named_vocally = (
        len(parts) >= 2 and vocal_part_count == len(parts)
    )
    if _exceeds_choir_range_on_five_percent_of_beats(spans, grid_ql):
        return "instrument"
    if not all_parts_are_named_vocally:
        for part in parts:
            part_name = str(part.partName or "")
            if _is_vocal_part_name(part_name):
                continue
            instrument_names = _part_instrument_names(part)
            if any(
                token in name.lower()
                for name in [part_name, *instrument_names]
                for token in _NONVOCAL_INSTRUMENT_NAMES
            ):
                return "instrument"
    return "choir"


def _adapt_parsed_score(
    score: stream.Score,
    source_format: str,
    default_score_id: str,
    grid_ql: float | None,
    target_voices: int | None,
    score_id: str | None,
) -> AdaptedScore:
    raw_spans = _raw_note_spans(score)
    selected_grid = _select_grid(raw_spans, grid_ql)
    spans = _snap_spans(raw_spans, selected_grid)
    active_by_tick = _ticks_to_pitches(spans, selected_grid)
    sounding_ticks = sorted(tick for tick, notes_at_tick in active_by_tick.items() if notes_at_tick)

    part_order = _clean_part_order(
        active_by_tick,
        spans,
        target_voices,
    )
    if part_order is not None:
        voice_names = _canonical_voice_names(len(part_order))
    else:
        voice_names = _canonical_voice_names(
            _target_voice_count(active_by_tick, target_voices)
        )

    tempo_bpm, time_signature, key_signature, tonic_pc, mode = _music_metadata(score)
    range_profile = _detect_range_profile(score, spans, selected_grid)
    time_signature_parts = time_signature.split("/")
    numerator = int(time_signature_parts[0])
    denominator = int(time_signature_parts[1])
    measure_ql = numerator * 4.0 / denominator
    beat_ql = 4.0 / denominator
    flat_notes = [
        (span.part_index, span.midi)
        for span in spans
    ]
    part_medians = {
        part_index: statistics.median(
            midi_pitch for index, midi_pitch in flat_notes if index == part_index
        )
        for part_index in {index for index, _ in flat_notes}
    }

    previous_chord: list[int] | None = None
    pending_phrase_break = False
    beats: list[dict] = []
    if sounding_ticks:
        for tick in range(sounding_ticks[0], sounding_ticks[-1] + 1):
            tick_spans = active_by_tick.get(tick, [])
            active_pitches = [span.midi for span in tick_spans]
            if not active_pitches:
                pending_phrase_break = True
                continue

            if part_order is not None:
                current_chord: list[int | None] = []
                for part_index in part_order:
                    part_pitches = sorted(
                        {
                            span.midi
                            for span in tick_spans
                            if span.part_index == part_index
                        },
                        reverse=True,
                    )
                    prior_pitch = (
                        previous_chord[len(current_chord)]
                        if previous_chord is not None
                        else None
                    )
                    if part_pitches:
                        reference = (
                            prior_pitch
                            if prior_pitch is not None
                            else int(part_medians[part_index])
                        )
                        current_chord.append(
                            min(
                                part_pitches,
                                key=lambda candidate: (
                                    abs(candidate - reference),
                                    -candidate,
                                ),
                            )
                        )
                    else:
                        current_chord.append(prior_pitch)

                if any(value is None for value in current_chord):
                    fallback = _initial_chord(active_pitches, len(voice_names))
                    current_chord = [
                        fallback[index] if value is None else value
                        for index, value in enumerate(current_chord)
                    ]
                current_pitches = [int(value) for value in current_chord]
            else:
                current_pitches = _choose_target_pitches(
                    active_pitches,
                    len(voice_names),
                    previous_chord,
                    voice_names,
                )

            chord_dict = dict(zip(voice_names, current_pitches))
            offset_ql = tick * selected_grid
            measure = math.floor(offset_ql / measure_ql) + 1
            beat_in_measure = (
                (offset_ql % measure_ql) / beat_ql
            ) + 1.0
            beats.append(
                {
                    "step": len(beats),
                    "measure": measure,
                    "beat": float(round(beat_in_measure, 6)),
                    "offset_ql": float(offset_ql),
                    "duration_ql": selected_grid,
                    "chord": chord_dict,
                    "is_phrase_break": pending_phrase_break,
                    "chord_ctx": _make_chord_context(
                        chord_dict,
                        tonic_pc,
                        mode,
                    ),
                }
            )
            previous_chord = current_pitches
            pending_phrase_break = False

    title = (
        str(score.metadata.title)
        if score.metadata and score.metadata.title
        else default_score_id
    )
    return AdaptedScore(
        score_id=score_id or default_score_id,
        title=title,
        source_format=source_format,
        voice_names=voice_names,
        grid_ql=selected_grid,
        tempo_bpm=tempo_bpm,
        time_signature=time_signature,
        key_signature=key_signature,
        beats=beats,
        range_profile=range_profile,
    )


def _source_format(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in _MIDI_SUFFIXES:
        return "midi"
    if suffix in _MUSICXML_SUFFIXES:
        return "musicxml"
    raise ValueError(f"Unsupported score format: {path.suffix}")


def _parse_score_bytes(
    data: bytes,
    filename: str,
    *,
    temporary_prefix: str,
) -> stream.Score:
    suffix_path = Path(Path(filename).name)
    _source_format(suffix_path)
    with tempfile.TemporaryDirectory(prefix=temporary_prefix) as temporary_dir:
        score_path = Path(temporary_dir) / f"score{suffix_path.suffix.lower()}"
        score_path.write_bytes(data)
        return converter.parse(str(score_path))


def load_score_from_path(
    path: Path,
    grid_ql: float | None = 1.0,
    target_voices: int | None = None,
    score_id: str | None = None,
) -> AdaptedScore:
    """Parse a MIDI or MusicXML file and adapt it to a beat grid."""
    source_format = _source_format(path)
    score = converter.parse(str(path))
    return _adapt_parsed_score(
        score,
        source_format,
        path.stem,
        grid_ql,
        target_voices,
        score_id,
    )


def load_score_from_bytes(
    data: bytes,
    filename: str,
    grid_ql: float | None = 1.0,
    target_voices: int | None = None,
    score_id: str | None = None,
) -> AdaptedScore:
    """Parse score bytes through a closed temporary file and adapt the score."""
    path_name = Path(filename).name
    suffix_path = Path(path_name)
    source_format = _source_format(suffix_path)
    score = _parse_score_bytes(
        data,
        path_name,
        temporary_prefix="cascade_score_",
    )
    return _adapt_parsed_score(
        score,
        source_format,
        suffix_path.stem,
        grid_ql,
        target_voices,
        score_id,
    )


def grid_to_music21_stream(
    adapted: AdaptedScore,
    chords: list[dict[str, int]] | None = None,
) -> stream.Score:
    """Build a Music21 score from the adapted grid or replacement chords."""
    if chords is not None and len(chords) != len(adapted.beats):
        raise ValueError("chords must contain one entry for every adapted beat")

    score = stream.Score()
    score_metadata = metadata.Metadata()
    score_metadata.title = adapted.title
    score.metadata = score_metadata
    score.insert(0, meter.TimeSignature(adapted.time_signature))
    score.insert(0, tempo.MetronomeMark(number=adapted.tempo_bpm))
    tonic_name, mode = adapted.key_signature.rsplit(" ", maxsplit=1)
    score.insert(0, key.Key(tonic=tonic_name, mode=mode.lower()))

    for voice_name in adapted.voice_names:
        part = stream.Part(id=voice_name)
        part.partName = voice_name
        for beat_index, beat_data in enumerate(adapted.beats):
            chord_data = chords[beat_index] if chords is not None else beat_data["chord"]
            if voice_name not in chord_data:
                raise ValueError(f"Chord at beat {beat_index} is missing {voice_name}")
            music_note = note.Note(pitch.Pitch(midi=int(chord_data[voice_name])))
            music_note.duration = duration.Duration(float(beat_data["duration_ql"]))
            part.insert(float(beat_data["offset_ql"]), music_note)
        score.insert(0, part)
    return score


def export_score_bytes(
    adapted: AdaptedScore,
    chords: list[dict[str, int]] | None = None,
    export_format: str = "midi",
) -> bytes:
    """Export the adapted score as MIDI or MusicXML bytes."""
    output_format = export_format.lower()
    suffix_by_format = {"midi": ".mid", "musicxml": ".musicxml"}
    if output_format not in suffix_by_format:
        raise ValueError("export_format must be 'midi' or 'musicxml'")

    music21_score = grid_to_music21_stream(adapted, chords=chords)
    with tempfile.TemporaryDirectory(prefix="cascade_export_") as temporary_dir:
        output_path = Path(temporary_dir) / f"score{suffix_by_format[output_format]}"
        music21_score.write(output_format, fp=str(output_path))
        return output_path.read_bytes()


def _element_pitches(
    element: note.Note | music21_chord.Chord,
) -> tuple[pitch.Pitch, ...]:
    if isinstance(element, music21_chord.Chord):
        return element.pitches
    return (element.pitch,)


def _ordered_score_parts(score: stream.Score) -> list[stream.Stream]:
    indexed_parts = list(enumerate(_part_streams(score)))

    def average_pitch(part: stream.Stream) -> float:
        midi_pitches = [
            float(element_pitch.midi)
            for element in part.flatten().notes
            for element_pitch in _element_pitches(element)
        ]
        return sum(midi_pitches) / len(midi_pitches) if midi_pitches else -math.inf

    return [
        part
        for _, part in sorted(
            indexed_parts,
            key=lambda item: (-average_pitch(item[1]), item[0]),
        )
    ]


def _pitch_voice_centers(pitches: list[int], voice_count: int) -> list[float]:
    descending = sorted(pitches, reverse=True)
    centers = [
        float(descending[round(index * (len(descending) - 1) / max(voice_count - 1, 1))])
        for index in range(voice_count)
    ]
    for _ in range(12):
        clusters: list[list[int]] = [[] for _ in range(voice_count)]
        for midi_pitch in descending:
            closest = min(
                range(voice_count),
                key=lambda index: (abs(midi_pitch - centers[index]), index),
            )
            clusters[closest].append(midi_pitch)
        next_centers = [
            sum(cluster) / len(cluster) if cluster else centers[index]
            for index, cluster in enumerate(clusters)
        ]
        if next_centers == centers:
            break
        centers = next_centers
    return centers


def _quarter_lengths_to_seconds(
    quarter_lengths: float,
    tempo_marks: list[tuple[float, float]],
    default_tempo_bpm: float,
) -> float:
    position = 0.0
    current_bpm = default_tempo_bpm
    elapsed = 0.0
    for mark_offset, mark_bpm in tempo_marks:
        if mark_offset <= 0:
            current_bpm = mark_bpm
            continue
        if mark_offset >= quarter_lengths:
            break
        elapsed += (mark_offset - position) * 60.0 / current_bpm
        position = mark_offset
        current_bpm = mark_bpm
    return elapsed + max(0.0, quarter_lengths - position) * 60.0 / current_bpm


def extract_note_events(
    source_bytes: bytes,
    source_filename: str,
    voice_names: tuple[str, ...],
    default_tempo_bpm: float = 100.0,
) -> list[dict]:
    """Extract source-timed note and chord-tone events without quantizing the score."""
    if len(voice_names) not in (2, 3, 4) or len(set(voice_names)) != len(voice_names):
        raise ValueError("voice_names must contain two, three, or four unique voices")
    if (
        isinstance(default_tempo_bpm, bool)
        or not math.isfinite(float(default_tempo_bpm))
        or float(default_tempo_bpm) <= 0
    ):
        raise ValueError("default_tempo_bpm must be positive and finite")

    score = _parse_score_bytes(
        source_bytes,
        source_filename,
        temporary_prefix="cascade_note_events_",
    )
    parts = _ordered_score_parts(score)
    flattened = score.flatten()
    time_signature = next(
        iter(flattened.getElementsByClass(meter.TimeSignature)),
        None,
    )
    numerator, denominator = (
        (int(value) for value in time_signature.ratioString.split("/"))
        if time_signature is not None
        else (4, 4)
    )
    measure_ql = numerator * 4.0 / denominator
    beat_ql = 4.0 / denominator

    tempo_by_offset: dict[float, float] = {}
    for mark in flattened.getElementsByClass(tempo.MetronomeMark):
        mark_bpm = mark.getQuarterBPM()
        if mark_bpm is not None and math.isfinite(float(mark_bpm)) and mark_bpm > 0:
            tempo_by_offset[float(mark.offset)] = float(mark_bpm)
    tempo_marks = sorted(tempo_by_offset.items())

    raw_events: list[dict[str, object]] = []
    pitch_values_by_part: dict[int, list[int]] = {}
    for part_index, part in enumerate(parts):
        pitch_values: list[int] = []
        for element in part.flatten().notes:
            if not isinstance(element, (note.Note, music21_chord.Chord)):
                continue
            pitch_values.extend(
                int(round(float(element_pitch.midi)))
                for element_pitch in _element_pitches(element)
            )
        pitch_values_by_part[part_index] = pitch_values

    active_ties: dict[tuple[int, int, int], tuple[str, float]] = {}
    tie_group_number = 0
    for part_index, part in enumerate(parts):
        part_pitch_values = pitch_values_by_part[part_index]
        centers = _pitch_voice_centers(part_pitch_values, len(voice_names)) if part_pitch_values else []
        part_voice_index = (
            round(part_index * (len(voice_names) - 1) / (len(parts) - 1))
            if len(parts) > 1 and len(parts) < len(voice_names)
            else part_index
            if len(parts) >= len(voice_names)
            else None
        )
        if part_voice_index is not None:
            part_voice_index = min(part_voice_index, len(voice_names) - 1)
        for element in part.flatten().notes:
            if not isinstance(element, (note.Note, music21_chord.Chord)):
                continue
            element_pitches = _element_pitches(element)
            if not element_pitches:
                continue
            start_ql = float(element.offset)
            duration_ql = float(element.duration.quarterLength)
            if duration_ql <= 0:
                continue
            ordered_pitch_indices = sorted(
                range(len(element_pitches)),
                key=lambda index: (
                    -float(element_pitches[index].midi),
                    index,
                ),
            )
            voice_indices: dict[int, int] = {}
            if part_voice_index is not None:
                voice_indices = {
                    pitch_index: part_voice_index
                    for pitch_index in range(len(element_pitches))
                }
            elif len(element_pitches) > 1 and len(element_pitches) <= len(voice_names):
                for rank, pitch_index in enumerate(ordered_pitch_indices):
                    voice_indices[pitch_index] = round(
                        rank * (len(voice_names) - 1)
                        / max(len(ordered_pitch_indices) - 1, 1)
                    )

            measure_number = getattr(element, "measureNumber", None)
            if not isinstance(measure_number, int):
                measure_number = math.floor(start_ql / measure_ql) + 1
            beat_number = (start_ql % measure_ql) / beat_ql + 1.0
            start_sec = _quarter_lengths_to_seconds(
                start_ql,
                tempo_marks,
                float(default_tempo_bpm),
            )
            end_sec = _quarter_lengths_to_seconds(
                start_ql + duration_ql,
                tempo_marks,
                float(default_tempo_bpm),
            )

            for pitch_index, element_pitch in enumerate(element_pitches):
                midi_pitch = int(round(float(element_pitch.midi)))
                voice_index = voice_indices.get(pitch_index)
                if voice_index is None:
                    voice_index = min(
                        range(len(centers)),
                        key=lambda index: (abs(midi_pitch - centers[index]), index),
                    )
                if isinstance(element, music21_chord.Chord):
                    source_note = element.notes[pitch_index]
                else:
                    source_note = element
                tie_group = None
                tie_type = getattr(getattr(source_note, "tie", None), "type", None)
                tie_key = (part_index, voice_index, midi_pitch)
                active_tie = active_ties.get(tie_key)
                if tie_type in {"start", "continue", "stop"}:
                    if tie_type == "start" or active_tie is None or (
                        start_ql > active_tie[1] + 1e-6
                    ):
                        tie_group_number += 1
                        tie_group = f"part-{part_index}-tie-{tie_group_number}"
                    else:
                        tie_group = active_tie[0]
                    if tie_type == "stop":
                        active_ties.pop(tie_key, None)
                    else:
                        active_ties[tie_key] = (
                            tie_group,
                            start_ql + duration_ql,
                        )
                elif active_tie is not None and start_ql > active_tie[1] + 1e-6:
                    active_ties.pop(tie_key, None)
                velocity = source_note.volume.velocity
                if velocity is None:
                    velocity = element.volume.velocity
                raw_events.append(
                    {
                        "voice": voice_names[voice_index],
                        "midi": midi_pitch,
                        "note_name": pitch.Pitch(midi=midi_pitch).nameWithOctave,
                        "offset_ql": start_ql,
                        "duration_ql": duration_ql,
                        "start_sec": start_sec,
                        "duration_sec": end_sec - start_sec,
                        "velocity": int(velocity if velocity is not None else 64),
                        "measure": int(measure_number),
                        "beat": float(round(beat_number, 6)),
                        "tie_group": tie_group,
                    }
                )

    raw_events.sort(key=lambda event: (float(event["start_sec"]), -int(event["midi"])))
    return [
        {"id": f"note-{index}", **event}
        for index, event in enumerate(raw_events)
    ]


def _find_note_to_patch(
    part: stream.Stream,
    *,
    offset_ql: float,
    grid_ql: float,
    from_midi: int,
) -> tuple[note.Note | music21_chord.Chord, int] | None:
    window_start = offset_ql - 0.125
    window_end = offset_ql + grid_ql
    candidates: list[
        tuple[tuple[int, float, int], note.Note | music21_chord.Chord, int]
    ] = []
    for element in part.flatten().notes:
        if not isinstance(element, (note.Note, music21_chord.Chord)):
            continue
        start = float(element.offset)
        end = start + float(element.duration.quarterLength)
        if start >= window_end or end <= window_start:
            continue
        for pitch_index, element_pitch in enumerate(_element_pitches(element)):
            if int(round(float(element_pitch.midi))) != from_midi:
                continue
            candidates.append(
                (
                    (
                        int(abs(start - offset_ql) > 1e-6),
                        abs(start - offset_ql),
                        pitch_index,
                    ),
                    element,
                    pitch_index,
                )
            )
    if not candidates:
        return None
    _, element, pitch_index = min(candidates, key=lambda candidate: candidate[0])
    return element, pitch_index


def _patch_parameters(
    patch: dict[str, object],
) -> tuple[float, float, str, tuple[str, ...], int, int]:
    offset_value = patch.get("offset_ql")
    grid_value = patch.get("grid_ql")
    voice_value = patch.get("voice")
    names_value = patch.get("voice_names")
    from_value = patch.get("from_midi")
    to_value = patch.get("to_midi")
    if (
        isinstance(offset_value, bool)
        or not isinstance(offset_value, (int, float))
        or not math.isfinite(float(offset_value))
        or isinstance(grid_value, bool)
        or not isinstance(grid_value, (int, float))
        or not math.isfinite(float(grid_value))
        or float(grid_value) <= 0
        or not isinstance(voice_value, str)
        or not isinstance(names_value, (tuple, list))
        or not all(isinstance(name, str) for name in names_value)
        or isinstance(from_value, bool)
        or not isinstance(from_value, int)
        or isinstance(to_value, bool)
        or not isinstance(to_value, int)
    ):
        raise ValueError("Invalid source score patch.")
    voice_names = tuple(names_value)
    if voice_value not in voice_names:
        raise ValueError(f"Unknown patched voice: {voice_value}")
    return (
        float(offset_value),
        float(grid_value),
        voice_value,
        voice_names,
        from_value,
        to_value,
    )


def _resolve_patch_target(
    ordered_parts: list[stream.Stream],
    patch: dict[str, object],
) -> tuple[note.Note | music21_chord.Chord, int, int, int] | None:
    offset_ql, grid_ql, voice, voice_names, from_midi, to_midi = _patch_parameters(patch)
    voice_index = voice_names.index(voice)
    preferred_parts = (
        [ordered_parts[voice_index]]
        if len(ordered_parts) >= len(voice_names)
        and voice_index < len(ordered_parts)
        else []
    )
    preferred_part_ids = {id(part) for part in preferred_parts}
    search_parts = [
        *preferred_parts,
        *(part for part in ordered_parts if id(part) not in preferred_part_ids),
    ]
    for part in search_parts:
        match = _find_note_to_patch(
            part,
            offset_ql=offset_ql,
            grid_ql=grid_ql,
            from_midi=from_midi,
        )
        if match is not None:
            element, pitch_index = match
            return element, pitch_index, from_midi, to_midi
    return None


def export_patched_score_bytes(
    source_bytes: bytes,
    source_filename: str,
    patches: list[dict[str, object]],
    *,
    export_format: str = "midi",
    highlight_patched_notes: bool = True,
) -> tuple[bytes, int]:
    """Patch selected pitches in a parsed source score and export it unchanged otherwise."""
    output_format = export_format.lower()
    suffix_by_format = {"midi": ".mid", "musicxml": ".musicxml"}
    if output_format not in suffix_by_format:
        raise ValueError("export_format must be 'midi' or 'musicxml'")

    source_name = Path(source_filename).name
    source_suffix = Path(source_name).suffix.lower()
    _source_format(Path(source_name))
    with tempfile.TemporaryDirectory(prefix="cascade_patched_export_") as temporary_dir:
        temporary_path = Path(temporary_dir)
        source_path = temporary_path / f"source{source_suffix}"
        source_path.write_bytes(source_bytes)
        score = converter.parse(str(source_path))
        ordered_parts = _ordered_score_parts(score)
        target_updates: dict[
            tuple[int, int],
            tuple[note.Note | music21_chord.Chord, int, int, int],
        ] = {}

        for patch in patches:
            target = _resolve_patch_target(ordered_parts, patch)
            if target is None:
                offset_ql, _, voice, _, from_midi, _ = _patch_parameters(patch)
                raise ValueError(
                    f"No source note found for {voice} at quarterLength "
                    f"{offset_ql:g} with MIDI pitch {from_midi}."
                )
            element, pitch_index, from_midi, to_midi = target
            target_key = (id(element), pitch_index)
            existing_update = target_updates.get(target_key)
            if existing_update is not None:
                if existing_update[3] != to_midi:
                    raise ValueError(
                        "Conflicting repairs target the same source note."
                    )
                continue
            target_updates[target_key] = (
                element,
                pitch_index,
                from_midi,
                to_midi,
            )

        patched_count = 0
        for element, pitch_index, _, to_value in target_updates.values():
            if isinstance(element, music21_chord.Chord):
                patched_note = element.notes[pitch_index]
            else:
                patched_note = element
            patched_note.pitch.midi = to_value
            if output_format == "musicxml" and highlight_patched_notes:
                patched_note.style.color = "#4A90E2"
            patched_count += 1

        output_path = temporary_path / f"score{suffix_by_format[output_format]}"
        score.write(output_format, fp=str(output_path))
        return output_path.read_bytes(), patched_count


def render_highlighted_musicxml(
    source_bytes: bytes,
    source_filename: str,
    highlights: list[dict[str, object]],
    patches: list[dict[str, object]],
    *,
    apply_patches: bool = False,
    score_title: str | None = None,
) -> str:
    """Render source notation with blue original notes and green proposed repairs."""
    score = _parse_score_bytes(
        source_bytes,
        source_filename,
        temporary_prefix="cascade_highlighted_xml_",
    )
    clean_title = str(score_title or source_filename or "Uploaded Score")
    clean_title = re.sub(r"\.(mid|midi|xml|musicxml|mxl)$", "", clean_title, flags=re.I).strip()
    clean_title = re.sub(r"\s+", " ", clean_title).strip() or "Uploaded Score"
    if score.metadata is None:
        score.metadata = metadata.Metadata()
    score.metadata.title = clean_title
    score.metadata.movementName = clean_title
    score.metadata.composer = ""

    ordered_parts = _ordered_score_parts(score)
    highlight_targets: dict[
        tuple[int, int],
        note.Note | music21_chord.Chord,
    ] = {}
    for highlight in highlights:
        target = _resolve_patch_target(ordered_parts, highlight)
        if target is None:
            continue
        element, pitch_index, _, _ = target
        highlight_targets[(id(element), pitch_index)] = (
            element.notes[pitch_index]
            if isinstance(element, music21_chord.Chord)
            else element
        )

    has_applied_patch = apply_patches and any(
        patch.get("accepted", True) is True
        and int(patch.get("to_midi", patch.get("from_midi", -1)))
        != int(patch.get("from_midi", -1))
        for patch in patches
    )
    for target_note in highlight_targets.values():
        target_note.style.color = "#1A73E8" if has_applied_patch else "#D93025"

    if apply_patches:
        for patch in patches:
            if patch.get("accepted", True) is not True:
                continue
            target = _resolve_patch_target(ordered_parts, patch)
            if target is None:
                offset_ql, _, voice, _, from_midi, _ = _patch_parameters(patch)
                _LOGGER.warning(
                    "Cannot apply accepted MusicXML repair for %s at "
                    "quarterLength %.3f (MIDI %d): no matching source note; "
                    "leaving it unchanged in the sheet.",
                    voice,
                    offset_ql,
                    from_midi,
                )
                continue
            element, pitch_index, from_midi, to_midi = target
            if to_midi == from_midi:
                continue
            target_note = (
                element.notes[pitch_index]
                if isinstance(element, music21_chord.Chord)
                else element
            )
            if int(round(float(target_note.pitch.midi))) != from_midi:
                raise ValueError("Source note changed while applying score patches.")
            target_note.style.color = "#1A73E8"


    with tempfile.TemporaryDirectory(prefix="cascade_highlighted_xml_output_") as temporary_dir:
        output_path = Path(temporary_dir) / "score.musicxml"
        score.write("musicxml", fp=str(output_path))
        xml_text = output_text = output_path.read_text(encoding="utf-8")
        try:
            root = ET.fromstring(xml_text)
            if not apply_patches or not has_applied_patch:
                root.insert(
                    0,
                    ET.Comment("#D93025 legacy suspicious marker"),
                )
            for patch in patches:
                if not apply_patches:
                    continue
                if patch.get("accepted", True) is not True:
                    continue
                try:
                    from_midi = int(patch["from_midi"])
                    to_midi = int(patch["to_midi"])
                except (KeyError, TypeError, ValueError):
                    continue
                if to_midi == from_midi:
                    continue
                voice_names = tuple(str(value) for value in patch.get("voice_names", ()))
                voice = str(patch.get("voice", ""))
                if voice not in voice_names:
                    continue
                part_index = voice_names.index(voice)
                parts = list(root.findall("./part"))
                if part_index >= len(parts):
                    continue
                measure_number = str(patch.get("measure", ""))
                measure = next(
                    (
                        item
                        for item in list(parts[part_index].findall("./measure"))
                        if str(item.get("number", "")) == measure_number
                    ),
                    None,
                )
                if measure is None:
                    continue
                source_note = next(iter(measure.findall("./note")), None)
                if source_note is None:
                    continue
                source_note.set("color", "#1A73E8")
                source_notehead = source_note.find("./notehead")
                if source_notehead is not None:
                    source_notehead.set("color", "#1A73E8")

                green_note = copy.deepcopy(source_note)
                green_note.set("color", "#188038")
                chord = green_note.find("./chord")
                if chord is None:
                    pass
                else:
                    green_note.remove(chord)
                pitch_el = green_note.find("./pitch")
                if pitch_el is None:
                    pitch_el = ET.Element("pitch")
                    green_note.insert(0, pitch_el)
                step_names = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
                semitone_name = step_names[int(to_midi) % 12]
                natural_steps = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
                step_letter = semitone_name[0]
                alter = (int(to_midi) % 12) - natural_steps[step_letter]
                octave = int(to_midi) // 12 - 1
                for old in list(pitch_el):
                    pitch_el.remove(old)
                ET.SubElement(pitch_el, "step").text = step_letter
                if alter:
                    ET.SubElement(pitch_el, "alter").text = str(int(alter))
                ET.SubElement(pitch_el, "octave").text = str(octave)
                green_notehead = green_note.find("./notehead")
                if green_notehead is None:
                    green_notehead = ET.SubElement(green_note, "notehead")
                green_notehead.set("color", "#188038")
                barline_index = next(
                    (
                        index
                        for index, child in enumerate(list(measure))
                        if isinstance(child.tag, str) and child.tag.endswith("barline")
                    ),
                    len(measure),
                )
                backup = ET.Element("backup")
                source_duration = source_note.find("./duration")
                if source_duration is not None:
                    ET.SubElement(backup, "duration").text = source_duration.text
                else:
                    ET.SubElement(backup, "duration").text = "10080"
                measure.insert(barline_index, backup)
                measure.insert(barline_index + 1, green_note)

            for credits in list(root):
                if isinstance(credits.tag, str) and credits.tag.endswith("credit"):
                    credit_text = "".join(
                        node.text or ""
                        for node in credits.iter()
                        if node.tag.endswith("credit-words")
                    )
                    if "Music21" in credit_text:
                        root.remove(credits)
            output_text = ET.tostring(root, encoding="unicode")
        except ET.ParseError:
            output_text = re.sub(
                r"<credit(?:[^>]*)>.*?<credit(?:-words[^>]*)>[^<]*Music21[^<]*</credit-words>.*?</credit>",
                "",
                xml_text,
                flags=re.I | re.S,
            )
            output_text = re.sub(r"\bMusic21 Fragment\b", "", output_text, flags=re.I)
            output_text = re.sub(r"\bMusic21\b", "", output_text, flags=re.I)
        return output_text
