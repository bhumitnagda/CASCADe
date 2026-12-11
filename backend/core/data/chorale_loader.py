import json
from itertools import combinations
from pathlib import Path
from typing import TypedDict

from music21 import chord, corpus, expressions, note
from music21.note import Rest

from ..rules.evaluator import evaluate_step
from ..rules.state_rules import check_voice_crossing, check_upper_spacing
from ..rules.transition_rules import (
    check_dissonance_resolution,
    check_exposed_fifths_octaves,
    check_melodic_leap_limit,
)


class Beat(TypedDict):
    chord: dict[str, int]
    measure: int | None
    offset: float
    has_fermata: bool
    after_rest: bool


Span = tuple[float, float, int | None, int | None, bool]


def _is_vocal_satb_score(score) -> bool:
    if len(score.parts) != 4:
        return False

    blocked = ("horn", "violin", "trumpet", "continuo", "strings", "flute", "oboe", "clarinet")
    for part in score.parts:
        labels = [
            str(part.id),
            str(getattr(part, "partName", "") or ""),
            str(getattr(part, "partAbbreviation", "") or ""),
        ]
        for instrument in part.getInstruments(returnDefault=False):
            labels.append(str(instrument))
            labels.append(str(type(instrument).__name__))
        label_text = " ".join(labels).lower()
        if any(blocked_name in label_text for blocked_name in blocked):
            return False
    return True


def _extract_spans(part) -> list[Span]:
    spans: list[Span] = []
    for element in part.flatten().notesAndRests:
        start = float(element.offset)
        end = start + float(element.duration.quarterLength)
        if isinstance(element, Rest):
            pitch = None
            has_fermata = False
        else:
            pitch = None
            if isinstance(element, chord.Chord) and element.pitches:
                pitch = int(element.pitches[-1].midi)
            elif isinstance(element, note.Note) and not element.isRest:
                pitch = int(element.pitch.midi)
            has_fermata = any(
                isinstance(expression, expressions.Fermata)
                for expression in getattr(element, "expressions", [])
            )
        measure = getattr(element, "measureNumber", None)
        spans.append((start, end, pitch, measure, has_fermata))
    return spans


def _span_at(spans: list[Span], beat: float) -> tuple[int | None, int | None, bool]:
    for start, end, pitch, measure, has_fermata in spans:
        if start <= beat < end:
            return pitch, measure, has_fermata
    return None, None, False


def load_bach_chorales(
    limit: int = 5,
    start: int = 0,
) -> list[tuple[str, list[Beat]]]:
    if limit < 0:
        raise ValueError("limit must be non-negative")
    if start < 0:
        raise ValueError("start must be non-negative")
    if limit == 0:
        return []

    chorales: list[tuple[str, list[Beat]]] = []
    eligible_count = 0
    for score in corpus.chorales.Iterator(returnType="stream"):
        if len(chorales) == limit and limit > 0:
            break
        if not _is_vocal_satb_score(score):
            continue
        if eligible_count < start:
            eligible_count += 1
            continue

        duration = max(float(part.highestTime) for part in score.parts[:4])
        beat_count = int(duration)
        if duration > beat_count:
            beat_count += 1

        flattened_spans = [_extract_spans(part) for part in score.parts]
        beats: list[Beat] = []
        previous_had_rest = False
        for beat in range(beat_count):
            pitches: list[int | None] = []
            measures: list[int | None] = []
            beat_has_fermata = False
            beat_has_rest = False
            for index in range(4):
                pitch, measure, has_fermata = _span_at(
                    flattened_spans[index],
                    float(beat),
                )
                pitches.append(pitch)
                measures.append(measure)
                beat_has_fermata = beat_has_fermata or has_fermata
                beat_has_rest = beat_has_rest or pitch is None

            if beat_has_rest:
                previous_had_rest = True
                continue

            chord_dict = {
                "S": pitches[0],
                "A": pitches[1],
                "T": pitches[2],
                "B": pitches[3],
            }
            if not beats or beats[-1]["chord"] != chord_dict:
                known_measures = [measure for measure in measures if measure is not None]
                beats.append(
                    {
                        "chord": chord_dict,
                        "measure": known_measures[-1] if known_measures else None,
                        "offset": float(beat),
                        "has_fermata": beat_has_fermata,
                        "after_rest": previous_had_rest,
                    }
                )
            elif beat_has_fermata:
                beats[-1]["has_fermata"] = True
            previous_had_rest = False

        title = (
            score.metadata.title
            if score.metadata and score.metadata.title
            else "Unnamed chorale"
        )
        chorales.append((str(title), beats))
        eligible_count += 1
    return chorales


def _original_parallel(
    chord1: dict[str, int],
    chord2: dict[str, int],
    interval_pc: int,
) -> list[tuple[str, str]]:
    hits: list[tuple[str, str]] = []
    for v1, v2 in combinations(("S", "A", "T", "B"), 2):
        d1 = chord2[v1] - chord1[v1]
        d2 = chord2[v2] - chord1[v2]
        first = abs(chord1[v1] - chord1[v2]) % 12 == interval_pc
        second = abs(chord2[v1] - chord2[v2]) % 12 == interval_pc
        if first and second:
            if d1 == 0 or d2 == 0:
                motion = "oblique"
            elif (d1 > 0 and d2 > 0) or (d1 < 0 and d2 < 0):
                motion = "parallel"
            else:
                motion = "contrary"
            hits.append((f"{v1}-{v2}", motion))
    return hits


def print_first_five_diagnostic() -> None:
    print("Original first-5 diagnostic:")
    event_count = 0
    voice_crossings = 0
    upper_gaps = 0
    for title, beats in load_bach_chorales(limit=5):
        for chord1, chord2 in zip(beats, beats[1:]):
            c1 = chord1["chord"]
            c2 = chord2["chord"]
            hard: list[str] = []
            soft: list[str] = []

            if not check_voice_crossing(c2) or not check_upper_spacing(c2):
                hard.append("voice_spacing")
            old_fifth_hits = [
                (pair, motion)
                for pair, motion in _original_parallel(c1, c2, 7)
                if motion != "oblique"
            ]
            old_octave_hits = [
                (pair, motion)
                for pair, motion in _original_parallel(c1, c2, 0)
                if motion != "oblique"
            ]
            if old_fifth_hits:
                soft.append("parallel_fifths")
            if old_octave_hits:
                soft.append("parallel_octaves")
            if not check_exposed_fifths_octaves(c1, c2):
                soft.append("exposed_fifths_octaves")
            if not check_melodic_leap_limit(c1, c2):
                soft.append("melodic_leap_limit")
            if not check_dissonance_resolution(c1, c2):
                soft.append("dissonance_resolution")

            fifth_hits = _original_parallel(c1, c2, 7)
            octave_hits = _original_parallel(c1, c2, 0)
            flagged = bool(hard or soft)
            if not flagged:
                continue

            event_count += 1
            phrase_boundary = chord1["has_fermata"] or chord2["after_rest"]
            spacing_detail = ""
            if "voice_spacing" in hard:
                crossings = [
                    f"{v1}-{v2}"
                    for v1, v2 in (
                        ("S", "A"),
                        ("A", "T"),
                        ("T", "B"),
                    )
                    if c2[v1] < c2[v2]
                ]
                gaps = [
                    f"{v1}-{v2}"
                    for v1, v2 in (("S", "A"), ("A", "T"))
                    if c2[v1] - c2[v2] > 12
                ]
                if crossings:
                    voice_crossings += 1
                if gaps:
                    upper_gaps += 1
                classes = []
                if crossings:
                    classes.append("crossing(" + ",".join(crossings) + ")")
                if gaps:
                    classes.append("gap>12(" + ",".join(gaps) + ")")
                spacing_detail = " spacing=" + "/".join(classes)

            motion_detail = ""
            for rule_name, hits in (
                ("parallel_fifths", fifth_hits),
                ("parallel_octaves", octave_hits),
            ):
                if hits:
                    motion_detail += " " + rule_name + "=" + ",".join(
                        f"{pair}:{motion}" for pair, motion in hits
                    )

            print(
                f"{title} measure={chord2['measure']} "
                f"{chord1['offset']}->{chord2['offset']} "
                f"{c1}->{c2}; "
                f"hard={hard}; soft={soft}; "
                f"phrase_boundary={phrase_boundary};"
                f"{spacing_detail}{motion_detail}"
            )
    print(
        f"Summary: events={event_count}, "
        f"voice_spacing_crossings={voice_crossings}, "
        f"voice_spacing_gaps>12={upper_gaps}"
    )


def run_bach_baseline(limit: int = 100, skip_phrase_boundaries: bool = True) -> dict:
    hard_names = ("voice_range", "voice_crossing", "chord_membership")
    soft_names = (
        "upper_spacing",
        "parallel_fifths",
        "parallel_octaves",
        "exposed_fifths_octaves",
        "melodic_leap_limit",
        "dissonance_resolution",
    )
    hard_counts = {name: 0 for name in hard_names}
    soft_counts = {name: 0 for name in soft_names}
    chorales_with_soft = 0
    total_transitions = 0
    total_chorales = 0

    for _, beats in load_bach_chorales(limit=limit):
        total_chorales += 1
        chorale_has_soft = False
        for chord1, chord2 in zip(beats, beats[1:]):
            if skip_phrase_boundaries and (
                chord1["has_fermata"] or chord2["after_rest"]
            ):
                continue
            total_transitions += 1
            result = evaluate_step(
                chord1["chord"],
                chord2["chord"],
                mode="fixed_soft",
            )
            for name in result.hard_violations:
                hard_counts[name] = hard_counts.get(name, 0) + 1
            for name in result.soft_violations:
                soft_counts[name] = soft_counts.get(name, 0) + 1
                chorale_has_soft = True
        if chorale_has_soft:
            chorales_with_soft += 1

    hard_total = sum(hard_counts.values())
    soft_total = sum(soft_counts.values())
    denominator = max(total_transitions, 1)
    metrics = {
        "limit": limit,
        "skip_phrase_boundaries": skip_phrase_boundaries,
        "total_chorales_evaluated": total_chorales,
        "total_connected_transitions": total_transitions,
        "hard_violation_count": hard_total,
        "hard_violation_rate": hard_total / denominator,
        "hard_per_rule": {
            name: {
                "count": hard_counts[name],
                "rate": hard_counts[name] / denominator,
            }
            for name in hard_names
        },
        "soft_violation_count": soft_total,
        "soft_violation_rate": soft_total / denominator,
        "soft_per_rule": {
            name: {
                "count": soft_counts[name],
                "rate": soft_counts[name] / denominator,
            }
            for name in soft_names
        },
        "chorales_with_soft_violation": chorales_with_soft,
        "strict_filter_rejection_rate": chorales_with_soft / max(total_chorales, 1),
    }

    output_path = Path(__file__).resolve().parents[2] / "experiments" / "bach_baseline.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def print_baseline_table(metrics: dict) -> None:
    print("Bach Human Reference Baseline:")
    print(
        f"chorales={metrics['total_chorales_evaluated']} "
        f"transitions={metrics['total_connected_transitions']}"
    )
    print(
        f"hard total={metrics['hard_violation_count']} "
        f"rate={metrics['hard_violation_rate']:.4f}"
    )
    for name, values in metrics["hard_per_rule"].items():
        print(f"  {name}: count={values['count']} rate={values['rate']:.4f}")
    print(
        f"soft total={metrics['soft_violation_count']} "
        f"rate={metrics['soft_violation_rate']:.4f}"
    )
    for name, values in metrics["soft_per_rule"].items():
        print(f"  {name}: count={values['count']} rate={values['rate']:.4f}")
    print(
        "strict-filter rejection="
        f"{metrics['strict_filter_rejection_rate']:.2%}"
    )


if __name__ == "__main__":
    print_first_five_diagnostic()
    print_baseline_table(run_bach_baseline(limit=100, skip_phrase_boundaries=True))
