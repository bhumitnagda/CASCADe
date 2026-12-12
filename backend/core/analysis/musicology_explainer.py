"""Deterministic, ear-first musical explanations for CASCADe decisions.

The analyzer turns solver facts (chords before/after a repair, their
neighbours and the rule violations involved) into plain musical language:
Roman numerals, voice-leading motion, named melodic intervals and a short
conservatory-style rationale.  Raw solver mathematics (uncertainty, NLL, tau,
rule codes) is never part of ``musician_summary``; it lives in the separate
``research_diagnostics`` dictionary so the UI can show it only on request.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Iterable, Mapping

from music21 import chord as m21chord
from music21 import key as m21key
from music21 import pitch as m21pitch
from music21 import roman

Chord = Mapping[str, int]

VOICE_ORDER = ("S", "A", "T", "B")

_VOICE_LABELS = {
    "choir_satb": {"S": "Soprano", "A": "Alto", "T": "Tenor", "B": "Bass"},
    "piano": {"S": "Soprano", "A": "Alto", "T": "Tenor", "B": "Bass"},
    "string_quartet": {
        "S": "Violin I",
        "A": "Violin II",
        "T": "Viola",
        "B": "Cello",
    },
}

_INTERVAL_NAMES = {
    0: "unison",
    1: "minor second",
    2: "major second",
    3: "minor third",
    4: "major third",
    5: "perfect fourth",
    6: "tritone",
    7: "perfect fifth",
    8: "minor sixth",
    9: "major sixth",
    10: "minor seventh",
    11: "major seventh",
    12: "octave",
}

_FUNCTION_BY_DEGREE = {
    1: "tonic",
    2: "predominant",
    3: "tonic-prolonging",
    4: "predominant",
    5: "dominant",
    6: "tonic-prolonging",
    7: "dominant",
}

# Musical phrasing for solver rule codes (used inside prose only).
_RULE_PHRASES = {
    "parallel_fifths": "parallel fifths",
    "parallel_octaves": "parallel octaves",
    "exposed_fifths_octaves": "exposed fifths or octaves",
    "melodic_leap_limit": "an awkward melodic leap",
    "dissonance_resolution": "an unresolved dissonance",
    "upper_spacing": "a wide gap between the upper voices",
    "voice_range": "a note outside the comfortable range",
    "voice_crossing": "voices crossing each other",
    "chord_membership": "a note that does not belong to the harmony",
    "out_of_key_accidental": "an out-of-key accidental",
}

_NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def pitch_name(midi: int) -> str:
    """Return a compact pitch name such as ``E5`` or ``F#4``."""
    midi = int(midi)
    return f"{_NOTE_NAMES[midi % 12]}{midi // 12 - 1}"


def voice_label(voice: str, ensemble_profile: str = "choir_satb") -> str:
    labels = _VOICE_LABELS.get(ensemble_profile, _VOICE_LABELS["choir_satb"])
    return labels.get(voice, voice)


def location_label(measure: int | None, beat: float | None) -> str:
    """Return the ``M73·B3`` style location code."""
    beat_value = "?" if beat is None else (
        str(int(beat)) if float(beat) == int(beat) else f"{float(beat):g}"
    )
    return f"M{measure if measure is not None else '?'}·B{beat_value}"


def _ordered_voices(chord: Chord) -> list[str]:
    return [voice for voice in VOICE_ORDER if voice in chord] + [
        voice for voice in chord if voice not in VOICE_ORDER
    ]


def _parse_key(key_signature: str | None) -> m21key.Key:
    try:
        tonic, mode = str(key_signature).rsplit(" ", maxsplit=1)
        return m21key.Key(tonic, mode.lower())
    except Exception:  # noqa: BLE001 - fall back to a neutral key
        return m21key.Key("C", "major")


def _minor_aug2_pcs(key_obj: m21key.Key) -> tuple[int, int] | None:
    """Return (b6, #7) pitch classes when the key is minor."""
    if key_obj.mode != "minor":
        return None
    tonic = key_obj.tonic.pitchClass
    return (tonic + 8) % 12, (tonic + 11) % 12


def interval_name(
    semitones: int,
    key_signature: str | None = None,
    from_midi: int | None = None,
    to_midi: int | None = None,
) -> dict[str, object]:
    """Name a melodic interval in musical (not semitone) terms."""
    signed = int(semitones)
    size = abs(signed)
    direction = "up" if signed > 0 else "down" if signed < 0 else "none"
    if size > 12:
        octaves, remainder = divmod(size, 12)
        base = _INTERVAL_NAMES[remainder] if remainder else "octave"
        name = (
            f"{octaves} octaves"
            if remainder == 0
            else f"{base} plus {octaves} octave{'s' if octaves > 1 else ''}"
        )
        kind = "leap"
    else:
        name = _INTERVAL_NAMES[size]
        kind = "repeat" if size == 0 else "step" if size <= 2 else "leap"
    if size == 3 and from_midi is not None and to_midi is not None:
        pair = _minor_aug2_pcs(_parse_key(key_signature))
        if pair and {int(from_midi) % 12, int(to_midi) % 12} == set(pair):
            name = "augmented second"
    if size == 0:
        description = "repeated note"
    elif kind == "step":
        description = f"{name} step {direction}"
    else:
        description = f"{name} leap {direction}" if name != "augmented second" else (
            f"augmented second {direction}"
        )
    return {
        "name": name,
        "kind": kind,
        "direction": direction,
        "semitones": signed,
        "description": description,
    }


@lru_cache(maxsize=4096)
def _roman_for(midis: tuple[int, ...], key_signature: str | None) -> dict[str, object]:
    key_obj = _parse_key(key_signature)
    try:
        ordered = []
        seen_pitch_classes: set[int] = set()
        for value in sorted(set(midis)):  # keep the bass, drop octave doublings
            if value % 12 not in seen_pitch_classes:
                seen_pitch_classes.add(value % 12)
                ordered.append(value)
        chord_obj = m21chord.Chord([m21pitch.Pitch(midi=value) for value in ordered])
        numeral = roman.romanNumeralFromChord(chord_obj, key_obj)
        figure = str(numeral.figure)
        degree = int(numeral.scaleDegree or 1)
        quality = str(chord_obj.quality)
        inversion = int(chord_obj.inversion() or 0)
        root = chord_obj.root()
        root_name = str(root.name).replace("-", "b") if root is not None else "?"
        if not (chord_obj.isTriad() or chord_obj.isSeventh()) or len(figure) > 7:
            figure = "?"  # not a plain triad/seventh: no honest Roman numeral
    except Exception:  # noqa: BLE001
        figure, degree, quality, inversion, root_name = "?", 1, "other", 0, "?"
    return {
        "figure": figure,
        "scale_degree": degree,
        "quality": quality,
        "inversion": inversion,
        "root": root_name,
        "function": _FUNCTION_BY_DEGREE.get(degree, "harmonic"),
    }


def roman_numeral(chord: Chord, key_signature: str | None) -> dict[str, object]:
    """Roman numeral, quality, root, inversion and function of ``chord``."""
    return dict(_roman_for(tuple(int(chord[v]) for v in _ordered_voices(chord)), key_signature))


def _doubling_notes(chord: Chord, key_signature: str | None) -> list[str]:
    """Describe awkward doublings (leading tone, chordal third)."""
    key_obj = _parse_key(key_signature)
    midis = [int(chord[v]) for v in _ordered_voices(chord)]
    notes: list[str] = []
    leading_pc = (key_obj.tonic.pitchClass + 11) % 12
    if sum(1 for value in midis if value % 12 == leading_pc) >= 2:
        notes.append("the leading tone is doubled")
    try:
        chord_obj = m21chord.Chord([m21pitch.Pitch(midi=value) for value in sorted(set(midis))])
        third = chord_obj.third
        if third is not None:
            third_pc = third.pitchClass
            if sum(1 for value in midis if value % 12 == third_pc) >= 2:
                notes.append("the third of the chord is doubled")
    except Exception:  # noqa: BLE001
        pass
    return notes


def _sign(value: int) -> int:
    return (value > 0) - (value < 0)


def classify_motion(
    first_before: int,
    first_after: int,
    second_before: int,
    second_after: int,
) -> str:
    """Classify the motion of two voices between two chords."""
    first_move = int(first_after) - int(first_before)
    second_move = int(second_after) - int(second_before)
    if first_move == 0 and second_move == 0:
        return "static"
    if first_move == 0 or second_move == 0:
        return "oblique"
    if _sign(first_move) != _sign(second_move):
        return "contrary"
    before_interval = abs(int(first_before) - int(second_before))
    after_interval = abs(int(first_after) - int(second_after))
    if before_interval == after_interval or (
        before_interval % 12 == after_interval % 12 and before_interval % 12 in (0, 7)
    ):
        return "parallel"
    return "similar"


def _pair_motions(
    before: Chord | None,
    after: Chord | None,
    voices: Iterable[str],
    focus: set[str],
) -> list[dict[str, object]]:
    if before is None or after is None:
        return []
    ordered = [v for v in voices if v in before and v in after]
    motions = []
    for index, upper in enumerate(ordered):
        for lower in ordered[index + 1:]:
            if upper not in focus and lower not in focus:
                continue
            motion = classify_motion(
                before[upper], after[upper], before[lower], after[lower]
            )
            if motion == "static":
                continue
            motions.append({"voices": [upper, lower], "motion": motion})
    return motions


def _outer_motion(before: Chord | None, after: Chord | None) -> str | None:
    if before is None or after is None:
        return None
    if not all(v in before and v in after for v in ("S", "B")):
        voices = _ordered_voices(before)
        if len(voices) < 2:
            return None
        top, bottom = voices[0], voices[-1]
    else:
        top, bottom = "S", "B"
    motion = classify_motion(before[top], after[top], before[bottom], after[bottom])
    return None if motion == "static" else motion


def _violating_pairs(
    kind: str,
    prev_chord: Chord | None,
    chord: Chord,
    voices: list[str],
) -> list[tuple[str, str]]:
    """Find voice pairs involved in a parallel/exposed perfect interval."""
    if prev_chord is None:
        return []
    pairs: list[tuple[str, str]] = []
    for index, upper in enumerate(voices):
        for lower in voices[index + 1:]:
            if not all(v in prev_chord and v in chord for v in (upper, lower)):
                continue
            before = abs(prev_chord[upper] - prev_chord[lower]) % 12
            after = abs(chord[upper] - chord[lower]) % 12
            moved = chord[upper] != prev_chord[upper] and chord[lower] != prev_chord[lower]
            if not moved:
                continue
            same_direction = _sign(chord[upper] - prev_chord[upper]) == _sign(
                chord[lower] - prev_chord[lower]
            )
            if kind == "parallel_fifths" and before == 7 and after == 7 and same_direction:
                pairs.append((upper, lower))
            elif kind == "parallel_octaves" and before == 0 and after == 0 and same_direction:
                pairs.append((upper, lower))
            elif kind == "exposed_fifths_octaves" and after in (0, 7) and same_direction:
                if (upper, lower) == (voices[0], voices[-1]):
                    pairs.append((upper, lower))
    return pairs


def _join(items: list[str]) -> str:
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def _article(word: str) -> str:
    return "an" if word[:1].lower() in "aeiou" else "a"


def _pick(options: list[str], seed: int) -> str:
    return options[seed % len(options)]


def _lookahead(
    voices: list[str],
    changed: list[str],
    original: Chord,
    repaired: Chord,
    prev_chord: Chord | None,
    next_chord: Chord | None,
    label: callable,
    next_beat_label: str | None,
) -> dict[str, object]:
    """Detect smoother voice-leading that the repair opens up for what follows."""
    result: dict[str, object] = {"applies": False, "text": "", "effects": []}
    if next_chord is None or not changed:
        return result
    effects: list[str] = []
    texts: list[str] = []
    target = next_beat_label or "the next beat"
    for voice in changed:
        if voice not in next_chord:
            continue
        before_leap = abs(int(next_chord[voice]) - int(original[voice]))
        after_leap = abs(int(next_chord[voice]) - int(repaired[voice]))
        if after_leap < before_leap:
            effects.append("smoother_approach")
            if after_leap == 0:
                texts.append(
                    f"the {label(voice)} can simply hold {pitch_name(next_chord[voice])} "
                    f"into {target} instead of moving by "
                    f"{_article(interval_name(before_leap)['name'])} {interval_name(before_leap)['name']}"
                )
            else:
                texts.append(
                    f"it lets the {label(voice)} reach {pitch_name(next_chord[voice])} "
                    f"by {_article(interval_name(after_leap)['name'])} "
                    f"{interval_name(after_leap)['name']} instead of "
                    f"{_article(interval_name(before_leap)['name'])} "
                    f"{interval_name(before_leap)['name']}"
                )
    before_outer = _outer_motion(original, next_chord)
    after_outer = _outer_motion(repaired, next_chord)
    if after_outer == "contrary" and before_outer != "contrary":
        effects.append("contrary_outer_voices")
        texts.append(f"it sets up contrary motion between the outer voices into {target}")
    elif before_outer == "parallel" and after_outer != "parallel":
        effects.append("avoids_parallel_outer_voices")
        texts.append(f"it avoids the outer voices running in parallel into {target}")
    if prev_chord is not None:
        for voice in changed:
            if voice in prev_chord and voice in next_chord:
                path_before = abs(int(original[voice]) - int(prev_chord[voice])) + abs(
                    int(next_chord[voice]) - int(original[voice])
                )
                path_after = abs(int(repaired[voice]) - int(prev_chord[voice])) + abs(
                    int(next_chord[voice]) - int(repaired[voice])
                )
                if path_after < path_before and len(
                    {int(prev_chord[voice]), int(repaired[voice]), int(next_chord[voice])}
                ) > 1:
                    effects.append("shorter_line")
                    texts.append(
                        f"the {label(voice)} line now travels a shorter, more singable path "
                        f"through {pitch_name(prev_chord[voice])}–"
                        f"{pitch_name(repaired[voice])}–{pitch_name(next_chord[voice])}"
                    )
                    break
    if effects:
        result.update(
            applies=True,
            effects=list(dict.fromkeys(effects)),
            text=("This also pays off in the next beats: " + _join(texts[:2]) + ".")
            if texts
            else "",
        )
    return result


def _change_sentence(
    voice: str,
    from_midi: int,
    to_midi: int,
    prev_chord: Chord | None,
    key_signature: str | None,
    label: callable,
) -> str:
    interval = interval_name(to_midi - from_midi, key_signature, from_midi, to_midi)
    move = "up" if to_midi > from_midi else "down"
    base = (
        f"the {label(voice)} moves {move} from {pitch_name(from_midi)} to "
        f"{pitch_name(to_midi)}"
    )
    if interval["kind"] == "step":
        return f"{base} (a gentle {interval['name']})"
    return f"{base} ({_article(interval['name'])} {interval['name']})"


def explain_beat(
    *,
    step: int,
    voice_names: tuple[str, ...] | list[str],
    original_chord: Chord,
    repaired_chord: Chord | None = None,
    prev_chord: Chord | None = None,
    next_chord: Chord | None = None,
    key_signature: str | None = "C major",
    rule_violations: list[str] | None = None,
    measure: int | None = None,
    beat: float | None = None,
    next_measure: int | None = None,
    next_beat: float | None = None,
    ensemble_profile: str = "choir_satb",
    diagnostics: dict | None = None,
    pinned_voices: list[str] | None = None,
    reason_override: str | None = None,
) -> dict[str, object]:
    """Build a structured ``MusicalExplanation`` for one beat."""
    repaired = dict(repaired_chord or original_chord)
    original = dict(original_chord)
    voices = [v for v in _ordered_voices(original) if v in voice_names or not voice_names]
    changed = [v for v in voices if int(original[v]) != int(repaired.get(v, original[v]))]
    label = lambda voice: voice_label(voice, ensemble_profile)  # noqa: E731
    rules = list(dict.fromkeys(rule_violations or []))
    location = location_label(measure, beat)
    next_label = (
        location_label(next_measure, next_beat) if next_chord is not None else None
    )

    roman_original = roman_numeral(original, key_signature)
    roman_repaired = roman_numeral(repaired, key_signature)
    function_label = roman_repaired["function"]

    voice_changes = []
    melodic = []
    for voice in changed:
        from_midi, to_midi = int(original[voice]), int(repaired[voice])
        shift = interval_name(to_midi - from_midi, key_signature, from_midi, to_midi)
        voice_changes.append(
            {
                "voice": voice,
                "voice_label": label(voice),
                "from_midi": from_midi,
                "to_midi": to_midi,
                "from_name": pitch_name(from_midi),
                "to_name": pitch_name(to_midi),
                "interval": shift,
            }
        )
        incoming = (
            interval_name(
                to_midi - int(prev_chord[voice]),
                key_signature,
                int(prev_chord[voice]),
                to_midi,
            )
            if prev_chord and voice in prev_chord
            else None
        )
        outgoing = (
            interval_name(
                int(next_chord[voice]) - to_midi,
                key_signature,
                to_midi,
                int(next_chord[voice]),
            )
            if next_chord and voice in next_chord
            else None
        )
        melodic.append(
            {"voice": voice, "incoming": incoming, "outgoing": outgoing}
        )

    focus = set(changed) or {voices[0], voices[-1]} if voices else set()
    motion_in = _pair_motions(prev_chord, repaired, voices, focus)
    motion_out = _pair_motions(repaired, next_chord, voices, focus)
    lookahead = _lookahead(
        voices, changed, original, repaired, prev_chord, next_chord, label, next_label
    )
    doubling_original = _doubling_notes(original, key_signature)
    doubling_repaired = _doubling_notes(repaired, key_signature)

    # ----- plain-English rationale ---------------------------------------
    sentences: list[str] = []
    seed = int(step)
    rule_text: list[str] = []
    for rule in rules:
        phrase = _RULE_PHRASES.get(rule)
        if not phrase:
            continue
        if rule in ("parallel_fifths", "parallel_octaves", "exposed_fifths_octaves"):
            pairs = _violating_pairs(rule, prev_chord, original, voices)
            if pairs:
                names = _join([f"{label(a)} and {label(b)}" for a, b in pairs[:1]])
                phrase = f"{phrase} between the {names}"
            elif rule == "exposed_fifths_octaves":
                phrase = f"{phrase} between the outer voices"
        rule_text.append(phrase)
    rule_text = list(dict.fromkeys(rule_text))

    chord_move = ""
    if "?" in (roman_original["figure"], roman_repaired["figure"]):
        chord_move = ""
    elif roman_original["figure"] != roman_repaired["figure"]:
        chord_move = (
            f" The harmony reads as {roman_repaired['figure']} rather than "
            f"{roman_original['figure']}."
        )
    elif roman_repaired["figure"] != "?":
        chord_move = (
            f" The chord stays {roman_repaired['figure']}, a "
            f"{function_label} sonority."
        )

    if changed:
        change_parts = [
            _change_sentence(
                c["voice"], c["from_midi"], c["to_midi"], prev_chord, key_signature, label
            )
            for c in voice_changes
        ]
        lead = _pick(
            [
                "At {loc}, ",
                "On {loc}, ",
                "Here at {loc}, ",
            ],
            seed,
        ).format(loc=location)
        first = lead + _join(change_parts) + "."
        sentences.append(first)
        if pinned_voices:
            pinned_names = _join([label(v) for v in pinned_voices if v not in changed])
            if pinned_names:
                sentences.append(
                    f"The {pinned_names} stays exactly as written, so the other voices were "
                    "re-voiced around it."
                )
        if reason_override and len(sentences) < 3:
            sentences.append(reason_override)
        elif rule_text and len(sentences) < 3:
            reason = _pick(
                [
                    "That removes {r}, which would have dulled the independence of the lines.",
                    "The change clears away {r} that the original voicing carried.",
                    "It is there to avoid {r}, keeping each line distinct.",
                ],
                seed + 1,
            ).format(r=_join(rule_text))
            sentences.append(reason)
        elif len(sentences) < 3 and not (lookahead["applies"] and lookahead["text"]):
            sentences.append(
                _pick(
                    [
                        "The original was playable, but this voicing lets the lines connect more smoothly.",
                        "Nothing was strictly wrong here; the new spacing simply sings more naturally.",
                    ],
                    seed + 2,
                )
            )
        if lookahead["applies"] and lookahead["text"]:
            sentences.append(str(lookahead["text"]))
        else:
            motion_bits = [
                m for m in motion_in if m["motion"] in ("contrary", "oblique")
            ]
            if motion_bits and len(sentences) < 3:
                pair = motion_bits[0]
                sentences.append(
                    f"It also gives {pair['motion']} motion between the "
                    f"{label(pair['voices'][0])} and {label(pair['voices'][1])} "
                    f"coming into this beat."
                )
        if len(sentences) < 3 and chord_move:
            sentences.append(chord_move.strip())
    else:
        if pinned_voices:
            pinned = _join([label(v) for v in pinned_voices])
            sentences.append(
                f"At {location} the {pinned} stays exactly as written, so the other voices were "
                f"arranged around it."
            )
        elif rule_text:
            sentences.append(
                f"At {location} the voicing carries {_join(rule_text)}, but it was left as written "
                f"because a singer or player would hear it as a deliberate colour."
            )
        else:
            sentences.append(f"At {location} the voicing works as written.")
        if chord_move:
            sentences.append(chord_move.strip())
        if doubling_original:
            sentences.append(f"One thing to listen for: {_join(doubling_original)}.")
    sentences = sentences[:3]
    musician_summary = " ".join(sentences)

    return {
        "step": int(step),
        "location": location,
        "changed": bool(changed),
        "changed_voices": changed,
        "harmony": {
            "original": roman_original,
            "repaired": roman_repaired,
            "progression": (
                ""
                if "?" in (roman_original["figure"], roman_repaired["figure"])
                else f"{roman_original['figure']} → {roman_repaired['figure']}"
                if roman_original["figure"] != roman_repaired["figure"]
                else str(roman_repaired["figure"])
            ),
            "doubling_notes_original": doubling_original,
            "doubling_notes_repaired": doubling_repaired,
        },
        "voice_changes": voice_changes,
        "melodic_intervals": melodic,
        "voice_motion": {"into_beat": motion_in, "out_of_beat": motion_out},
        "lookahead": lookahead,
        "musician_summary": musician_summary,
        "research_diagnostics": {
            "uncertainty": (diagnostics or {}).get("uncertainty"),
            "nll_delta": (diagnostics or {}).get("nll_delta"),
            "input_nll": (diagnostics or {}).get("input_nll"),
            "repaired_nll": (diagnostics or {}).get("repaired_nll"),
            "tau_threshold": (diagnostics or {}).get("tau_threshold"),
            "top2_margin": (diagnostics or {}).get("top2_margin"),
            "blocked_candidates": (diagnostics or {}).get("blocked_candidates"),
            "rule_codes": rules,
        },
    }


def explain_voice_choice(
    explanation: dict,
    voice: str | None = None,
) -> str:
    """Return the sentence(s) about one voice from an existing explanation."""
    if voice is None:
        return str(explanation.get("musician_summary", ""))
    for change in explanation.get("voice_changes", []):
        if change["voice"] == voice:
            return (
                f"The {change['voice_label']} goes from {change['from_name']} to "
                f"{change['to_name']} — a {change['interval']['description']}. "
                + str(explanation.get("musician_summary", ""))
            )
    return (
        f"The {voice_label(voice)} was not changed here. "
        + str(explanation.get("musician_summary", ""))
    )


def finite(value: object) -> float | None:
    """Convert to a finite float for diagnostics payloads."""
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None
