"""Ensemble-aware MusicXML engraving (grand staff or open score).

The engraver draws the active (original + accepted-fix) voicing of a score on
the beat grid, with authentic clefs per ensemble profile:

* ``choir_satb``      - Soprano/Alto treble, Tenor octave-treble (open score)
                         or bass staff (grand staff), Bass bass clef.
* ``piano``           - treble + bass, full keyboard range.
* ``string_quartet``  - Violin I/II treble, Viola alto (C3 line) clef,
                         Cello bass clef switching to tenor clef when high.

Notes that the musician may have changed are coloured: sage green for an
applied fix, periwinkle for a flagged original.  Notes outside the playable
range of the chosen instrument are reported (never silently changed).
"""

from __future__ import annotations

import re
import tempfile
from pathlib import Path
from xml.etree import ElementTree as ET

from music21 import clef, duration, key, layout, metadata, meter, note, pitch, stream, tempo

from ..analysis.musicology_explainer import pitch_name

LAYOUTS = ("grand_staff", "open_score")
GRAND_STAFF = "grand_staff"
OPEN_SCORE = "open_score"

# Darker tones than the UI accents so they stay legible on the light notation paper.
FIX_COLOR = "#188038"
ORIGINAL_COLOR = "#1A73E8"
RANGE_COLOR = "#B06000"

# voice -> (display name, abbreviation, open-score clef factory, range (lo, hi))
ENSEMBLE_PROFILES: dict[str, dict] = {
    "choir_satb": {
        "label": "Choir SATB",
        "voices": {
            "S": ("Soprano", "S.", clef.TrebleClef, (60, 81)),
            "A": ("Alto", "A.", clef.TrebleClef, (55, 74)),
            "T": ("Tenor", "T.", clef.Treble8vbClef, (48, 69)),
            "B": ("Bass", "B.", clef.BassClef, (40, 64)),
        },
        "grand_staff": {"upper": ("S", "A"), "lower": ("T", "B")},
    },
    "piano": {
        "label": "Piano",
        "voices": {
            "S": ("Right Hand · upper", "RH", clef.TrebleClef, (21, 108)),
            "A": ("Right Hand · lower", "RH", clef.TrebleClef, (21, 108)),
            "T": ("Left Hand · upper", "LH", clef.BassClef, (21, 108)),
            "B": ("Left Hand · lower", "LH", clef.BassClef, (21, 108)),
        },
        "grand_staff": {"upper": ("S", "A"), "lower": ("T", "B")},
    },
    "string_quartet": {
        "label": "String Quartet",
        "voices": {
            "S": ("Violin I", "Vln. I", clef.TrebleClef, (55, 100)),
            "A": ("Violin II", "Vln. II", clef.TrebleClef, (55, 96)),
            "T": ("Viola", "Vla.", clef.AltoClef, (48, 81)),
            "B": ("Violoncello", "Vc.", clef.BassClef, (36, 81)),
        },
        "grand_staff": {"upper": ("S", "A"), "lower": ("T", "B")},
    },
}
DEFAULT_ENSEMBLE = "choir_satb"
CELLO_TENOR_THRESHOLD = 67  # G4: above this the cello reads tenor clef


def validate_layout(layout_name: str | None) -> str | None:
    if layout_name is None:
        return None
    if layout_name not in LAYOUTS:
        raise ValueError(f"Unsupported layout {layout_name!r}; use one of {LAYOUTS}.")
    return layout_name


def validate_ensemble(profile: str | None) -> str | None:
    if profile is None:
        return None
    if profile not in ENSEMBLE_PROFILES:
        raise ValueError(
            f"Unsupported ensemble_profile {profile!r}; use one of "
            f"{tuple(ENSEMBLE_PROFILES)}."
        )
    return profile


def describe_profile(profile: str) -> dict:
    spec = ENSEMBLE_PROFILES[profile]
    voices = {}
    for voice, (name, abbreviation, clef_factory, rng) in spec["voices"].items():
        sample = clef_factory()
        voices[voice] = {
            "name": name,
            "abbreviation": abbreviation,
            "clef": f"{sample.sign}{sample.line}"
            + (f"{sample.octaveChange:+d}" if sample.octaveChange else ""),
            "range": {"low": rng[0], "high": rng[1],
                      "low_name": pitch_name(rng[0]), "high_name": pitch_name(rng[1])},
        }
    return {"profile": profile, "label": spec["label"], "voices": voices}


def _measure_starts(beats: list[dict]) -> dict[int, float]:
    starts: dict[int, float] = {}
    for beat in beats:
        number = int(beat.get("measure", 1))
        offset = float(beat["offset_ql"])
        starts[number] = min(offset, starts.get(number, offset))
    return starts


def _build_part(
    *,
    voices: tuple[str, ...],
    part_name: str,
    abbreviation: str,
    clef_obj: clef.Clef,
    adapted,
    chords: list[dict[str, int]],
    colors: dict[tuple[int, str], str],
    cello_switch: bool = False,
) -> stream.Part:
    part = stream.Part(id=re.sub(r"\W+", "_", part_name))
    part.partName = part_name
    part.partAbbreviation = abbreviation
    starts = _measure_starts(adapted.beats)
    tonic, mode = adapted.key_signature.rsplit(" ", maxsplit=1)
    key_obj = key.Key(tonic=tonic, mode=mode.lower())
    by_measure: dict[int, list[int]] = {}
    for index, beat in enumerate(adapted.beats):
        by_measure.setdefault(int(beat.get("measure", 1)), []).append(index)
    current_clef = None
    for number in sorted(by_measure):
        measure = stream.Measure(number=number)
        indexes = by_measure[number]
        if number == min(by_measure):
            measure.insert(0, clef_obj)
            measure.insert(0, meter.TimeSignature(adapted.time_signature))
            measure.insert(0, key_obj.asKey() if hasattr(key_obj, "asKey") else key_obj)
            current_clef = clef_obj.__class__.__name__
        elif cello_switch:
            high = max(chords[i][voices[0]] for i in indexes)
            wanted = clef.TenorClef if high > CELLO_TENOR_THRESHOLD else clef.BassClef
            if wanted.__name__ != current_clef:
                measure.insert(0, wanted())
                current_clef = wanted.__name__
        if len(voices) == 1:
            containers = {voices[0]: measure}
        else:
            containers = {}
            for voice in voices:
                container = stream.Voice(id=f"{part.id}_{voice}")
                measure.insert(0, container)
                containers[voice] = container
        for index in indexes:
            beat = adapted.beats[index]
            local = float(beat["offset_ql"]) - starts[number]
            for voice in voices:
                midi = int(chords[index][voice])
                element = note.Note(pitch.Pitch(midi=midi))
                element.duration = duration.Duration(float(beat["duration_ql"]))
                color = colors.get((index, voice))
                if color:
                    element.style.color = color
                containers[voice].insert(local, element)
        part.insert(starts[number], measure)
    return part


def build_notation_score(
    adapted,
    chords: list[dict[str, int]],
    original_chords: list[dict[str, int]],
    accepted_steps: set[int],
    flagged_steps: set[int],
    layout_name: str,
    ensemble_profile: str,
    title: str,
) -> tuple[stream.Score, dict]:
    """Return the music21 score and a report of notation facts."""
    layout_name = validate_layout(layout_name) or GRAND_STAFF
    ensemble_profile = validate_ensemble(ensemble_profile) or DEFAULT_ENSEMBLE
    spec = ENSEMBLE_PROFILES[ensemble_profile]
    voice_names = tuple(adapted.voice_names)
    if len(voice_names) != 4 or set(voice_names) != {"S", "A", "T", "B"}:
        # Smaller scores are engraved voice-per-staff in order.
        spec = {
            **spec,
            "voices": {
                v: spec["voices"].get(v, spec["voices"]["S"]) for v in voice_names
            },
        }

    colors: dict[tuple[int, str], str] = {}
    out_of_range: list[dict] = []
    for index, chord in enumerate(chords):
        for voice in voice_names:
            midi = int(chord[voice])
            if midi != int(original_chords[index][voice]) and index in accepted_steps:
                colors[(index, voice)] = FIX_COLOR
            elif index in flagged_steps and midi == int(original_chords[index][voice]):
                colors.setdefault((index, voice), ORIGINAL_COLOR)
            low, high = spec["voices"][voice][3]
            if midi < low or midi > high:
                out_of_range.append(
                    {
                        "step": index,
                        "voice": voice,
                        "midi": midi,
                        "note_name": pitch_name(midi),
                        "instrument": spec["voices"][voice][0],
                    }
                )
                colors.setdefault((index, voice), RANGE_COLOR)

    score = stream.Score()
    score_metadata = metadata.Metadata()
    score_metadata.title = title
    score_metadata.movementName = title
    score_metadata.composer = ""
    score.metadata = score_metadata
    score.insert(0, tempo.MetronomeMark(number=adapted.tempo_bpm))

    staves: list[dict] = []
    if layout_name == OPEN_SCORE:
        for voice in voice_names:
            name, abbreviation, clef_factory, _ = spec["voices"][voice]
            cello = ensemble_profile == "string_quartet" and voice == "B"
            part = _build_part(
                voices=(voice,),
                part_name=name,
                abbreviation=abbreviation,
                clef_obj=clef_factory(),
                adapted=adapted,
                chords=chords,
                colors=colors,
                cello_switch=cello,
            )
            score.insert(0, part)
            staves.append({"name": name, "voices": [voice]})
    else:
        groups = spec["grand_staff"]
        upper = tuple(v for v in groups["upper"] if v in voice_names)
        lower = tuple(v for v in groups["lower"] if v in voice_names)
        parts = []
        for group, clef_obj, label in (
            (upper, clef.TrebleClef(), "Treble"),
            (lower, clef.BassClef(), "Bass"),
        ):
            if not group:
                continue
            part = _build_part(
                voices=group,
                part_name=f"{spec['label']} · {label}",
                abbreviation="",
                clef_obj=clef_obj,
                adapted=adapted,
                chords=chords,
                colors=colors,
            )
            score.insert(0, part)
            parts.append(part)
            staves.append({"name": label, "voices": list(group)})
        if len(parts) == 2:
            score.insert(0, layout.StaffGroup(parts, name=spec["label"], symbol="brace"))
    report = {
        "layout": layout_name,
        "ensemble_profile": ensemble_profile,
        "ensemble_label": spec["label"],
        "staves": staves,
        "staff_count": len(staves),
        "out_of_range": out_of_range,
        "profile": describe_profile(ensemble_profile),
    }
    return score, report


def render_notation_musicxml(
    adapted,
    chords: list[dict[str, int]],
    original_chords: list[dict[str, int]],
    accepted_steps: set[int],
    flagged_steps: set[int],
    layout_name: str,
    ensemble_profile: str,
    title: str,
) -> tuple[str, dict]:
    """Engrave the active voicing and return ``(musicxml_text, report)``."""
    score, report = build_notation_score(
        adapted, chords, original_chords, accepted_steps, flagged_steps,
        layout_name, ensemble_profile, title,
    )
    with tempfile.TemporaryDirectory(prefix="cascade_notation_") as directory:
        output = Path(directory) / "score.musicxml"
        score.write("musicxml", fp=str(output))
        text = output.read_text(encoding="utf-8")
    try:
        root = ET.fromstring(text)
        for credit in list(root):
            if isinstance(credit.tag, str) and credit.tag.endswith("credit"):
                words = "".join(
                    node.text or "" for node in credit.iter() if node.tag.endswith("credit-words")
                )
                if "Music21" in words:
                    root.remove(credit)
        text = ET.tostring(root, encoding="unicode")
    except ET.ParseError:
        pass
    return text, report
