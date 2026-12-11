"""Grounded conversational harmony coach.

Design principle: a language model never invents pitches or music theory
here.  The Viterbi solver and the ``music21`` analyzer are the only source of
harmonic truth.  This module

1. routes a musician's message to an intent *deterministically* (no LLM), and
2. narrates verified ``MusicalExplanation`` facts as warm prose, using a
   zero-dependency template engine, optionally polished by a local Ollama
   model that is only ever shown the verified facts.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field

from ..analysis.musicology_explainer import (
    _article as article,
    classify_motion,
    interval_name,
    location_label,
    pitch_name,
    roman_numeral,
    voice_label,
)

OLLAMA_SYSTEM_PROMPT = (
    "You are a warm, knowledgeable conservatory harmony coach. Answer strictly from "
    "the provided verified musical facts. Never invent note names, chords, or measures "
    "not in the JSON. Never mention NLL, thresholds, or percentages unless explicitly "
    "asked. Keep the answer to two or three natural sentences."
)
_VOICE_WORDS = {
    "soprano": "S", "treble": "S", "top voice": "S", "melody": "S", "descant": "S",
    "alto": "A", "tenor": "T", "bass": "B", "bassline": "B", "bass line": "B",
    "violin i": "S", "violin ii": "A", "viola": "T", "cello": "B",
}
_NOTE_BASES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_PITCH_RE = re.compile(r"\b([A-Ga-g])([#♯b♭]?)(-?\d)\b")


@dataclass
class CoachContext:
    voice_names: tuple[str, ...]
    key_signature: str
    time_signature: str
    beats_meta: list[tuple[int, float]]  # (measure, beat) per step
    active_chords: list[dict[str, int]]
    original_chords: list[dict[str, int]]
    flagged_steps: list[int]
    selected_step: int | None = None
    selected_measure: int | None = None
    active_voice: str | None = None
    ensemble_profile: str = "choir_satb"
    title: str = "this score"

    def steps_in_measure(self, measure: int) -> list[int]:
        return [i for i, (m, _) in enumerate(self.beats_meta) if m == measure]

    def step_for(self, measure: int, beat: float | None) -> int | None:
        steps = self.steps_in_measure(measure)
        if not steps:
            return None
        if beat is None:
            return steps[0]
        for step in steps:
            if abs(self.beats_meta[step][1] - beat) < 1e-6:
                return step
        index = int(beat) - 1
        return steps[index] if 0 <= index < len(steps) else None

    def label(self, step: int) -> str:
        measure, beat = self.beats_meta[step]
        return location_label(measure, beat)

    def voice_name(self, voice: str) -> str:
        return voice_label(voice, self.ensemble_profile)


@dataclass
class Intent:
    kind: str  # explain | pin | alternatives | qa | help
    step: int | None = None
    measure: int | None = None
    voice: str | None = None
    pitches: list[int] = field(default_factory=list)
    measure_range: tuple[int, int] | None = None
    pin_action: str | None = None  # pin | lock | allow_leap | keep_original
    style: str | None = None
    qa_topic: str | None = None
    window: int = 0


def _pitch_to_midi(match: re.Match) -> int:
    letter, accidental, octave = match.group(1).upper(), match.group(2), int(match.group(3))
    value = _NOTE_BASES[letter] + (1 if accidental in ("#", "♯") else -1 if accidental in ("b", "♭") else 0)
    return 12 * (octave + 1) + value


def _find_voice(text: str) -> str | None:
    lowered = text.lower()
    for word in sorted(_VOICE_WORDS, key=len, reverse=True):
        if re.search(rf"\b{re.escape(word)}\b", lowered):
            return _VOICE_WORDS[word]
    return None


def _find_location(text: str, context: CoachContext) -> tuple[int | None, int | None]:
    """Return ``(step, measure)`` referenced in the message."""
    lowered = text.lower()
    combined = re.search(r"\bm\s*(\d+)\s*[·.\-\s]?\s*b(?:eat)?\s*(\d+(?:\.\d+)?)", lowered)
    if combined:
        measure, beat = int(combined.group(1)), float(combined.group(2))
        return context.step_for(measure, beat), measure
    measure_match = re.search(r"\b(?:measure|bar|m)\s*(\d+)\b", lowered)
    beat_match = re.search(r"\bbeat\s*(\d+(?:\.\d+)?)\b", lowered)
    if measure_match:
        measure = int(measure_match.group(1))
        beat = float(beat_match.group(1)) if beat_match else None
        step = context.step_for(measure, beat)
        return (step if beat is not None else None), measure
    step_match = re.search(r"\bstep\s*(\d+)\b", lowered)
    if step_match:
        step = int(step_match.group(1))
        if 0 <= step < len(context.beats_meta):
            return step, context.beats_meta[step][0]
    return None, None


def route_intent(message: str, context: CoachContext) -> Intent:
    """Deterministically map a musician's message to an intent."""
    text = message.strip()
    lowered = text.lower()
    step, measure = _find_location(text, context)
    voice = _find_voice(text)
    pitch_text = re.sub(
        r"\bm\s*\d+\s*[·.\-\s]?\s*b(?:eat)?\s*\d+(?:\.\d+)?\b", " ", text, flags=re.I
    )
    pitches = [_pitch_to_midi(m) for m in _PITCH_RE.finditer(pitch_text)]
    range_match = re.search(
        r"\b(?:measures|bars|mm\.?)\s*(\d+)\s*(?:[-–—]|to|through|and)\s*(\d+)", lowered
    )
    measure_range = (
        (int(range_match.group(1)), int(range_match.group(2))) if range_match else None
    )
    if step is None and measure is None:
        step = context.selected_step
        measure = context.selected_measure
        if step is not None and measure is None:
            measure = context.beats_meta[step][0]
    base = dict(step=step, measure=measure, voice=voice, pitches=pitches,
                measure_range=measure_range)

    if re.search(r"\b(allow|permit|let)\b.*\b(leap|jump)\b|\b(big|large|wide|expressive)\s+leap\b.*\b(ok|fine|allow)", lowered):
        return Intent("pin", pin_action="allow_leap", **base)
    if re.search(
        r"\b(keep|hold|leave|don'?t touch|do not touch|dont touch|untouched|unchanged|pin|lock|preserve|stay)\b", lowered
    ) and not re.match(r"\s*why\b", lowered):
        action = "pin"
        if measure_range or re.search(
            r"\b(untouched|don'?t touch|do not touch|dont touch|across|throughout|melody)\b", lowered
        ) and (measure is not None or measure_range):
            action = "lock"
        if not pitches and re.search(r"\boriginal|as written|unchanged\b", lowered):
            action = "keep_original" if action == "pin" else action
        return Intent("pin", pin_action=action, **base)
    if re.match(r"\s*(why|how come|what'?s wrong|what is wrong|what happened|explain|what changed|what did you change|tell me why)", lowered) or re.search(
        r"\bwhy\b.*\b(change|changed|instead|move|moved|flag|flagged|note)\b|\bwhat'?s wrong\b|\bwhat is wrong\b|\bexplain\b", lowered
    ):
        return Intent("explain", **base)
    if re.search(
        r"\b(other|another|alternative|alternatives|different|options?|ways?|voicings?|try)\b", lowered
    ) or re.search(r"\b(darker|brighter|more open|open it up|warmer|smoother)\b", lowered):
        style = (
            "contrary_open" if re.search(r"open|wider|spacious|contrary", lowered)
            else "smooth_classical" if re.search(r"smooth|classical|gentle|stepwise", lowered)
            else "original_anchored" if re.search(r"original|faithful|expressive", lowered)
            else None
        )
        window = 1 if re.search(r"\b(phrase|bars?|measure)\b", lowered) else 0
        return Intent("alternatives", style=style, window=window, **base)
    topic = None
    if re.search(r"\bwhat key\b|\bwhich key\b|\bkey (is|of)\b|\btonality\b", lowered):
        topic = "key"
    elif re.search(r"\bbiggest\b.*\b(leap|jump)\b|\blargest\b.*\b(leap|jump)\b|\bwidest\b.*\b(leap|jump)\b", lowered):
        topic = "biggest_leap"
    elif re.search(r"\bcontrary\b", lowered):
        topic = "contrary_motion"
    elif re.search(r"\bwhat chord\b|\bwhich chord\b|\broman\b|\bharmony here\b|\bchord (is|here)\b", lowered):
        topic = "chord"
    elif re.search(r"\bhow many\b.*\b(flag|issue|problem|beat)", lowered) or re.search(r"\bwhat'?s flagged\b|\bflagged\b", lowered):
        topic = "flagged"
    elif re.search(r"\btime signature\b|\bmeter\b|\btempo\b", lowered):
        topic = "meter"
    if topic:
        return Intent("qa", qa_topic=topic, **base)
    return Intent("help", **base)


# --------------------------------------------------------------------------
# General Q&A answered directly from the active score
# --------------------------------------------------------------------------
def answer_question(intent: Intent, context: CoachContext) -> dict:
    topic = intent.qa_topic
    chords = context.active_chords
    step = intent.step if intent.step is not None else (context.selected_step or 0)
    step = max(0, min(step, len(chords) - 1)) if chords else 0
    facts: dict = {"topic": topic}
    if topic == "key":
        facts.update(key=context.key_signature, time_signature=context.time_signature)
        text = (
            f"{context.title} is in {context.key_signature}, written in "
            f"{context.time_signature} time."
        )
    elif topic == "meter":
        facts.update(time_signature=context.time_signature)
        text = f"It is in {context.time_signature} time."
    elif topic == "biggest_leap":
        best = None
        for index in range(1, len(chords)):
            for voice in context.voice_names:
                delta = chords[index][voice] - chords[index - 1][voice]
                if best is None or abs(delta) > abs(best[0]):
                    best = (delta, voice, index)
        if best is None:
            text = "The score is too short to compare melodic leaps."
        else:
            delta, voice, index = best
            name = interval_name(delta, context.key_signature,
                                 chords[index - 1][voice], chords[index][voice])
            facts.update(
                voice=voice, step=index, interval=name["name"],
                from_name=pitch_name(chords[index - 1][voice]),
                to_name=pitch_name(chords[index][voice]),
                location=context.label(index),
            )
            text = (
                f"The widest leap is in the {context.voice_name(voice)}: "
                f"{pitch_name(chords[index - 1][voice])} up to {pitch_name(chords[index][voice])}"
                if delta > 0 else
                f"The widest leap is in the {context.voice_name(voice)}: "
                f"{pitch_name(chords[index - 1][voice])} down to {pitch_name(chords[index][voice])}"
            )
            text += f", {article(name['name'])} {name['name']} arriving at {context.label(index)}."
            facts["step"] = index
    elif topic == "contrary_motion":
        if step == 0 or not chords:
            text = "Pick a beat after the first one and I can tell you which voices move in contrary motion into it."
        else:
            pairs = []
            voices = list(context.voice_names)
            for i, upper in enumerate(voices):
                for lower in voices[i + 1:]:
                    motion = classify_motion(
                        chords[step - 1][upper], chords[step][upper],
                        chords[step - 1][lower], chords[step][lower],
                    )
                    if motion == "contrary":
                        pairs.append((upper, lower))
            facts.update(step=step, location=context.label(step),
                         pairs=[[a, b] for a, b in pairs])
            if pairs:
                names = ", ".join(
                    f"{context.voice_name(a)} against {context.voice_name(b)}" for a, b in pairs[:3]
                )
                text = f"Coming into {context.label(step)}, these voices move in contrary motion: {names}."
            else:
                text = (
                    f"No pair of voices moves in contrary motion into {context.label(step)}; "
                    "the lines travel together or hold still."
                )
    elif topic == "chord":
        figure = roman_numeral(chords[step], context.key_signature)
        facts.update(step=step, location=context.label(step), roman=figure)
        if figure["figure"] == "?":
            text = (
                f"At {context.label(step)} the notes don't stack into a plain triad or seventh "
                f"chord in {context.key_signature}, so I'd hear it as a passing sonority."
            )
            return {"text": text, "facts": facts}
        text = (
            f"At {context.label(step)} the harmony is {figure['figure']} in "
            f"{context.key_signature}, a {figure['function']} chord built on {figure['root']}."
        )
    elif topic == "flagged":
        count = len(context.flagged_steps)
        facts.update(count=count)
        if count == 0:
            text = "Nothing is flagged right now; every beat works as written."
        else:
            places = ", ".join(context.label(s) for s in context.flagged_steps[:5])
            text = f"{count} beat{'s are' if count != 1 else ' is'} worth a second look, starting at {places}."
    else:
        text = HELP_TEXT
    return {"text": text, "facts": facts}


HELP_TEXT = (
    "I can explain why a note was changed, keep a note or a melody exactly as written "
    "while the other voices adapt, or offer three different ways to voice a chord. "
    "Try “Why this note change?”, “Keep the original Soprano here”, or “Show 3 harmonic alternatives”."
)


# --------------------------------------------------------------------------
# Optional local Ollama polish (zero-config fallback)
# --------------------------------------------------------------------------
def _ollama_base() -> str:
    return os.environ.get("CASCADE_OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")


def ollama_model(timeout: float = 1.5) -> str | None:
    """Return a usable local model name, or ``None`` when Ollama is unavailable."""
    if os.environ.get("CASCADE_OLLAMA_DISABLE") == "1":
        return None
    try:
        with urllib.request.urlopen(f"{_ollama_base()}/api/tags", timeout=timeout) as response:
            tags = json.loads(response.read().decode("utf-8"))
    except (urllib.error.URLError, OSError, ValueError, TimeoutError):
        return None
    names = [m.get("name") for m in tags.get("models", []) if m.get("name")]
    wanted = os.environ.get("CASCADE_OLLAMA_MODEL", "").strip()
    if wanted:
        return wanted if wanted in names or not names else (wanted if any(n.startswith(wanted) for n in names) else None)
    return names[0] if names else None


def _grounded(reply: str, facts_text: str) -> bool:
    """Reject replies that invent note names or leak solver jargon."""
    if re.search(r"\bNLL\b|%|threshold|caution limit|uncertain", reply, re.I):
        return False
    for match in _PITCH_RE.finditer(reply):
        name = f"{match.group(1).upper()}{match.group(2)}{match.group(3)}"
        if name not in facts_text and name.replace("♯", "#") not in facts_text:
            return False
    return True


def polish_reply(user_message: str, facts: dict, fallback: str) -> tuple[str, str]:
    """Return ``(reply, source)``; ``source`` is ``ollama`` or ``deterministic``."""
    model = ollama_model()
    if not model:
        return fallback, "deterministic"
    facts_text = json.dumps(facts, ensure_ascii=False, default=str)
    payload = {
        "model": model,
        "stream": False,
        "messages": [
            {"role": "system", "content": OLLAMA_SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Musician's question: {user_message}\n\nVerified musical facts (JSON):\n"
                    f"{facts_text}\n\nDraft answer to rephrase warmly: {fallback}"
                ),
            },
        ],
    }
    request = urllib.request.Request(
        f"{_ollama_base()}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=25) as response:
            body = json.loads(response.read().decode("utf-8"))
        reply = str(body.get("message", {}).get("content", "")).strip()
    except (urllib.error.URLError, OSError, ValueError, TimeoutError):
        return fallback, "deterministic"
    if not reply or not _grounded(reply, facts_text + " " + fallback):
        return fallback, "deterministic"
    return reply, "ollama"


# --------------------------------------------------------------------------
# Prose composers (deterministic, varied)
# --------------------------------------------------------------------------
def _vary(options: list[str], seed: int) -> str:
    return options[seed % len(options)]


def compose_explain(explanations: list[dict], context: CoachContext, intent: Intent) -> str:
    if not explanations:
        where = context.label(intent.step) if intent.step is not None else "that spot"
        return (
            f"I don't see anything the solver changed or flagged at {where}; "
            "the voicing stands as written."
        )
    first = explanations[0]
    parts = [str(first["musician_summary"])]
    if intent.voice:
        change = next((c for c in first.get("voice_changes", []) if c["voice"] == intent.voice), None)
        if change:
            wanted = [pitch_name(p) for p in intent.pitches]
            if wanted and change["to_name"] in wanted and change["from_name"] in wanted:
                parts.insert(
                    0,
                    f"The {change['voice_label']} takes {change['to_name']} rather than {change['from_name']}.",
                )
        else:
            parts.insert(0, f"The {context.voice_name(intent.voice)} actually stays where it was written here.")
    if len(explanations) > 1:
        others = ", ".join(e["location"] for e in explanations[1:4])
        parts.append(f"The same measure has more to look at around {others}.")
    return " ".join(parts)


def compose_pin_result(
    *,
    intent: Intent,
    context: CoachContext,
    report: list[dict],
    adjusted: list[dict],
    explanation: dict | None,
    hard_errors: int,
    patch_steps: set[int] | None = None,
) -> tuple[str, dict]:
    """Return ``(prose, banner)`` for a solved pin/lock/override request."""
    if patch_steps is not None:
        report = [r for r in report if int(r.get("step", -1)) in patch_steps]
    applied = [r for r in report if r.get("status") == "applied"]
    rejected = [r for r in report if r.get("status") == "rejected"]
    pinned_bits = []
    for item in applied[:2]:
        for voice, midi in item["required"].items():
            pinned_bits.append(
                f"{context.voice_name(voice)} {pitch_name(midi)} at {context.label(item['step'])}"
            )
    adjusted_voices = sorted({a["voice"] for a in adjusted})
    adjusted_names = [context.voice_name(v) for v in adjusted_voices]
    banner = {
        "pinned": pinned_bits,
        "adjusted_voices": adjusted_voices,
        "hard_errors": hard_errors,
        "rejected": [r.get("reason", "") for r in rejected],
    }
    if rejected and not applied:
        reason = rejected[0].get("reason", "the voicing rules would be broken")
        return (
            f"I couldn't hold that one: {reason} Nothing was changed, so the current voicing is still in place.",
            banner,
        )
    lead = (
        f"Done — I kept {', '.join(pinned_bits[:2])}"
        if pinned_bits
        else "Done — I updated the constraints"
    )
    if adjusted_names:
        tail = f" and re-voiced the {' and '.join(adjusted_names)} around it."
    else:
        tail = "; the other voices already fit around it, so nothing else needed to move."
    text = lead + tail
    if explanation and explanation.get("changed") and explanation.get("musician_summary"):
        text += " " + str(explanation["musician_summary"])
    if rejected:
        text += f" One request couldn't be honoured: {rejected[0].get('reason', '')}"
    return text, banner


def compose_alternatives(alternatives: list[dict], context: CoachContext, step: int) -> str:
    if not alternatives:
        return (
            f"I couldn't find another hard-valid voicing at {context.label(step)} "
            "that sounds meaningfully different from what's there."
        )
    names = ", ".join(a["title"] for a in alternatives)
    return (
        f"Here {'are' if len(alternatives) != 1 else 'is'} {len(alternatives)} different way"
        f"{'s' if len(alternatives) != 1 else ''} to voice {context.label(step)}: {names}. "
        "Press Preview to hear each one on piano, then Apply the one you like."
    )
