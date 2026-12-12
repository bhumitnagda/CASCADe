"""Local, self-contained memory of the musician's decisions.

Every accept / keep / pick / pin decision is logged to a small SQLite
database together with musical features of the beat.  Once enough decisions
exist, a regularized online logistic regression over the four soft-rule
dimensions (``leap``, ``spacing``, ``parallel``, ``fidelity``) turns them into
a personal taste profile.  The profile is advisory only: it never touches the
model checkpoint or the hard structural rules.
"""

from __future__ import annotations

import json
import math
import os
import sqlite3
import threading
import time
from pathlib import Path

DECISION_KINDS = ("accept_fix", "keep_original", "pick_alternative", "pin_note")
FEATURES = ("leap", "spacing", "parallel", "fidelity")
MIN_DECISIONS = 5
_PRIOR = 1.0
_L2 = 0.5
_DEFAULT_PATH = Path(__file__).resolve().parents[2] / "data" / "preferences.db"


def default_database_path() -> Path:
    override = os.environ.get("CASCADE_PREFERENCES_DB")
    return Path(override) if override else _DEFAULT_PATH


def beat_features(
    chord: dict[str, int],
    previous: dict[str, int] | None,
    original: dict[str, int] | None,
) -> dict[str, float]:
    """Musical features of a voicing in context (all in semitones/flags)."""
    voices = [v for v in ("S", "A", "T", "B") if v in chord] or list(chord)
    leap = (
        max(abs(chord[v] - previous[v]) for v in voices if v in previous)
        if previous
        else 0
    )
    spacing = 0
    if "S" in chord and "A" in chord:
        spacing = max(spacing, chord["S"] - chord["A"])
    if "A" in chord and "T" in chord:
        spacing = max(spacing, chord["A"] - chord["T"])
    has_parallel = 0
    if previous:
        for index, upper in enumerate(voices):
            for lower in voices[index + 1:]:
                if upper in previous and lower in previous:
                    before = abs(previous[upper] - previous[lower]) % 12
                    after = abs(chord[upper] - chord[lower]) % 12
                    moved_same = (
                        chord[upper] != previous[upper]
                        and (chord[upper] - previous[upper] > 0)
                        == (chord[lower] - previous[lower] > 0)
                        and chord[lower] != previous[lower]
                    )
                    if moved_same and before == after and before in (0, 7):
                        has_parallel = 1
    fidelity = (
        sum(abs(chord[v] - original[v]) for v in voices if v in original)
        if original
        else 0
    )
    return {
        "leap_semitones": float(leap),
        "spacing_semitones": float(spacing),
        "has_parallel": float(has_parallel),
        "fidelity_semitones": float(fidelity),
    }


def feature_vector(features: dict[str, float]) -> list[float]:
    """Normalized [leap, spacing, parallel, fidelity] penalty features."""
    return [
        max(0.0, features.get("leap_semitones", 0.0) - 2.0) / 12.0,
        features.get("spacing_semitones", 0.0) / 12.0,
        1.0 if features.get("has_parallel", 0.0) else 0.0,
        features.get("fidelity_semitones", 0.0) / 12.0,
    ]


class PreferenceStore:
    """SQLite-backed decision log and taste calibration."""

    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path) if path else default_database_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS decisions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at REAL NOT NULL,
                    kind TEXT NOT NULL,
                    score_id TEXT,
                    step INTEGER,
                    leap_semitones REAL,
                    spacing_semitones REAL,
                    has_parallel INTEGER,
                    uncertainty REAL,
                    ensemble_profile TEXT,
                    chosen TEXT NOT NULL,
                    rejected TEXT NOT NULL
                )
                """
            )

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(str(self.path), timeout=5.0)
        connection.row_factory = sqlite3.Row
        return connection

    def log_decision(
        self,
        kind: str,
        *,
        chosen: dict[str, float],
        rejected: dict[str, float],
        score_id: str | None = None,
        step: int | None = None,
        uncertainty: float | None = None,
        ensemble_profile: str = "choir_satb",
    ) -> int:
        """Record one decision; ``chosen``/``rejected`` are beat feature dicts."""
        if kind not in DECISION_KINDS:
            raise ValueError(f"Unknown decision kind: {kind}")
        with self._lock, self._connect() as connection:
            cursor = connection.execute(
                """
                INSERT INTO decisions (
                    created_at, kind, score_id, step, leap_semitones,
                    spacing_semitones, has_parallel, uncertainty,
                    ensemble_profile, chosen, rejected
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    time.time(),
                    kind,
                    score_id,
                    step,
                    chosen.get("leap_semitones", 0.0),
                    chosen.get("spacing_semitones", 0.0),
                    int(chosen.get("has_parallel", 0.0)),
                    uncertainty if uncertainty is None or math.isfinite(uncertainty) else None,
                    ensemble_profile,
                    json.dumps(chosen),
                    json.dumps(rejected),
                ),
            )
            return int(cursor.lastrowid)

    def decisions(self) -> list[dict]:
        with self._lock, self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM decisions ORDER BY id ASC"
            ).fetchall()
        return [dict(row) for row in rows]

    def count(self) -> int:
        with self._lock, self._connect() as connection:
            return int(connection.execute("SELECT COUNT(*) FROM decisions").fetchone()[0])

    def reset(self) -> None:
        with self._lock, self._connect() as connection:
            connection.execute("DELETE FROM decisions")

    # ------------------------------------------------------------------
    def _fit(self, rows: list[dict]) -> list[float]:
        """Regularized online logistic regression over the four rule weights.

        P(chosen over rejected) = sigmoid(-w . (f_chosen - f_rejected)); a
        larger weight therefore means the musician dislikes that quality.
        """
        weights = [_PRIOR] * len(FEATURES)
        samples = []
        for row in rows:
            chosen = feature_vector(json.loads(row["chosen"]))
            rejected = feature_vector(json.loads(row["rejected"]))
            samples.append([c - r for c, r in zip(chosen, rejected)])
        for epoch in range(60):
            rate = 0.12 / (1.0 + 0.1 * epoch)
            for diff in samples:
                margin = -sum(w * d for w, d in zip(weights, diff))
                probability = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, margin))))
                for index, d in enumerate(diff):
                    # d(loss)/dw_k = (1 - p) * (f_chosen - f_rejected)_k
                    gradient = (1.0 - probability) * d
                    gradient += _L2 * (weights[index] - _PRIOR)
                    weights[index] = max(0.0, weights[index] - rate * gradient)
        return weights

    def profile(self) -> dict:
        rows = self.decisions()
        count = len(rows)
        base = {
            "decision_count": count,
            "calibrated": False,
            "min_decisions": MIN_DECISIONS,
            "weights": {name: _PRIOR for name in FEATURES},
            "insights": [],
            "summary": "",
            "kinds": {
                kind: sum(1 for row in rows if row["kind"] == kind)
                for kind in DECISION_KINDS
            },
        }
        if count < MIN_DECISIONS:
            base["summary"] = (
                f"Make {MIN_DECISIONS - count} more choice"
                f"{'s' if MIN_DECISIONS - count != 1 else ''} to calibrate your taste profile."
            )
            return base
        weights = self._fit(rows)
        named = {name: round(value, 3) for name, value in zip(FEATURES, weights)}
        insights, short = _describe(named)
        base.update(
            calibrated=True,
            weights=named,
            insights=insights,
            summary=short,
        )
        return base


def _describe(weights: dict[str, float]) -> tuple[list[str], str]:
    insights: list[str] = []
    short: list[str] = []
    leap, spacing = weights["leap"], weights["spacing"]
    parallel, fidelity = weights["parallel"], weights["fidelity"]
    if leap < 0.75:
        insights.append("You tend to favor wider, more expressive melodic leaps.")
        short.append("prefers expressive leaps")
    elif leap > 1.35:
        insights.append("You tend to favor smooth, stepwise melodic lines.")
        short.append("prefers stepwise lines")
    if spacing > 1.35:
        insights.append("You like to keep the inner voices tightly spaced.")
        short.append("keeps inner spacing tight")
    elif spacing < 0.75:
        insights.append("You are comfortable with open, wide spacing between the voices.")
        short.append("likes open spacing")
    if parallel > 1.35:
        insights.append("You are strict about parallel fifths and octaves.")
        short.append("avoids parallels")
    elif parallel < 0.75:
        insights.append("You will accept parallel motion when the line sings well.")
        short.append("tolerates parallels")
    if fidelity > 1.35:
        insights.append("You tend to protect the notes you originally wrote.")
        short.append("protects original notes")
    elif fidelity < 0.75:
        insights.append("You are open to re-voicing the original notes.")
        short.append("open to re-voicing")
    if not insights:
        insights.append("Your choices so far are balanced; no strong preference yet.")
        short.append("balanced taste")
    return insights, ", ".join(short[:2])
