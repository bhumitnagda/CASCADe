"""Metrics and paired statistical helpers for sequence ablations."""

import math
import statistics
from collections import Counter

from scipy.stats import wilcoxon


VOICES = ("S", "A", "T", "B")


def _mean(values: list[float]) -> float | None:
    return statistics.fmean(values) if values else None


def _std(values: list[float]) -> float | None:
    return statistics.pstdev(values) if values else None


def compute_sequence_metrics(result: dict, runtime_ms: float) -> dict:
    """Compute JSON-friendly metrics for one decoded chorale sequence."""
    trace = result.get("trace", [])
    feasible = bool(result.get("feasible", False))
    num_steps = len(trace)
    num_transitions = max(num_steps - 1, 0)
    violations_by_rule: Counter[str] = Counter()
    soft_steps: list[float] = []
    uncertainties: list[float] = []
    chord_keys: set[tuple[int, int, int, int]] = set()
    pitch_counts: Counter[int] = Counter()
    total_hard_blocked = 0
    violating_transition_count = 0

    for step_index, item in enumerate(trace):
        violations = item.get("soft_violations", [])
        uncertainty = float(item.get("uncertainty", 0.0))
        uncertainties.append(uncertainty)
        if step_index > 0:
            violations_by_rule.update(violations)
            violating_transition_count += int(bool(violations))
        if step_index > 0 and violations:
            soft_steps.append(uncertainty)
        total_hard_blocked += int(item.get("hard_blocked_count", 0))

        chord = item.get("chord", {})
        if all(voice in chord for voice in VOICES):
            pitches = tuple(int(chord[voice]) for voice in VOICES)
            chord_keys.add(pitches)
            pitch_counts.update(pitch % 12 for pitch in pitches)

    soft_violation_count = sum(violations_by_rule.values())
    pitch_entropy = 0.0
    note_count = sum(pitch_counts.values())
    if note_count:
        entropy = -sum(
            (count / note_count) * math.log(count / note_count)
            for count in pitch_counts.values()
        )
        pitch_entropy = entropy / math.log(12)

    total_nll = (
        float(result.get("total_nll", 0.0))
        if feasible and result.get("total_nll") is not None
        else None
    )
    mean_nll = total_nll / num_steps if total_nll is not None and num_steps else None

    return {
        "feasible": feasible,
        "num_steps": num_steps,
        "num_transitions": num_transitions,
        "total_nll": total_nll,
        "mean_nll_per_step": mean_nll,
        "soft_violation_count": soft_violation_count,
        "soft_violation_rate": soft_violation_count / max(num_transitions, 1),
        "violating_transition_count": violating_transition_count,
        "violating_transition_rate": (
            violating_transition_count / max(num_transitions, 1)
        ),
        "has_any_soft_violation": violating_transition_count > 0,
        "total_hard_blocked": total_hard_blocked,
        "unique_chord_ratio": len(chord_keys) / max(num_steps, 1),
        "pitch_class_entropy": pitch_entropy,
        "mean_uncertainty_all": _mean(uncertainties) or 0.0,
        "mean_uncertainty_on_soft_violations": _mean(soft_steps),
        "violation_counts_by_rule": dict(violations_by_rule),
        "runtime_ms": float(runtime_ms),
    }


def aggregate_mode_metrics(per_chorale_rows: list[dict]) -> dict:
    """Aggregate sequence metrics for one experimental mode."""
    row_count = len(per_chorale_rows)
    feasible_rows = [row for row in per_chorale_rows if row["feasible"]]
    means = {
        key: [float(row[key]) for row in per_chorale_rows if row.get(key) is not None]
        for key in (
            "mean_nll_per_step",
            "soft_violation_rate",
            "violating_transition_rate",
            "unique_chord_ratio",
            "pitch_class_entropy",
            "mean_uncertainty_on_soft_violations",
            "runtime_ms",
        )
    }
    return {
        "num_chorales": row_count,
        "feasibility_rate": len(feasible_rows) / max(row_count, 1),
        "mean_nll_per_step_mean": _mean(means["mean_nll_per_step"]),
        "mean_nll_per_step_std": _std(means["mean_nll_per_step"]),
        "soft_violation_rate_mean": _mean(means["soft_violation_rate"]),
        "soft_violation_rate_std": _std(means["soft_violation_rate"]),
        "violating_transition_rate_mean": _mean(
            means["violating_transition_rate"]
        ),
        "violating_transition_rate_std": _std(
            means["violating_transition_rate"]
        ),
        "chorales_with_soft_violation_percentage": (
            100.0
            * sum(bool(row["has_any_soft_violation"]) for row in per_chorale_rows)
            / max(row_count, 1)
        ),
        "mean_unique_chord_ratio": _mean(means["unique_chord_ratio"]),
        "mean_pitch_class_entropy": _mean(means["pitch_class_entropy"]),
        "mean_uncertainty_on_soft_violations": _mean(
            means["mean_uncertainty_on_soft_violations"]
        ),
        "mean_runtime_ms": _mean(means["runtime_ms"]),
    }


def compute_paired_significance(
    rows_a: list[dict],
    rows_b: list[dict],
    metric_key: str,
) -> dict:
    """Run a paired two-sided Wilcoxon test on feasible matched chorales."""
    def row_identifier(row: dict, fallback: int) -> object:
        if "chorale_index" in row:
            return row["chorale_index"]
        if "chorale_id" in row:
            return row["chorale_id"]
        return fallback

    indexed_a = {
        row_identifier(row, index): row
        for index, row in enumerate(rows_a)
    }
    indexed_b = {
        row_identifier(row, index): row
        for index, row in enumerate(rows_b)
    }
    differences = [
        float(indexed_a[key][metric_key]) - float(indexed_b[key][metric_key])
        for key in indexed_a
        if key in indexed_b
        and indexed_a[key].get("feasible")
        and indexed_b[key].get("feasible")
        and indexed_a[key].get(metric_key) is not None
        and indexed_b[key].get(metric_key) is not None
    ]
    if not differences:
        return {
            "n_pairs": 0,
            "mean_diff": None,
            "p_value": None,
            "significant_0_05": False,
        }

    mean_diff = statistics.fmean(differences)
    if all(difference == 0.0 for difference in differences):
        p_value = 1.0
    else:
        p_value = float(wilcoxon(differences).pvalue)
    return {
        "n_pairs": len(differences),
        "mean_diff": mean_diff,
        "p_value": p_value,
        "significant_0_05": p_value < 0.05,
    }