"""Reproducible validation calibration and held-out CASCADe ablation."""

import csv
import json
import math
import random
import statistics
import time
from pathlib import Path
from typing import TypedDict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from core.data.chorale_loader import load_bach_chorales
from core.model.music_model import (
    DEFAULT_CHECKPOINT,
    build_teacher_forced_steps,
    load_satb_model,
)
from core.solver.dp_decoder import StepInput, decode_sequence
from .metrics import (
    aggregate_mode_metrics,
    compute_paired_significance,
    compute_sequence_metrics,
)


PENALTY_WEIGHTS = (0.04, 0.08, 0.12, 0.18, 0.25, 0.35)
PARETO_WEIGHTS = (0.02, 0.04, 0.06, 0.08, 0.12, 0.18, 0.25, 0.40)
MODES = ("always_relaxed", "strict", "fixed_soft", "scheduled", "adaptive")
OUTPUT_DIR = Path(__file__).parent / "outputs"


class CachedChorale(TypedDict):
    chorale_index: int
    title: str
    steps: list[StepInput]
    uncertainty: list[float]


def _cache_split(
    model,
    start: int,
    limit: int,
) -> list[CachedChorale]:
    cached: list[CachedChorale] = []
    for offset, (title, beats) in enumerate(
        load_bach_chorales(limit=limit, start=start)
    ):
        if not beats:
            continue
        steps, uncertainty_rows = build_teacher_forced_steps(model, beats)
        cached.append(
            {
                "chorale_index": start + offset,
                "title": title,
                "steps": steps,
                "uncertainty": [
                    float(row["uncertainty"]) for row in uncertainty_rows
                ],
            }
        )
    return cached


def _evaluate(
    chorale: CachedChorale,
    mode: str,
    penalty_weight: float,
    adaptive_tau: float,
) -> tuple[dict, dict]:
    start = time.perf_counter()
    result = decode_sequence(
        chorale["steps"],
        mode=mode,
        beam_width=16,
        top_k=48,
        penalty_weight=penalty_weight,
        adaptive_tau=adaptive_tau,
    )
    runtime_ms = (time.perf_counter() - start) * 1000.0
    row = compute_sequence_metrics(result, runtime_ms)
    row.update(
        {
            "chorale_index": chorale["chorale_index"],
            "chorale_title": chorale["title"],
            "mode": mode,
            "penalty_weight": penalty_weight,
        }
    )
    return row, result


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(value, ensure_ascii=False)
                    if isinstance(value, (dict, list))
                    else value
                    for key, value in row.items()
                }
            )


def _collect_rows(
    chorales: list[CachedChorale],
    mode: str,
    penalty_weight: float,
    adaptive_tau: float,
) -> tuple[list[dict], dict[int, dict]]:
    rows: list[dict] = []
    results: dict[int, dict] = {}
    for chorale in chorales:
        row, result = _evaluate(
            chorale,
            mode,
            penalty_weight,
            adaptive_tau,
        )
        rows.append(row)
        results[chorale["chorale_index"]] = result
    return rows, results


def _median_uncertainty(chorales: list[CachedChorale]) -> float:
    values = [
        uncertainty
        for chorale in chorales
        for uncertainty in chorale["uncertainty"]
    ]
    if not values:
        raise ValueError("validation split has no beat uncertainty values")
    return float(statistics.median(values))


def _select_penalty_weight(
    sweep_rows: list[dict],
    strict_summary: dict,
) -> tuple[float, dict]:
    strict_nll = strict_summary["mean_nll_per_step_mean"]
    adaptive_rows = [
        row
        for row in sweep_rows
        if row["mode"] == "adaptive"
        and strict_nll is not None
        and row["mean_nll_per_step_mean"] is not None
        and row["mean_nll_per_step_mean"] < strict_nll
    ]
    if not adaptive_rows:
        raise RuntimeError(
            "no adaptive calibration candidate has lower validation NLL than strict"
        )

    def band_distance(rate: float | None) -> float:
        if rate is None:
            return math.inf
        if rate < 0.03:
            return 0.03 - rate
        if rate > 0.06:
            return rate - 0.06
        return 0.0

    chosen = min(
        adaptive_rows,
        key=lambda row: (
            band_distance(row["soft_violation_rate_mean"]),
            abs((row["soft_violation_rate_mean"] or 0.0) - 0.045),
            row["penalty_weight"],
        ),
    )
    return float(chosen["penalty_weight"]), chosen


def _stratified_rates_for_results(
    chorales: list[CachedChorale],
    results_by_chorale: dict[int, dict],
    adaptive_tau: float,
) -> dict:
    counts = {
        "low_uncertainty": {
            "transitions": 0,
            "soft_violations": 0,
            "violating_transitions": 0,
        },
        "high_uncertainty": {
            "transitions": 0,
            "soft_violations": 0,
            "violating_transitions": 0,
        },
    }
    for chorale in chorales:
        result = results_by_chorale.get(chorale["chorale_index"])
        if not result or not result.get("feasible"):
            continue
        trace = result["trace"]
        for step_index in range(1, min(len(trace), len(chorale["steps"]))):
            item = trace[step_index]
            group = (
                "low_uncertainty"
                if float(item["uncertainty"]) < adaptive_tau
                else "high_uncertainty"
            )
            rule_count = len(item["soft_violations"])
            counts[group]["transitions"] += 1
            counts[group]["soft_violations"] += rule_count
            counts[group]["violating_transitions"] += int(rule_count > 0)

    summary = {"low_uncertainty_threshold": adaptive_tau}
    for group, values in counts.items():
        prefix = group
        total = values["transitions"]
        summary[f"{prefix}_transitions"] = total
        summary[f"{prefix}_soft_violation_count"] = values["soft_violations"]
        summary[f"{prefix}_soft_violation_rate"] = (
            values["soft_violations"] / total if total else None
        )
        summary[f"{prefix}_violating_transition_count"] = values[
            "violating_transitions"
        ]
        summary[f"{prefix}_violating_transition_rate"] = (
            values["violating_transitions"] / total if total else None
        )
    return summary


def _stratified_violation_rates(
    chorales: list[CachedChorale],
    results_by_mode: dict[str, dict[int, dict]],
    adaptive_tau: float,
) -> dict:
    return {
        mode: _stratified_rates_for_results(
            chorales,
            results_by_mode[mode],
            adaptive_tau,
        )
        for mode in MODES
    }


def _plot_pareto(
    rows: list[dict],
    human_rate: float,
    path: Path,
) -> None:
    colors = {
        "always_relaxed": "#777777",
        "strict": "#222222",
        "fixed_soft": "#1f77b4",
        "scheduled": "#ff7f0e",
        "adaptive": "#2ca02c",
    }
    fig, axis = plt.subplots(figsize=(8, 5))
    for mode in MODES:
        points = [
            row for row in rows
            if row["mode"] == mode
            and row["mean_nll_per_step"] is not None
            and row["soft_violation_rate"] is not None
        ]
        points.sort(key=lambda row: row["soft_violation_rate"])
        if points:
            axis.plot(
                [row["soft_violation_rate"] for row in points],
                [row["mean_nll_per_step"] for row in points],
                marker="o",
                label=mode,
                color=colors[mode],
            )
    axis.axvline(
        human_rate,
        color="#b22222",
        linestyle="--",
        label=f"Bach reference ({human_rate:.2%})",
    )
    axis.set_xlabel("Mean soft violation rate")
    axis.set_ylabel("Mean NLL per step")
    axis.set_title("CASCADe Pareto sweep")
    axis.grid(True, alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _plot_stratified(rates: dict, path: Path) -> None:
    labels = list(MODES)
    low = [
        rates[mode]["low_uncertainty_violating_transition_rate"] or 0.0
        for mode in labels
    ]
    high = [
        rates[mode]["high_uncertainty_violating_transition_rate"] or 0.0
        for mode in labels
    ]
    positions = list(range(len(labels)))
    width = 0.36
    fig, axis = plt.subplots(figsize=(9, 5))
    axis.bar(
        [position - width / 2 for position in positions],
        low,
        width,
        label="Confident (U < tau)",
        color="#4c9f70",
    )
    axis.bar(
        [position + width / 2 for position in positions],
        high,
        width,
        label="Uncertain (U >= tau)",
        color="#e39c37",
    )
    axis.set_xticks(positions, labels)
    axis.set_ylabel("Violating-transition rate")
    axis.set_title("Uncertainty-stratified transition violations")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def _write_calibration_sweep(
    validation: list[CachedChorale],
    adaptive_tau: float,
    output_dir: Path,
) -> tuple[list[dict], float, dict]:
    strict_rows, _ = _collect_rows(
        validation,
        "strict",
        penalty_weight=1.0,
        adaptive_tau=adaptive_tau,
    )
    strict_summary = aggregate_mode_metrics(strict_rows)
    table: list[dict] = []
    for penalty_weight in PENALTY_WEIGHTS:
        for mode in ("adaptive", "fixed_soft"):
            rows, _ = _collect_rows(
                validation,
                mode,
                penalty_weight=penalty_weight,
                adaptive_tau=adaptive_tau,
            )
            aggregate = aggregate_mode_metrics(rows)
            table.append(
                {
                    "mode": mode,
                    "penalty_weight": penalty_weight,
                    **aggregate,
                    "strict_mean_nll_per_step": strict_summary[
                        "mean_nll_per_step_mean"
                    ],
                    "lower_nll_than_strict": (
                        aggregate["mean_nll_per_step_mean"] is not None
                        and strict_summary["mean_nll_per_step_mean"] is not None
                        and aggregate["mean_nll_per_step_mean"]
                        < strict_summary["mean_nll_per_step_mean"]
                    ),
                }
            )

    selected_weight, selected_row = _select_penalty_weight(table, strict_summary)
    payload = {
        "adaptive_tau": adaptive_tau,
        "penalty_weights": list(PENALTY_WEIGHTS),
        "strict_validation_summary": strict_summary,
        "sweep": table,
        "selected": selected_row,
    }
    (output_dir / "calibration_val.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return table, selected_weight, strict_summary


def run_ablation() -> dict:
    """Run validation calibration, held-out ablation, and Pareto sweep."""
    random.seed(42)
    torch.manual_seed(42)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(min(previous_threads, 4))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    checkpoint_path = DEFAULT_CHECKPOINT
    model = load_satb_model(checkpoint_path, device="cpu")
    validation = _cache_split(model, start=200, limit=25)
    test = _cache_split(model, start=225, limit=50)
    if not validation:
        raise ValueError("validation split contains no chorales")
    if not test:
        raise ValueError("test split contains no chorales")

    adaptive_tau = _median_uncertainty(validation)
    calibration_table, penalty_weight, strict_validation_summary = (
        _write_calibration_sweep(validation, adaptive_tau, OUTPUT_DIR)
    )

    test_rows_by_mode: dict[str, list[dict]] = {}
    test_results_by_mode: dict[str, dict[int, dict]] = {}
    test_result_cache: dict[tuple[int, str, float | None], tuple[dict, dict]] = {}
    per_chorale_rows: list[dict] = []
    for mode in MODES:
        weight: float | None = penalty_weight
        if mode in ("always_relaxed", "strict"):
            weight = 1.0
        rows: list[dict] = []
        results: dict[int, dict] = {}
        for chorale in test:
            cache_key = (chorale["chorale_index"], mode, weight)
            row, result = _evaluate(
                chorale,
                mode,
                penalty_weight=float(weight),
                adaptive_tau=adaptive_tau,
            )
            test_result_cache[cache_key] = (row, result)
            rows.append(row)
            results[chorale["chorale_index"]] = result
            per_chorale_rows.append(row)
        test_rows_by_mode[mode] = rows
        test_results_by_mode[mode] = results

    _write_csv(OUTPUT_DIR / "ablation_per_chorale.csv", per_chorale_rows)

    aggregates = {
        mode: aggregate_mode_metrics(test_rows_by_mode[mode])
        for mode in MODES
    }
    significance = {
        comparison: {
            metric: compute_paired_significance(
                test_rows_by_mode["adaptive"],
                test_rows_by_mode[comparison],
                metric,
            )
            for metric in ("mean_nll_per_step", "soft_violation_rate")
        }
        for comparison in ("fixed_soft", "scheduled")
    }

    baseline_path = Path(__file__).with_name("bach_baseline.json")
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    human_reference = {
        "total_chorales_evaluated": baseline["total_chorales_evaluated"],
        "total_connected_transitions": baseline["total_connected_transitions"],
        "soft_violation_rate": baseline["soft_violation_rate"],
        "strict_filter_rejection_rate": baseline["strict_filter_rejection_rate"],
    }

    stratified = _stratified_violation_rates(
        test,
        test_results_by_mode,
        adaptive_tau,
    )

    pareto_rows: list[dict] = []
    for mode in MODES:
        weights: tuple[float | None, ...]
        if mode in ("always_relaxed", "strict"):
            weights = (1.0,)
        else:
            weights = PARETO_WEIGHTS
        for weight in weights:
            rows: list[dict] = []
            candidate_results: dict[int, dict] = {}
            for chorale in test:
                cache_key = (chorale["chorale_index"], mode, weight)
                cached = test_result_cache.get(cache_key)
                if cached is None:
                    row, result = _evaluate(
                        chorale,
                        mode,
                        penalty_weight=float(weight),
                        adaptive_tau=adaptive_tau,
                    )
                    test_result_cache[cache_key] = (row, result)
                else:
                    row, result = cached
                rows.append(row)
                candidate_results[chorale["chorale_index"]] = result
            aggregate = aggregate_mode_metrics(rows)
            candidate_stratified = _stratified_rates_for_results(
                test,
                candidate_results,
                adaptive_tau,
            )
            pareto_rows.append(
                {
                    "mode": mode,
                    "penalty_weight": weight,
                    "adaptive_tau": adaptive_tau if mode == "adaptive" else None,
                    "mean_nll_per_step": aggregate["mean_nll_per_step_mean"],
                    "soft_violation_rate": aggregate["soft_violation_rate_mean"],
                    "violating_transition_rate": aggregate[
                        "violating_transition_rate_mean"
                    ],
                    "low_u_violation_rate": candidate_stratified[
                        "low_uncertainty_violating_transition_rate"
                    ],
                    "high_u_violation_rate": candidate_stratified[
                        "high_uncertainty_violating_transition_rate"
                    ],
                    "feasibility_rate": aggregate["feasibility_rate"],
                    "chorales_with_soft_violation_percentage": aggregate[
                        "chorales_with_soft_violation_percentage"
                    ],
                }
            )

    adaptive_soft_rate = aggregates["adaptive"]["soft_violation_rate_mean"]
    if adaptive_soft_rate is None:
        raise RuntimeError("adaptive test sweep has no soft-violation rate")

    def matched_candidate(mode: str) -> dict:
        candidates = [
            row
            for row in pareto_rows
            if row["mode"] == mode and row["soft_violation_rate"] is not None
        ]
        if not candidates:
            raise RuntimeError(f"Pareto sweep has no usable {mode} operating point")
        return min(
            candidates,
            key=lambda row: (
                abs(row["soft_violation_rate"] - adaptive_soft_rate),
                row["penalty_weight"],
            ),
        )

    def comparison_point(
        mode: str,
        weight: float,
        mean_nll: float | None,
        soft_rate: float | None,
        low_rate: float | None,
        high_rate: float | None,
    ) -> dict:
        return {
            "mode": mode,
            "penalty_weight": weight,
            "mean_nll_per_step": mean_nll,
            "soft_violation_rate": soft_rate,
            "low_u_violation_rate": low_rate,
            "high_u_violation_rate": high_rate,
            "selectivity_ratio": (
                low_rate / max(high_rate, 1e-6)
                if low_rate is not None and high_rate is not None
                else None
            ),
        }

    matched_violation_comparison = {
        "rate_definitions": {
            "soft_violation_rate": (
                "Triggered soft-rule instances divided by all transitions."
            ),
            "low_u_violation_rate_and_high_u_violation_rate": (
                "Transitions with at least one soft violation divided by "
                "transitions in that uncertainty stratum."
            ),
        },
        "target_adaptive_soft_violation_rate": adaptive_soft_rate,
        "adaptive": comparison_point(
            "adaptive",
            penalty_weight,
            aggregates["adaptive"]["mean_nll_per_step_mean"],
            adaptive_soft_rate,
            stratified["adaptive"][
                "low_uncertainty_violating_transition_rate"
            ],
            stratified["adaptive"][
                "high_uncertainty_violating_transition_rate"
            ],
        ),
    }
    for mode in ("fixed_soft", "scheduled"):
        point = matched_candidate(mode)
        matched_violation_comparison[mode] = comparison_point(
            mode,
            point["penalty_weight"],
            point["mean_nll_per_step"],
            point["soft_violation_rate"],
            point["low_u_violation_rate"],
            point["high_u_violation_rate"],
        )

    summary = {
        "calibration": {
            "adaptive_tau": adaptive_tau,
            "penalty_weight": penalty_weight,
            "validation_strict_summary": strict_validation_summary,
            "validation_selected_sweep_row": next(
                row
                for row in calibration_table
                if row["mode"] == "adaptive"
                and row["penalty_weight"] == penalty_weight
            ),
        },
        "test_split": {
            "start": 225,
            "limit": 50,
            "chorales_evaluated": len(test),
        },
        "rate_definitions": {
            "soft_violation_rate": (
                "Triggered soft-rule instances divided by all transitions."
            ),
            "violating_transition_rate": (
                "Transitions containing at least one soft violation divided "
                "by all transitions."
            ),
        },
        "mode_aggregates": aggregates,
        "human_reference": human_reference,
        "paired_wilcoxon": significance,
        "uncertainty_stratified_violation_rates": stratified,
        "matched_violation_comparison": matched_violation_comparison,
    }
    (OUTPUT_DIR / "ablation_summary.json").write_text(
        json.dumps(_json_safe(summary), indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    _write_csv(OUTPUT_DIR / "pareto_sweep.csv", pareto_rows)
    _plot_pareto(
        pareto_rows,
        human_reference["soft_violation_rate"],
        OUTPUT_DIR / "pareto_frontier.png",
    )
    _plot_stratified(
        stratified,
        OUTPUT_DIR / "uncertainty_stratified_violations.png",
    )

    print(f"Calibration: adaptive_tau={adaptive_tau:.4f}, penalty_weight={penalty_weight:.2f}")
    print(
        f"{'mode':<16} {'feasible':>10} {'mean NLL/step':>16} "
        f"{'soft-rule rate':>16} {'violating transitions':>23}"
    )
    for mode in MODES:
        metrics = aggregates[mode]
        nll = metrics["mean_nll_per_step_mean"]
        soft_rate = metrics["soft_violation_rate_mean"]
        transition_rate = metrics["violating_transition_rate_mean"]
        print(
            f"{mode:<16} {metrics['feasibility_rate']:>10.2%} "
            f"{nll if nll is not None else float('nan'):>16.4f} "
            f"{soft_rate if soft_rate is not None else float('nan'):>16.2%} "
            f"{transition_rate if transition_rate is not None else float('nan'):>22.2%}"
        )
    print(
        "Bach reference: "
        f"soft_rate={human_reference['soft_violation_rate']:.2%}, "
        f"strict_rejection={human_reference['strict_filter_rejection_rate']:.2%}"
    )
    print("Paired Wilcoxon:")
    for comparison, tests in significance.items():
        for metric, result in tests.items():
            print(
                f"  adaptive vs {comparison} ({metric}): "
                f"n={result['n_pairs']}, mean_diff={result['mean_diff']}, "
                f"p={result['p_value']}"
            )
    print("Uncertainty-stratified rates (rule instances / violating transitions):")
    for mode, rates in stratified.items():
        print(
            f"  {mode:<16} "
            f"low={rates['low_uncertainty_soft_violation_rate'] or 0.0:.2%}/"
            f"{rates['low_uncertainty_violating_transition_rate'] or 0.0:.2%}, "
            f"high={rates['high_uncertainty_soft_violation_rate'] or 0.0:.2%}/"
            f"{rates['high_uncertainty_violating_transition_rate'] or 0.0:.2%}"
        )
    print("Matched-violation-rate comparison:")
    print(
        f"{'mode':<16} {'weight':>8} {'NLL/step':>12} {'soft-rule rate':>16} "
        f"{'low-U':>10} {'high-U':>10} {'selectivity':>13}"
    )
    for mode in ("adaptive", "fixed_soft", "scheduled"):
        point = matched_violation_comparison[mode]
        print(
            f"{mode:<16} {point['penalty_weight']:>8.2f} "
            f"{point['mean_nll_per_step'] if point['mean_nll_per_step'] is not None else float('nan'):>12.4f} "
            f"{point['soft_violation_rate'] if point['soft_violation_rate'] is not None else float('nan'):>16.2%} "
            f"{point['low_u_violation_rate'] if point['low_u_violation_rate'] is not None else float('nan'):>10.2%} "
            f"{point['high_u_violation_rate'] if point['high_u_violation_rate'] is not None else float('nan'):>10.2%} "
            f"{point['selectivity_ratio'] if point['selectivity_ratio'] is not None else float('nan'):>13.3f}"
        )

    torch.set_num_threads(previous_threads)
    return summary


if __name__ == "__main__":
    run_ablation()