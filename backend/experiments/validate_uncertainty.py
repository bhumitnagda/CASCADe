"""Compare uncertainty signals on the held-out Bach chorale split."""

import argparse
import json
import math
import random
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score, roc_curve

from core.data.chorale_loader import load_bach_chorales
from core.model.music_model import (
    DEFAULT_CHECKPOINT,
    VOICES,
    extract_top_k_candidates,
    load_satb_model,
    midi_to_token,
    predict_mc_dropout,
)
from core.model.uncertainty import (
    compute_mc_dropout_uncertainty,
    compute_step_uncertainty,
)
from core.rules.evaluator import evaluate_step
from core.rules.state_rules import check_voice_crossing, check_voice_range
from core.solver.dp_decoder import StepInput


OUTPUT_DIR = Path(__file__).parent / "outputs"
SIGNALS = (
    "output_entropy",
    "margin_uncertainty",
    "attention_entropy",
    "blended_cascade",
    "mc_dropout_variance",
)


def _top_hard_valid_chord(step) -> dict[str, int] | None:
    for chord, _ in step.candidates:
        if check_voice_range(chord) and check_voice_crossing(chord):
            return chord
    return None


def _auc(labels: list[int], scores: list[float]) -> float | None:
    if len(labels) != len(scores) or len(set(labels)) < 2:
        return None
    return float(roc_auc_score(labels, scores))


def _spearman(labels: list[int], scores: list[float]) -> float | None:
    if len(labels) != len(scores) or len(labels) < 2:
        return None
    result = spearmanr(labels, scores)
    value = float(result.statistic)
    return value if math.isfinite(value) else None


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _plot_roc(
    chord_labels: list[int],
    soft_labels: list[int],
    chord_scores_by_signal: dict[str, list[float]],
    transition_scores_by_signal: dict[str, list[float]],
    path: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    panels = (
        (
            axes[0],
            chord_labels,
            chord_scores_by_signal,
            "Next-chord error detection",
        ),
        (
            axes[1],
            soft_labels,
            transition_scores_by_signal,
            "Soft-rule violation detection",
        ),
    )
    for axis, labels, signal_scores, title in panels:
        for signal in SIGNALS:
            scores = signal_scores[signal]
            if len(labels) != len(scores) or len(set(labels)) < 2:
                continue
            false_positive_rate, true_positive_rate, _ = roc_curve(labels, scores)
            auc_value = float(roc_auc_score(labels, scores))
            axis.plot(
                false_positive_rate,
                true_positive_rate,
                label=f"{signal} (AUC={auc_value:.3f})",
            )
        axis.plot([0, 1], [0, 1], linestyle="--", color="#777777")
        axis.set_title(title)
        axis.set_xlabel("False positive rate")
        axis.set_ylabel("True positive rate")
        axis.grid(True, alpha=0.25)
        if axis.get_legend_handles_labels()[0]:
            axis.legend(loc="lower right", fontsize=8)
        else:
            axis.text(
                0.5,
                0.5,
                "ROC unavailable (single target class)",
                ha="center",
                va="center",
                transform=axis.transAxes,
            )
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def validate_uncertainty(
    start: int = 225,
    limit: int = 50,
    mc_passes: int = 10,
    seed: int = 42,
    checkpoint_path: Path | None = None,
) -> dict:
    """Evaluate five uncertainty signals against held-out prediction errors."""
    if start < 0 or limit < 1 or mc_passes < 1:
        raise ValueError("start must be non-negative; limit and mc_passes positive")
    random.seed(seed)
    torch.manual_seed(seed)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(min(previous_threads, 4))
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    try:
        model = load_satb_model(checkpoint_path or DEFAULT_CHECKPOINT, device="cpu")
        chorales = load_bach_chorales(limit=limit, start=start)
        if not chorales:
            raise ValueError(f"no chorales found in requested split {start}:{start + limit}")

        scores_by_signal = {signal: [] for signal in SIGNALS}
        transition_scores = {signal: [] for signal in SIGNALS}
        chord_labels: list[int] = []
        voice_error_counts: list[int] = []
        soft_labels: list[int] = []
        single_pass_latencies: list[float] = []
        mc_latencies: list[float] = []
        total_beats = 0

        for offset, (title, beats) in enumerate(chorales):
            if not beats:
                continue
            chorale_index = start + offset
            single_started = time.perf_counter()
            tokens = torch.zeros(
                (1, len(beats), len(VOICES)),
                dtype=torch.long,
                device=next(model.parameters()).device,
            )
            target_chords = [
                beat.get("chord", beat) for beat in beats
            ]
            for step_index in range(1, len(beats)):
                for voice_index, voice in enumerate(VOICES):
                    tokens[0, step_index, voice_index] = midi_to_token(
                        int(target_chords[step_index - 1][voice])
                    )

            probability_rows: list[dict[str, torch.Tensor]] = []
            uncertainty_rows: list[dict[str, float | None]] = []
            with torch.no_grad():
                logits, attention = model(tokens)
                for step_index in range(len(beats)):
                    voice_probs = {
                        voice: torch.softmax(
                            logits[voice][0, step_index],
                            dim=-1,
                        )
                        for voice in VOICES
                    }
                    probability_rows.append(voice_probs)
                    uncertainty_rows.append(
                        compute_step_uncertainty(
                            voice_probs,
                            attn_weights=attention[
                                0, step_index, : step_index + 1
                            ],
                        )
                    )
            single_pass_latencies.append(
                (time.perf_counter() - single_started) * 1000.0
            )

            mc_started = time.perf_counter()
            mc_samples = predict_mc_dropout(
                model,
                beats,
                num_passes=mc_passes,
                seed=seed + chorale_index,
            )
            mc_latencies.append((time.perf_counter() - mc_started) * 1000.0)

            steps = [
                StepInput(
                    candidates=extract_top_k_candidates(
                        probability_rows[step_index],
                        top_k=48,
                        per_voice_top_m=4,
                    ),
                    uncertainty=float(uncertainty_rows[step_index]["uncertainty"]),
                )
                for step_index in range(len(beats))
            ]
            hard_valid_predictions = [
                _top_hard_valid_chord(step) for step in steps
            ]
            raw_predictions = [
                step.candidates[0][0] if step.candidates else None
                for step in steps
            ]
            beat_scores: dict[str, list[float]] = {
                signal: [] for signal in SIGNALS
            }
            for step_index, breakdown in enumerate(uncertainty_rows):
                output_entropy = float(breakdown["output_entropy"])
                margin = float(breakdown["margin_uncertainty"])
                attention = float(breakdown["attention_entropy"] or 0.0)
                beat_scores["output_entropy"].append(output_entropy)
                beat_scores["margin_uncertainty"].append(margin)
                beat_scores["attention_entropy"].append(attention)
                beat_scores["blended_cascade"].append(
                    0.5 * output_entropy + 0.3 * margin + 0.2 * attention
                )
                beat_scores["mc_dropout_variance"].append(
                    compute_mc_dropout_uncertainty(mc_samples[step_index])
                )

                target_chord = beats[step_index].get("chord", beats[step_index])
                prediction = hard_valid_predictions[step_index]
                if prediction is None:
                    voice_errors = len(VOICES)
                else:
                    voice_errors = sum(
                        prediction[voice] != int(target_chord[voice])
                        for voice in VOICES
                    )
                chord_labels.append(int(voice_errors > 0))
                voice_error_counts.append(voice_errors)

            for signal in SIGNALS:
                scores_by_signal[signal].extend(beat_scores[signal])

            for step_index in range(1, len(steps)):
                previous_chord = raw_predictions[step_index - 1]
                current_chord = raw_predictions[step_index]
                if previous_chord is None or current_chord is None:
                    continue
                result = evaluate_step(
                    previous_chord,
                    current_chord,
                    mode="always_relaxed",
                    uncertainty=steps[step_index].uncertainty,
                    chord_ctx=steps[step_index].chord_ctx,
                )
                soft_labels.append(int(bool(result.soft_violations)))
                for signal in SIGNALS:
                    transition_scores[signal].append(beat_scores[signal][step_index])
            total_beats += len(beats)
            print(
                f"Processed chorale {chorale_index}: {title} "
                f"({len(beats)} beats)"
            )

        if len(soft_labels) != len(transition_scores[SIGNALS[0]]):
            raise RuntimeError("soft-transition targets and uncertainty scores are misaligned")

        signal_metrics = {}
        for signal in SIGNALS:
            signal_metrics[signal] = {
                "chord_error_auc": _auc(chord_labels, scores_by_signal[signal]),
                "soft_violation_auc": _auc(
                    soft_labels,
                    transition_scores[signal],
                ),
                "spearman_voice_error_count": _spearman(
                    voice_error_counts,
                    scores_by_signal[signal],
                ),
                "mean_inference_runtime_ms_per_chorale": (
                    sum(mc_latencies) / len(mc_latencies)
                    if signal == "mc_dropout_variance" and mc_latencies
                    else (
                        sum(single_pass_latencies) / len(single_pass_latencies)
                        if single_pass_latencies
                        else None
                    )
                ),
            }

        payload = {
            "test_split": {
                "start": start,
                "limit": limit,
                "chorales_evaluated": len(chorales),
            },
            "sample_counts": {
                "beats": total_beats,
                "chord_error_samples": len(chord_labels),
                "transitions": len(soft_labels),
            },
            "error_base_rates": {
                "chord_error": (
                    sum(chord_labels) / len(chord_labels) if chord_labels else None
                ),
                "soft_violation_error": (
                    sum(soft_labels) / len(soft_labels) if soft_labels else None
                ),
            },
            "latency_ms_per_chorale": {
                "single_pass_mean": (
                    sum(single_pass_latencies) / len(single_pass_latencies)
                    if single_pass_latencies
                    else None
                ),
                "mc_dropout_mean": (
                    sum(mc_latencies) / len(mc_latencies) if mc_latencies else None
                ),
                "mc_passes": mc_passes,
            },
            "signal_metrics": signal_metrics,
        }
        (OUTPUT_DIR / "uncertainty_validation.json").write_text(
            json.dumps(_json_safe(payload), indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        _plot_roc(
            chord_labels,
            soft_labels,
            scores_by_signal,
            transition_scores,
            OUTPUT_DIR / "uncertainty_roc.png",
        )

        print(
            f"{'signal':<24} {'Chord AUC':>11} {'Soft AUC':>11} "
            f"{'Spearman r':>12} {'ms/chorale':>13}"
        )
        for signal in SIGNALS:
            row = signal_metrics[signal]
            print(
                f"{signal:<24} "
                f"{row['chord_error_auc'] if row['chord_error_auc'] is not None else float('nan'):>11.4f} "
                f"{row['soft_violation_auc'] if row['soft_violation_auc'] is not None else float('nan'):>11.4f} "
                f"{row['spearman_voice_error_count'] if row['spearman_voice_error_count'] is not None else float('nan'):>12.4f} "
                f"{row['mean_inference_runtime_ms_per_chorale'] if row['mean_inference_runtime_ms_per_chorale'] is not None else float('nan'):>13.2f}"
            )
        return payload
    finally:
        torch.set_num_threads(previous_threads)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start", type=int, default=225)
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--mc-passes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--checkpoint", type=Path, default=None)
    args = parser.parse_args()
    validate_uncertainty(
        start=args.start,
        limit=args.limit,
        mc_passes=args.mc_passes,
        seed=args.seed,
        checkpoint_path=args.checkpoint,
    )


if __name__ == "__main__":
    main()
