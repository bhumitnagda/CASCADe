"""Numerically stable uncertainty metrics for next-chord predictions."""

import math

import torch


def _normalized_distribution(values: torch.Tensor) -> torch.Tensor:
    distribution = torch.nan_to_num(
        values.detach().to(dtype=torch.float64, device="cpu").reshape(-1),
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    ).clamp_min(0.0)
    if distribution.numel() == 0:
        return distribution
    total = distribution.sum()
    if total <= 0:
        return torch.full_like(distribution, 1.0 / distribution.numel())
    return distribution / total


def output_entropy(probs: torch.Tensor) -> float:
    """Return normalized Shannon entropy for a categorical distribution."""
    distribution = _normalized_distribution(probs)
    vocabulary_size = distribution.numel()
    if vocabulary_size <= 1:
        return 0.0
    positive = distribution[distribution > 0]
    entropy = -(positive * positive.log()).sum() / math.log(vocabulary_size)
    return float(entropy.clamp(0.0, 1.0).item())


def top2_margin_uncertainty(probs: torch.Tensor) -> float:
    """Return one minus the normalized top-two probability margin."""
    distribution = _normalized_distribution(probs)
    if distribution.numel() == 0:
        return 0.0
    top = torch.topk(distribution, k=min(2, distribution.numel())).values
    second = float(top[1].item()) if top.numel() > 1 else 0.0
    uncertainty = 1.0 - (float(top[0].item()) - second)
    return max(0.0, min(1.0, uncertainty))


def attention_entropy(attn_weights: torch.Tensor) -> float:
    """Return normalized entropy for a one-dimensional attention distribution."""
    distribution = _normalized_distribution(attn_weights)
    length = distribution.numel()
    if length <= 1:
        return 0.0
    positive = distribution[distribution > 0]
    entropy = -(positive * positive.log()).sum() / math.log(length)
    return float(entropy.clamp(0.0, 1.0).item())


def compute_step_uncertainty(
    voice_probs: dict[str, torch.Tensor],
    attn_weights: torch.Tensor | None = None,
    weights: tuple[float, float, float] = (0.5, 0.3, 0.2),
) -> dict[str, float | None]:
    """Combine four-voice output uncertainty and optional attention entropy."""
    voices = ("S", "A", "T", "B")
    missing = [voice for voice in voices if voice not in voice_probs]
    if missing:
        raise ValueError(f"Missing voice probability tensors: {', '.join(missing)}")
    if len(weights) != 3 or any(weight < 0 for weight in weights):
        raise ValueError("weights must contain three non-negative values")

    entropy = sum(output_entropy(voice_probs[voice]) for voice in voices) / 4.0
    margin = sum(
        top2_margin_uncertainty(voice_probs[voice]) for voice in voices
    ) / 4.0

    attention = attention_entropy(attn_weights) if attn_weights is not None else None
    selected_weights = weights if attention is not None else weights[:2]
    denominator = sum(selected_weights)
    if denominator <= 0:
        raise ValueError("at least one uncertainty weight must be positive")

    uncertainty = (
        selected_weights[0] * entropy + selected_weights[1] * margin
    )
    if attention is not None:
        uncertainty += selected_weights[2] * attention
    uncertainty = max(0.0, min(1.0, uncertainty / denominator))

    return {
        "uncertainty": uncertainty,
        "output_entropy": entropy,
        "margin_uncertainty": margin,
        "attention_entropy": attention,
    }


def mc_dropout_variance(prob_samples: torch.Tensor) -> float:
    """Return total predictive variance across stochastic probability samples."""
    if prob_samples.ndim != 2:
        raise ValueError("prob_samples must have shape (num_passes, vocab_size)")
    if prob_samples.shape[0] <= 1 or prob_samples.shape[1] == 0:
        return 0.0
    normalized = torch.stack(
        [_normalized_distribution(sample) for sample in prob_samples],
        dim=0,
    )
    variance = normalized.var(dim=0, unbiased=False).sum()
    return float(variance.clamp(0.0, 1.0).item())


def compute_mc_dropout_uncertainty(
    voice_samples: dict[str, torch.Tensor],
) -> float:
    """Average total predictive variance across the four SATB voices."""
    voices = ("S", "A", "T", "B")
    missing = [voice for voice in voices if voice not in voice_samples]
    if missing:
        raise ValueError(f"Missing MC probability samples: {', '.join(missing)}")
    return sum(mc_dropout_variance(voice_samples[voice]) for voice in voices) / 4.0