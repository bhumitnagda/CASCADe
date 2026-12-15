from collections.abc import Iterator

import pytest
import torch

from core.model.music_model import (
    SATBTransformer,
    build_teacher_forced_steps,
    predict_mc_dropout,
)
from core.model.uncertainty import (
    attention_entropy,
    compute_mc_dropout_uncertainty,
    compute_step_uncertainty,
    mc_dropout_variance,
    output_entropy,
    top2_margin_uncertainty,
)
from core.solver.dp_decoder import decode_sequence


VOICES = ("S", "A", "T", "B")


@pytest.fixture(scope="module", autouse=True)
def _limit_torch_threads() -> Iterator[None]:
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous_threads)


def _small_model(dropout: float = 0.0) -> SATBTransformer:
    torch.manual_seed(42)
    return SATBTransformer(
        d_model=32,
        num_heads=4,
        num_layers=2,
        max_len=32,
        dropout=dropout,
    )


def test_uncertainty_metrics_for_peaked_and_uniform_distributions() -> None:
    peaked = torch.tensor([0.999, 0.001, 0.0, 0.0])
    uniform = torch.full((8,), 1.0 / 8)

    assert output_entropy(peaked) == pytest.approx(0.0, abs=0.01)
    assert top2_margin_uncertainty(peaked) == pytest.approx(0.0, abs=0.01)
    assert output_entropy(uniform) == pytest.approx(1.0)
    assert top2_margin_uncertainty(uniform) == pytest.approx(1.0)


def test_tied_top_two_margin_uncertainty_is_one() -> None:
    tied = torch.tensor([0.5, 0.5, 0.0, 0.0])
    assert top2_margin_uncertainty(tied) == pytest.approx(1.0)


def test_attention_entropy_bounds_and_uniform_distribution() -> None:
    assert attention_entropy(torch.tensor([1.0])) == 0.0
    uniform = torch.full((5,), 0.2)
    assert attention_entropy(uniform) == pytest.approx(1.0)

    metrics = [
        attention_entropy(torch.tensor([1.0])),
        attention_entropy(uniform),
        output_entropy(torch.tensor([0.8, 0.2])),
        top2_margin_uncertainty(torch.tensor([0.8, 0.2])),
    ]
    assert all(0.0 <= value <= 1.0 for value in metrics)


def test_compute_step_uncertainty_without_attention_renormalizes_weights() -> None:
    probabilities = {
        voice: torch.tensor([0.9, 0.1])
        for voice in VOICES
    }

    result = compute_step_uncertainty(probabilities)

    assert result["attention_entropy"] is None
    assert 0.0 <= result["uncertainty"] <= 1.0
    assert result["output_entropy"] == pytest.approx(output_entropy(probabilities["S"]))


def test_mc_dropout_variance_and_satb_aggregation() -> None:
    identical = torch.tensor([[0.7, 0.3], [0.7, 0.3], [0.7, 0.3]])
    assert mc_dropout_variance(identical) == 0.0
    assert mc_dropout_variance(identical[:1]) == 0.0

    disagreeing = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    variance = mc_dropout_variance(disagreeing)
    assert 0.0 < variance <= 1.0

    voice_samples = {
        voice: identical for voice in VOICES
    }
    voice_samples["S"] = disagreeing
    assert compute_mc_dropout_uncertainty(voice_samples) == pytest.approx(
        variance / 4.0
    )


def test_predict_mc_dropout_is_stochastic_and_leaves_model_in_eval_mode() -> None:
    model = _small_model(dropout=0.1).eval()
    beats = [
        {"chord": {"S": 67, "A": 60, "T": 55, "B": 48}},
        {"chord": {"S": 69, "A": 62, "T": 57, "B": 50}},
        {"chord": {"S": 71, "A": 64, "T": 59, "B": 43}},
        {"chord": {"S": 72, "A": 65, "T": 60, "B": 48}},
    ]

    samples = predict_mc_dropout(model, beats, num_passes=6, seed=7)

    assert len(samples) == len(beats)
    assert all(
        samples[0][voice].shape == (6, model.vocab_size)
        for voice in VOICES
    )
    assert sum(mc_dropout_variance(samples[0][voice]) for voice in VOICES) > 0.0
    assert model.training is False


def test_transformer_causal_mask_blocks_future_input_changes() -> None:
    model = _small_model().eval()
    tokens = torch.randint(1, 50, (1, 6, 4))
    changed = tokens.clone()
    changed[:, 4, :] = torch.randint(1, 50, (1, 4))
    changed[:, 5, :] = torch.randint(1, 50, (1, 4))

    with torch.no_grad():
        logits, attention = model(tokens)
        changed_logits, _ = model(changed)

    for voice in VOICES:
        assert torch.allclose(logits[voice][:, :4], changed_logits[voice][:, :4])
    assert attention.shape == (1, 6, 6)
    assert all(logits[voice].shape == (1, 6, 50) for voice in VOICES)


def test_teacher_forced_steps_integrate_with_decoder_all_modes() -> None:
    model = _small_model()
    pitches = [
        {"S": 67, "A": 60, "T": 55, "B": 48},
        {"S": 69, "A": 62, "T": 57, "B": 50},
        {"S": 71, "A": 64, "T": 59, "B": 43},
        {"S": 72, "A": 65, "T": 60, "B": 48},
        {"S": 69, "A": 64, "T": 57, "B": 45},
        {"S": 67, "A": 62, "T": 55, "B": 43},
    ]
    beats = [{"chord": chord} for chord in pitches]

    steps, uncertainty_rows = build_teacher_forced_steps(
        model,
        beats,
        top_k=48,
        per_voice_top_m=12,
    )
    assert len(steps) == len(beats)
    assert len(uncertainty_rows) == len(beats)
    assert all(0.0 <= step.uncertainty <= 1.0 for step in steps)
    assert all(
        0.0 <= float(metrics["uncertainty"]) <= 1.0
        for metrics in uncertainty_rows
    )

    for mode in ("always_relaxed", "strict", "fixed_soft", "scheduled", "adaptive"):
        result = decode_sequence(steps, mode=mode)
        assert result["mode"] == mode
        assert isinstance(result["feasible"], bool)
        if result["feasible"]:
            assert len(result["trace"]) == len(steps)
            assert all(
                0.0 <= item["uncertainty"] <= 1.0
                for item in result["trace"]
            )
        else:
            assert result["trace"] == []


def test_accuracy_evaluation_matches_training_token_accuracy() -> None:
    from core.model.music_model import _batch_metrics
    from experiments.evaluate_accuracy import evaluate_sequences

    model = _small_model()
    model.train()
    generator = torch.Generator().manual_seed(7)
    sequences = [
        torch.randint(1, model.vocab_size, (length, 4), generator=generator)
        for length in (6, 9, 12)
    ]

    metrics = evaluate_sequences(model, sequences, top_n=3)

    correct = total = 0
    with torch.no_grad():
        for sequence in sequences:
            _, batch_correct, batch_total = _batch_metrics(model, [sequence], torch.device("cpu"))
            correct += batch_correct
            total += batch_total
    assert metrics["num_steps"] == 27
    assert metrics["num_voice_tokens"] == total == 108
    assert metrics["token_accuracy"] == pytest.approx(correct / total)
    for key in ("token_accuracy", "top_n_token_accuracy", "exact_chord_accuracy", "candidate_recall"):
        assert 0.0 <= metrics[key] <= 1.0
    assert metrics["top_n_token_accuracy"] >= metrics["token_accuracy"]
    assert metrics["candidate_recall"] >= metrics["exact_chord_accuracy"]
    assert metrics["perplexity_per_voice"] >= 1.0
    assert model.training  # evaluation restores the previous mode
