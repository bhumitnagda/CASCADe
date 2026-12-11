"""CPU-friendly causal Transformer for four-part SATB chorales."""

import argparse
import copy
import math
import random
from itertools import product
from pathlib import Path
from typing import TypedDict

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..data.chorale_loader import load_bach_chorales
from ..rules.state_rules import check_voice_crossing, check_voice_range
from ..solver.dp_decoder import StepInput, decode_sequence
from .uncertainty import compute_step_uncertainty


VOICES = ("S", "A", "T", "B")
PAD = 0
MIN_MIDI = 36
MAX_MIDI = 84
VOCAB_SIZE = MAX_MIDI - MIN_MIDI + 2
DEFAULT_CHECKPOINT = Path(__file__).parent / "checkpoints" / "satb_transformer.pt"


class ModelConfig(TypedDict):
    vocab_size: int
    d_model: int
    num_heads: int
    num_layers: int
    max_len: int
    dropout: float


class CausalTransformerBlock(nn.Module):
    """Pre-norm Transformer block exposing averaged attention weights."""

    def __init__(
        self,
        d_model: int = 128,
        num_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.attention_norm = nn.LayerNorm(d_model)
        self.attention = nn.MultiheadAttention(
            d_model,
            num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.feed_forward_norm = nn.LayerNorm(d_model)
        self.feed_forward = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.GELU(),
            nn.Linear(d_model * 4, d_model),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, values: Tensor, causal_mask: Tensor) -> tuple[Tensor, Tensor]:
        """Apply causal attention and return its averaged weights."""
        normalized = self.attention_norm(values)
        attended, weights = self.attention(
            normalized,
            normalized,
            normalized,
            attn_mask=causal_mask,
            need_weights=True,
            average_attn_weights=True,
        )
        values = values + self.dropout(attended)
        values = values + self.dropout(self.feed_forward(self.feed_forward_norm(values)))
        return values, weights


class SATBTransformer(nn.Module):
    """Four-voice factorized causal model with one vocabulary per voice."""

    def __init__(
        self,
        vocab_size: int = VOCAB_SIZE,
        d_model: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        max_len: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if d_model % num_heads:
            raise ValueError("d_model must be divisible by num_heads")
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.max_len = max_len
        self.dropout_rate = dropout
        self.voice_embeddings = nn.ModuleDict(
            {voice: nn.Embedding(vocab_size, d_model, padding_idx=PAD) for voice in VOICES}
        )
        self.input_projection = nn.Linear(d_model, d_model)
        self.position_embeddings = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList(
            CausalTransformerBlock(d_model, num_heads, dropout)
            for _ in range(num_layers)
        )
        self.output_norm = nn.LayerNorm(d_model)
        self.output_heads = nn.ModuleDict(
            {voice: nn.Linear(d_model, vocab_size) for voice in VOICES}
        )

    def forward(self, tokens: Tensor) -> tuple[dict[str, Tensor], Tensor]:
        """Return per-voice next-token logits and last-layer attention weights."""
        if tokens.ndim != 3 or tokens.shape[-1] != len(VOICES):
            raise ValueError("tokens must have shape (batch, time, 4)")
        batch_size, sequence_length, _ = tokens.shape
        if sequence_length > self.max_len:
            raise ValueError(
                f"sequence length {sequence_length} exceeds max_len {self.max_len}"
            )

        embedded = sum(
            self.voice_embeddings[voice](tokens[:, :, index])
            for index, voice in enumerate(VOICES)
        )
        positions = torch.arange(sequence_length, device=tokens.device)
        values = self.input_projection(embedded) + self.position_embeddings(positions)
        causal_mask = torch.triu(
            torch.ones(
                sequence_length,
                sequence_length,
                dtype=torch.bool,
                device=tokens.device,
            ),
            diagonal=1,
        )

        attention_weights: Tensor | None = None
        for block in self.blocks:
            values, attention_weights = block(values, causal_mask)
        if attention_weights is None:
            attention_weights = values.new_zeros(
                (batch_size, sequence_length, sequence_length)
            )

        values = self.output_norm(values)
        logits = {
            voice: self.output_heads[voice](values)
            for voice in VOICES
        }
        return logits, attention_weights

    def config(self) -> ModelConfig:
        """Return constructor settings suitable for checkpoint metadata."""
        return {
            "vocab_size": self.vocab_size,
            "d_model": self.d_model,
            "num_heads": self.num_heads,
            "num_layers": self.num_layers,
            "max_len": self.max_len,
            "dropout": self.dropout_rate,
        }


def midi_to_token(pitch: int) -> int:
    """Map a MIDI pitch to the shared clamped pitch-token vocabulary."""
    return max(MIN_MIDI, min(MAX_MIDI, int(pitch))) - MIN_MIDI + 1


def token_to_midi(token: int) -> int:
    """Map a non-padding pitch token back to MIDI."""
    if token == PAD:
        raise ValueError("PAD/BOS token has no MIDI pitch")
    return token + MIN_MIDI - 1


def _as_chord(beat: dict) -> dict[str, int]:
    chord = beat.get("chord", beat)
    if not all(voice in chord for voice in VOICES):
        raise ValueError("each beat must contain an SATB chord")
    return {voice: int(chord[voice]) for voice in VOICES}


def extract_top_k_candidates(
    voice_probs: dict[str, Tensor],
    top_k: int = 48,
    per_voice_top_m: int = 4,
) -> list[tuple[dict[str, int], float]]:
    """Build and normalize the top joint SATB voicing candidates."""
    if top_k < 1 or per_voice_top_m < 1:
        raise ValueError("top_k and per_voice_top_m must be positive")

    voice_options: list[list[tuple[int, float]]] = []
    for voice in VOICES:
        if voice not in voice_probs:
            raise ValueError(f"missing probability tensor for voice {voice}")
        probabilities = voice_probs[voice].detach().to(dtype=torch.float64, device="cpu").reshape(-1)
        if probabilities.numel() != VOCAB_SIZE:
            raise ValueError(f"{voice} probabilities must have length {VOCAB_SIZE}")
        pitch_probs = probabilities[1:]
        count = min(per_voice_top_m, pitch_probs.numel())
        values, indices = torch.topk(pitch_probs, k=count)
        options = [
            (int(index.item()) + 1, max(0.0, float(value.item())))
            for value, index in zip(values, indices)
        ]
        voice_options.append(options)

    joint_candidates: list[tuple[dict[str, int], float]] = []
    for choices in product(*voice_options):
        tokens = [choice[0] for choice in choices]
        probability = math.prod(choice[1] for choice in choices)
        chord = {
            voice: token_to_midi(token)
            for voice, token in zip(VOICES, tokens)
        }
        joint_candidates.append((chord, probability))
    joint_candidates.sort(key=lambda item: item[1], reverse=True)
    joint_candidates = joint_candidates[:top_k]
    total = sum(probability for _, probability in joint_candidates)
    if total <= 0:
        uniform_probability = 1.0 / len(joint_candidates)
        return [(chord, uniform_probability) for chord, _ in joint_candidates]
    return [
        (chord, probability / total)
        for chord, probability in joint_candidates
    ]


def _softmax_voice_probs(
    logits: dict[str, Tensor],
    batch_index: int,
    step: int,
    temperature: float,
) -> dict[str, Tensor]:
    return {
        voice: torch.softmax(logits[voice][batch_index, step] / temperature, dim=-1)
        for voice in VOICES
    }


def _step_inputs_at(
    logits: dict[str, Tensor],
    attention: Tensor,
    step: int,
    temperature: float,
    top_k: int,
    per_voice_top_m: int,
    chord_ctx: dict | None,
) -> tuple[StepInput, dict[str, float | None]]:
    probabilities = _softmax_voice_probs(logits, 0, step, temperature)
    uncertainty = compute_step_uncertainty(
        probabilities,
        attn_weights=attention[0, step, : step + 1],
    )
    return (
        StepInput(
            candidates=extract_top_k_candidates(
                probabilities,
                top_k=top_k,
                per_voice_top_m=per_voice_top_m,
            ),
            uncertainty=float(uncertainty["uncertainty"]),
            chord_ctx=chord_ctx,
        ),
        uncertainty,
    )


def build_teacher_forced_steps(
    model: SATBTransformer,
    beats: list[dict],
    top_k: int = 48,
    per_voice_top_m: int = 4,
    temperature: float = 1.0,
    chord_ctx_list: list[dict | None] | None = None,
) -> tuple[list[StepInput], list[dict]]:
    """Generate decoder steps and uncertainty metrics from teacher context."""
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if chord_ctx_list is not None and len(chord_ctx_list) != len(beats):
        raise ValueError("chord_ctx_list must match the number of beats")
    if not beats:
        return [], []

    device = next(model.parameters()).device
    target_chords = [_as_chord(beat) for beat in beats]
    tokens = torch.zeros((1, len(beats), len(VOICES)), dtype=torch.long, device=device)
    for t in range(1, len(beats)):
        for voice_index, voice in enumerate(VOICES):
            tokens[0, t, voice_index] = midi_to_token(target_chords[t - 1][voice])

    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            logits, attention = model(tokens)
            step_inputs: list[StepInput] = []
            uncertainty_rows: list[dict] = []
            for t in range(len(beats)):
                chord_ctx = chord_ctx_list[t] if chord_ctx_list is not None else None
                step_input, breakdown = _step_inputs_at(
                    logits,
                    attention,
                    t,
                    temperature,
                    top_k,
                    per_voice_top_m,
                    chord_ctx,
                )
                step_inputs.append(step_input)
                uncertainty_rows.append(breakdown)
    finally:
        model.train(was_training)
    return step_inputs, uncertainty_rows


def predict_mc_dropout(
    model: SATBTransformer,
    beats: list[dict],
    num_passes: int = 10,
    seed: int = 42,
) -> list[dict[str, Tensor]]:
    """Return per-beat SATB probability samples with dropout enabled only."""
    if num_passes < 1:
        raise ValueError("num_passes must be positive")
    if not beats:
        return []

    device = next(model.parameters()).device
    target_chords = [_as_chord(beat) for beat in beats]
    tokens = torch.zeros(
        (1, len(beats), len(VOICES)),
        dtype=torch.long,
        device=device,
    )
    for t in range(1, len(beats)):
        for voice_index, voice in enumerate(VOICES):
            tokens[0, t, voice_index] = midi_to_token(target_chords[t - 1][voice])

    original_training_state = model.training
    model.eval()
    samples: list[dict[str, list[Tensor]]] = [
        {voice: [] for voice in VOICES} for _ in beats
    ]
    try:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            for module in model.modules():
                if isinstance(module, nn.Dropout):
                    module.train()
            for block in model.blocks:
                # MultiheadAttention applies its attention dropout functionally.
                block.attention.train()

            with torch.no_grad():
                for _ in range(num_passes):
                    logits, _ = model(tokens)
                    for step in range(len(beats)):
                        for voice in VOICES:
                            samples[step][voice].append(
                                torch.softmax(logits[voice][0, step], dim=-1).cpu()
                            )
    finally:
        model.eval()

    # Keep the original state observable for debugging without restoring train mode:
    # MC inference intentionally leaves the model deterministic and evaluation-only.
    _ = original_training_state
    return [
        {voice: torch.stack(voice_samples) for voice, voice_samples in step.items()}
        for step in samples
    ]


def _context_tensor(
    chords: list[dict[str, int]],
    model: SATBTransformer,
    device: torch.device,
) -> Tensor:
    max_context = model.max_len - 1
    recent = chords[-max_context:] if max_context > 0 else []
    tokens = torch.zeros((1, len(recent) + 1, len(VOICES)), dtype=torch.long, device=device)
    for t, chord in enumerate(recent, start=1):
        for voice_index, voice in enumerate(VOICES):
            tokens[0, t, voice_index] = midi_to_token(chord[voice])
    return tokens


def build_continuation_steps(
    model: SATBTransformer,
    seed_beats: list[dict],
    num_steps: int = 16,
    top_k: int = 48,
    per_voice_top_m: int = 4,
    temperature: float = 1.0,
) -> tuple[list[StepInput], list[dict]]:
    """Autoregressively build decoder inputs from a supplied SATB prefix."""
    if num_steps < 0:
        raise ValueError("num_steps must be non-negative")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if model.max_len < 2:
        raise ValueError("model.max_len must be at least 2 for continuation")

    context = [_as_chord(beat) for beat in seed_beats]
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    steps: list[StepInput] = []
    uncertainty_rows: list[dict] = []
    try:
        with torch.no_grad():
            for _ in range(num_steps):
                tokens = _context_tensor(context, model, device)
                logits, attention = model(tokens)
                prediction_index = tokens.shape[1] - 1
                step_input, breakdown = _step_inputs_at(
                    logits,
                    attention,
                    prediction_index,
                    temperature,
                    top_k,
                    per_voice_top_m,
                    None,
                )
                steps.append(step_input)
                uncertainty_rows.append(breakdown)

                valid_candidates = [
                    chord
                    for chord, _ in step_input.candidates
                    if check_voice_range(chord) and check_voice_crossing(chord)
                ]
                if not valid_candidates:
                    expanded = extract_top_k_candidates(
                        _softmax_voice_probs(
                            logits,
                            0,
                            prediction_index,
                            temperature,
                        ),
                        top_k=per_voice_top_m**4,
                        per_voice_top_m=per_voice_top_m,
                    )
                    valid_candidates = [
                        chord
                        for chord, _ in expanded
                        if check_voice_range(chord) and check_voice_crossing(chord)
                    ]
                if not valid_candidates:
                    raise ValueError(
                        "model produced no hard-valid SATB candidate for continuation"
                    )
                context.append(valid_candidates[0])
    finally:
        model.train(was_training)
    return steps, uncertainty_rows


def _encode_chorale(beats: list[dict]) -> Tensor:
    return torch.tensor(
        [
            [midi_to_token(_as_chord(beat)[voice]) for voice in VOICES]
            for beat in beats
        ],
        dtype=torch.long,
    )


def _make_batch(
    sequences: list[Tensor],
    device: torch.device,
) -> tuple[Tensor, Tensor]:
    max_length = min(max(sequence.shape[0] for sequence in sequences), 256)
    batch_size = len(sequences)
    inputs = torch.zeros((batch_size, max_length, len(VOICES)), dtype=torch.long)
    targets = torch.zeros_like(inputs)
    for row, sequence in enumerate(sequences):
        sequence = sequence[:max_length]
        length = sequence.shape[0]
        targets[row, :length] = sequence
        if length > 1:
            inputs[row, 1:length] = sequence[:-1]
    return inputs.to(device), targets.to(device)


def _batch_metrics(
    model: SATBTransformer,
    sequences: list[Tensor],
    device: torch.device,
) -> tuple[Tensor, int, int]:
    inputs, targets = _make_batch(sequences, device)
    logits, _ = model(inputs)
    losses = [
        F.cross_entropy(
            logits[voice].reshape(-1, model.vocab_size),
            targets[:, :, voice_index].reshape(-1),
            ignore_index=PAD,
        )
        for voice_index, voice in enumerate(VOICES)
    ]
    loss = sum(losses)
    correct = 0
    total = 0
    for voice_index, voice in enumerate(VOICES):
        valid = targets[:, :, voice_index] != PAD
        correct += int(
            ((logits[voice].argmax(dim=-1) == targets[:, :, voice_index]) & valid)
            .sum()
            .item()
        )
        total += int(valid.sum().item())
    return loss, correct, total


def _run_epoch(
    model: SATBTransformer,
    sequences: list[Tensor],
    batch_size: int,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
) -> tuple[float, float]:
    training = optimizer is not None
    model.train(training)
    order = (
        torch.randperm(len(sequences)).tolist()
        if training
        else list(range(len(sequences)))
    )
    total_loss = 0.0
    batches = 0
    correct = 0
    token_count = 0
    for start in range(0, len(order), batch_size):
        batch = [sequences[index] for index in order[start : start + batch_size]]
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            loss, batch_correct, batch_tokens = _batch_metrics(model, batch, device)
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
        total_loss += float(loss.detach().item())
        batches += 1
        correct += batch_correct
        token_count += batch_tokens
    return total_loss / max(batches, 1), correct / max(token_count, 1)


def train_satb_model(
    train_start: int = 0,
    train_limit: int = 200,
    val_start: int = 200,
    val_limit: int = 25,
    epochs: int = 20,
    patience: int = 5,
    batch_size: int = 16,
    lr: float = 1e-3,
    seed: int = 42,
    checkpoint_path: Path | None = None,
) -> dict:
    """Train and checkpoint the causal SATB model using corpus index splits."""
    if epochs < 1 or patience < 1 or batch_size < 1 or lr <= 0:
        raise ValueError("epochs, patience, batch_size, and lr must be positive")
    random.seed(seed)
    torch.manual_seed(seed)
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(min(previous_threads, 4))

    train_chorales = load_bach_chorales(limit=train_limit, start=train_start)
    val_chorales = load_bach_chorales(limit=val_limit, start=val_start)
    train_sequences = [_encode_chorale(beats) for _, beats in train_chorales if beats]
    val_sequences = [_encode_chorale(beats) for _, beats in val_chorales if beats]
    if not train_sequences:
        torch.set_num_threads(previous_threads)
        raise ValueError("training split contains no non-empty chorales")
    if not val_sequences:
        torch.set_num_threads(previous_threads)
        raise ValueError("validation split contains no non-empty chorales")

    model = SATBTransformer()
    device = torch.device("cpu")
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

    final_metrics: dict[str, float] = {}
    try:
        best_val_loss = math.inf
        best_epoch = 0
        best_val_acc = 0.0
        best_train_loss = 0.0
        best_state_dict: dict[str, Tensor] | None = None
        epochs_without_improvement = 0
        final_epoch = 0
        for epoch in range(1, epochs + 1):
            final_epoch = epoch
            train_loss, _ = _run_epoch(
                model,
                train_sequences,
                batch_size,
                device,
                optimizer,
            )
            val_loss, val_accuracy = _run_epoch(
                model,
                val_sequences,
                batch_size,
                device,
                optimizer=None,
            )
            improved = val_loss < best_val_loss
            if improved:
                best_val_loss = val_loss
                best_epoch = epoch
                best_val_acc = val_accuracy
                best_train_loss = train_loss
                best_state_dict = copy.deepcopy(model.state_dict())
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1
            print(
                f"epoch {epoch:02d}/{epochs}: "
                f"train_loss={train_loss:.4f} "
                f"val_loss={val_loss:.4f} "
                f"val_accuracy={val_accuracy:.4f}"
                f"{' (best)' if improved else ''}"
            )
            final_metrics = {
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_accuracy": val_accuracy,
            }
            if epochs_without_improvement >= patience:
                break

        if best_state_dict is None:
            raise RuntimeError("training did not produce a finite validation checkpoint")
        model.load_state_dict(best_state_dict)
        destination = checkpoint_path or DEFAULT_CHECKPOINT
        destination.parent.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            "state_dict": model.state_dict(),
            "config": model.config(),
            "best_epoch": best_epoch,
            "best_train_loss": best_train_loss,
            "best_val_loss": best_val_loss,
            "best_val_acc": best_val_acc,
            "final_epoch": final_epoch,
            "split_indices": {
                "train": [train_start, train_start + train_limit],
                "val": [val_start, val_start + val_limit],
                "unseen": [val_start + val_limit, None],
            },
        }
        torch.save(checkpoint, destination)
    finally:
        torch.set_num_threads(previous_threads)

    final_metrics.update(
        {
            "train_loss": best_train_loss,
            "val_loss": best_val_loss,
            "val_accuracy": best_val_acc,
            "best_epoch": float(best_epoch),
            "best_train_loss": best_train_loss,
            "best_val_loss": best_val_loss,
            "best_val_acc": best_val_acc,
            "final_epoch": float(final_epoch),
        }
    )
    final_metrics["train_chorales"] = float(len(train_sequences))
    final_metrics["val_chorales"] = float(len(val_sequences))
    final_metrics["checkpoint"] = str(destination)
    return final_metrics


def load_satb_model(
    checkpoint_path: Path | None = None,
    device: str = "cpu",
) -> SATBTransformer:
    """Load a trained SATB Transformer checkpoint onto the requested device."""
    source = checkpoint_path or DEFAULT_CHECKPOINT
    if not source.exists():
        raise FileNotFoundError(f"SATB model checkpoint not found: {source}")
    checkpoint = torch.load(source, map_location=device, weights_only=True)
    model = SATBTransformer(**checkpoint["config"])
    model.load_state_dict(checkpoint["state_dict"])
    model.to(torch.device(device))
    model.eval()
    return model


def _smoke_test(checkpoint_path: Path | None = None) -> None:
    model = load_satb_model(checkpoint_path)
    test_chorales = load_bach_chorales(limit=1, start=225)
    if not test_chorales:
        raise ValueError("no unseen chorale was found at corpus index 225")
    title, beats = test_chorales[0]
    steps, uncertainty_rows = build_teacher_forced_steps(model, beats)

    print(f"Unseen chorale #225: {title}")
    print(
        f"{'mode':<16} {'feasible':<10} {'total_nll':>12} "
        f"{'soft_violations':>16} {'mean_uncertainty':>18}"
    )
    for mode in ("always_relaxed", "strict", "fixed_soft", "scheduled", "adaptive"):
        result = decode_sequence(steps, mode=mode)
        mean_uncertainty = (
            sum(float(item["uncertainty"]) for item in uncertainty_rows)
            / max(len(uncertainty_rows), 1)
        )
        print(
            f"{mode:<16} {str(result['feasible']):<10} "
            f"{result['total_nll']:>12.4f} "
            f"{result['total_soft_violations']:>16} "
            f"{mean_uncertainty:>18.4f}"
        )


def main() -> None:
    """Run training and/or the held-out chorale smoke test."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true", help="train and save the model")
    parser.add_argument("--epochs", type=int, default=20, help="training epochs")
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="evaluate all decoder modes on unseen chorale #225",
    )
    args = parser.parse_args()
    if args.train:
        train_satb_model(epochs=args.epochs)
    if args.smoke_test:
        _smoke_test()
    if not args.train and not args.smoke_test:
        parser.print_help()


if __name__ == "__main__":
    main()