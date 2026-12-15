"""Measure how accurately the SATB Transformer predicts Bach's next chord.

Reports, on a held-out split (default: the 50 test chorales, indices 225-274):

* token accuracy: argmax prediction equals Bach's note, pooled over all four
  voices (the same rule the training loop uses for its validation accuracy)
* per-voice token accuracy (S, A, T, B)
* top-N token accuracy: Bach's note is among the N most probable for its voice
* exact chord accuracy: all four voices correct at the same step
* candidate recall@K: Bach's whole chord is among the K joint candidates the
  decoder is allowed to choose from (built exactly like the decoder's input)
* cross-entropy and perplexity per voice token

Run from ``backend/``::

    python -m experiments.evaluate_accuracy
    python -m experiments.evaluate_accuracy --start 200 --limit 25   # validation split
"""

import argparse
import json
import math
from pathlib import Path

import torch
from torch import Tensor

from core.data.chorale_loader import load_bach_chorales
from core.model.music_model import (
    DEFAULT_CHECKPOINT,
    PAD,
    VOICES,
    SATBTransformer,
    _encode_chorale,
    _make_batch,
    extract_top_k_candidates,
    load_satb_model,
    token_to_midi,
)


OUTPUT_DIR = Path(__file__).parent / "outputs"


def evaluate_sequences(
    model: SATBTransformer,
    sequences: list[Tensor],
    top_n: int = 3,
    top_k: int = 48,
    per_voice_top_m: int = 4,
) -> dict:
    """Score next-chord predictions for token sequences of shape (steps, 4)."""
    if top_n < 1:
        raise ValueError("top_n must be positive")
    device = torch.device("cpu")
    was_training = model.training
    model.eval()

    voice_correct = {voice: 0 for voice in VOICES}
    voice_total = {voice: 0 for voice in VOICES}
    top_n_correct = 0
    nll_sum = 0.0
    chord_correct = 0
    candidate_hits = 0
    chord_total = 0

    try:
        with torch.no_grad():
            for sequence in sequences:
                sequence = sequence[: model.max_len]
                if sequence.shape[0] == 0:
                    continue
                inputs, targets = _make_batch([sequence], device)
                logits, _ = model(inputs)
                for step in range(sequence.shape[0]):
                    voice_probs = {
                        voice: torch.softmax(logits[voice][0, step], dim=-1)
                        for voice in VOICES
                    }
                    truth_tokens = {
                        voice: int(targets[0, step, index])
                        for index, voice in enumerate(VOICES)
                    }
                    if any(token == PAD for token in truth_tokens.values()):
                        continue
                    all_voices_correct = True
                    for voice in VOICES:
                        probabilities = voice_probs[voice]
                        truth = truth_tokens[voice]
                        correct = int(probabilities.argmax()) == truth
                        voice_correct[voice] += int(correct)
                        voice_total[voice] += 1
                        all_voices_correct &= correct
                        count = min(top_n, probabilities.numel())
                        top_n_correct += int(
                            truth in probabilities.topk(count).indices.tolist()
                        )
                        nll_sum -= math.log(max(float(probabilities[truth]), 1e-12))
                    chord_correct += int(all_voices_correct)
                    chord_total += 1

                    truth_chord = {
                        voice: token_to_midi(token)
                        for voice, token in truth_tokens.items()
                    }
                    candidates = extract_top_k_candidates(
                        voice_probs,
                        top_k=top_k,
                        per_voice_top_m=per_voice_top_m,
                    )
                    candidate_hits += int(
                        any(chord == truth_chord for chord, _ in candidates)
                    )
    finally:
        model.train(was_training)

    token_total = sum(voice_total.values())
    token_correct = sum(voice_correct.values())
    cross_entropy = nll_sum / token_total if token_total else None
    return {
        "num_sequences": len(sequences),
        "num_steps": chord_total,
        "num_voice_tokens": token_total,
        "token_accuracy": token_correct / token_total if token_total else None,
        "per_voice_accuracy": {
            voice: voice_correct[voice] / voice_total[voice] if voice_total[voice] else None
            for voice in VOICES
        },
        "top_n": top_n,
        "top_n_token_accuracy": top_n_correct / token_total if token_total else None,
        "exact_chord_accuracy": chord_correct / chord_total if chord_total else None,
        "candidate_top_k": top_k,
        "candidate_per_voice_top_m": per_voice_top_m,
        "candidate_recall": candidate_hits / chord_total if chord_total else None,
        "cross_entropy_per_voice_token": cross_entropy,
        "perplexity_per_voice": math.exp(cross_entropy) if cross_entropy is not None else None,
        "chance_token_accuracy": 1.0 / (model.vocab_size - 1),
    }


def evaluate_accuracy(
    start: int = 225,
    limit: int = 50,
    checkpoint_path: Path | None = None,
    top_n: int = 3,
    write_output: bool = True,
) -> dict:
    """Load the checkpoint, score a corpus split, print and save the metrics."""
    model = load_satb_model(checkpoint_path or DEFAULT_CHECKPOINT, device="cpu")
    chorales = load_bach_chorales(limit=limit, start=start)
    sequences = [_encode_chorale(beats) for _, beats in chorales]
    metrics = evaluate_sequences(model, sequences, top_n=top_n)
    metrics["split"] = {"start": start, "limit": limit, "chorales_loaded": len(chorales)}

    print(f"Chorales {start}-{start + len(chorales) - 1} "
          f"({metrics['num_steps']} steps, {metrics['num_voice_tokens']} voice tokens)")
    print(f"  token accuracy          {metrics['token_accuracy']:.2%}  "
          f"(chance {metrics['chance_token_accuracy']:.2%})")
    for voice, value in metrics["per_voice_accuracy"].items():
        print(f"    {voice}                     {value:.2%}")
    print(f"  top-{top_n} token accuracy    {metrics['top_n_token_accuracy']:.2%}")
    print(f"  exact chord accuracy    {metrics['exact_chord_accuracy']:.2%}")
    print(f"  candidate recall@{metrics['candidate_top_k']}     {metrics['candidate_recall']:.2%}")
    print(f"  perplexity per voice    {metrics['perplexity_per_voice']:.2f}")

    if write_output:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        path = OUTPUT_DIR / "model_accuracy.json"
        path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print(f"Saved {path}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", type=int, default=225, help="first corpus index (default: test split)")
    parser.add_argument("--limit", type=int, default=50, help="number of chorales")
    parser.add_argument("--top-n", type=int, default=3, help="N for top-N token accuracy")
    parser.add_argument("--checkpoint", type=Path, default=None)
    args = parser.parse_args()
    evaluate_accuracy(
        start=args.start,
        limit=args.limit,
        checkpoint_path=args.checkpoint,
        top_n=args.top_n,
    )


if __name__ == "__main__":
    main()
