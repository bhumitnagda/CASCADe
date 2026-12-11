import math
from dataclasses import dataclass

from .state_rules import (
    check_voice_range,
    check_voice_crossing,
    check_upper_spacing,
    check_chord_membership,
)
from .transition_rules import (
    check_parallel_fifths,
    check_parallel_octaves,
    check_exposed_fifths_octaves,
    check_melodic_leap_limit,
    check_dissonance_resolution,
)


SOFT_WEIGHTS = {
    "parallel_fifths": 10.0,
    "parallel_octaves": 10.0,
    "exposed_fifths_octaves": 6.0,
    "melodic_leap_limit": 5.0,
    "dissonance_resolution": 8.0,
    "upper_spacing": 4.0,
}


@dataclass
class EvalResult:
    cost: float
    hard_violations: list[str]
    soft_violations: list[str]


def scheduled_scale(step: int) -> float:
    return 1.0 if step % 4 in (0, 1) else 0.3


def active_scale(
    mode: str,
    step: int,
    uncertainty: float = 1.0,
    adaptive_tau: float | None = None,
    adaptive_k: float = 10.0,
    adaptive_min_scale: float = 0.05,
) -> float:
    if mode == "strict":
        return math.inf
    if mode == "fixed_soft":
        return 1.0
    if mode == "always_relaxed":
        return 0.0
    if mode == "scheduled":
        return scheduled_scale(step)
    if mode == "adaptive":
        if adaptive_tau is not None:
            if not 0.0 <= adaptive_min_scale <= 1.0:
                raise ValueError("adaptive_min_scale must be in [0.0, 1.0]")
            logit = adaptive_k * (uncertainty - adaptive_tau)
            if logit >= 0:
                sigmoid = 1.0 / (1.0 + math.exp(-logit))
            else:
                exp_logit = math.exp(logit)
                sigmoid = exp_logit / (1.0 + exp_logit)
            return adaptive_min_scale + (1.0 - adaptive_min_scale) * sigmoid
        return max(0.2, min(1.0, uncertainty))
    raise ValueError(f"Unrecognized mode: {mode}")


def evaluate_initial_state(
    chord: dict[str, int],
    mode: str,
    scale: float,
    penalty_weight: float = 1.0,
) -> EvalResult:
    valid_modes = {"strict", "fixed_soft", "scheduled", "adaptive", "always_relaxed"}
    if mode not in valid_modes:
        raise ValueError(f"Unrecognized mode: {mode}")

    soft_v = []
    if not check_upper_spacing(chord):
        soft_v.append("upper_spacing")

    if mode == "strict":
        cost = math.inf if soft_v else 0.0
    elif mode == "always_relaxed":
        cost = 0.0
    else:
        cost = penalty_weight * sum(SOFT_WEIGHTS[v] * scale for v in soft_v)
    return EvalResult(cost=cost, hard_violations=[], soft_violations=soft_v)


def evaluate_step(
    chord1: dict[str, int],
    chord2: dict[str, int],
    mode: str,
    uncertainty: float = 1.0,
    chord_ctx: dict | None = None,
    penalty_weight: float = 1.0,
    scale: float | None = None,
    adaptive_tau: float | None = None,
    adaptive_k: float = 10.0,
    adaptive_min_scale: float = 0.05,
) -> EvalResult:
    valid_modes = {"strict", "fixed_soft", "scheduled", "adaptive", "always_relaxed"}
    if mode not in valid_modes:
        raise ValueError(f"Unrecognized mode: {mode}")

    ctx = chord_ctx or {}

    hard_v = []
    if not check_voice_range(chord2):
        hard_v.append("voice_range")
    if not check_voice_crossing(chord2):
        hard_v.append("voice_crossing")
    if "allowed_pcs" in ctx and not check_chord_membership(
        chord2,
        ctx["allowed_pcs"],
        ctx["third_pc"],
        ctx.get("leading_tone_pc"),
        ctx.get("seventh_pc"),
    ):
        hard_v.append("chord_membership")

    if hard_v:
        return EvalResult(
            cost=math.inf,
            hard_violations=hard_v,
            soft_violations=[],
        )

    soft_v = []
    if not check_upper_spacing(chord2):
        soft_v.append("upper_spacing")
    if not check_parallel_fifths(chord1, chord2):
        soft_v.append("parallel_fifths")
    if not check_parallel_octaves(chord1, chord2):
        soft_v.append("parallel_octaves")
    if not check_exposed_fifths_octaves(chord1, chord2):
        soft_v.append("exposed_fifths_octaves")
    if not check_melodic_leap_limit(chord1, chord2, ctx.get("aug2_pairs")):
        soft_v.append("melodic_leap_limit")
    if not check_dissonance_resolution(chord1, chord2, ctx.get("dissonant_voice")):
        soft_v.append("dissonance_resolution")

    if mode == "strict":
        cost = math.inf if soft_v else 0.0
    elif mode == "always_relaxed":
        cost = 0.0
    else:
        if scale is None:
            if mode == "fixed_soft":
                scale = 1.0
            elif mode == "scheduled":
                scale = uncertainty
            else:
                scale = active_scale(
                    mode,
                    step=0,
                    uncertainty=uncertainty,
                    adaptive_tau=adaptive_tau,
                    adaptive_k=adaptive_k,
                    adaptive_min_scale=adaptive_min_scale,
                )
        cost = penalty_weight * sum(SOFT_WEIGHTS[v] * scale for v in soft_v)

    return EvalResult(cost=cost, hard_violations=[], soft_violations=soft_v)