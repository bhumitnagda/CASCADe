import math
from dataclasses import dataclass

from ..rules.evaluator import (
    active_scale,
    evaluate_initial_state,
    evaluate_step,
)
from ..rules.state_rules import (
    check_chord_membership,
    check_voice_crossing,
    check_voice_range,
)


@dataclass
class StepInput:
    candidates: list[tuple[dict[str, int], float]]
    uncertainty: float = 1.0
    chord_ctx: dict | None = None


@dataclass
class BeamNode:
    """One cumulative beam state with a predecessor pointer."""

    chord: dict[str, int]
    prob: float
    nll: float
    rule_cost: float
    step_cost: float
    total_cost: float
    total_nll: float
    total_rule_cost: float
    soft_count: int
    soft_violations: list[str]
    uncertainty: float
    active_scale: float
    hard_blocked_count: int
    predecessor: int | None


def compute_nll(prob: float) -> float:
    """Compute negative log-likelihood for a candidate probability."""
    return -math.log(max(prob, 1e-12))


def _is_hard_valid(chord: dict[str, int], chord_ctx: dict | None) -> bool:
    ctx = chord_ctx or {}
    if not check_voice_range(chord) or not check_voice_crossing(chord):
        return False
    if "allowed_pcs" in ctx:
        if not check_chord_membership(
            chord,
            ctx["allowed_pcs"],
            ctx["third_pc"],
            ctx.get("leading_tone_pc"),
            ctx.get("seventh_pc"),
        ):
            return False
    return True


def _infeasible_result(mode: str, failed_step: int) -> dict:
    """Return the consistent infeasible-result schema."""
    return {
        "mode": mode,
        "feasible": False,
        "failed_step": failed_step,
        "total_cost": math.inf,
        "total_nll": math.inf,
        "total_rule_cost": math.inf,
        "total_soft_violations": 0,
        "trace": [],
    }


def decode_sequence(
    steps: list[StepInput],
    mode: str = "adaptive",
    beam_width: int = 16,
    top_k: int | None = None,
    penalty_weight: float = 1.0,
    adaptive_tau: float | None = None,
    adaptive_k: float = 10.0,
    adaptive_min_scale: float = 0.05,
) -> dict:
    valid_modes = {"always_relaxed", "strict", "fixed_soft", "scheduled", "adaptive"}
    if mode not in valid_modes:
        raise ValueError(f"Unrecognized mode: {mode}")
    if beam_width < 1:
        raise ValueError("beam_width must be at least 1")
    if top_k is not None and top_k < 1:
        raise ValueError("top_k must be at least 1")
    if not steps:
        return {
            "mode": mode,
            "feasible": True,
            "failed_step": None,
            "total_cost": 0.0,
            "total_nll": 0.0,
            "total_rule_cost": 0.0,
            "total_soft_violations": 0,
            "trace": [],
        }

    beam: list[BeamNode] = []
    beam_history: list[list[BeamNode]] = []

    for t, step in enumerate(steps):
        candidates = sorted(
            step.candidates,
            key=lambda item: item[1],
            reverse=True,
        )
        if top_k is not None:
            candidates = candidates[:top_k]

        surviving: list[tuple[dict[str, int], float]] = []
        hard_blocked_count = 0
        for chord, probability in candidates:
            if _is_hard_valid(chord, step.chord_ctx):
                surviving.append((chord, probability))
            else:
                hard_blocked_count += 1

        if not surviving:
            return _infeasible_result(mode, t)

        scale = active_scale(
            mode,
            t,
            step.uncertainty,
            adaptive_tau=adaptive_tau,
            adaptive_k=adaptive_k,
            adaptive_min_scale=adaptive_min_scale,
        )
        step_states: list[BeamNode] = []
        if t == 0:
            for chord, probability in surviving:
                nll = compute_nll(float(probability))
                initial = evaluate_initial_state(
                    chord,
                    mode,
                    scale,
                    penalty_weight=penalty_weight,
                )
                rule_cost = initial.cost
                step_cost = nll + rule_cost
                if math.isinf(step_cost):
                    continue
                state = BeamNode(
                    chord=chord,
                    prob=float(probability),
                    nll=nll,
                    rule_cost=rule_cost,
                    step_cost=step_cost,
                    total_cost=step_cost,
                    total_nll=nll,
                    total_rule_cost=rule_cost,
                    soft_count=len(initial.soft_violations),
                    soft_violations=initial.soft_violations,
                    uncertainty=step.uncertainty,
                    active_scale=scale,
                    hard_blocked_count=hard_blocked_count,
                    predecessor=None,
                )
                step_states.append(state)
        else:
            for chord, probability in surviving:
                nll = compute_nll(float(probability))
                best_state: BeamNode | None = None
                for predecessor_index, previous in enumerate(beam):
                    eval_result = evaluate_step(
                        previous.chord,
                        chord,
                        mode,
                        uncertainty=step.uncertainty,
                        chord_ctx=step.chord_ctx,
                        penalty_weight=penalty_weight,
                        scale=scale,
                        adaptive_tau=adaptive_tau,
                        adaptive_k=adaptive_k,
                        adaptive_min_scale=adaptive_min_scale,
                    )
                    rule_cost = eval_result.cost
                    step_cost = nll + rule_cost
                    total_cost = previous.total_cost + step_cost
                    if math.isinf(total_cost):
                        continue
                    if best_state is None or total_cost < best_state.total_cost:
                        best_state = BeamNode(
                            chord=chord,
                            prob=float(probability),
                            nll=nll,
                            rule_cost=rule_cost,
                            step_cost=step_cost,
                            total_cost=total_cost,
                            total_nll=previous.total_nll + nll,
                            total_rule_cost=previous.total_rule_cost + rule_cost,
                            soft_count=previous.soft_count + len(eval_result.soft_violations),
                            soft_violations=eval_result.soft_violations,
                            uncertainty=step.uncertainty,
                            active_scale=scale,
                            hard_blocked_count=hard_blocked_count,
                            predecessor=predecessor_index,
                        )
                if best_state is not None:
                    step_states.append(best_state)

        if not step_states:
            return _infeasible_result(mode, t)

        beam = sorted(
            step_states,
            key=lambda state: state.total_cost,
        )[:beam_width]
        beam_history.append(beam)

    final_state_index = min(
        range(len(beam)),
        key=lambda index: beam[index].total_cost,
    )
    final_state = beam[final_state_index]

    chain: list[BeamNode] = []
    state = beam_history[-1][final_state_index]
    for t in range(len(steps) - 1, -1, -1):
        chain.append(state)
        if t == 0:
            break
        predecessor_index = state.predecessor
        assert predecessor_index is not None
        state = beam_history[t - 1][predecessor_index]
    chain.reverse()

    assert len(chain) == len(steps)

    trace = [
        {
            "step": t,
            "chord": {
                "S": int(state.chord["S"]),
                "A": int(state.chord["A"]),
                "T": int(state.chord["T"]),
                "B": int(state.chord["B"]),
            },
            "prob": float(state.prob),
            "nll": float(state.nll),
            "uncertainty": float(state.uncertainty),
            # strict uses math.inf internally; API/JSON serialization must map it explicitly (for example, to "inf").
            "active_scale": float(state.active_scale),
            "hard_blocked_count": int(state.hard_blocked_count),
            "soft_violations": list(state.soft_violations),
            "rule_cost": float(state.rule_cost),
            "step_cost": float(state.step_cost),
        }
        for t, state in enumerate(chain)
    ]

    assert all(item["step"] == t for t, item in enumerate(trace))

    total_nll = float(sum(item["nll"] for item in trace))
    total_rule_cost = float(sum(item["rule_cost"] for item in trace))
    total_cost = float(final_state.total_cost)
    assert math.isclose(total_cost, total_nll + total_rule_cost, rel_tol=1e-9, abs_tol=1e-9)

    return {
        "mode": mode,
        "feasible": True,
        "failed_step": None,
        "total_cost": total_cost,
        "total_nll": total_nll,
        "total_rule_cost": total_rule_cost,
        "total_soft_violations": int(
            sum(len(item["soft_violations"]) for item in trace)
        ),
        "trace": trace,
    }
