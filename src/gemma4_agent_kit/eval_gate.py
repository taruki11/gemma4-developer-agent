"""Paired trajectory evaluator and regression-gated rollback controller."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable


@dataclass(frozen=True)
class TaskOutcome:
    """Measured outcome for one coding-agent task under a fixed budget."""

    task_id: str
    resolved: bool
    edits_attempted: int
    edits_accepted: int
    empty_patch: bool = False
    timed_out: bool = False


@dataclass(frozen=True)
class ArmReport:
    """Aggregate summary for one arm over a fixed task set."""

    name: str
    n_tasks: int
    resolved: int
    edits_attempted: int
    edits_accepted: int
    empty_patches: int
    timeouts: int

    @property
    def resolve_rate(self) -> float:
        return self.resolved / self.n_tasks if self.n_tasks else 0.0

    @property
    def edit_landing_rate(self) -> float:
        return self.edits_accepted / self.edits_attempted if self.edits_attempted else 0.0

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "n_tasks": self.n_tasks,
            "resolved": self.resolved,
            "resolve_rate": round(self.resolve_rate, 4),
            "edits_attempted": self.edits_attempted,
            "edits_accepted": self.edits_accepted,
            "edit_landing_rate": round(self.edit_landing_rate, 4),
            "empty_patches": self.empty_patches,
            "timeouts": self.timeouts,
        }


@dataclass(frozen=True)
class GateDecision:
    """Regression-gated policy-update verdict on paired trajectories."""

    verdict: str  # "ACCEPT", "ROLLBACK", or "HOLD_INSUFFICIENT_EVIDENCE"
    reason: str
    gained: int
    lost: int
    net_delta: int
    mcnemar_p: float
    baseline: ArmReport
    candidate: ArmReport

    def to_dict(self) -> dict[str, object]:
        return {
            "verdict": self.verdict,
            "reason": self.reason,
            "paired": {
                "gained": self.gained,
                "lost": self.lost,
                "net_delta": self.net_delta,
                "mcnemar_p_two_sided": round(self.mcnemar_p, 6),
            },
            "baseline": self.baseline.to_dict(),
            "candidate": self.candidate.to_dict(),
        }


def exact_mcnemar_two_sided(gained: int, lost: int) -> float:
    """Exact two-sided binomial sign test for paired binary discordant counts."""
    n = gained + lost
    if n == 0:
        return 1.0
    k = min(gained, lost)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2**n)
    return min(1.0, 2.0 * tail)


def _summarize(name: str, outcomes: list[TaskOutcome]) -> ArmReport:
    return ArmReport(
        name=name,
        n_tasks=len(outcomes),
        resolved=sum(1 for o in outcomes if o.resolved),
        edits_attempted=sum(o.edits_attempted for o in outcomes),
        edits_accepted=sum(o.edits_accepted for o in outcomes),
        empty_patches=sum(1 for o in outcomes if o.empty_patch),
        timeouts=sum(1 for o in outcomes if o.timed_out),
    )


def evaluate_policy_update(
    baseline: Iterable[TaskOutcome],
    candidate: Iterable[TaskOutcome],
    *,
    baseline_name: str = "baseline",
    candidate_name: str = "candidate",
    max_allowed_losses: int = 0,
    min_net_gain_to_accept: int = 1,
) -> GateDecision:
    """Evaluate a candidate policy update against a baseline on identical task IDs.

    Policy updates that regress on net resolved tasks or exceed max_allowed_losses
    trigger an immediate ROLLBACK. Improvements limited to intermediate metrics
    (such as edit landing rate) without higher task resolves return
    HOLD_INSUFFICIENT_EVIDENCE rather than claiming a resolve gain.
    """
    base_map = {o.task_id: o for o in baseline}
    cand_map = {o.task_id: o for o in candidate}
    if set(base_map) != set(cand_map):
        missing = sorted(set(base_map) ^ set(cand_map))
        raise ValueError(f"Paired evaluation requires identical task IDs; mismatch: {missing}")
    if not base_map:
        raise ValueError("Paired evaluation requires at least one task.")

    ordered_ids = sorted(base_map)
    base_list = [base_map[tid] for tid in ordered_ids]
    cand_list = [cand_map[tid] for tid in ordered_ids]

    gained = sum(1 for b, c in zip(base_list, cand_list) if not b.resolved and c.resolved)
    lost = sum(1 for b, c in zip(base_list, cand_list) if b.resolved and not c.resolved)
    net_delta = gained - lost
    p_val = exact_mcnemar_two_sided(gained, lost)

    base_report = _summarize(baseline_name, base_list)
    cand_report = _summarize(candidate_name, cand_list)

    if net_delta < 0 or lost > max_allowed_losses:
        verdict = "ROLLBACK"
        reason = (
            f"Candidate regressed on resolved tasks (gained={gained}, lost={lost}, "
            f"net={net_delta:+d}); rolling back to {baseline_name}."
        )
    elif net_delta >= min_net_gain_to_accept:
        verdict = "ACCEPT"
        reason = (
            f"Candidate improved resolved tasks without violating the regression cap "
            f"(gained={gained}, lost={lost}, net={net_delta:+d}, exact McNemar p={p_val:.4f})."
        )
    else:
        verdict = "HOLD_INSUFFICIENT_EVIDENCE"
        reason = (
            f"No net resolve gain (gained={gained}, lost={lost}); intermediate edit landing "
            f"moved {base_report.edit_landing_rate:.1%} -> {cand_report.edit_landing_rate:.1%}, "
            "which is logged as diagnostic only."
        )

    return GateDecision(
        verdict=verdict,
        reason=reason,
        gained=gained,
        lost=lost,
        net_delta=net_delta,
        mcnemar_p=p_val,
        baseline=base_report,
        candidate=cand_report,
    )
