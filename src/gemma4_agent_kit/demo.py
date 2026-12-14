"""Runnable offline demo exercising tool parsing, edit feedback, and regression gating."""

from __future__ import annotations

import json

from .eval_gate import TaskOutcome, evaluate_policy_update
from .feedback import EditTracker, diagnose_edit_rejection
from .tool_parser import parse_tool_calls


def run_demo() -> dict[str, object]:
    """Run deterministic offline scenarios on synthetic fixtures (no private data or GPUs)."""
    # 1. Malformed Gemma-style tool call + truncated JSON payload fallback
    gemma_output = (
        '<tool_call>call:edit_file{path:<|"|>pkg/utils.py<|"|>,'
        'old_text:<|"|>return x > 0<|"|>,new_text:<|"|>return x >= 0<|"|>}</tool_call>'
    )
    truncated_output = '<tool_call>call:edit_file{path:"pkg/utils.py",old_text:"line1\nline2'
    parsed_valid = [c.to_dict() for c in parse_tool_calls(gemma_output)]
    parsed_degraded = [c.to_dict() for c in parse_tool_calls(truncated_output)]

    # 2. Structured leak-free edit feedback diagnostics
    sample_source = "def clamp(x: int) -> int:\n    return x if x > 0 else 0\n"
    tracker = EditTracker()
    rej_noop = diagnose_edit_rejection(
        path="pkg/utils.py",
        file_text=sample_source,
        old_text="return x if x > 0 else 0",
        new_text="return x if x > 0 else 0",
        tracker=tracker,
    )
    rej_escape = diagnose_edit_rejection(
        path="pkg/utils.py",
        file_text=sample_source,
        old_text="def clamp(x: int) -> int:\\n    return x if x > 0 else 0",
        new_text="def clamp(x: int) -> int:\n    return max(0, x)",
        tracker=tracker,
    )

    # 3. Regression-gated evaluation on synthetic 6-task paired traces
    baseline = [
        TaskOutcome(f"synth-{i}", resolved=(i < 2), edits_attempted=15, edits_accepted=1)
        for i in range(6)
    ]
    # Wording-only candidate: higher edit landing rate, identical resolve set -> HOLD
    wording_only = [
        TaskOutcome(f"synth-{i}", resolved=(i < 2), edits_attempted=15, edits_accepted=5)
        for i in range(6)
    ]
    # Regressing candidate: drops one previously solved task -> ROLLBACK
    regressing = [
        TaskOutcome(f"synth-{i}", resolved=(i == 0), edits_attempted=12, edits_accepted=4)
        for i in range(6)
    ]

    return {
        "note": "Synthetic offline fixtures only; no private competition data or model weights.",
        "tool_parser": {
            "gemma_delimiters_normalized": parsed_valid,
            "truncated_payload_degraded": parsed_degraded,
        },
        "edit_feedback": {
            "noop_rejection": rej_noop.to_dict() if rej_noop else None,
            "escaping_rejection": rej_escape.to_dict() if rej_escape else None,
        },
        "regression_gate": {
            "wording_only_update": evaluate_policy_update(
                baseline,
                wording_only,
                baseline_name="baseline",
                candidate_name="feedback_wording",
            ).to_dict(),
            "regressing_update": evaluate_policy_update(
                baseline,
                regressing,
                baseline_name="baseline",
                candidate_name="regressing_adapter",
            ).to_dict(),
        },
    }


def main() -> int:
    print(json.dumps(run_demo(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
