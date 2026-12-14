"""Zero-dependency utilities for coding-agent tool feedback, parsing, and paired evaluation."""

from .eval_gate import (
    ArmReport,
    GateDecision,
    TaskOutcome,
    evaluate_policy_update,
    exact_mcnemar_two_sided,
)
from .feedback import EditRejection, EditTracker, diagnose_edit_rejection
from .tool_parser import ParsedToolCall, parse_tool_calls

__all__ = [
    "ArmReport",
    "EditRejection",
    "EditTracker",
    "GateDecision",
    "ParsedToolCall",
    "TaskOutcome",
    "diagnose_edit_rejection",
    "evaluate_policy_update",
    "exact_mcnemar_two_sided",
    "parse_tool_calls",
]
