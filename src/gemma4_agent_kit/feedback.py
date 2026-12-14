"""Structured, leak-free rejection diagnostics for repository edit_file tool calls."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib


@dataclass(frozen=True)
class EditRejection:
    """Structured diagnosis for a rejected search-and-replace edit attempt."""

    code: str
    repeated_count: int
    verbatim_match_count: int
    escaping_suspect: bool
    message: str

    def to_dict(self) -> dict[str, object]:
        return {
            "code": self.code,
            "repeated_count": self.repeated_count,
            "verbatim_match_count": self.verbatim_match_count,
            "escaping_suspect": self.escaping_suspect,
            "message": self.message,
        }


def _has_escaping_suspect(target: str) -> bool:
    """Detect common double-escaped newline/tab/quote artifacts in tool arguments."""
    return any(tok in target for tok in ("\\n", "\\t", '\\"', "\\'"))


def _normalized_ws_match(file_text: str, target: str) -> bool:
    norm_file = " ".join(file_text.split())
    norm_target = " ".join(target.split())
    return bool(norm_target) and norm_target in norm_file


def _edit_fingerprint(path: str, old_text: str, new_text: str) -> str:
    payload = f"{path}\x00{old_text}\x00{new_text}".encode("utf-8", errors="replace")
    return hashlib.sha256(payload).hexdigest()[:16]


class EditTracker:
    """Tracks repeated rejected edits within an episode without storing file contents."""

    def __init__(self) -> None:
        self._rejection_counts: dict[str, int] = {}

    def record(self, path: str, old_text: str, new_text: str) -> int:
        key = _edit_fingerprint(path, old_text, new_text)
        count = self._rejection_counts.get(key, 0) + 1
        self._rejection_counts[key] = count
        return count

    def reset(self) -> None:
        self._rejection_counts.clear()


def diagnose_edit_rejection(
    *,
    path: str,
    file_text: str,
    old_text: str,
    new_text: str,
    tracker: EditTracker | None = None,
) -> EditRejection | None:
    """Return a structured rejection diagnosis, or None if the edit can be applied cleanly.

    Design invariant: rejection messages never echo source-file text; they report only
    actionable structural properties (no-op edit, repeat count, verbatim occurrence count,
    and suspected escaping artifacts).
    """
    if old_text == new_text:
        repeats = tracker.record(path, old_text, new_text) if tracker else 1
        msg = (
            f"Edit rejected on {path}: old_text and new_text are identical (no-op; "
            f"attempt #{repeats}). Inspect the target lines with read_file and provide "
            "a distinct replacement."
        )
        return EditRejection(
            code="identical_target_replacement",
            repeated_count=repeats,
            verbatim_match_count=file_text.count(old_text) if old_text else 0,
            escaping_suspect=False,
            message=msg,
        )

    if not old_text:
        repeats = tracker.record(path, old_text, new_text) if tracker else 1
        return EditRejection(
            code="empty_target",
            repeated_count=repeats,
            verbatim_match_count=0,
            escaping_suspect=False,
            message=(
                f"Edit rejected on {path}: old_text is empty (attempt #{repeats}). "
                "Supply a verbatim anchor snippet from read_file."
            ),
        )

    match_count = file_text.count(old_text)
    if match_count == 1:
        return None

    repeats = tracker.record(path, old_text, new_text) if tracker else 1
    escaping = _has_escaping_suspect(old_text)

    if match_count > 1:
        msg = (
            f"Edit rejected on {path}: target matched {match_count} locations verbatim "
            f"(attempt #{repeats}). Include additional surrounding context lines to make "
            "the target unique."
        )
        return EditRejection(
            code="ambiguous_match",
            repeated_count=repeats,
            verbatim_match_count=match_count,
            escaping_suspect=escaping,
            message=msg,
        )

    hints: list[str] = [
        f"Edit rejected on {path}: target does not appear verbatim in the file "
        f"(0 matches; attempt #{repeats})."
    ]
    if repeats >= 2:
        hints.append("This exact edit was already rejected; do not retry unchanged arguments.")
    if escaping:
        hints.append(
            "Suspected escaping issue (literal \\n, \\t, or escaped quotes detected in old_text)."
        )
    elif _normalized_ws_match(file_text, old_text):
        hints.append(
            "Target matches only after collapsing whitespace; check indentation and line breaks."
        )
    hints.append("Call read_file on the relevant range before retrying.")

    return EditRejection(
        code="repeated_target_not_found" if repeats >= 2 else "target_not_found",
        repeated_count=repeats,
        verbatim_match_count=0,
        escaping_suspect=escaping,
        message=" ".join(hints),
    )
