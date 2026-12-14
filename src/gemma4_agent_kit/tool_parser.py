"""Resilient parser for Gemma-style and fenced tool calls with safe non-JSON fallback."""

from __future__ import annotations

from dataclasses import dataclass
import json
import re


_GEMMA_CALL_RE = re.compile(
    r"<tool_call>\s*call:(?P<name>[A-Za-z_][A-Za-z0-9_.-]*)\s*(?P<body>\{.*?\})\s*</tool_call>",
    re.DOTALL,
)
_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_UNQUOTED_KEY_RE = re.compile(r'([{\s,])([A-Za-z_][A-Za-z0-9_]*)\s*:')


@dataclass(frozen=True)
class ParsedToolCall:
    """Normalized tool call returned to an agent harness."""

    name: str
    arguments: dict[str, object]
    degraded: bool = False
    parse_error: str | None = None

    def to_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "arguments": self.arguments,
            "degraded": self.degraded,
            "parse_error": self.parse_error,
        }


def _normalize_gemma_delimiters(raw: str) -> str:
    """Convert Gemma <|"|> string delimiters and unquoted top-level keys into valid JSON."""
    if '<|"|>' in raw:
        parts = raw.split('<|"|>')
        rebuilt: list[str] = []
        for idx, chunk in enumerate(parts):
            if idx % 2 == 1:
                rebuilt.append(json.dumps(chunk))
            else:
                rebuilt.append(chunk)
        raw = "".join(rebuilt)
    raw = _UNQUOTED_KEY_RE.sub(r'\1"\2":', raw)
    return raw


def _decode_arguments(
    raw_body: str,
    *,
    allow_non_json: bool = True,
    max_raw_chars: int = 512,
) -> tuple[dict[str, object], bool, str | None]:
    """Decode JSON arguments, normalizing Gemma syntax or degrading safely on truncation."""
    for candidate in (raw_body, _normalize_gemma_delimiters(raw_body)):
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed, False, None
        except json.JSONDecodeError as exc:
            last_err = f"{exc.msg} (pos {exc.pos})"

    if not allow_non_json:
        raise ValueError(f"Malformed tool-call arguments: {last_err}")

    truncated = raw_body[:max_raw_chars]
    return (
        {
            "raw_arguments": truncated,
            "truncated": len(raw_body) > max_raw_chars,
        },
        True,
        last_err,
    )


def parse_tool_calls(
    text: str,
    *,
    allow_non_json: bool = True,
    max_raw_chars: int = 512,
    aliases: dict[str, str] | None = None,
) -> list[ParsedToolCall]:
    """Extract normalized tool calls from model output without crashing on malformed JSON."""
    alias_map = aliases or {}
    calls: list[ParsedToolCall] = []

    for match in _GEMMA_CALL_RE.finditer(text):
        raw_name = match.group("name").strip()
        name = alias_map.get(raw_name, raw_name)
        args, degraded, err = _decode_arguments(
            match.group("body").strip(),
            allow_non_json=allow_non_json,
            max_raw_chars=max_raw_chars,
        )
        calls.append(ParsedToolCall(name=name, arguments=args, degraded=degraded, parse_error=err))

    if calls:
        return calls

    # Handle truncated <tool_call> blocks missing their closing tag or closing brace.
    open_match = re.search(r"<tool_call>\s*call:([A-Za-z_][A-Za-z0-9_.-]*)\s*(\{.*)", text, re.DOTALL)
    if open_match:
        raw_name = open_match.group(1).strip()
        name = alias_map.get(raw_name, raw_name)
        args, degraded, err = _decode_arguments(
            open_match.group(2).strip(),
            allow_non_json=allow_non_json,
            max_raw_chars=max_raw_chars,
        )
        return [ParsedToolCall(name=name, arguments=args, degraded=degraded, parse_error=err)]

    # Fallback to fenced JSON objects containing {"name": ..., "arguments": ...}.
    for match in _JSON_FENCE_RE.finditer(text):
        body = match.group(1).strip()
        try:
            obj = json.loads(body)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("name"), str):
            raw_name = obj["name"].strip()
            name = alias_map.get(raw_name, raw_name)
            raw_args = obj.get("arguments", {})
            if isinstance(raw_args, dict):
                calls.append(ParsedToolCall(name=name, arguments=raw_args))
            elif isinstance(raw_args, str):
                args, degraded, err = _decode_arguments(
                    raw_args,
                    allow_non_json=allow_non_json,
                    max_raw_chars=max_raw_chars,
                )
                calls.append(
                    ParsedToolCall(name=name, arguments=args, degraded=degraded, parse_error=err)
                )

    return calls
