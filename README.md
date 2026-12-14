# gemma4-developer-agent

[![Offline checks](https://github.com/taruki11/gemma4-developer-agent/actions/workflows/offline-checks.yml/badge.svg)](https://github.com/taruki11/gemma4-developer-agent/actions/workflows/offline-checks.yml)

**Tool-feedback diagnostics, resilient tool-call parsing, and paired regression-gated evaluation utilities for repository-level coding agents.**

This repository accompanies our engineering experiments on repository-level coding agents built on the public Kaggle *Gemma 4 Developer Agent* harness (`swegemma`). It provides a zero-dependency Python toolkit and an honest measurement protocol (`docs/MEASUREMENT.md`). Competition task data, hidden tests, model weights, and unpublished manuscripts are intentionally excluded.

---

## Core Observation

In controlled 20-task coding-agent comparisons under a fixed budget, replacing opaque `edit_file` rejections with structured, file-leak-free feedback (reporting repeated attempts, verbatim match counts, and suspected escaping issues—without leaking file contents) increased accepted edits from **6 to 26** (4.3×; edit landing rate **2.1% → 10.7%**), yet task-level resolves remained **2/20**.

Improving intermediate tool hygiene does not automatically convert into solved repository issues. That gap motivates decoupling three pieces of coding-agent infrastructure:

```text
Model Output ──► Resilient Tool Parser ──► Leak-Free Edit Feedback ──► Paired Regression Gate
                 (Gemma <|"|> & fallback)  (repeat / escape / match)   (ACCEPT / ROLLBACK / HOLD)
```

---

## What Is Included (`gemma4_agent_kit`)

Pure Python standard library (`>=3.11`), zero third-party runtime dependencies:

- **`gemma4_agent_kit.tool_parser`**: Parses Gemma-style `<tool_call>call:name{...}</tool_call>` payloads (including `<|"|>` string delimiters and unquoted keys) and fenced JSON blocks, safely degrading truncated multi-line edit payloads to a bounded `raw_arguments` fallback instead of crashing the serving loop with HTTP 500 `JSONDecodeError`.
- **`gemma4_agent_kit.feedback`**: Diagnoses rejected `edit_file` calls (`identical_target_replacement`, `repeated_target_not_found`, `ambiguous_match`, suspected escaping artifacts, whitespace mismatches) without echoing source-file contents.
- **`gemma4_agent_kit.eval_gate`**: Compares a baseline arm against a candidate update over identical task IDs under a fixed budget, computing paired gained/lost counts, exact two-sided McNemar $p$-values, and edit landing rates, returning an explicit **`ACCEPT`**, **`ROLLBACK`**, or **`HOLD_INSUFFICIENT_EVIDENCE`** verdict.
- **`docs/MEASUREMENT.md`**: Summary of the paired evaluation protocol (separate agent/scoring phases, baseline-fail / gold-pass controls, split hygiene, and honest negative-result reporting).

---

## Quickstart (30 Seconds, Offline)

```bash
pip install .
python -m gemma4_agent_kit.demo
python -m unittest discover -s tests -v
```

`python -m gemma4_agent_kit.demo` runs deterministic offline scenarios on synthetic fixtures covering delimiter normalization, truncated-payload degradation, leak-free edit diagnostics, and regression-gated rollback decisions.

---

## Engineering Notes from GPU Runs

- **Malformed tool arguments are a first-class failure mode.** Small models occasionally emit non-JSON tool arguments (`<|"|>` delimiters, unquoted keys, or truncated multi-line edits). Catching and degrading malformed payloads at the parser boundary avoids wasting session budgets on HTTP 500 server failures.
- **Long-context attention memory.** Over growing multi-turn agent transcripts on 48 GiB VRAM hardware, switching from eager attention to `sdpa` reduced peak memory usage from ~47 GiB to ~30 GiB and prevented mid-session OOM failures.
- **Narrow synthetic SFT vs. repository-level generalization.** Fine-tuning a small adapter on narrow single-function repair windows shifted behavior sharply (jumping straight to `edit_file` before reading context) without adding new repository-level resolves.

---

## Repository Layout

```text
├── .github/workflows/offline-checks.yml  # Cross-platform CI (Python 3.11 & 3.13)
├── docs/MEASUREMENT.md                   # Paired evaluation & control protocol
├── src/gemma4_agent_kit/
│   ├── tool_parser.py                    # Gemma delimiter normalization + safe fallback
│   ├── feedback.py                       # Leak-free edit_file rejection diagnostics
│   ├── eval_gate.py                      # Paired McNemar + ACCEPT/ROLLBACK/HOLD gate
│   └── demo.py                           # Deterministic offline CLI demo
└── tests/                                # Standard-library unit tests
```

---

## Scope & License

- Open-source helper code in `src/` and `tests/` is licensed under the [MIT License](LICENSE).
- Private competition tasks, hidden tests, model weights, and unpublished research drafts are not included in this repository.
- Competition reference: <https://www.kaggle.com/competitions/gemma-4-developer-agent>
