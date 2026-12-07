# Scholar-Harness-RAG Project Rules

- `SPEC.md` is the authoritative engineering specification and milestone acceptance checklist for this repository. Read it before planning or modifying code.
- **Orchestration & Models**:
  - **Coordinator**: Antigravity (`gemini-4-carbon`, effort `high`). Owns architecture, milestone breakdown, task specs, code review, and benchmark verification.
  - **Subagents (Workers)**: Dispatch coding, data scripts, tests, and UI work through Orca Orchestration (`orca orchestration worker-start`) with `--agent codex --model gpt-6.1-sol --effort high`.
  - Never use shell heredocs (`<<` or `<<<`); write multiline specs/messages to files and pass `--spec-file`, `--body-file`, or `git commit -F`.
- **Budget & Security Guardrails**:
  - Total cloud API spend across the entire project must stay strictly under **300 RMB**.
  - Do **not** build code-level off-peak/budget blocking guards (`CostOffPeakGuard` removed per owner preference); instead, the Coordinator must estimate and report expected RMB cost to the owner for confirmation before running any paid cloud evaluation, while keeping local disk request caching (`LLMDiskCache`) and resume checkpoints. Use local GPU models (`BGE-M3` + `BGE-Reranker-v2-m3` + local vLLM) for daily development and smoke tests.
  - Never commit secrets, `.env` files, raw datasets, SQLite databases, or vector indexes to Git.
- **Code Style — Readability, Chinese Comments & Minimal Complete Implementation (Mandatory)**:
  - Write **simple, flat, easy-to-understand Python code** so the project owner can read every module top-to-bottom and master all implementation details.
  - Write **clear, generous Chinese comments and docstrings** (`中文文档字符串与关键步骤行内注释`) explaining each module's role, core data flow, algorithm logic (e.g., RRF, CRAG, SQL self-healing, routing, memory compression), and non-obvious lines.
  - Write **all evaluation reports, experiment summaries, and project documentation** (`eval/reports/*.md`, report templates in `eval/`, `README.md`) in clear, concise **Chinese**.
  - Keep implementations **minimal and complete**: satisfy `SPEC.md` core logic directly without over-engineering (no unnecessary `Protocol`/ABC layers, factory boilerplate, or deep indirection).
  - Omit unnecessary defensive parameter type/range checks and redundant `try/except` blocks; only catch exceptions where core business logic explicitly requires it (e.g., SQLite error -> SQL self-healing diagnostic, or download mirror fallback).
