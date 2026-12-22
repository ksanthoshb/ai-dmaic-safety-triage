# Project Constitution: AI-Assisted Safety Defect Triage (DMAIC + PMP)

## Mission
Build a production-grade, portfolio-ready AI Transformation case study combining
Lean Six Sigma (DMAIC), PMP delivery governance, and hybrid AI engineering on
public U.S. DOT NHTSA vehicle safety data. Every artifact must serve two audiences:
1. Executive / Recruiter (plain English, visual Mermaid/PNG diagrams, quantified ROI)
2. Technical / LSSBB / PMP Lead (auditable code, MSA, FMEA, SPC, CI eval gates)

## Verified Official Data Sources
- Complaints ZIP: https://static.nhtsa.gov/odi/ffdd/cmpl/FLAT_CMPL.zip
- Complaints Dict: https://static.nhtsa.gov/odi/ffdd/cmpl/CMPL.txt
- Recalls ZIP (post-2010): https://static.nhtsa.gov/odi/ffdd/rcl/FLAT_RCL_POST_2010.zip
- Recalls Dict: https://static.nhtsa.gov/odi/ffdd/rcl/RCL.txt

## Hard Engineering & Data Hygiene Rules
- NEVER hardcode column indices for FLAT_CMPL or FLAT_RCL_POST_2010; always parse
  column names and count dynamically from CMPL.txt and RCL.txt and assert exact match.
  (NHTSA periodically adds fields—e.g., May 2025 DO_NOT_DRIVE/PARK_OUTSIDE in recalls;
  April 30, 2026 Fields 50-51 in complaints.)
- Always deduplicate complaints on `ODINO` (aggregate multi-component rows cleanly).
- Always flag placeholder `YEARTXT == "9999"` and invalid dates in data audit reports.
- NEVER commit files inside `data/`, `.tmp/`, or `.env` (must stay in `.gitignore`).
- Keep temporary/cache files inside `.tmp/` inside the repo root on D:\ (never C:\).
- NEVER fabricate metrics, sample labels, recall dates, or ROI numbers. Every number
  cited in Markdown docs must originate from a script output saved to `data/processed/`
  or `evals/`.
- Ground-truth `evals/golden_set.jsonl` is human-labeled ONLY. Never auto-label it.

## AI Architecture & Cost Rules
- Hybrid design: deterministic fast-path rules first -> LLM structured JSON only for
  ambiguous/unflagged narratives -> Pydantic schema validation -> HITL review queue.
- Primary LLM: `claude-haiku-5-5` (configurable via env var `TRIAGE_MODEL`).
- Optional escalation tier: `claude-sonnet-5-6` (configurable via `ESCALATION_MODEL`).
- Asymmetric risk principle: missing a true safety hazard (false negative) is more
  costly than routing an extra record to human review (false positive).

## Visual & Diagram Standards
- Use native GitHub Mermaid syntax (`flowchart`, `sequenceDiagram`, `stateDiagram-v2`,
  `gantt`) in Markdown; keep diagrams under ~50 nodes, quote labels with parentheses,
  and avoid hardcoded colors inside Mermaid so dark/light mode both stay readable.
- For exported Matplotlib PNG charts in `assets/charts/`, use this executive palette:
  Background `#F6F2EA` (warm paper), Text/Ink `#1F2421`, Primary Good `#557A3E`
  (moss olive), Alert/Hazard `#C8553D` (burnt terracotta), Neutral muted `#8C857B`.
  No default blue bars, no chart junk, always include titles, units, and data dates.

## Commands (PowerShell)
- Virtual env: `.venv\Scripts\Activate.ps1`
- Ingest: `python src/ingest.py`
- Audit: `python src/data_audit.py`
- Eval suite: `pytest evals/test_triage_eval.py -v`
