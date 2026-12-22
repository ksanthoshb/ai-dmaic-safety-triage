# Rule: Evaluation Gate (mirrors CLAUDE.md)

## Ground truth
- `evals/golden_set.jsonl` is human-labeled ONLY. Never auto-label it. Never generate,
  infer, or "pre-fill" its labels with an LLM or with rules.
- NEVER fabricate eval metrics. Every reported precision/recall/cost figure must come
  from an eval run saved to `evals/`.

## Gate
- Run the suite with: `pytest evals/test_triage_eval.py -v`
- A change to triage rules, prompts, models, or schemas is not done until the eval
  suite passes.

## Asymmetric risk principle
- A false negative (a missed true safety hazard) costs more than a false positive (an
  extra record routed to human review).
- Gate on hazard recall first. When precision and recall trade off, prefer routing to
  HITL review over auto-clearing.

## Architecture under test
- Deterministic fast-path rules run first.
- LLM structured JSON runs only for ambiguous or unflagged narratives.
- Pydantic schema validation follows. An invalid output fails closed and goes to HITL.
- HITL review queue.
- Models: `TRIAGE_MODEL` (default `claude-haiku-5-5`); optional `ESCALATION_MODEL`
  (default `claude-sonnet-5-6`).
