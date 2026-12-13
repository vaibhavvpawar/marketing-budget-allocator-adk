# Campaign Budget Allocation Agent (Google ADK)

Solution for **HackerRank Orchestrate - December 2026 ("Are the Campaigns Working?")** built with **Google ADK (`google-adk==2.16.1`)**, **Python 3.14**, and **`uv`**.

## Architecture

- **`campaign_agent/db.py`**: Read-only SQLite + campaign brief loader enforcing strict `as_of` temporal filtering (`delivery_date <= as_of`, `reported_on <= as_of`, `effective_on <= as_of`, latest snapshot per `(delivery_id, event/metric)`).
- **`campaign_agent/calculator.py`**: Deterministic metric engine computing `cost_per_outcome`, `max_confirmed_outcomes`, and `net_value` (including full-budget reservation projections), secondary limit checks (`<=` / `>=`), effective spend caps, A/B test arm summaries, and video segment engagement rates.
- **`campaign_agent/tools.py`**: ADK `FunctionTool`s (`get_campaign_context`, `compute_metric_summary`, `inspect_creative_media` for multimodal `.jpg`/`.mp4` inspection via `google-genai` with caching).
- **`campaign_agent/guardrails.py`**: ADK `BasePlugin` guardrails (`CampaignGuardrailPlugin` & `UsageTrackingPlugin`) enforcing temporal cutoff compliance, eligible/campaign-only allocations, secondary-limit protection, budget/cap reconciliation, and `source_id` citation grounding, plus per-call token telemetry.
- **`campaign_agent/agent.py`**: Google ADK `LlmAgent` (`root_agent`) supporting both Gemini models (`gemini-3.5-flash` / `gemini-4-neon`) and OpenAI-compatible local gateway endpoints (`LiteLlm` via `OPENAI_API_BASE`, `OPENAI_API_KEY`, `LOCAL_LLM_MODEL`) with `CampaignPlanOutput` validation and `ReflectAndRetryToolPlugin`.
- **`evaluation/main.py`**: Two-tier evaluator (Google ADK `EvalSet`/`EvalConfig` trajectory checks + full deterministic Evidence/Reasoning/Decision auditor) generating `evaluation/evaluation.md` and `evaluation/usage_report.md`.

## Setup

From the repository root (with `code/campaign_agent/.env` containing your Gemini API configuration):

```bash
uv --project code sync
```

## Commands

Run unit tests:

```bash
uv --project code run pytest code/tests
```

Run calibration on the 37 sample requests:

```bash
python code/main.py --sample
python code/evaluation/main.py --sample
```

Reproduce the full 500-request `output.csv` at the repository root and generate evaluation/usage reports:

```bash
uv --project code run python code/main.py
uv --project code run python code/evaluation/main.py
```

For interrupted runs, pass `--resume` or `--only-missing` to `code/main.py` to reuse completed traces in `code/evaluation/traces/`.

## Notes on Comparisons, Evaluation, and Nondeterminism

- **Comparisons**: Completed A/B tests (`ab_tests.sqlite`) visible by `as_of` are aggregated per arm with spend, outcomes, and secondary limits, flagging confounded vs. isolated elements. Proposed follow-up tests include arms, varied/held-fixed elements, decision rules, and budget/deadline feasibility when specified.
- **Evaluator**: Audits every scored `case_id` across **Evidence** (required context/metrics tool calls, cutoff compliance, grounded `source_id`s), **Reasoning** (exact metric/status/A/B parity against SQLite ground truth), and **Decision** (eligibility, secondary limits, caps, and budget reconciliation).
- **Nondeterminism**: LLM generation uses `temperature=0.1` and deterministic SQLite/math tools so numeric allocations and metric calculations are reproducible; prose rationales and creative phrasing may vary slightly across runs.
