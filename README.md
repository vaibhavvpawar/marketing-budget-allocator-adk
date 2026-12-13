# Campaign Budget Allocation Agent (Google ADK)

Solution for **HackerRank Orchestrate - December 2026 ("Are the Campaigns Working?")** built with **Google ADK (`google-adk==2.16.1`)**, **Python 3.14**, and **`uv`**.

See [`problem_statement.md`](./problem_statement.md) for the challenge specification, [`code/evaluation/evaluation.md`](./code/evaluation/evaluation.md) for the **500/500 PASS** audit report, and [`code/evaluation/usage_report.md`](./code/evaluation/usage_report.md) for token and cost telemetry.

---

## Architecture

- **[`code/campaign_agent/db.py`](./code/campaign_agent/db.py)**: Read-only SQLite + campaign brief loader enforcing strict `as_of` temporal filtering (`delivery_date <= as_of`, `reported_on <= as_of`, `effective_on <= as_of`, latest snapshot per `(delivery_id, event/metric)`).
- **[`code/campaign_agent/calculator.py`](./code/campaign_agent/calculator.py)**: Deterministic metric engine computing `cost_per_outcome`, `max_confirmed_outcomes`, and `net_value` (including full-budget reservation projections), secondary limit checks (`<=` / `>=`), shared cross-ad caps, indivisible single-block bookings, effective spend caps, A/B test arm summaries, and video segment engagement rates.
- **[`code/campaign_agent/tools.py`](./code/campaign_agent/tools.py)**: ADK `FunctionTool`s (`get_campaign_context`, `compute_metric_summary`, `inspect_creative_media` for multimodal `.jpg`/`.mp4` inspection with persistent disk caching in `media_cache.json`).
- **[`code/campaign_agent/guardrails.py`](./code/campaign_agent/guardrails.py)**: ADK `BasePlugin` guardrails (`CampaignGuardrailPlugin`, `UsageTrackingPlugin`, `RateLimitPlugin`) enforcing temporal cutoff compliance, eligible/campaign-only allocations, secondary-limit protection, shared/scope/ad caps, budget reconciliation, metric fidelity, and `source_id` citation grounding.
- **[`code/campaign_agent/agent.py`](./code/campaign_agent/agent.py)**: Google ADK `LlmAgent` (`root_agent`) supporting both Gemini models (`gemini-3.5-flash` / `gemini-4-neon`) and OpenAI-compatible local gateway endpoints (`LiteLlm` via `OPENAI_API_BASE`, `OPENAI_API_KEY`, `LOCAL_LLM_MODEL`) with `CampaignPlanOutput` validation and `ReflectAndRetryToolPlugin`.
- **[`code/campaign_agent/schemas.py`](./code/campaign_agent/schemas.py)**: Pydantic v2 output schema and compact UTF-8/LF CSV serializer matching `dataset/output.csv`.
- **[`code/evaluation/main.py`](./code/evaluation/main.py)**: Two-tier evaluator (Google ADK `EvalSet`/`EvalConfig` trajectory checks + full deterministic Evidence/Reasoning/Decision auditor) generating `code/evaluation/evaluation.md` and `code/evaluation/usage_report.md`.

---

## Setup

From the repository root:

1. Copy the environment template and configure your API credentials (Gemini or OpenAI-compatible local gateway):

   ```bash
   cp code/campaign_agent/.env.example code/campaign_agent/.env
   ```

2. Sync the Python 3.14 virtual environment with `uv`:

   ```bash
   uv --project code sync
   ```

---

## Commands

Run unit and guardrail tests:

```bash
uv --project code run pytest code/tests
```

Run calibration on the 37 sample requests:

```bash
uv --project code run python code/main.py --sample
uv --project code run python code/evaluation/main.py --sample
```

Reproduce the full 500-request `output.csv` at the repository root and generate evaluation and usage reports:

```bash
uv --project code run python code/main.py
uv --project code run python code/evaluation/main.py
```

For interrupted runs, pass `--resume` or `--only-missing` to `code/main.py` to reuse completed traces in `code/evaluation/traces/`.

---

## Notes on Comparisons, Evaluation, and Nondeterminism

- **Comparisons**: Completed A/B tests (`ab_tests.sqlite`) visible by `as_of` are aggregated per arm with spend, outcomes, and secondary limits, flagging confounded vs. isolated elements. Proposed follow-up tests include arms, varied/held-fixed elements, decision rules, and budget/deadline feasibility when specified.
- **Evaluator**: Audits every scored `case_id` across **Evidence** (required context/metrics tool calls, cutoff compliance, grounded `source_id`s), **Reasoning** (exact metric/status/A/B parity against SQLite ground truth), and **Decision** (eligibility, secondary limits, caps, and budget reconciliation).
- **Nondeterminism**: LLM generation uses `temperature=0.1` and deterministic SQLite/math tools so numeric allocations and metric calculations are reproducible; prose rationales and creative phrasing may vary slightly across runs.
