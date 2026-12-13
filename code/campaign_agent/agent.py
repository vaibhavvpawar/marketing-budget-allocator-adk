"""Google ADK Campaign Budget Allocation Agent definition and runner factory."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google.adk.agents.llm_agent import LlmAgent
from google.adk.apps import App
from google.adk.models.lite_llm import LiteLlm
from google.adk.plugins import ReflectAndRetryToolPlugin
from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from .guardrails import AsyncRateLimiter, CampaignGuardrailPlugin, RateLimitPlugin, UsageTrackingPlugin
from .schemas import CampaignPlanOutput
from .tools import (
    compute_metric_summary,
    get_campaign_context,
    inspect_creative_media,
    set_media_rate_limiter,
)

_ENV_PATH = Path(__file__).resolve().parent / ".env"
if _ENV_PATH.exists():
    load_dotenv(_ENV_PATH, override=True)


def get_default_model_name() -> str:
    """Resolve the active model from environment (preferring OpenAI local gateway when configured)."""
    if os.getenv("CAMPAIGN_AGENT_MODEL"):
        return os.environ["CAMPAIGN_AGENT_MODEL"]
    if os.getenv("OPENAI_API_KEY") and not os.getenv("GOOGLE_API_KEY"):
        local_m = os.getenv("LOCAL_LLM_MODEL", "auto")
        return local_m if local_m.startswith("openai/") else f"openai/{local_m}"
    return "gemini-3.5-flash"


DEFAULT_MODEL = get_default_model_name()

SYSTEM_INSTRUCTION = """You are a senior marketing agency decision agent. Your job is to turn campaign evidence as of `as_of` into a rigorous, reconciled budget plan matching CampaignPlanOutput.

Follow this exact workflow for every request:
1. In your FIRST turn, call `get_campaign_context(case_id)` AND `compute_metric_summary(case_id)` together in parallel to load the brief, scopes, ads, deliveries, limits, A/B tests, video segments, and verified deterministic metrics.
2. Call `inspect_creative_media(ad_id, focus_question)` ONLY when visual/audio details in an image (`.jpg`) or video (`.mp4`) matter for the question and aren't already in `cached_media_summaries`. You already have `ad_copy`, `cta`, and `video_segment_metrics` in the context.

Decision & Schema Rules:
- **Strict Cutoff (`as_of`)**: Base today's allocations ONLY on evidence visible on or before `as_of`. Explain pending or post-deadline reports when relevant, but NEVER fund placements with `pending` or `unavailable` metrics or `meets_limit != true`.
- **Eligibility & Caps**: Only allocate to placements where `eligible == 1`, `ad_source == 'campaign'`, `bookable == true`, and `allocation_usd <= effective_cap_usd`. Never allocate to `peer` ads.
- **Budget Reconciliation**: `sum(allocations.allocation_usd) + unallocated_budget_usd` MUST equal `budget_usd` exactly. Omit zero-dollar allocations (`allocation_usd > 0`). Leave unsupported or over-cap funds in `unallocated_budget_usd`.
- **Special Request Rules**: Check the `question` carefully for special instructions (e.g., minimum confirmed outcomes thresholds, reservation alternatives where at most one full-budget option is chosen, shared cross-ad caps, or specific booking constraints).
- **Decision Metrics (`decision_metrics`)**: Include every campaign `(ad_variant_id, scope_id)` evaluated for the decision, copying exact `spend_usd`, `qualifying_outcomes`, `primary.value`, `secondary.value`, and `meets_limit` from `compute_metric_summary` without mixing values across `scope_id`s. Use `null` for `value`/`meets_limit` when `pending` or `unavailable`, and `0` for measured zero.
- **Creative Recommendations (`creative_recommendations`)**: Populate when the request asks for creative edits, opening-shot recommendations, copy fixes, or a new creative brief (use `ad_variant_id: null` for a net-new idea). Cite exact timestamps (e.g., `00:03–00:04`), image details, or copy lines in `reference` and the supporting `source_id` (e.g., `video-segment_02` or `ad_139`). Use `[]` if not applicable.
- **Comparisons (`comparisons`)**:
  - For completed tests in `ab_tests_summary`: set `status: "analyzed"`, use the exact `comparison_id` and `arm_id`s (`arms`), list `varied` and `held_fixed`, and write a precise `finding` covering both metrics, limit compliance, and whether elements were isolated or confounded.
  - For requested/needed future tests: set `status: "proposed"`, `comparison_id: null`, short `arms` labels, `varied`, `held_fixed`, and `decision_rule`. ONLY set `estimated_cost_usd`, `available_for_test_usd`, and `fits_budget` when the request specifies test prices/fees: `estimated_cost_usd` MUST be the TOTAL cost for BOTH arms plus any fees (never per-arm), and `available_for_test_usd` MUST equal total `unallocated_budget_usd` (never per-arm). Set `fits_deadline` ONLY when the request specifies a deadline for the test result.
  - Use `[]` if no comparisons are relevant.
- **Evidence Refs (`evidence_refs`)**: Cite exact `source_id`s from the retrieved records (`case_id`, `scope_id`, `ad_id`, `delivery_id`, `outcome-report_*`, `secondary-report_*`, `ad-limit_*`, `ab-test_*`, `video-segment_*`) with concise `detail` strings.
- **Rationale (`rationale`)**: Concise, factual explanation covering objective, budget, secondary limit, and cutoff timing.

Output Format:
When you have finished calling the tools, return ONLY a single valid JSON object matching the CampaignPlanOutput schema (with top-level keys: `allocations`, `unallocated_budget_usd`, `decision_metrics`, `creative_recommendations`, `comparisons`, `evidence_refs`, `rationale`).
"""


def _is_openai_gateway_model(model: str) -> bool:
    return model.startswith("openai/") or (
        bool(os.getenv("OPENAI_API_KEY")) and not os.getenv("GOOGLE_API_KEY") and not model.startswith("gemini-")
    )


def build_agent(model: str | None = None) -> LlmAgent:
    """Create the Campaign Budget Allocation LlmAgent (Gemini or OpenAI-compatible LiteLlm)."""
    resolved = model or get_default_model_name()
    if _is_openai_gateway_model(resolved):
        litellm_name = resolved if resolved.startswith("openai/") else f"openai/{resolved}"
        llm_model: Any = LiteLlm(
            model=litellm_name,
            api_base=os.getenv("OPENAI_API_BASE"),
            api_key=os.getenv("OPENAI_API_KEY"),
        )
        schema_json = json.dumps(CampaignPlanOutput.model_json_schema(), separators=(",", ":"))
        return LlmAgent(
            name="campaign_agent",
            model=llm_model,
            description="Marketing agency budget allocation and creative/A-B decision agent.",
            instruction=SYSTEM_INSTRUCTION + f"\nExact JSON Schema:\n{schema_json}",
            tools=[get_campaign_context, compute_metric_summary, inspect_creative_media],
            generate_content_config=types.GenerateContentConfig(temperature=0.1),
        )

    return LlmAgent(
        name="campaign_agent",
        model=resolved,
        description="Marketing agency budget allocation and creative/A-B decision agent.",
        instruction=SYSTEM_INSTRUCTION,
        tools=[get_campaign_context, compute_metric_summary, inspect_creative_media],
        output_schema=CampaignPlanOutput,
        generate_content_config=types.GenerateContentConfig(
            temperature=0.1,
            thinking_config=types.ThinkingConfig(thinking_budget=1024),
        ),
    )


root_agent = build_agent()


def create_runner(
    model: str | None = None,
    rate_limiter: AsyncRateLimiter | None = None,
) -> tuple[Runner, InMemorySessionService, UsageTrackingPlugin, CampaignGuardrailPlugin]:
    """Create an ADK App + Runner wired with guardrail, rate-limit, and telemetry plugins."""
    resolved = model or get_default_model_name()
    agent = build_agent(model=resolved)
    guardrail_plugin = CampaignGuardrailPlugin()
    usage_plugin = UsageTrackingPlugin(default_model=resolved)
    retry_plugin = ReflectAndRetryToolPlugin(max_retries=2, throw_exception_if_retry_exceeded=False)

    plugins: list[Any] = [retry_plugin, guardrail_plugin, usage_plugin]
    if rate_limiter is not None:
        plugins.insert(0, RateLimitPlugin(rate_limiter))
        set_media_rate_limiter(rate_limiter)

    app = App(
        name="campaign_agent_app",
        root_agent=agent,
        plugins=plugins,
    )
    session_service = InMemorySessionService()
    runner = Runner(app=app, session_service=session_service, auto_create_session=True)
    return runner, session_service, usage_plugin, guardrail_plugin
