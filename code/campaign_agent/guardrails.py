"""Google ADK Plugins for temporal, eligibility, budget, citation guardrails and token telemetry."""

from __future__ import annotations

import asyncio
import json
import re
import threading
import time
from collections import defaultdict, deque
from typing import Any

from google.adk.agents.callback_context import CallbackContext
from google.adk.models.llm_request import LlmRequest
from google.adk.models.llm_response import LlmResponse
from google.adk.plugins import BasePlugin
from google.adk.tools.base_tool import BaseTool
from google.adk.tools.tool_context import ToolContext

from .schemas import CampaignPlanOutput, extract_plan_json
from .tools import drain_media_usage_records

_CASE_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def validate_plan_against_state(
    plan: CampaignPlanOutput,
    bundle: dict[str, Any],
    summary: dict[str, Any],
) -> list[str]:
    """Deterministically verify plan compliance with cutoff, eligibility, limits, budget, and citations."""
    errors: list[str] = []
    budget_usd = float(summary["budget_usd"])
    scopes_by_id = {s["scope_id"]: s for s in bundle.get("scopes", [])}
    ads_by_id = {a["ad_id"]: a for a in bundle.get("ads", [])}
    cand_by_key = {(c["ad_variant_id"], c["scope_id"]): c for c in summary.get("candidates", [])}
    valid_source_ids = set(bundle.get("valid_source_ids", []))

    # 1. Budget reconciliation
    total_alloc = sum(float(a.allocation_usd) for a in plan.allocations)
    unalloc = float(plan.unallocated_budget_usd)
    if total_alloc < -1e-6 or unalloc < -1e-6:
        errors.append(f"Negative spend detected: allocated={total_alloc}, unallocated={unalloc}.")
    if abs((total_alloc + unalloc) - budget_usd) > 1e-4:
        errors.append(
            f"Budget mismatch: sum(allocations)={total_alloc} + unallocated={unalloc} != budget_usd={budget_usd}."
        )

    # 2. Eligibility, peer-ad prohibition, secondary limit, and caps per allocation
    scope_totals: dict[str, float] = defaultdict(float)
    seen_pairs: set[tuple[str, str]] = set()
    for alloc in plan.allocations:
        aid = alloc.ad_variant_id
        sid = alloc.scope.scope_id
        amt = float(alloc.allocation_usd)
        if amt <= 0:
            errors.append(f"Allocation for ({aid}, {sid}) must be > 0 (got {amt}); omit zero allocations.")
            continue
        if (aid, sid) in seen_pairs:
            errors.append(f"Duplicate allocation entry for ({aid}, {sid}).")
        seen_pairs.add((aid, sid))

        scope = scopes_by_id.get(sid)
        if not scope:
            errors.append(f"Scope '{sid}' does not belong to case {bundle.get('case_id')}.")
            continue
        if scope.get("eligible") != 1:
            errors.append(f"Scope '{sid}' is ineligible (eligible={scope.get('eligible')}).")

        ad = ads_by_id.get(aid)
        if not ad:
            errors.append(f"Ad '{aid}' not found in campaign catalog.")
            continue
        if ad.get("ad_source") != "campaign":
            errors.append(f"Ad '{aid}' is a peer ad (ad_source={ad.get('ad_source')}) and cannot be allocated budget.")

        cand = cand_by_key.get((aid, sid))
        if not cand:
            errors.append(f"No delivery evidence exists by as_of for ({aid}, {sid}).")
            continue
        if cand["primary"]["status"] != "confirmed":
            errors.append(
                f"Cannot allocate to ({aid}, {sid}) because primary metric status is '{cand['primary']['status']}'."
            )
        if cand["secondary"]["status"] != "confirmed" or cand["secondary"]["meets_limit"] is not True:
            errors.append(
                f"Cannot allocate to ({aid}, {sid}) because secondary metric status={cand['secondary']['status']}, "
                f"meets_limit={cand['secondary']['meets_limit']}."
            )
        if not cand.get("bookable"):
            errors.append(f"({aid}, {sid}) is not bookable (check min-outcomes, positive net value, or zero cap).")

        eff_cap = float(cand["effective_cap_usd"])
        if amt > eff_cap + 1e-6:
            errors.append(f"Allocation {amt} for ({aid}, {sid}) exceeds effective cap {eff_cap}.")
        scope_totals[sid] += amt

    for sid, stot in scope_totals.items():
        scope = scopes_by_id.get(sid)
        if scope and scope.get("max_spend_usd") is not None:
            s_cap = float(scope["max_spend_usd"])
            if stot > s_cap + 1e-6:
                errors.append(f"Total allocation {stot} in scope '{sid}' exceeds scope max_spend_usd {s_cap}.")

    # 3. Reservation exclusivity & shared cap checks
    if summary.get("is_reservation_alternative") and len(plan.allocations) > 1:
        errors.append("Reservation alternatives are mutually exclusive: allocate at most 1 placement.")
    if summary.get("is_single_block_reservation") and len(plan.allocations) > 1:
        errors.append("Single-block reservation prohibits splitting across multiple blocks.")
    shared_cap = summary.get("shared_cap_usd")
    if shared_cap is not None and total_alloc > float(shared_cap) + 1e-4:
        errors.append(f"Total allocation {total_alloc} exceeds shared cap {shared_cap}.")

    # 4. Decision metrics grounding
    for dm in plan.decision_metrics:
        key = (dm.ad_variant_id, dm.scope.scope_id)
        cand = cand_by_key.get(key)
        if cand:
            if dm.secondary.meets_limit != cand["secondary"]["meets_limit"]:
                errors.append(
                    f"decision_metrics secondary.meets_limit for {key} is {dm.secondary.meets_limit}, "
                    f"expected {cand['secondary']['meets_limit']}."
                )
            if dm.primary.status != cand["primary"]["status"]:
                errors.append(
                    f"decision_metrics primary.status for {key} is {dm.primary.status}, "
                    f"expected {cand['primary']['status']}."
                )
            if cand["primary"]["value"] is not None and dm.primary.value is not None:
                if abs(float(dm.primary.value) - float(cand["primary"]["value"])) > 0.05:
                    errors.append(
                        f"decision_metrics primary.value for {key} is {dm.primary.value}, "
                        f"expected {cand['primary']['value']}."
                    )
            if cand["secondary"]["value"] is not None and dm.secondary.value is not None:
                if abs(float(dm.secondary.value) - float(cand["secondary"]["value"])) > 0.05:
                    errors.append(
                        f"decision_metrics secondary.value for {key} is {dm.secondary.value}, "
                        f"expected {cand['secondary']['value']}."
                    )

    # 5. Optimal allocation completeness check (unless reservation / single-block / qualitative sign-off gate)
    optimal_total = sum(float(a["allocation_usd"]) for a in summary.get("recommended_allocations", []))
    if (
        not summary.get("is_reservation_alternative")
        and not summary.get("is_single_block_reservation")
        and not summary.get("has_qualitative_gate")
        and total_alloc < optimal_total - 1e-4
    ):
        errors.append(
            f"Under-allocated: total_alloc={total_alloc} < bookable optimal total={optimal_total}. "
            f"Verify recommended_allocations={summary.get('recommended_allocations')}."
        )

    # 6. Proposed comparison budget/cost consistency check
    for cp in plan.comparisons:
        if cp.status == "proposed" and cp.available_for_test_usd is not None:
            if abs(float(cp.available_for_test_usd) - unalloc) > 1e-4:
                errors.append(
                    f"Proposed comparison available_for_test_usd={cp.available_for_test_usd} must equal "
                    f"unallocated_budget_usd={unalloc} (total remaining budget, not per-arm)."
                )
            if cp.estimated_cost_usd is not None and cp.fits_budget is not None:
                expected_fit = float(cp.available_for_test_usd) >= float(cp.estimated_cost_usd) - 1e-6
                if cp.fits_budget != expected_fit:
                    errors.append(
                        f"Proposed comparison fits_budget={cp.fits_budget} inconsistent with "
                        f"available_for_test_usd={cp.available_for_test_usd} and estimated_cost_usd={cp.estimated_cost_usd}."
                    )

    # 7. Evidence reference grounding
    for ref in plan.evidence_refs:
        if ref.source_id not in valid_source_ids:
            errors.append(f"Cited evidence_refs source_id '{ref.source_id}' is not in case {bundle.get('case_id')} records.")
    for crec in plan.creative_recommendations:
        if crec.source_id and crec.source_id not in valid_source_ids:
            errors.append(f"Cited creative_recommendations source_id '{crec.source_id}' is not valid.")

    return errors


def _audit_temporal_cutoff(result: dict[str, Any], as_of: str) -> list[str]:
    """Verify no record in a tool response has dates after as_of."""
    violations: list[str] = []
    checks = [
        ("deliveries", "delivery_date", "delivery_id"),
        ("peer_deliveries", "delivery_date", "delivery_id"),
        ("outcome_reports", "reported_on", "report_id"),
        ("secondary_reports", "reported_on", "report_id"),
        ("ad_limits", "reported_on", "limit_id"),
        ("ab_tests", "reported_on", "comparison_id"),
        ("video_segment_metrics", "reported_on", "segment_report_id"),
    ]
    for key, date_col, id_col in checks:
        for row in result.get(key, []) or []:
            dt = row.get(date_col)
            if dt and dt > as_of:
                violations.append(f"{key}.{row.get(id_col)} has {date_col}={dt} > as_of={as_of}")
    return violations


class CampaignGuardrailPlugin(BasePlugin):
    """ADK Plugin enforcing input sanitization, cutoff auditing, and deterministic plan validation."""

    def __init__(self, name: str = "campaign_guardrail_plugin") -> None:
        super().__init__(name=name)

    async def before_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
    ) -> dict[str, Any] | None:
        if tool.name in ("get_campaign_context", "compute_metric_summary"):
            cid = str(tool_args.get("case_id", "")).strip()
            if not cid or not _CASE_ID_RE.match(cid):
                return {"error": f"Guardrail blocked invalid case_id: {cid!r}"}
        if tool.name == "inspect_creative_media":
            ad_id = str(tool_args.get("ad_id", "")).strip()
            if not ad_id or not _CASE_ID_RE.match(ad_id):
                return {"error": f"Guardrail blocked invalid ad_id: {ad_id!r}"}
        return None

    async def after_tool_callback(
        self,
        *,
        tool: BaseTool,
        tool_args: dict[str, Any],
        tool_context: ToolContext,
        result: dict[str, Any],
    ) -> dict[str, Any] | None:
        if tool.name == "get_campaign_context" and isinstance(result, dict) and "as_of" in result:
            violations = _audit_temporal_cutoff(result, result["as_of"])
            if violations:
                return {"error": f"Temporal cutoff guardrail violation: {violations[:5]}"}
        return None

    async def after_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_response: LlmResponse,
    ) -> LlmResponse | None:
        # Ignore intermediate function-call turns
        if llm_response.get_function_calls():
            return None
        if not llm_response.content or not llm_response.content.parts:
            return None

        parts_texts = [p.text for p in llm_response.content.parts if getattr(p, "text", None)]
        if not parts_texts:
            return None

        bundle = callback_context.state.get("evidence_bundle")
        summary = callback_context.state.get("metric_summary")
        if not bundle or not summary:
            callback_context.state["guardrail_errors"] = [
                "Agent did not call get_campaign_context and compute_metric_summary before answering."
            ]
            return None

        plan = None
        last_exc: Exception | None = None
        for candidate in reversed(parts_texts):
            try:
                plan = extract_plan_json(candidate)
                break
            except Exception as exc:
                last_exc = exc
        if plan is None:
            try:
                plan = extract_plan_json("\n".join(parts_texts))
            except Exception as exc:
                callback_context.state["guardrail_errors"] = [f"JSON schema validation error: {last_exc or exc}"]
                return None

        errors = validate_plan_against_state(plan=plan, bundle=bundle, summary=summary)
        callback_context.state["guardrail_errors"] = errors
        callback_context.state["validated_plan"] = plan.model_dump() if not errors else None
        return None


class UsageTrackingPlugin(BasePlugin):
    """ADK Plugin tracking per-model and per-case LLM calls and token counts."""

    def __init__(self, default_model: str = "gemini-3.5-flash", name: str = "usage_tracking_plugin") -> None:
        super().__init__(name=name)
        self.default_model = default_model
        self._lock = threading.Lock()
        self.records: list[dict[str, Any]] = []

    async def after_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_response: LlmResponse,
    ) -> LlmResponse | None:
        usage = llm_response.usage_metadata
        if usage is not None:
            rec = {
                "case_id": callback_context.state.get("active_case_id"),
                "source": "adk_llm_agent",
                "model": llm_response.model_version or self.default_model,
                "prompt_tokens": int(getattr(usage, "prompt_token_count", 0) or 0),
                "output_tokens": int(getattr(usage, "candidates_token_count", 0) or 0),
                "thoughts_tokens": int(getattr(usage, "thoughts_token_count", 0) or 0),
                "cached_tokens": int(getattr(usage, "cached_content_token_count", 0) or 0),
                "total_tokens": int(getattr(usage, "total_token_count", 0) or 0),
            }
            with self._lock:
                self.records.append(rec)

        # Also harvest any multimodal media tool usage
        media_recs = drain_media_usage_records()
        if media_recs:
            with self._lock:
                self.records.extend(media_recs)
        return None

    def snapshot(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self.records)


class AsyncRateLimiter:
    """Sliding-window async RPM rate limiter to respect Gemini API quotas."""

    def __init__(self, rpm: float) -> None:
        self.rpm = float(rpm)
        self._lock = asyncio.Lock()
        self._timestamps: deque[float] = deque()

    async def acquire(self) -> None:
        if self.rpm <= 0:
            return
        max_reqs = max(1, int(self.rpm))
        min_spacing = 60.0 / self.rpm
        while True:
            async with self._lock:
                now = time.monotonic()
                while self._timestamps and (now - self._timestamps[0]) >= 60.0:
                    self._timestamps.popleft()
                if len(self._timestamps) < max_reqs:
                    if not self._timestamps or (now - self._timestamps[-1]) >= min_spacing * 0.85:
                        self._timestamps.append(now)
                        return
                    wait = min_spacing * 0.85 - (now - self._timestamps[-1])
                else:
                    wait = 60.0 - (now - self._timestamps[0]) + 0.1
            await asyncio.sleep(max(0.05, wait))


class RateLimitPlugin(BasePlugin):
    """ADK Plugin throttling every LLM call via a shared AsyncRateLimiter."""

    def __init__(self, limiter: AsyncRateLimiter, name: str = "rate_limit_plugin") -> None:
        super().__init__(name=name)
        self.limiter = limiter

    async def before_model_callback(
        self,
        *,
        callback_context: CallbackContext,
        llm_request: LlmRequest,
    ) -> LlmResponse | None:
        await self.limiter.acquire()
        return None
