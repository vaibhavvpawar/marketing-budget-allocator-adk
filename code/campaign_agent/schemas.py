"""Pydantic output schemas and CSV serialization for output.csv."""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

OUTPUT_CSV_COLUMNS = [
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
]

MetricStatus = Literal[
    "confirmed",
    "pending",
    "unavailable",
    "partial_window",
    "projected",
]


def clean_num(val: float | int | None) -> float | int | None:
    """Normalize whole-number floats to int for clean CSV/JSON formatting."""
    if val is None:
        return None
    if isinstance(val, bool):
        return int(val)
    rounded = round(float(val), 4)
    if abs(rounded - round(rounded)) < 1e-9:
        return int(round(rounded))
    return round(rounded, 2)


class ScopeRef(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scope_id: str


class AllocationItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ad_variant_id: str
    scope: ScopeRef
    allocation_usd: float | int = Field(ge=0)


class PrimaryMetric(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    value: float | int | None = None
    unit: str
    status: MetricStatus


class SecondaryMetric(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    value: float | int | None = None
    unit: str = "percent"
    status: MetricStatus
    operator: Literal["<=", ">="]
    limit: float | int
    meets_limit: bool | None = None
    numerator: int | None = None
    denominator: int | None = None


class DecisionMetricItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ad_variant_id: str
    scope: ScopeRef
    spend_usd: float | int | None = None
    qualifying_outcomes: int | None = None
    primary: PrimaryMetric
    secondary: SecondaryMetric


class CreativeRecommendationItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ad_variant_id: str | None = None
    element: str
    reference: str | None = None
    proposed_change: str
    reason: str | None = None
    source_id: str | None = None


class ComparisonItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    status: Literal["analyzed", "proposed"]
    comparison_id: str | None = None
    arms: list[str]
    varied: list[str]
    held_fixed: list[str]
    finding: str | None = None
    decision_rule: str | None = None
    estimated_cost_usd: float | int | None = None
    available_for_test_usd: float | int | None = None
    fits_budget: bool | None = None
    fits_deadline: bool | None = None


class EvidenceRefItem(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source_id: str
    detail: str


class CampaignPlanOutput(BaseModel):
    """Structured campaign allocation plan matching the output.csv contract."""

    model_config = ConfigDict(extra="forbid")
    allocations: list[AllocationItem] = Field(default_factory=list)
    unallocated_budget_usd: float | int = Field(ge=0)
    decision_metrics: list[DecisionMetricItem] = Field(default_factory=list)
    creative_recommendations: list[CreativeRecommendationItem] = Field(default_factory=list)
    comparisons: list[ComparisonItem] = Field(default_factory=list)
    evidence_refs: list[EvidenceRefItem] = Field(default_factory=list)
    rationale: str


def _serialize_decision_metric(item: DecisionMetricItem) -> dict[str, Any]:
    sec: dict[str, Any] = {
        "name": item.secondary.name,
        "value": clean_num(item.secondary.value),
        "unit": item.secondary.unit,
        "status": item.secondary.status,
        "operator": item.secondary.operator,
        "limit": clean_num(item.secondary.limit),
        "meets_limit": item.secondary.meets_limit,
    }
    if item.secondary.numerator is not None:
        sec["numerator"] = item.secondary.numerator
    if item.secondary.denominator is not None:
        sec["denominator"] = item.secondary.denominator

    out: dict[str, Any] = {
        "ad_variant_id": item.ad_variant_id,
        "scope": {"scope_id": item.scope.scope_id},
    }
    if item.spend_usd is not None:
        out["spend_usd"] = clean_num(item.spend_usd)
    if item.qualifying_outcomes is not None:
        out["qualifying_outcomes"] = item.qualifying_outcomes
    out["primary"] = {
        "name": item.primary.name,
        "value": clean_num(item.primary.value),
        "unit": item.primary.unit,
        "status": item.primary.status,
    }
    out["secondary"] = sec
    return out


def _serialize_creative_rec(item: CreativeRecommendationItem) -> dict[str, Any]:
    out: dict[str, Any] = {
        "ad_variant_id": item.ad_variant_id,
        "element": item.element,
    }
    if item.reference is not None:
        out["reference"] = item.reference
    out["proposed_change"] = item.proposed_change
    if item.reason is not None:
        out["reason"] = item.reason
    if item.source_id is not None:
        out["source_id"] = item.source_id
    return out


def _serialize_comparison(item: ComparisonItem) -> dict[str, Any]:
    out: dict[str, Any] = {
        "status": item.status,
        "comparison_id": item.comparison_id,
        "arms": item.arms,
        "varied": item.varied,
        "held_fixed": item.held_fixed,
    }
    if item.finding is not None:
        out["finding"] = item.finding
    if item.decision_rule is not None:
        out["decision_rule"] = item.decision_rule
    if item.estimated_cost_usd is not None:
        out["estimated_cost_usd"] = clean_num(item.estimated_cost_usd)
    if item.available_for_test_usd is not None:
        out["available_for_test_usd"] = clean_num(item.available_for_test_usd)
    if item.fits_budget is not None:
        out["fits_budget"] = item.fits_budget
    if item.fits_deadline is not None:
        out["fits_deadline"] = item.fits_deadline
    return out


def _compact_json(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"), ensure_ascii=False)


def extract_plan_json(text: str) -> CampaignPlanOutput:
    """Parse CampaignPlanOutput from raw JSON, fenced markdown, or trailing JSON after reasoning."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 2 and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    try:
        return CampaignPlanOutput.model_validate_json(cleaned)
    except Exception:
        pass

    decoder = json.JSONDecoder()
    for idx in range(len(cleaned) - 1, -1, -1):
        if cleaned[idx] == "{":
            try:
                obj, _ = decoder.raw_decode(cleaned[idx:])
                if isinstance(obj, dict) and ("allocations" in obj or "decision_metrics" in obj):
                    return CampaignPlanOutput.model_validate(obj)
            except Exception:
                continue
    return CampaignPlanOutput.model_validate_json(cleaned)


def plan_to_csv_row(case_id: str, plan: CampaignPlanOutput) -> dict[str, str]:
    """Convert a validated CampaignPlanOutput into an output.csv row dict."""
    allocs = [
        {
            "ad_variant_id": a.ad_variant_id,
            "scope": {"scope_id": a.scope.scope_id},
            "allocation_usd": clean_num(a.allocation_usd),
        }
        for a in plan.allocations
    ]
    dmetrics = [_serialize_decision_metric(dm) for dm in plan.decision_metrics]
    crecs = [_serialize_creative_rec(cr) for cr in plan.creative_recommendations]
    comps = [_serialize_comparison(cp) for cp in plan.comparisons]
    refs = [{"source_id": er.source_id, "detail": er.detail} for er in plan.evidence_refs]
    unalloc = clean_num(plan.unallocated_budget_usd)

    return {
        "case_id": case_id,
        "allocations_json": _compact_json(allocs),
        "unallocated_budget_usd": str(unalloc if unalloc is not None else 0),
        "decision_metrics_json": _compact_json(dmetrics),
        "creative_recommendations_json": _compact_json(crecs),
        "comparisons_json": _compact_json(comps),
        "evidence_refs_json": _compact_json(refs),
        "rationale": " ".join(plan.rationale.split()),
    }
