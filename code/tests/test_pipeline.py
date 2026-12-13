"""Unit tests for schemas, temporal DB filtering, metric math, and ADK guardrails."""

from __future__ import annotations

import json
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from campaign_agent.calculator import summarize_case_metrics
from campaign_agent.db import DATASET_DIR, fetch_case_evidence, load_campaign_briefs, load_requests
from campaign_agent.guardrails import validate_plan_against_state
from campaign_agent.schemas import (
    OUTPUT_CSV_COLUMNS,
    AllocationItem,
    CampaignPlanOutput,
    DecisionMetricItem,
    EvidenceRefItem,
    PrimaryMetric,
    ScopeRef,
    SecondaryMetric,
    plan_to_csv_row,
)


def test_case_01_temporal_cutoff_and_metrics() -> None:
    reqs = load_requests(DATASET_DIR / "sample_marketing_requests.csv")
    briefs = load_campaign_briefs()
    req = reqs["case_01"]
    bundle = fetch_case_evidence("case_01", req, briefs[req["campaign_id"]])
    as_of = req["as_of"]

    for d in bundle["deliveries"]:
        assert d["delivery_date"] <= as_of
    for r in bundle["outcome_reports"] + bundle["secondary_reports"] + bundle["ad_limits"]:
        assert r["reported_on"] <= as_of

    summary = summarize_case_metrics(bundle)
    assert summary["budget_usd"] == 180
    assert summary["recommended_allocations"] == [
        {"ad_variant_id": "ad_13", "scope_id": "scope_29", "allocation_usd": 110},
        {"ad_variant_id": "ad_12", "scope_id": "scope_110", "allocation_usd": 55},
    ]
    assert summary["recommended_unallocated_budget_usd"] == 15


def test_case_59_cutoff_excludes_future_reports_and_limits() -> None:
    reqs = load_requests(DATASET_DIR / "marketing_requests.csv")
    briefs = load_campaign_briefs()
    req = reqs["case_59"]
    bundle = fetch_case_evidence("case_59", req, briefs[req["campaign_id"]])
    as_of = req["as_of"]

    # Ensure 2026-07-25 revisions are excluded when as_of is 2026-07-24
    assert all(r["reported_on"] <= as_of for r in bundle["outcome_reports"])
    assert all(r["reported_on"] <= as_of for r in bundle["ad_limits"])
    summary = summarize_case_metrics(bundle)
    assert summary["is_reservation_alternative"] is True
    assert len(summary["recommended_allocations"]) <= 1


def test_case_12_net_value_ranking() -> None:
    reqs = load_requests(DATASET_DIR / "sample_marketing_requests.csv")
    briefs = load_campaign_briefs()
    req = reqs["case_12"]
    bundle = fetch_case_evidence("case_12", req, briefs[req["campaign_id"]])
    summary = summarize_case_metrics(bundle)
    assert summary["recommended_allocations"] == [
        {"ad_variant_id": "ad_53", "scope_id": "scope_101", "allocation_usd": 75},
        {"ad_variant_id": "ad_53", "scope_id": "scope_46", "allocation_usd": 50},
    ]
    assert summary["recommended_unallocated_budget_usd"] == 0


def test_guardrail_rejects_bad_budget_peer_and_invalid_source() -> None:
    reqs = load_requests(DATASET_DIR / "sample_marketing_requests.csv")
    briefs = load_campaign_briefs()
    req = reqs["case_01"]
    bundle = fetch_case_evidence("case_01", req, briefs[req["campaign_id"]])
    summary = summarize_case_metrics(bundle)

    bad_plan = CampaignPlanOutput(
        allocations=[AllocationItem(ad_variant_id="ad_13", scope=ScopeRef(scope_id="scope_110"), allocation_usd=100)],
        unallocated_budget_usd=50,  # 100 + 50 != 180
        decision_metrics=[
            DecisionMetricItem(
                ad_variant_id="ad_13",
                scope=ScopeRef(scope_id="scope_110"),
                primary=PrimaryMetric(name="cost_per_outcome", value=6, unit="USD", status="confirmed"),
                secondary=SecondaryMetric(
                    name="seven_day_uninstall_rate",
                    value=12,
                    unit="percent",
                    status="confirmed",
                    operator="<=",
                    limit=10,
                    meets_limit=False,
                ),
            )
        ],
        evidence_refs=[EvidenceRefItem(source_id="nonexistent_999", detail="bad citation")],
        rationale="Invalid test plan.",
    )
    errs = validate_plan_against_state(bad_plan, bundle, summary)
    assert any("Budget mismatch" in e for e in errs)
    assert any("meets_limit=False" in e for e in errs)
    assert any("nonexistent_999" in e for e in errs)
    assert any("Under-allocated" in e for e in errs)


def test_csv_row_serialization_contract() -> None:
    plan = CampaignPlanOutput(
        allocations=[AllocationItem(ad_variant_id="ad_12", scope=ScopeRef(scope_id="scope_110"), allocation_usd=55.0)],
        unallocated_budget_usd=125.0,
        decision_metrics=[],
        creative_recommendations=[],
        comparisons=[],
        evidence_refs=[EvidenceRefItem(source_id="case_01", detail="budget $180")],
        rationale="Test rationale.",
    )
    row = plan_to_csv_row("case_01", plan)
    assert list(row.keys()) == OUTPUT_CSV_COLUMNS
    assert row["unallocated_budget_usd"] == "125"
    assert json.loads(row["allocations_json"]) == [
        {"ad_variant_id": "ad_12", "scope": {"scope_id": "scope_110"}, "allocation_usd": 55}
    ]
    assert row["creative_recommendations_json"] == "[]"


def test_shared_cap_and_single_block_constraints() -> None:
    reqs = load_requests(DATASET_DIR / "marketing_requests.csv")
    briefs = load_campaign_briefs()

    # Shared cap in case_221 ($115 effective cap <= as_of)
    req221 = reqs["case_221"]
    b221 = fetch_case_evidence("case_221", req221, briefs[req221["campaign_id"]])
    s221 = summarize_case_metrics(b221)
    assert s221["shared_cap_usd"] == 115
    assert sum(a["allocation_usd"] for a in s221["recommended_allocations"]) == 115
    assert s221["recommended_unallocated_budget_usd"] == 15

    # Single-block indivisible reservation in case_54
    req54 = reqs["case_54"]
    b54 = fetch_case_evidence("case_54", req54, briefs[req54["campaign_id"]])
    s54 = summarize_case_metrics(b54)
    assert s54["is_single_block_reservation"] is True
    assert len(s54["recommended_allocations"]) == 1
    assert s54["recommended_allocations"][0]["allocation_usd"] == 150
