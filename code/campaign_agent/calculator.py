"""Deterministic metric calculation, limit evaluation, and budget/cap optimization."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Any

from .schemas import clean_num


def _latest_by_key(rows: list[dict[str, Any]], key_fields: tuple[str, ...]) -> dict[tuple[Any, ...], dict[str, Any]]:
    latest: dict[tuple[Any, ...], dict[str, Any]] = {}
    for row in rows:
        k = tuple(row[f] for f in key_fields)
        prev = latest.get(k)
        if prev is None or (row["reported_on"], row.get("report_id", "")) >= (
            prev["reported_on"],
            prev.get("report_id", ""),
        ):
            latest[k] = row
    return latest


def _effective_ad_limits(ad_limits: list[dict[str, Any]], as_of: str) -> dict[tuple[str, str], dict[str, Any]]:
    """Return latest ad_limit with effective_on <= as_of per (scope_id, ad_id)."""
    eff: dict[tuple[str, str], dict[str, Any]] = {}
    for row in ad_limits:
        if row["effective_on"] > as_of:
            continue
        k = (row["scope_id"], row["ad_id"])
        prev = eff.get(k)
        if prev is None or (row["effective_on"], row["reported_on"], row["limit_id"]) >= (
            prev["effective_on"],
            prev["reported_on"],
            prev["limit_id"],
        ):
            eff[k] = row
    return eff


def _parse_contribution_from_reason(reason: str) -> float | None:
    """Extract signed per-order contribution USD from ad_limits.reason when present."""
    if not reason:
        return None
    m = re.search(r"contribution\s+(?:is\s+)?\$(\d+(?:\.\d+)?)", reason, re.IGNORECASE)
    if m:
        return float(m.group(1))
    return None


def _parse_min_outcomes_requirement(question: str) -> int | None:
    m = re.search(r"at least\s+(\d+)\s+confirmed\s+outcomes?", question, re.IGNORECASE)
    return int(m.group(1)) if m else None


def _is_reservation_question(question: str) -> bool:
    q = question.lower()
    return "full-budget alternative" in q or "reservation price" in q or "rounding down" in q


def _is_single_block_question(question: str) -> bool:
    q = question.lower()
    return "no partial blocks" in q or "book at most one complete block" in q


def _parse_shared_cap(question: str, as_of: str) -> float | None:
    """Extract the latest shared cap effective on or before as_of when stated in the question."""
    matches = re.findall(
        r"shared cap\s+published and effective on\s+(\d{4}-\d{2}-\d{2})\s+(?:was|is)\s+\$(\d+(?:\.\d+)?)",
        question,
        re.IGNORECASE,
    )
    valid = [(dt, float(amt)) for dt, amt in matches if dt <= as_of]
    if not valid:
        return None
    valid.sort(key=lambda x: x[0])
    return valid[-1][1]


def _has_qualitative_gate(question: str, ad_limits: list[dict[str, Any]]) -> bool:
    """Detect whether eligibility depends on creative artwork/footage/sign-off rules."""
    if re.search(
        r"(sign-off|placement approval|placement clearance|signed conditions|artwork|actual footage|"
        r"address visible|inventory-approved|bundle overlaps|cannot be prorated|cannot be split)",
        question,
        re.IGNORECASE,
    ):
        return True
    for lim in ad_limits:
        reason = lim.get("reason") or ""
        if re.search(r"(requires|must show|only if|not approved|disqualified|ineligible|lacks)", reason, re.IGNORECASE):
            return True
    return False


def _compare_limit(val: float, operator: str, limit: float) -> bool:
    if operator == "<=":
        return val <= limit + 1e-9
    if operator == ">=":
        return val >= limit - 1e-9
    raise ValueError(f"Unsupported secondary operator: {operator}")


def summarize_case_metrics(bundle: dict[str, Any]) -> dict[str, Any]:
    """Compute exact per-(ad_id, scope_id) metrics, caps, A/B arms, and video segments."""
    req = bundle["request"]
    as_of = bundle["as_of"]
    budget_usd = float(req["budget_usd"])
    objective = req["objective"]
    success_event = req["success_event"]
    sec_metric_name = req["secondary_metric"]
    sec_operator = req["secondary_operator"]
    sec_limit_pct = float(req["secondary_limit_pct"])
    outcome_value_usd = float(req["outcome_value_usd"]) if req.get("outcome_value_usd") else None
    incentive_cost_usd = float(req["incentive_cost_usd"]) if req.get("incentive_cost_usd") else 0.0
    min_outcomes_req = _parse_min_outcomes_requirement(req.get("question", ""))
    is_reservation = _is_reservation_question(req.get("question", ""))
    is_single_block = _is_single_block_question(req.get("question", ""))
    shared_cap_usd = _parse_shared_cap(req.get("question", ""), as_of)
    qualitative_gate = _has_qualitative_gate(req.get("question", ""), bundle["ad_limits"])

    scopes_by_id = {s["scope_id"]: s for s in bundle["scopes"]}
    ads_by_id = {a["ad_id"]: a for a in bundle["ads"]}
    latest_outcomes = _latest_by_key(bundle["outcome_reports"], ("delivery_id", "event"))
    latest_secondary = _latest_by_key(bundle["secondary_reports"], ("delivery_id", "metric"))
    eff_ad_limits = _effective_ad_limits(bundle["ad_limits"], as_of)

    # Group case deliveries by (ad_id, scope_id)
    case_scope_ids = set(scopes_by_id.keys())
    grouped_deliveries: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for d in bundle["deliveries"]:
        if d["scope_id"] in case_scope_ids:
            grouped_deliveries[(d["ad_id"], d["scope_id"])].append(d)

    candidates: list[dict[str, Any]] = []
    for (ad_id, scope_id), dels in sorted(grouped_deliveries.items(), key=lambda x: (x[0][1], x[0][0])):
        scope = scopes_by_id[scope_id]
        ad = ads_by_id.get(ad_id, {})
        total_spend = sum(float(d["spend_usd"]) for d in dels)
        total_impressions = sum(int(d["impressions"]) for d in dels)
        total_clicks = sum(int(d["clicks"]) for d in dels)

        # Outcomes aggregation
        outcome_reports = [latest_outcomes.get((d["delivery_id"], success_event)) for d in dels]
        outcome_reports = [r for r in outcome_reports if r is not None]
        funnel_reports = [
            r for r in latest_outcomes.values()
            if r["delivery_id"] in {d["delivery_id"] for d in dels} and r["stage"] == "funnel"
        ]

        if not outcome_reports:
            outcome_status = "unavailable"
            qualifying_outcomes = None
            outcome_settles_on = None
        elif any(r["count"] is None for r in outcome_reports):
            outcome_status = "pending"
            qualifying_outcomes = None
            outcome_settles_on = max((r["settles_on"] or "" for r in outcome_reports if r["settles_on"]), default=None)
        else:
            outcome_status = "confirmed"
            qualifying_outcomes = sum(int(r["count"]) for r in outcome_reports)
            outcome_settles_on = None

        # Secondary metric aggregation
        sec_reports = [latest_secondary.get((d["delivery_id"], sec_metric_name)) for d in dels]
        sec_reports = [r for r in sec_reports if r is not None]
        if not sec_reports:
            sec_status = "unavailable"
            sec_num = None
            sec_den = None
            sec_value = None
            sec_meets = None
            sec_settles_on = None
        elif any(r["numerator"] is None for r in sec_reports):
            sec_status = "pending"
            sec_num = None
            sec_den = None
            sec_value = None
            sec_meets = None
            sec_settles_on = max((r["settles_on"] or "" for r in sec_reports if r["settles_on"]), default=None)
        else:
            sec_den = sum(int(r["denominator"]) for r in sec_reports)
            sec_num = sum(int(r["numerator"]) for r in sec_reports)
            if sec_den == 0:
                sec_status = "unavailable"
                sec_value = None
                sec_meets = None
            else:
                sec_status = "confirmed"
                sec_value = round((sec_num / sec_den) * 100.0, 2)
                sec_meets = _compare_limit(sec_value, sec_operator, sec_limit_pct)
            sec_settles_on = None

        # Effective spend cap & ad_limit metadata
        scope_cap = float(scope["max_spend_usd"]) if scope.get("max_spend_usd") is not None else None
        ad_limit = eff_ad_limits.get((scope_id, ad_id))
        ad_limit_cap = float(ad_limit["max_spend_usd"]) if ad_limit and ad_limit.get("max_spend_usd") is not None else None
        if ad_limit and ad_limit.get("remaining_capacity") == 0:
            ad_limit_cap = 0.0

        caps = [c for c in (scope_cap, ad_limit_cap, budget_usd) if c is not None]
        effective_cap = min(caps) if caps else budget_usd

        # Contribution override from ad_limits.reason if outcome_value_usd not on CSV
        parsed_contrib = _parse_contribution_from_reason(ad_limit["reason"]) if ad_limit else None
        unit_val = outcome_value_usd if outcome_value_usd is not None else parsed_contrib

        # Primary metric calculation
        projected_reservation_net_value = None
        projected_reservation_outcomes = None
        if objective == "cost_per_outcome":
            primary_unit = "USD"
            if outcome_status == "confirmed" and qualifying_outcomes and qualifying_outcomes > 0:
                primary_value = round(total_spend / qualifying_outcomes, 2)
                primary_status = "confirmed"
            elif outcome_status == "confirmed" and qualifying_outcomes == 0:
                primary_value = None
                primary_status = "unavailable"
            else:
                primary_value = None
                primary_status = outcome_status
        elif objective == "max_confirmed_outcomes":
            primary_unit = "count"
            primary_value = qualifying_outcomes
            primary_status = outcome_status
        elif objective == "net_value":
            primary_unit = "USD"
            if outcome_status == "confirmed" and qualifying_outcomes is not None and unit_val is not None:
                net_unit_val = unit_val - incentive_cost_usd
                if is_reservation and total_spend > 0:
                    res_price = effective_cap
                    projected_reservation_outcomes = math.floor(res_price * (qualifying_outcomes / total_spend))
                    projected_reservation_net_value = round(projected_reservation_outcomes * net_unit_val - res_price, 2)
                primary_value = round(qualifying_outcomes * net_unit_val - total_spend, 2)
                primary_status = "confirmed"
            else:
                primary_value = None
                primary_status = outcome_status if outcome_status != "confirmed" else "unavailable"
        else:
            primary_unit = "USD"
            primary_value = None
            primary_status = "unavailable"

        # Max tolerance / gap helper for secondary metric
        max_tolerable_numerator = None
        if sec_den is not None and sec_den > 0 and sec_operator == "<=":
            max_tolerable_numerator = math.floor((sec_limit_pct / 100.0) * sec_den + 1e-9)

        # Eligibility to receive budget
        is_eligible_scope = scope.get("eligible") == 1
        is_campaign_ad = ad.get("ad_source") == "campaign"
        meets_min_outcomes = True
        if min_outcomes_req is not None:
            meets_min_outcomes = outcome_status == "confirmed" and (qualifying_outcomes or 0) >= min_outcomes_req
        positive_net = True
        if objective == "net_value":
            if is_reservation and projected_reservation_net_value is not None:
                positive_net = projected_reservation_net_value > 0
            elif primary_value is not None:
                positive_net = primary_value > 0

        bookable = (
            is_eligible_scope
            and is_campaign_ad
            and primary_status == "confirmed"
            and primary_value is not None
            and sec_status == "confirmed"
            and sec_meets is True
            and effective_cap > 0
            and meets_min_outcomes
            and positive_net
        )

        # Net value per dollar of spend (for ranking net_value candidates)
        net_val_per_dollar = None
        if objective == "net_value" and primary_value is not None and total_spend > 0:
            net_val_per_dollar = round(primary_value / total_spend, 4)

        candidates.append({
            "ad_variant_id": ad_id,
            "scope_id": scope_id,
            "region": scope.get("region"),
            "country": scope.get("country"),
            "platform": scope.get("platform"),
            "channel": scope.get("channel"),
            "eligible": is_eligible_scope,
            "ad_source": ad.get("ad_source"),
            "delivery_ids": [d["delivery_id"] for d in dels],
            "spend_usd": clean_num(total_spend),
            "impressions": total_impressions,
            "clicks": total_clicks,
            "qualifying_outcomes": qualifying_outcomes,
            "outcome_report_ids": [r["report_id"] for r in outcome_reports],
            "funnel_reports": [
                {"report_id": r["report_id"], "event": r["event"], "count": r["count"], "reported_on": r["reported_on"]}
                for r in funnel_reports
            ],
            "primary": {
                "name": objective,
                "value": clean_num(primary_value),
                "unit": primary_unit,
                "status": primary_status,
                "settles_on": outcome_settles_on,
            },
            "secondary": {
                "name": sec_metric_name,
                "value": clean_num(sec_value),
                "numerator": sec_num,
                "denominator": sec_den,
                "unit": "percent",
                "status": sec_status,
                "operator": sec_operator,
                "limit": clean_num(sec_limit_pct),
                "meets_limit": sec_meets,
                "settles_on": sec_settles_on,
                "max_tolerable_numerator": max_tolerable_numerator,
            },
            "secondary_report_ids": [r["report_id"] for r in sec_reports],
            "scope_max_spend_usd": clean_num(scope_cap),
            "ad_limit": ad_limit,
            "effective_cap_usd": clean_num(effective_cap),
            "unit_contribution_usd": clean_num(unit_val),
            "incentive_cost_usd": clean_num(incentive_cost_usd) if incentive_cost_usd else 0,
            "net_value_per_dollar": net_val_per_dollar,
            "projected_reservation_outcomes": projected_reservation_outcomes,
            "projected_reservation_net_value": clean_num(projected_reservation_net_value),
            "bookable": bookable,
        })

    # Rank bookable candidates by objective
    bookable_list = [c for c in candidates if c["bookable"]]
    if objective == "cost_per_outcome":
        bookable_list.sort(key=lambda c: (c["primary"]["value"], -(c["qualifying_outcomes"] or 0)))
    elif objective == "max_confirmed_outcomes":
        bookable_list.sort(key=lambda c: (-(c["primary"]["value"] or 0), c["spend_usd"]))
    elif objective == "net_value":
        if is_reservation:
            bookable_list.sort(key=lambda c: -(c["projected_reservation_net_value"] or -1e9))
        else:
            bookable_list.sort(key=lambda c: (-(c["net_value_per_dollar"] or -1e9), -(c["primary"]["value"] or -1e9)))

    # Greedy optimal allocation respecting budget_usd, shared_cap_usd, scope caps, and reservation exclusivity
    alloc_budget_limit = min(budget_usd, shared_cap_usd) if shared_cap_usd is not None else budget_usd
    remaining = alloc_budget_limit
    used_scope_spend: dict[str, float] = defaultdict(float)
    recommended_allocations: list[dict[str, Any]] = []
    if is_reservation and objective == "net_value":
        if bookable_list:
            top = bookable_list[0]
            alloc = min(remaining, float(top["effective_cap_usd"]))
            if alloc > 0:
                recommended_allocations.append({
                    "ad_variant_id": top["ad_variant_id"],
                    "scope_id": top["scope_id"],
                    "allocation_usd": clean_num(alloc),
                })
                remaining -= alloc
    elif is_single_block:
        if bookable_list:
            # Pick single block with highest projected outcomes (outcomes/spend * cap)
            def _proj_outcomes(c: dict[str, Any]) -> float:
                sp = float(c["spend_usd"] or 0)
                out_c = float(c["qualifying_outcomes"] or 0)
                cap = float(c["effective_cap_usd"] or 0)
                return math.floor(cap / sp * out_c) if sp > 0 else 0.0

            best = max(bookable_list, key=lambda c: (_proj_outcomes(c), float(c["effective_cap_usd"] or 0)))
            alloc = min(remaining, float(best["effective_cap_usd"]))
            if alloc > 0:
                recommended_allocations.append({
                    "ad_variant_id": best["ad_variant_id"],
                    "scope_id": best["scope_id"],
                    "allocation_usd": clean_num(alloc),
                })
                remaining -= alloc
    else:
        for c in bookable_list:
            if remaining <= 1e-9:
                break
            sid = c["scope_id"]
            s_cap = float(c["scope_max_spend_usd"]) if c["scope_max_spend_usd"] is not None else budget_usd
            scope_rem = max(0.0, s_cap - used_scope_spend[sid])
            eff_cap = min(float(c["effective_cap_usd"]), scope_rem, remaining)
            if eff_cap > 1e-9:
                recommended_allocations.append({
                    "ad_variant_id": c["ad_variant_id"],
                    "scope_id": sid,
                    "allocation_usd": clean_num(eff_cap),
                })
                used_scope_spend[sid] += eff_cap
                remaining -= eff_cap

    recommended_unallocated = budget_usd - sum(float(a["allocation_usd"]) for a in recommended_allocations)

    # Summarize A/B tests
    ab_tests_summary: list[dict[str, Any]] = []
    by_comp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in bundle["ab_tests"]:
        by_comp[row["comparison_id"]].append(row)
    dels_by_id = {d["delivery_id"]: d for d in bundle["deliveries"]}
    for comp_id, rows in sorted(by_comp.items()):
        arms_data: dict[str, dict[str, Any]] = defaultdict(lambda: {"delivery_ids": [], "spend_usd": 0.0, "outcomes": 0, "outcome_pending": False, "sec_num": 0, "sec_den": 0, "sec_pending": False, "ad_ids": set()})
        for r in rows:
            arm = arms_data[r["arm_id"]]
            did = r["delivery_id"]
            arm["delivery_ids"].append(did)
            d = dels_by_id.get(did)
            if d:
                arm["spend_usd"] += float(d["spend_usd"])
                arm["ad_ids"].add(d["ad_id"])
            oc = latest_outcomes.get((did, success_event))
            if oc is None or oc["count"] is None:
                arm["outcome_pending"] = True
            else:
                arm["outcomes"] += int(oc["count"])
            sr = latest_secondary.get((did, sec_metric_name))
            if sr is None or sr["numerator"] is None:
                arm["sec_pending"] = True
            else:
                arm["sec_num"] += int(sr["numerator"])
                arm["sec_den"] += int(sr["denominator"])

        arms_out = {}
        for arm_id, a in sorted(arms_data.items()):
            cpo = round(a["spend_usd"] / a["outcomes"], 2) if (not a["outcome_pending"] and a["outcomes"] > 0) else None
            sec_rate = round((a["sec_num"] / a["sec_den"]) * 100.0, 2) if (not a["sec_pending"] and a["sec_den"] > 0) else None
            arms_out[arm_id] = {
                "ad_ids": sorted(a["ad_ids"]),
                "delivery_ids": a["delivery_ids"],
                "spend_usd": clean_num(a["spend_usd"]),
                "outcomes": None if a["outcome_pending"] else a["outcomes"],
                "cost_per_outcome": cpo,
                "secondary_num": None if a["sec_pending"] else a["sec_num"],
                "secondary_den": None if a["sec_pending"] else a["sec_den"],
                "secondary_rate_pct": sec_rate,
                "meets_limit": _compare_limit(sec_rate, sec_operator, sec_limit_pct) if sec_rate is not None else None,
            }
        ab_tests_summary.append({
            "comparison_id": comp_id,
            "changed_element": rows[0]["changed_element"],
            "held_fixed": rows[0]["held_fixed"],
            "assignment_method": rows[0]["assignment_method"],
            "reported_on": rows[0]["reported_on"],
            "arms": arms_out,
        })

    # Summarize video segments with CTA clicks per 100 playbacks
    video_summary: list[dict[str, Any]] = []
    for v in bundle["video_segment_metrics"]:
        starts = int(v["playbacks_at_start"])
        ends = int(v["playbacks_at_end"])
        clicks = v.get("cta_clicks")
        d = dels_by_id.get(v["delivery_id"], {})
        video_summary.append({
            "segment_report_id": v["segment_report_id"],
            "delivery_id": v["delivery_id"],
            "ad_id": d.get("ad_id"),
            "start_sec": round(v["segment_start_ms"] / 1000.0, 2),
            "end_sec": round(v["segment_end_ms"] / 1000.0, 2),
            "playbacks_at_start": starts,
            "playbacks_at_end": ends,
            "retention_pct": round((ends / starts) * 100.0, 2) if starts > 0 else None,
            "cta_clicks": clicks,
            "cta_per_100_playbacks": round((clicks / starts) * 100.0, 2) if (clicks is not None and starts > 0) else None,
        })

    # Peer benchmark summary
    peer_summary: list[dict[str, Any]] = []
    peer_dels_by_ad: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for d in bundle["peer_deliveries"]:
        peer_dels_by_ad[d["ad_id"]].append(d)
    peer_scopes_by_id = {s["scope_id"]: s for s in bundle["peer_scopes"]}
    for ad_id, pdels in sorted(peer_dels_by_ad.items()):
        ad = ads_by_id.get(ad_id, {})
        for d in pdels:
            did = d["delivery_id"]
            oc = latest_outcomes.get((did, success_event))
            sr = latest_secondary.get((did, sec_metric_name))
            peer_summary.append({
                "ad_id": ad_id,
                "brand": ad.get("brand"),
                "ad_copy": ad.get("ad_copy"),
                "cta": ad.get("cta"),
                "media_path": ad.get("media_path"),
                "delivery_id": did,
                "scope": peer_scopes_by_id.get(d["scope_id"], {"scope_id": d["scope_id"]}),
                "spend_usd": clean_num(d["spend_usd"]),
                "outcome_report": oc,
                "secondary_report": sr,
            })

    return {
        "case_id": bundle["case_id"],
        "as_of": as_of,
        "decision_deadline": req["decision_deadline"],
        "budget_usd": clean_num(budget_usd),
        "objective": objective,
        "success_event": success_event,
        "secondary_metric": sec_metric_name,
        "secondary_operator": sec_operator,
        "secondary_limit_pct": clean_num(sec_limit_pct),
        "min_outcomes_required": min_outcomes_req,
        "is_reservation_alternative": is_reservation,
        "is_single_block_reservation": is_single_block,
        "shared_cap_usd": clean_num(shared_cap_usd),
        "has_qualitative_gate": qualitative_gate,
        "candidates": candidates,
        "recommended_allocations": recommended_allocations,
        "recommended_unallocated_budget_usd": clean_num(max(0.0, recommended_unallocated)),
        "ab_tests_summary": ab_tests_summary,
        "video_segments_summary": video_summary,
        "peer_benchmarks": peer_summary,
    }
