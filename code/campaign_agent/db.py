"""Read-only SQLite, CSV, and campaign brief loader with strict as_of temporal filtering."""

from __future__ import annotations

import csv
import os
import re
import sqlite3
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = REPO_ROOT / "dataset"
BRIEFS_DIR = DATASET_DIR / "campaign_briefs"
MEDIA_DIR = DATASET_DIR / "media"

DB_PATHS = {
    "case_scopes": DATASET_DIR / "case_scopes.sqlite",
    "ads": DATASET_DIR / "ads.sqlite",
    "delivery_report": DATASET_DIR / "delivery_report.sqlite",
    "outcome_reports": DATASET_DIR / "outcome_reports.sqlite",
    "secondary_reports": DATASET_DIR / "secondary_reports.sqlite",
    "ad_limits": DATASET_DIR / "ad_limits.sqlite",
    "ab_tests": DATASET_DIR / "ab_tests.sqlite",
    "video_segment_metrics": DATASET_DIR / "video_segment_metrics.sqlite",
}


def _connect_ro(db_path: Path) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _rows_to_dicts(rows: list[sqlite3.Row]) -> list[dict[str, Any]]:
    return [dict(r) for r in rows]


def load_requests(csv_path: Path | None = None) -> dict[str, dict[str, str]]:
    """Load marketing requests keyed by case_id."""
    target = csv_path or (DATASET_DIR / "marketing_requests.csv")
    requests: dict[str, dict[str, str]] = {}
    with open(target, "r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            requests[row["case_id"]] = row
    return requests


def load_all_requests_index() -> dict[str, dict[str, str]]:
    """Load both sample and scored requests so tools work in dev and prod."""
    merged: dict[str, dict[str, str]] = {}
    for fname in ("sample_marketing_requests.csv", "marketing_requests.csv"):
        path = DATASET_DIR / fname
        if path.exists():
            merged.update(load_requests(path))
    return merged


def load_campaign_briefs() -> dict[str, dict[str, str]]:
    """Load all campaign brief markdown files indexed by campaign_id."""
    briefs: dict[str, dict[str, str]] = {}
    for md_path in sorted(BRIEFS_DIR.glob("*.md")):
        text = md_path.read_text(encoding="utf-8")
        m = re.search(r"Campaign ID\*\*\s*`([^`]+)`", text)
        if m:
            cid = m.group(1).strip()
            briefs[cid] = {
                "campaign_id": cid,
                "filename": md_path.name,
                "content": text,
            }
    return briefs


def fetch_case_evidence(case_id: str, request_row: dict[str, str], brief: dict[str, str] | None) -> dict[str, Any]:
    """Retrieve the complete as_of-filtered evidence bundle for one case_id."""
    as_of = request_row["as_of"]
    campaign_id = request_row["campaign_id"]

    # 1. Scopes for this case
    with _connect_ro(DB_PATHS["case_scopes"]) as conn:
        scopes = _rows_to_dicts(
            conn.execute(
                "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id",
                (case_id,),
            ).fetchall()
        )
    scope_ids = [s["scope_id"] for s in scopes]
    scope_map = {s["scope_id"]: s for s in scopes}

    # 2. Campaign & peer ads catalog for this campaign_id
    with _connect_ro(DB_PATHS["ads"]) as conn:
        ads_list = _rows_to_dicts(
            conn.execute(
                "SELECT * FROM ads WHERE campaign_id = ? ORDER BY ad_id",
                (campaign_id,),
            ).fetchall()
        )
    ads_map = {a["ad_id"]: a for a in ads_list}
    peer_ad_ids = [a["ad_id"] for a in ads_list if a["ad_source"] == "peer"]

    # 3. Deliveries for case scopes (strictly delivery_date <= as_of)
    deliveries: list[dict[str, Any]] = []
    if scope_ids:
        ph = ",".join("?" * len(scope_ids))
        with _connect_ro(DB_PATHS["delivery_report"]) as conn:
            deliveries = _rows_to_dicts(
                conn.execute(
                    f"SELECT * FROM delivery_report WHERE scope_id IN ({ph}) AND delivery_date <= ? ORDER BY delivery_id",
                    (*scope_ids, as_of),
                ).fetchall()
            )

    # Also fetch peer deliveries for peer ads of this campaign (delivery_date <= as_of)
    peer_deliveries: list[dict[str, Any]] = []
    peer_scopes: dict[str, dict[str, Any]] = {}
    if peer_ad_ids:
        ph = ",".join("?" * len(peer_ad_ids))
        with _connect_ro(DB_PATHS["delivery_report"]) as conn:
            peer_deliveries = _rows_to_dicts(
                conn.execute(
                    f"SELECT * FROM delivery_report WHERE ad_id IN ({ph}) AND delivery_date <= ? ORDER BY delivery_id",
                    (*peer_ad_ids, as_of),
                ).fetchall()
            )
        peer_scope_ids = sorted({d["scope_id"] for d in peer_deliveries if d["scope_id"] not in scope_map})
        if peer_scope_ids:
            sph = ",".join("?" * len(peer_scope_ids))
            with _connect_ro(DB_PATHS["case_scopes"]) as conn:
                for row in conn.execute(
                    f"SELECT * FROM case_scopes WHERE scope_id IN ({sph})",
                    peer_scope_ids,
                ).fetchall():
                    d = dict(row)
                    peer_scopes[d["scope_id"]] = d

    case_delivery_ids = [d["delivery_id"] for d in deliveries]
    all_delivery_ids = sorted({d["delivery_id"] for d in deliveries + peer_deliveries})

    # Ensure any ad referenced in case deliveries is also in ads_map
    missing_ad_ids = sorted({d["ad_id"] for d in deliveries if d["ad_id"] not in ads_map})
    if missing_ad_ids:
        aph = ",".join("?" * len(missing_ad_ids))
        with _connect_ro(DB_PATHS["ads"]) as conn:
            for row in conn.execute(f"SELECT * FROM ads WHERE ad_id IN ({aph})", missing_ad_ids).fetchall():
                d = dict(row)
                ads_map[d["ad_id"]] = d

    # 4. A/B tests referencing case deliveries (reported_on <= as_of)
    ab_test_rows: list[dict[str, Any]] = []
    if case_delivery_ids:
        dph = ",".join("?" * len(case_delivery_ids))
        with _connect_ro(DB_PATHS["ab_tests"]) as conn:
            comp_ids = [
                r[0]
                for r in conn.execute(
                    f"SELECT DISTINCT comparison_id FROM ab_tests WHERE delivery_id IN ({dph}) AND reported_on <= ?",
                    (*case_delivery_ids, as_of),
                ).fetchall()
            ]
            if comp_ids:
                cph = ",".join("?" * len(comp_ids))
                ab_test_rows = _rows_to_dicts(
                    conn.execute(
                        f"SELECT * FROM ab_tests WHERE comparison_id IN ({cph}) AND reported_on <= ? ORDER BY comparison_id, arm_id, delivery_id",
                        (*comp_ids, as_of),
                    ).fetchall()
                )
    # Include any extra deliveries belonging to those ab_tests (filtered by delivery_date <= as_of)
    ab_extra_dids = sorted({r["delivery_id"] for r in ab_test_rows if r["delivery_id"] not in all_delivery_ids})
    if ab_extra_dids:
        eph = ",".join("?" * len(ab_extra_dids))
        with _connect_ro(DB_PATHS["delivery_report"]) as conn:
            for row in conn.execute(
                f"SELECT * FROM delivery_report WHERE delivery_id IN ({eph}) AND delivery_date <= ?",
                (*ab_extra_dids, as_of),
            ).fetchall():
                d = dict(row)
                deliveries.append(d)
                all_delivery_ids.append(d["delivery_id"])

    # 5. Outcome reports (reported_on <= as_of) -> keep all visible + latest per (delivery_id, event)
    outcome_rows: list[dict[str, Any]] = []
    if all_delivery_ids:
        dph = ",".join("?" * len(all_delivery_ids))
        with _connect_ro(DB_PATHS["outcome_reports"]) as conn:
            outcome_rows = _rows_to_dicts(
                conn.execute(
                    f"SELECT * FROM outcome_reports WHERE delivery_id IN ({dph}) AND reported_on <= ? ORDER BY delivery_id, event, reported_on, report_id",
                    (*all_delivery_ids, as_of),
                ).fetchall()
            )

    # 6. Secondary reports (reported_on <= as_of)
    secondary_rows: list[dict[str, Any]] = []
    if all_delivery_ids:
        dph = ",".join("?" * len(all_delivery_ids))
        with _connect_ro(DB_PATHS["secondary_reports"]) as conn:
            secondary_rows = _rows_to_dicts(
                conn.execute(
                    f"SELECT * FROM secondary_reports WHERE delivery_id IN ({dph}) AND reported_on <= ? ORDER BY delivery_id, metric, reported_on, report_id",
                    (*all_delivery_ids, as_of),
                ).fetchall()
            )

    # 7. Ad limits (reported_on <= as_of AND effective_on <= as_of; also include future effective_on <= decision_deadline? No, cutoff is as_of, though record all reported_on <= as_of with flag)
    ad_limits_rows: list[dict[str, Any]] = []
    if scope_ids:
        sph = ",".join("?" * len(scope_ids))
        with _connect_ro(DB_PATHS["ad_limits"]) as conn:
            ad_limits_rows = _rows_to_dicts(
                conn.execute(
                    f"SELECT * FROM ad_limits WHERE scope_id IN ({sph}) AND reported_on <= ? ORDER BY scope_id, ad_id, effective_on, reported_on, limit_id",
                    (*scope_ids, as_of),
                ).fetchall()
            )

    # 8. Video segment metrics (reported_on <= as_of)
    video_segments: list[dict[str, Any]] = []
    if all_delivery_ids:
        dph = ",".join("?" * len(all_delivery_ids))
        with _connect_ro(DB_PATHS["video_segment_metrics"]) as conn:
            video_segments = _rows_to_dicts(
                conn.execute(
                    f"SELECT * FROM video_segment_metrics WHERE delivery_id IN ({dph}) AND reported_on <= ? ORDER BY delivery_id, segment_start_ms",
                    (*all_delivery_ids, as_of),
                ).fetchall()
            )

    # Collect valid source_ids for guardrail citation grounding
    valid_source_ids: set[str] = {case_id, campaign_id}
    valid_source_ids.update(scope_ids)
    valid_source_ids.update(peer_scopes.keys())
    valid_source_ids.update(ads_map.keys())
    valid_source_ids.update(d["delivery_id"] for d in deliveries + peer_deliveries)
    valid_source_ids.update(o["report_id"] for o in outcome_rows)
    valid_source_ids.update(s["report_id"] for s in secondary_rows)
    valid_source_ids.update(l["limit_id"] for l in ad_limits_rows)
    valid_source_ids.update(t["comparison_id"] for t in ab_test_rows)
    valid_source_ids.update(v["segment_report_id"] for v in video_segments)

    return {
        "case_id": case_id,
        "as_of": as_of,
        "request": request_row,
        "brief": brief or {},
        "scopes": scopes,
        "peer_scopes": list(peer_scopes.values()),
        "ads": list(ads_map.values()),
        "deliveries": deliveries,
        "peer_deliveries": peer_deliveries,
        "outcome_reports": outcome_rows,
        "secondary_reports": secondary_rows,
        "ad_limits": ad_limits_rows,
        "ab_tests": ab_test_rows,
        "video_segment_metrics": video_segments,
        "valid_source_ids": sorted(valid_source_ids),
    }
