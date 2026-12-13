"""Batch runner for the Campaign Budget Allocation ADK Agent."""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import re
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from google.genai import types

# Ensure `code/` is on sys.path when invoked as `python code/main.py` from repo root
CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

ENV_PATH = CODE_DIR / "campaign_agent" / ".env"
if ENV_PATH.exists():
    load_dotenv(ENV_PATH, override=True)

from campaign_agent.agent import DEFAULT_MODEL, create_runner
from campaign_agent.calculator import summarize_case_metrics
from campaign_agent.db import DATASET_DIR, fetch_case_evidence, load_campaign_briefs, load_requests
from campaign_agent.guardrails import AsyncRateLimiter, validate_plan_against_state
from campaign_agent.schemas import OUTPUT_CSV_COLUMNS, CampaignPlanOutput, extract_plan_json, plan_to_csv_row


def _build_prompt(row: dict[str, str]) -> str:
    return (
        f"Produce a CampaignPlanOutput for case_id `{row['case_id']}`.\n"
        f"Campaign ID: {row['campaign_id']}\n"
        f"Evidence Cutoff (as_of): {row['as_of']}\n"
        f"Decision Deadline: {row['decision_deadline']}\n"
        f"Budget (USD): {row['budget_usd']}\n"
        f"Objective: {row['objective']}\n"
        f"Success Event: {row['success_event']}\n"
        f"Outcome Value (USD): {row.get('outcome_value_usd') or 'N/A'}\n"
        f"Incentive Cost (USD): {row.get('incentive_cost_usd') or 'N/A'}\n"
        f"Secondary Limit: {row['secondary_metric']} {row['secondary_operator']} {row['secondary_limit_pct']}%\n"
        f"Client Question: {row['question']}\n\n"
        "Start by calling `get_campaign_context` and `compute_metric_summary` for this case_id. "
        "Call `inspect_creative_media` only when visual/video details or timestamps are needed."
    )


async def _run_turn(
    runner: Any,
    session_id: str,
    user_id: str,
    text: str,
) -> tuple[list[dict[str, Any]], str]:
    content = types.Content(role="user", parts=[types.Part.from_text(text=text)])
    events_log: list[dict[str, Any]] = []
    final_text = ""

    async for event in runner.run_async(
        user_id=user_id,
        session_id=session_id,
        new_message=content,
    ):
        ev_info: dict[str, Any] = {"author": event.author}
        if event.content and event.content.parts:
            fcalls = []
            fresps = []
            texts = []
            for p in event.content.parts:
                if getattr(p, "function_call", None):
                    fcalls.append({"name": p.function_call.name, "args": dict(p.function_call.args or {})})
                if getattr(p, "function_response", None):
                    fresps.append({"name": p.function_response.name})
                if getattr(p, "text", None):
                    texts.append(p.text)
            if fcalls:
                ev_info["function_calls"] = fcalls
            if fresps:
                ev_info["function_responses"] = fresps
            if texts:
                joined = "".join(texts).strip()
                ev_info["text_preview"] = joined[:400]
                if event.is_final_response():
                    final_text = joined
        events_log.append(ev_info)
    return events_log, final_text


def _extract_retry_delay(exc: Exception) -> float | None:
    m = re.search(r"retry in (\d+(?:\.\d+)?)s", str(exc), re.IGNORECASE)
    if m:
        return float(m.group(1))
    m2 = re.search(r"retryDelay['\"]?\s*:\s*['\"](\d+)s", str(exc), re.IGNORECASE)
    if m2:
        return float(m2.group(1))
    return None


async def process_case(
    row: dict[str, str],
    briefs: dict[str, dict[str, str]],
    model: str,
    trace_dir: Path,
    semaphore: asyncio.Semaphore,
    rate_limiter: AsyncRateLimiter | None = None,
    max_guardrail_retries: int = 2,
    max_api_retries: int = 6,
) -> tuple[dict[str, str], dict[str, Any]]:
    """Run one marketing request through ADK Runner with guardrails and retry."""
    case_id = row["case_id"]
    trace_path = trace_dir / f"{case_id}.json"

    async with semaphore:
        last_err: Exception | None = None
        for attempt in range(max_api_retries):
            runner, session_service, usage_plugin, _ = create_runner(model=model, rate_limiter=rate_limiter)
            user_id = "batch_user"
            session_id = f"{case_id}_{uuid.uuid4().hex[:8]}"
            await session_service.create_session(
                app_name=runner.app_name,
                user_id=user_id,
                session_id=session_id,
                state={"active_case_id": case_id},
            )
            try:
                t0 = time.perf_counter()
                all_events: list[dict[str, Any]] = []
                events, final_text = await _run_turn(runner, session_id, user_id, _build_prompt(row))
                all_events.extend(events)

                session = await session_service.get_session(
                    app_name=runner.app_name,
                    user_id=user_id,
                    session_id=session_id,
                )
                state = session.state if session else {}
                guardrail_errors = list(state.get("guardrail_errors") or [])
                validated_dict = state.get("validated_plan")

                # Parse final text directly if plugin didn't populate validated_plan yet
                if validated_dict is None and final_text:
                    try:
                        parsed = extract_plan_json(final_text)
                        bundle = state.get("evidence_bundle") or fetch_case_evidence(
                            case_id, row, briefs.get(row["campaign_id"], {})
                        )
                        summary = state.get("metric_summary") or summarize_case_metrics(bundle)
                        guardrail_errors = validate_plan_against_state(parsed, bundle, summary)
                        if not guardrail_errors:
                            validated_dict = parsed.model_dump()
                    except Exception as exc:
                        guardrail_errors = [f"Final output parse error: {exc}"]

                # Guardrail correction turns inside the same ADK session
                retries_used = 0
                while (validated_dict is None or guardrail_errors) and retries_used < max_guardrail_retries:
                    retries_used += 1
                    err_text = "; ".join(guardrail_errors) if guardrail_errors else "Missing valid CampaignPlanOutput JSON."
                    fix_prompt = (
                        f"Guardrail validation failed for {case_id}:\n- {err_text}\n\n"
                        "Correct these exact issues using the retrieved evidence and return a valid CampaignPlanOutput."
                    )
                    fix_events, final_text = await _run_turn(runner, session_id, user_id, fix_prompt)
                    all_events.extend(fix_events)

                    session = await session_service.get_session(
                        app_name=runner.app_name,
                        user_id=user_id,
                        session_id=session_id,
                    )
                    state = session.state if session else {}
                    guardrail_errors = list(state.get("guardrail_errors") or [])
                    validated_dict = state.get("validated_plan")
                    if validated_dict is None and final_text:
                        try:
                            parsed = extract_plan_json(final_text)
                            bundle = state.get("evidence_bundle") or fetch_case_evidence(
                                case_id, row, briefs.get(row["campaign_id"], {})
                            )
                            summary = state.get("metric_summary") or summarize_case_metrics(bundle)
                            guardrail_errors = validate_plan_against_state(parsed, bundle, summary)
                            if not guardrail_errors:
                                validated_dict = parsed.model_dump()
                        except Exception as exc:
                            guardrail_errors = [f"Final output parse error: {exc}"]

                if validated_dict is not None:
                    plan = CampaignPlanOutput.model_validate(validated_dict)
                else:
                    # Last-resort parse of final_text so issues are surfaced transparently by evaluator
                    plan = extract_plan_json(final_text)

                elapsed = round(time.perf_counter() - t0, 2)
                csv_row = plan_to_csv_row(case_id, plan)
                usage_records = usage_plugin.snapshot()

                trace_obj = {
                    "case_id": case_id,
                    "campaign_id": row["campaign_id"],
                    "as_of": row["as_of"],
                    "elapsed_sec": elapsed,
                    "guardrail_retries": retries_used,
                    "guardrail_errors": guardrail_errors,
                    "guardrail_passed": len(guardrail_errors) == 0,
                    "events": all_events,
                    "usage": usage_records,
                    "csv_row": csv_row,
                }
                trace_path.write_text(json.dumps(trace_obj, ensure_ascii=False, indent=2), encoding="utf-8")
                return csv_row, trace_obj
            except Exception as exc:
                last_err = exc
                parsed_delay = _extract_retry_delay(exc)
                wait_sec = max(parsed_delay + 2.0, min(45.0, 2.0 * (2**attempt))) if parsed_delay else min(45.0, 3.0 * (2**attempt))
                print(f"[{case_id}] Attempt {attempt + 1}/{max_api_retries} failed ({str(exc)[:180]}); retrying in {wait_sec:.1f}s")
                await asyncio.sleep(wait_sec)

        raise RuntimeError(f"Case {case_id} failed after {max_api_retries} attempts: {last_err}")


async def run_batch(args: argparse.Namespace) -> None:
    input_path = Path(args.input)
    output_path = Path(args.output)
    trace_dir = Path(args.trace_dir)
    trace_dir.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    requests_map = load_requests(input_path)
    ordered_rows = list(requests_map.values())
    if args.case_ids:
        wanted = {c.strip() for c in args.case_ids.split(",") if c.strip()}
        ordered_rows = [r for r in ordered_rows if r["case_id"] in wanted]
    if args.limit is not None:
        ordered_rows = ordered_rows[: args.limit]

    briefs = load_campaign_briefs()
    semaphore = asyncio.Semaphore(args.concurrency)
    rate_limiter = AsyncRateLimiter(args.rpm) if args.rpm > 0 else None

    results_by_id: dict[str, dict[str, str]] = {}
    traces_by_id: dict[str, dict[str, Any]] = {}
    pending_rows: list[dict[str, str]] = []

    for r in ordered_rows:
        cid = r["case_id"]
        tpath = trace_dir / f"{cid}.json"
        if (args.resume or args.only_missing) and tpath.exists():
            try:
                tdata = json.loads(tpath.read_text(encoding="utf-8"))
                if tdata.get("csv_row") and (args.only_missing or tdata.get("guardrail_passed")):
                    results_by_id[cid] = tdata["csv_row"]
                    traces_by_id[cid] = tdata
                    continue
            except Exception:
                pass
        pending_rows.append(r)

    print(
        f"Running {len(pending_rows)} pending cases (resumed {len(results_by_id)}) "
        f"with model={args.model}, concurrency={args.concurrency}, rpm={args.rpm}..."
    )
    t_start = time.perf_counter()

    tasks = [
        process_case(
            row=r,
            briefs=briefs,
            model=args.model,
            trace_dir=trace_dir,
            semaphore=semaphore,
            rate_limiter=rate_limiter,
        )
        for r in pending_rows
    ]

    completed = 0
    for coro in asyncio.as_completed(tasks):
        csv_row, trace_obj = await coro
        cid = csv_row["case_id"]
        results_by_id[cid] = csv_row
        traces_by_id[cid] = trace_obj
        completed += 1
        if completed % 10 == 0 or completed == len(pending_rows):
            elapsed = time.perf_counter() - t_start
            print(f"Progress: {completed}/{len(pending_rows)} completed in {elapsed:.1f}s")

    # Write output.csv preserving exact input order, UTF-8, LF line endings
    tmp_out = output_path.with_suffix(".csv.tmp")
    with open(tmp_out, "w", encoding="utf-8", newline="\n") as f:
        writer = csv.DictWriter(f, fieldnames=OUTPUT_CSV_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for r in ordered_rows:
            writer.writerow(results_by_id[r["case_id"]])
    tmp_out.replace(output_path)

    # Save aggregated usage summary for evaluation/usage_report.md
    usage_all: list[dict[str, Any]] = []
    for r in ordered_rows:
        t = traces_by_id.get(r["case_id"], {})
        usage_all.extend(t.get("usage", []))
    usage_out = CODE_DIR / "evaluation" / "usage_raw.json"
    usage_out.parent.mkdir(parents=True, exist_ok=True)
    usage_out.write_text(
        json.dumps(
            {
                "num_requests": len(ordered_rows),
                "input_csv": str(input_path),
                "output_csv": str(output_path),
                "records": usage_all,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Wrote {len(ordered_rows)} rows to {output_path} and usage telemetry to {usage_out}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Campaign Budget Allocation ADK Agent")
    parser.add_argument("--input", default=str(DATASET_DIR / "marketing_requests.csv"))
    parser.add_argument("--output", default=str(REPO_ROOT / "output.csv"))
    parser.add_argument("--sample", action="store_true", help="Run on dataset/sample_marketing_requests.csv")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of requests")
    parser.add_argument("--case-ids", default=None, help="Comma-separated case_ids to run")
    parser.add_argument("--concurrency", type=int, default=3, help="Max concurrent requests")
    parser.add_argument("--rpm", type=float, default=4.5, help="Max LLM requests per minute (0 disables throttling)")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Gemini model name")
    parser.add_argument("--trace-dir", default=str(CODE_DIR / "evaluation" / "traces"))
    parser.add_argument("--resume", action="store_true", help="Reuse existing passing traces in trace-dir")
    parser.add_argument("--only-missing", action="store_true", help="Reuse any existing valid trace csv_row and run only missing case_ids")
    args = parser.parse_args()
    if args.sample:
        args.input = str(DATASET_DIR / "sample_marketing_requests.csv")
        if args.output == str(REPO_ROOT / "output.csv"):
            args.output = str(CODE_DIR / "evaluation" / "sample_pred.csv")
        if args.trace_dir == str(CODE_DIR / "evaluation" / "traces"):
            args.trace_dir = str(CODE_DIR / "evaluation" / "sample_traces")
    return args


if __name__ == "__main__":
    asyncio.run(run_batch(parse_args()))
