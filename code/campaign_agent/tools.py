"""ADK FunctionTools for campaign evidence retrieval, metric computation, and multimodal media inspection."""

from __future__ import annotations

import asyncio
import json
import os
import threading
from pathlib import Path
from typing import Any, Callable, Awaitable

from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.adk.tools.tool_context import ToolContext
from openai import AsyncOpenAI

from .calculator import summarize_case_metrics
from .db import (
    MEDIA_DIR,
    REPO_ROOT,
    fetch_case_evidence,
    load_all_requests_index,
    load_campaign_briefs,
)

# Load .env once if present so genai.Client() picks up credentials
_ENV_PATH = Path(__file__).resolve().parent / ".env"
if _ENV_PATH.exists():
    load_dotenv(_ENV_PATH)

MEDIA_CACHE_PATH = Path(__file__).resolve().parent / "media_cache.json"

_REQUESTS_CACHE: dict[str, dict[str, str]] | None = None
_BRIEFS_CACHE: dict[str, dict[str, str]] | None = None
_MEDIA_INSPECTION_CACHE: dict[str, dict[str, Any]] | None = None
_CACHE_LOCK = threading.Lock()
_GENAI_CLIENT: genai.Client | None = None
_MEDIA_USAGE_SINK: list[dict[str, Any]] = []
_RATE_LIMITER: Any = None


def set_media_rate_limiter(limiter: Any) -> None:
    """Register a shared AsyncRateLimiter for multimodal media calls."""
    global _RATE_LIMITER
    _RATE_LIMITER = limiter


def _get_requests() -> dict[str, dict[str, str]]:
    global _REQUESTS_CACHE
    with _CACHE_LOCK:
        if _REQUESTS_CACHE is None:
            _REQUESTS_CACHE = load_all_requests_index()
        return _REQUESTS_CACHE


def _get_briefs() -> dict[str, dict[str, str]]:
    global _BRIEFS_CACHE
    with _CACHE_LOCK:
        if _BRIEFS_CACHE is None:
            _BRIEFS_CACHE = load_campaign_briefs()
        return _BRIEFS_CACHE


def _load_media_cache() -> dict[str, dict[str, Any]]:
    global _MEDIA_INSPECTION_CACHE
    with _CACHE_LOCK:
        if _MEDIA_INSPECTION_CACHE is None:
            if MEDIA_CACHE_PATH.exists():
                try:
                    _MEDIA_INSPECTION_CACHE = json.loads(MEDIA_CACHE_PATH.read_text(encoding="utf-8"))
                except Exception:
                    _MEDIA_INSPECTION_CACHE = {}
            else:
                _MEDIA_INSPECTION_CACHE = {}
        return _MEDIA_INSPECTION_CACHE


def _save_media_cache_entry(ad_id: str, entry: dict[str, Any]) -> None:
    cache = _load_media_cache()
    with _CACHE_LOCK:
        cache[ad_id] = entry
        MEDIA_CACHE_PATH.write_text(json.dumps(cache, ensure_ascii=False, indent=2), encoding="utf-8")


def _get_genai_client() -> genai.Client:
    global _GENAI_CLIENT
    with _CACHE_LOCK:
        if _GENAI_CLIENT is None:
            _GENAI_CLIENT = genai.Client()
        return _GENAI_CLIENT


def drain_media_usage_records() -> list[dict[str, Any]]:
    """Pop recorded multimodal tool usage entries for telemetry aggregation."""
    with _CACHE_LOCK:
        items = list(_MEDIA_USAGE_SINK)
        _MEDIA_USAGE_SINK.clear()
        return items


def get_campaign_context(case_id: str, tool_context: ToolContext) -> dict[str, Any]:
    """Retrieve the marketing request, campaign brief, and as_of-filtered evidence bundle for a case_id.

    Call this together with compute_metric_summary(case_id) in your first turn.
    """
    requests = _get_requests()
    req = requests.get(case_id)
    if req is None:
        return {"error": f"Unknown case_id: {case_id}"}

    briefs = _get_briefs()
    brief = briefs.get(req["campaign_id"], {})
    bundle = fetch_case_evidence(case_id=case_id, request_row=req, brief=brief)

    # Persist canonical evidence in session state for deterministic tools and guardrails
    tool_context.state["active_case_id"] = case_id
    tool_context.state["evidence_bundle"] = bundle
    tool_context.state["valid_source_ids"] = bundle["valid_source_ids"]

    media_cache = _load_media_cache()
    cached_media = {
        a["ad_id"]: media_cache[a["ad_id"]]["visual_summary"]
        for a in bundle["ads"]
        if a["ad_id"] in media_cache
    }

    return {
        "case_id": case_id,
        "as_of": bundle["as_of"],
        "request": bundle["request"],
        "brief_filename": brief.get("filename"),
        "brief_content": brief.get("content", ""),
        "scopes": bundle["scopes"],
        "ads": bundle["ads"],
        "cached_media_summaries": cached_media,
        "deliveries": [
            {
                "delivery_id": d["delivery_id"],
                "scope_id": d["scope_id"],
                "ad_id": d["ad_id"],
                "delivery_date": d["delivery_date"],
                "impressions": d["impressions"],
                "clicks": d["clicks"],
                "spend_usd": d["spend_usd"],
            }
            for d in bundle["deliveries"]
        ],
        "ad_limits": bundle["ad_limits"],
        "ab_tests": bundle["ab_tests"],
        "video_segment_metrics": bundle["video_segment_metrics"],
        "peer_scopes": bundle["peer_scopes"],
    }


def compute_metric_summary(case_id: str, tool_context: ToolContext) -> dict[str, Any]:
    """Compute verified primary/secondary metrics, limit checks, effective caps, A/B arms, and video segments.

    Call this in parallel with get_campaign_context(case_id) in your first turn.
    """
    bundle = tool_context.state.get("evidence_bundle")
    if not bundle or bundle.get("case_id") != case_id:
        ctx_res = get_campaign_context(case_id=case_id, tool_context=tool_context)
        if "error" in ctx_res:
            return ctx_res
        bundle = tool_context.state["evidence_bundle"]

    summary = summarize_case_metrics(bundle)
    tool_context.state["metric_summary"] = summary
    return summary


async def inspect_creative_media(ad_id: str, focus_question: str, tool_context: ToolContext) -> dict[str, Any]:
    """Inspect the image (.jpg) or video (.mp4) asset for a campaign or peer ad_id using multimodal Gemini.

    Use this when visual scenes, on-screen text, timestamps, cup/product counts, or creative edits
    affect recommendations or A/B test proposals. Results are cached on disk per ad_id.
    """
    bundle = tool_context.state.get("evidence_bundle")
    if not bundle:
        return {"error": "Call get_campaign_context(case_id) before inspect_creative_media."}

    ads_map = {a["ad_id"]: a for a in bundle.get("ads", [])}
    ad = ads_map.get(ad_id)
    if not ad:
        return {"error": f"ad_id '{ad_id}' is not part of this case's campaign or peer catalog."}

    rel_media_path = ad.get("media_path") or ""
    if not rel_media_path:
        return {
            "ad_id": ad_id,
            "media_path": "",
            "note": "This ad is text-only and has no attached image or video file.",
            "ad_copy": ad.get("ad_copy"),
            "cta": ad.get("cta"),
        }

    media_root = MEDIA_DIR.resolve()
    full_path = (REPO_ROOT / "dataset" / rel_media_path).resolve()
    if not full_path.is_relative_to(media_root) or not full_path.is_file():
        return {"error": f"Media file not found or outside allowed directory: {rel_media_path}"}

    cache = _load_media_cache()
    if ad_id in cache:
        return dict(cache[ad_id], cached=True)

    ext = full_path.suffix.lower()
    mime_type = "video/mp4" if ext == ".mp4" else "image/jpeg"
    media_bytes = full_path.read_bytes()

    prompt = (
        f"Inspect creative asset {ad_id} (brand: {ad.get('brand')}, source: {ad.get('ad_source')}).\n"
        f"Ad copy: {ad.get('ad_copy')!r}\n"
        f"CTA: {ad.get('cta')!r}\n"
        f"Focus question: {focus_question}\n\n"
        "Give a thorough, factual visual and text inventory using ONLY what is directly visible or audible:\n"
        "1. For videos: list EVERY scene from 00:00 to end with exact 00:ss–00:ss timestamps, phone/UI/product demo shots, "
        "verbatim on-screen text overlays, and spoken audio/CTA.\n"
        "2. For images: list exact counts of featured items (e.g., 1 cup vs 2 cups), product details, verbatim text overlays, "
        "setting/background, and composition."
    )

    # Use OpenAI-compatible local gateway when OPENAI_API_KEY is configured and GOOGLE_API_KEY is absent
    if os.getenv("OPENAI_API_KEY") and not os.getenv("GOOGLE_API_KEY") and ext != ".mp4":
        import base64
        b64 = base64.b64encode(media_bytes).decode("ascii")
        oai_model = os.getenv("LOCAL_LLM_MODEL", "auto")
        if _RATE_LIMITER is not None:
            await _RATE_LIMITER.acquire()
        oai_client = AsyncOpenAI(
            base_url=os.getenv("OPENAI_API_BASE"),
            api_key=os.environ["OPENAI_API_KEY"],
        )
        oai_resp = await oai_client.chat.completions.create(
            model=oai_model,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{b64}"}},
                ],
            }],
            temperature=0.1,
        )
        u = oai_resp.usage
        if u is not None:
            with _CACHE_LOCK:
                _MEDIA_USAGE_SINK.append({
                    "case_id": bundle.get("case_id"),
                    "source": "inspect_creative_media",
                    "model": getattr(oai_resp, "model", None) or oai_model,
                    "prompt_tokens": int(getattr(u, "prompt_tokens", 0) or 0),
                    "output_tokens": int(getattr(u, "completion_tokens", 0) or 0),
                    "thoughts_tokens": 0,
                    "cached_tokens": 0,
                    "total_tokens": int(getattr(u, "total_tokens", 0) or 0),
                })
        result = {
            "ad_id": ad_id,
            "media_path": rel_media_path,
            "mime_type": mime_type,
            "visual_summary": oai_resp.choices[0].message.content or "",
            "cached": False,
        }
        _save_media_cache_entry(ad_id, result)
        return result

    if not os.getenv("GOOGLE_API_KEY"):
        return {
            "ad_id": ad_id,
            "media_path": rel_media_path,
            "note": "Video inspection skipped without GOOGLE_API_KEY; rely on video_segment_metrics, ad_copy, and cta.",
            "ad_copy": ad.get("ad_copy"),
            "cta": ad.get("cta"),
        }

    model_name = os.getenv("MEDIA_INSPECTION_MODEL", "gemini-4-neon")
    client = _get_genai_client()
    fallback_models = [model_name]
    for fb in ("gemini-4-neon", "gemini-3.5-flash"):
        if fb not in fallback_models:
            fallback_models.append(fb)

    response = None
    last_exc: Exception | None = None
    for candidate_model in fallback_models:
        try:
            if _RATE_LIMITER is not None:
                await _RATE_LIMITER.acquire()
            response = await client.aio.models.generate_content(
                model=candidate_model,
                contents=[
                    types.Part.from_bytes(data=media_bytes, mime_type=mime_type),
                    prompt,
                ],
                config=types.GenerateContentConfig(temperature=0.1),
            )
            model_name = candidate_model
            break
        except Exception as exc:
            last_exc = exc
    if response is None:
        return {"error": f"Media inspection failed for {ad_id}: {last_exc}"}

    usage = response.usage_metadata
    if usage is not None:
        with _CACHE_LOCK:
            _MEDIA_USAGE_SINK.append({
                "case_id": bundle.get("case_id"),
                "source": "inspect_creative_media",
                "model": getattr(response, "model_version", None) or model_name,
                "prompt_tokens": int(getattr(usage, "prompt_token_count", 0) or 0),
                "output_tokens": int(getattr(usage, "candidates_token_count", 0) or 0),
                "thoughts_tokens": int(getattr(usage, "thoughts_token_count", 0) or 0),
                "cached_tokens": int(getattr(usage, "cached_content_token_count", 0) or 0),
                "total_tokens": int(getattr(usage, "total_token_count", 0) or 0),
            })

    result = {
        "ad_id": ad_id,
        "media_path": rel_media_path,
        "mime_type": mime_type,
        "visual_summary": response.text or "",
        "cached": False,
    }
    _save_media_cache_entry(ad_id, result)
    return result
