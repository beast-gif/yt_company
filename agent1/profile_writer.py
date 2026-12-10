"""Step 4c — One LLM call per channel to interpret the computed metrics.

The LLM only sees numbers computed in aggregator.py (plus short text hints),
so it interprets the data but can't invent metrics.
"""
from __future__ import annotations

import json

from .llm import LLMClient

_RANK = {"low": 0, "medium": 1, "high": 2}

SYSTEM_PROMPT = """You are an influencer-marketing analyst. You get computed metrics about one
YouTube channel and write an audience profile for brands. Base every statement on the metrics
given. Do not invent numbers. Answer ONLY with one JSON object, in English."""

USER_TEMPLATE = """CHANNEL
Title: {title}
Handle: {handle}
Country: {country}
Subscribers: {subs}
Channel description: {description}

COMPUTED METRICS (from the last {n} videos and {n_comments} labeled comments):
{metrics}

Comment-based confidence cap: "{cap}". Fields inferred mainly from comments (age_group,
life_stage, gender_skew) must not have a confidence above this cap. If comments are few,
lean on content cues (spoken language, price ranges, target_viewer_hints, audience_level).

Return JSON with exactly these keys:
{{
  "audience": {{
    "primary_language": {{"value": "...", "confidence": "high|medium|low"}},
    "region": {{"value": "...", "confidence": "..."}},
    "age_group": {{"value": "e.g. 18-25", "confidence": "..."}},
    "life_stage": {{"value": "e.g. mostly students and young professionals", "confidence": "..."}},
    "gender_skew": {{"value": "e.g. mostly male / mixed / unclear", "confidence": "..."}},
    "interests": ["up to 6"],
    "buying_power": {{"value": "e.g. budget (Rs 300-3,000 products)", "confidence": "..."}},
    "purchase_readiness": {{"value": "short description", "confidence": "..."}}
  }},
  "content_summary": "2 sentences on what the creator makes and how",
  "brand_fit_categories": ["5-10 specific product/service categories that would suit sponsoring this creator"],
  "strengths": ["2-4 short points for brands"],
  "risks": ["0-3 short points, e.g. Shorts-heavy, low engagement, inconsistent niche, few comments"],
  "summary": "one sentence pitch for a brand"
}}"""


def _cap(field: dict, cap: str) -> dict:
    if not isinstance(field, dict):
        return {"value": None, "confidence": "low"}
    conf = field.get("confidence", "low")
    if _RANK.get(conf, 0) > _RANK[cap]:
        field["confidence"] = cap
    return field


def write_profile(llm: LLMClient, model: str, bundle: dict, metrics: dict) -> dict:
    ch = bundle["channel"]
    cap = metrics["comment_audience"].get("confidence", "low")
    user = USER_TEMPLATE.format(
        title=ch["title"],
        handle=ch.get("handle") or "-",
        country=ch.get("country") or "unknown",
        subs=ch.get("subscribers") if ch.get("subscribers") is not None else "hidden",
        description=(ch.get("description") or "")[:800] or "(empty)",
        n=metrics["content"]["videos_analyzed"],
        n_comments=metrics["comment_audience"].get("comments_labeled", 0),
        metrics=json.dumps(metrics, ensure_ascii=False, indent=1),
        cap=cap,
    )
    result = llm.chat_json(model=model, system=SYSTEM_PROMPT, user=user, max_tokens=2000)

    # Enforce the confidence cap on comment-driven fields in code, not just in the prompt
    aud = result.get("audience") or {}
    for key in ("age_group", "life_stage", "gender_skew"):
        aud[key] = _cap(aud.get(key), cap)
    result["audience"] = aud
    return result