"""Step 3 — Per-video LLM analysis.

For each video the LLM reads title + description + tags + transcript and
returns a fixed set of fields. "category" is picked from a FIXED list (config)
so that Step 4 can count categories across the 12 videos.
"""
from __future__ import annotations

from typing import List

from .llm import LLMClient

FORMATS = [
    "review", "comparison", "buying_guide", "unboxing", "tutorial", "news_update",
    "tips_tricks", "vlog", "reaction", "entertainment", "educational", "other",
]

SYSTEM_PROMPT = """You analyze a single YouTube video for an influencer-marketing team.
The transcript may be in Telugu, Hindi, Tamil or another Indian language, in native
script, romanized, or mixed with English. Auto-generated transcripts contain errors;
infer meaning sensibly. Answer ONLY with one JSON object, no extra text.
Write all free-text fields in English."""

USER_TEMPLATE = """VIDEO
Title: {title}
Duration: {duration} seconds ({kind})
Views: {views}
Tags: {tags}

Description:
{description}

Transcript ({transcript_note}):
{transcript}

Return JSON with exactly these keys:
{{
  "category": one of {categories},
  "sub_niche": "specific niche, e.g. 'budget smartphones under 15k' or 'water heaters'",
  "main_topic": "what this video is about in under 12 words",
  "format": one of {formats},
  "products_mentioned": ["specific products/models named"],
  "brands_mentioned": ["brands named"],
  "sponsored": {{
    "is_sponsored": true/false,
    "sponsor_brands": ["brands that paid for this video or a segment"],
    "evidence": "short reason, e.g. 'says sponsored by boAt at start' or 'paid partnership'; empty if not sponsored"
  }},
  "has_affiliate_links": true/false  (description has Amazon/Flipkart/affiliate/buy links),
  "price_range_discussed": "e.g. 'under Rs 7000'; null if none",
  "spoken_language": "e.g. 'Telugu', 'Telugu-English mix', 'Hindi', 'English'",
  "tone": "e.g. 'casual and friendly', 'energetic', 'informative'",
  "audience_level": one of ["beginner", "intermediate", "expert"],
  "target_viewer_hint": "who this video seems made for, e.g. 'students buying first phone', 'homemakers buying appliances'",
  "summary": "1-2 sentence English summary",
  "confidence": one of ["high", "medium", "low"]  (low if transcript is missing or very short)
}}"""


def _truncate_transcript(text: str, max_chars: int) -> str:
    """Keep the start (intro + sponsor segment) and the end (outro + calls to action)."""
    if len(text) <= max_chars:
        return text
    head = int(max_chars * 0.75)
    tail = max_chars - head
    return text[:head] + "\n[... middle cut ...]\n" + text[-tail:]


def build_prompt(video: dict, categories: List[str], cfg: dict) -> str:
    t = (video.get("transcript") or {})
    t_text = t.get("text") or ""
    if not t_text:
        note, t_text = "NOT AVAILABLE — rely on title, description and tags", "(none)"
    elif len(t_text) < cfg["min_transcript_chars"]:
        note = f"VERY SHORT ({len(t_text)} chars, source={t.get('source')}) — rely more on title/description/tags"
    else:
        note = f"source={t.get('source')}, language={t.get('language')}"

    description = (video.get("description") or "")[: cfg["max_description_chars"]]
    tags = ", ".join((video.get("tags") or [])[:30]) or "(none)"

    return USER_TEMPLATE.format(
        title=video.get("title", ""),
        duration=video.get("duration_seconds", 0),
        kind="Short" if video.get("is_short") else "long-form",
        views=video.get("views", 0),
        tags=tags,
        description=description or "(empty)",
        transcript_note=note,
        transcript=_truncate_transcript(t_text, cfg["max_transcript_chars"]),
        categories=categories,
        formats=FORMATS,
    )


def _clean(result: dict, categories: List[str]) -> dict:
    """Force enum fields back into their allowed values."""
    if result.get("category") not in categories:
        result["category_raw"] = result.get("category")
        result["category"] = "Other"
    if result.get("format") not in FORMATS:
        result["format_raw"] = result.get("format")
        result["format"] = "other"
    sp = result.get("sponsored") or {}
    result["sponsored"] = {
        "is_sponsored": bool(sp.get("is_sponsored", False)),
        "sponsor_brands": sp.get("sponsor_brands") or [],
        "evidence": sp.get("evidence") or "",
    }
    for key in ("products_mentioned", "brands_mentioned"):
        if not isinstance(result.get(key), list):
            result[key] = []
    return result


def analyze_video(llm: LLMClient, model: str, video: dict, categories: List[str], cfg: dict) -> dict:
    prompt = build_prompt(video, categories, cfg)
    result = llm.chat_json(model=model, system=SYSTEM_PROMPT, user=prompt)
    return _clean(result, categories)