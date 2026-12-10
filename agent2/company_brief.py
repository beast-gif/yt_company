"""Mode 2 — turn a company brief into a 'virtual profile' that Steps 5-7 can read
in place of a real creator's profile (1 LLM call).

e.g. "small fitness supplement brands in India looking for promotion"
"""
from __future__ import annotations

import re

from agent1.llm import LLMClient

SYSTEM_PROMPT = """You turn a brief about which COMPANIES to find into structured filters.
Only fill what the brief says or clearly implies; use null otherwise.
Answer ONLY with one JSON object."""

USER_TEMPLATE = """BRIEF:
{brief}

Return:
{{
  "primary_niche": "short category, e.g. 'Fitness & Health', 'Tech & Gadgets'",
  "sub_niche_themes": ["2-4 short themes, e.g. 'protein supplements', 'pre-workout'"],
  "brand_fit_categories": ["5-10 specific product/service categories the companies should sell"],
  "company_size": "small" | "medium" | "big" | null,
  "promotion_only": true if the brief asks for companies looking for promotion / influencer
                    marketing / sponsorships, else false,
  "target_customers": "who the companies sell to, if stated, else null",
  "audience_buying_power": "price range the end customers can afford, e.g. 'Rs 1,000-3,000', or null",
  "language": "audience language if stated, else null",
  "region": "two-letter country code, default 'IN'"
}}"""


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:50] or "brief"


def parse_company_brief(llm: LLMClient, model: str, brief: str) -> dict:
    out = llm.chat_json(model=model, system=SYSTEM_PROMPT, max_tokens=900,
                        user=USER_TEMPLATE.format(brief=brief))
    if out.get("company_size") not in ("small", "medium", "big"):
        out["company_size"] = None
    out["promotion_only"] = bool(out.get("promotion_only"))
    out["region"] = (out.get("region") or "IN").upper()
    out["sub_niche_themes"] = out.get("sub_niche_themes") or []
    out["brand_fit_categories"] = out.get("brand_fit_categories") or []
    return out


def virtual_profile(parsed: dict, brief: str) -> dict:
    """Same shape as an Agent 1 profile, as far as Steps 5-7 need it."""
    def v(x):
        return {"value": x, "confidence": "high" if x else "low"}

    return {
        "channel": {
            "channel_id": f"brief-{slugify(brief)}",
            "title": f"Brief: {brief[:60]}",
            "handle": None,
            "country": parsed["region"],
            "subscribers": None,
        },
        "metrics": {
            "niche": {
                "primary_niche": parsed.get("primary_niche") or brief[:40],
                "sub_niche_themes": parsed["sub_niche_themes"],
                "top_sub_niches": parsed["sub_niche_themes"],
            },
            "brands": {"past_sponsors": {}, "brands_mentioned": {}},
            "size_tier": None,
        },
        "audience": {
            "primary_language": v(parsed.get("language")),
            "region": v(parsed["region"]),
            "life_stage": v(parsed.get("target_customers")),
            "buying_power": v(parsed.get("audience_buying_power")),
        },
        "brand_fit_categories": parsed["brand_fit_categories"],
    }