"""Step 5a — Turn a YouTuber profile into web + YouTube search queries (1 LLM call)."""
from __future__ import annotations

import json

from agent1.llm import LLMClient

SYSTEM_PROMPT = """You plan web searches to find COMPANIES (brands that make or sell their own
products or services) that could sponsor a specific YouTube creator.
Prefer companies in the creator's country. Answer ONLY with one JSON object."""

USER_TEMPLATE = """CREATOR PROFILE
Primary niche: {primary}
Sub-niche themes: {themes}
Brand-fit categories: {fit}
Audience: {audience}
Country/region: {region}
Past sponsors: {sponsors}
Brands they already mention: {brands}

Write search queries in 4 groups:
- niche_queries ({n_niche}): find brands selling products in the brand-fit categories,
  matched to the audience's buying power. e.g. "budget TWS earbuds brands India"
- promotion_queries ({n_promo}): find brands in these categories that actively do influencer /
  YouTuber marketing, creator or affiliate programs, or brand ambassador campaigns.
  e.g. "earbuds brand influencer marketing campaign India"
- growth_queries ({n_growth}): find newer or growing brands in these categories: recent funding,
  new product launches, D2C startups. e.g. "consumer electronics D2C startup raises funding India"
- youtube_queries ({n_yt}): YouTube searches that would find OTHER creators in the same niche and
  language whose videos are likely sponsored. e.g. "budget earbuds review telugu"

Rules:
- Every niche, promotion and growth query MUST name a specific product or service category
  taken from the brand-fit categories (e.g. "TWS earbuds", "power banks", "phone cases").
- Never use broad words on their own, such as "tech companies", "startups", "mobile apps",
  "electronics". Only include apps/software if the primary niche is about software or apps.
- Spread the queries across different brand-fit categories instead of repeating one.
- Short queries (3-8 words), no quotes or operators, no brand names unless essential,
  English words (YouTube queries may include the audience language name).

Return:
{{"niche_queries": [...], "promotion_queries": [...], "growth_queries": [...], "youtube_queries": [...]}}"""


def plan_queries(llm: LLMClient, model: str, profile: dict, counts: dict) -> dict:
    m = profile["metrics"]
    aud = profile.get("audience") or {}

    def val(k):
        return (aud.get(k) or {}).get("value")

    audience = {
        "language": val("primary_language"),
        "age_group": val("age_group"),
        "life_stage": val("life_stage"),
        "buying_power": val("buying_power"),
        "interests": aud.get("interests"),
    }
    user = USER_TEMPLATE.format(
        primary=m["niche"]["primary_niche"],
        themes=m["niche"].get("sub_niche_themes") or m["niche"].get("top_sub_niches"),
        fit=profile.get("brand_fit_categories") or [],
        audience=json.dumps(audience, ensure_ascii=False),
        region=val("region") or profile["channel"].get("country") or "India",
        sponsors=list(m["brands"]["past_sponsors"].keys()) or "none",
        brands=list(m["brands"]["brands_mentioned"].keys())[:10] or "none",
        n_niche=counts["niche"], n_promo=counts["promotion"],
        n_growth=counts["growth"], n_yt=counts["youtube"],
    )
    result = llm.chat_json(model=model, system=SYSTEM_PROMPT, user=user, max_tokens=1200)

    out = {}
    for key, n in (("niche_queries", counts["niche"]), ("promotion_queries", counts["promotion"]),
                   ("growth_queries", counts["growth"]), ("youtube_queries", counts["youtube"])):
        qs = [str(q).strip() for q in (result.get(key) or []) if str(q).strip()]
        out[key] = qs[:n]
    return out