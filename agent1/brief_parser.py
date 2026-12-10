"""Turn a plain-English brief into search filters (1 LLM call).

e.g. "gym YouTuber who makes videos in English, medium size, campaign budget Rs 50,000"
  -> niche, YouTube search queries, language, size tier, campaign budget, audience needs.
"""
from __future__ import annotations

from agent1.llm import LLMClient

SYSTEM_PROMPT = """You turn an influencer-marketing brief into structured search filters for
finding YouTube creators. Only fill what the brief says or clearly implies; use null otherwise.
Answer ONLY with one JSON object."""

USER_TEMPLATE = """BRIEF:
{brief}

Return:
{{
  "niche_text": "creator niche as 'Category: themes. Products: ...', e.g.
                 'Fitness & Health: gym workouts, strength training. Products: protein, gym wear'",
  "search_queries": ["{n_queries} short YouTube search queries (3-6 words) that find videos by such
                      creators; include the language name if a non-English language is required"],
  "language": "required video language, e.g. 'English', 'Telugu', or null",
  "relevance_language": "ISO 639-1 code of that language, e.g. 'en', 'te', 'hi', or null",
  "size": "creator size exactly as given: 'small' | 'medium' | 'large' | a number like '100K' |
           a range like '1-2M'; null if not mentioned",
  "campaign_budget_inr": number or null  (money the company will pay per creator/video),
  "audience_requirements": "who the viewers should be, e.g. 'young men 18-30 into gym', or null",
  "audience_buying_power": "what the viewers should be able to afford, e.g. 'Rs 2,000-5,000
                            supplements', or null",
  "region": "two-letter country code, default 'IN'"
}}
Money words: 'budget', 'campaign budget', 'we can pay' = campaign_budget_inr.
'audience who buys / can afford' = audience_buying_power."""


def parse_youtuber_brief(llm: LLMClient, model: str, brief: str, n_queries: int = 3) -> dict:
    out = llm.chat_json(model=model, system=SYSTEM_PROMPT, max_tokens=900,
                        user=USER_TEMPLATE.format(brief=brief, n_queries=n_queries))
    out["search_queries"] = [q for q in (out.get("search_queries") or []) if str(q).strip()][:n_queries]
    if not out["search_queries"]:
        out["search_queries"] = [brief[:80]]
    out["region"] = (out.get("region") or "IN").upper()
    try:
        out["campaign_budget_inr"] = float(out["campaign_budget_inr"]) if out.get("campaign_budget_inr") else None
    except (TypeError, ValueError):
        out["campaign_budget_inr"] = None
    return out