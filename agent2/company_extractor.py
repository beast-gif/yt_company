"""Step 5b — Pull company names out of web search results (1 LLM call per query)."""
from __future__ import annotations

from typing import List

from agent1.llm import LLMClient

SIGNALS = [
    "sponsors_creators",      # evidence they pay YouTubers / influencers
    "creator_program",        # affiliate, creator, ambassador or collab program
    "influencer_marketing",   # runs influencer campaigns
    "hiring_marketing",       # hiring influencer / brand-partnership roles
    "funding",                # recently raised money
    "product_launch",         # recently launched a product
    "none",
]

SYSTEM_PROMPT = """You extract COMPANIES from web search results for an influencer-marketing team.
Only include brands that make or sell their OWN products or services.
EXCLUDE: marketplaces and retailers (Amazon, Flipkart, Croma, Reliance Digital, Myntra),
news/media/review/blog sites, marketing or influencer agencies, social platforms, and YouTubers.
Answer ONLY with one JSON object."""

USER_TEMPLATE = """Search goal: {goal}
Query: {query}
Relevant product categories: {categories}

RESULTS:
{results}

Return up to {max_companies} companies relevant to the categories:
{{"companies": [{{
  "name": "brand name",
  "website": "official site domain if shown or clearly known, e.g. 'mivi.in', else null",
  "what_they_sell": "short phrase",
  "signal": one of {signals},
  "evidence": "short reason from the results (e.g. 'listed in top budget earbuds 2026', 'raised Rs 10 Cr seed')",
  "source_url": "url of the result where it appeared"
}}]}}
Use signal "none" when the result only lists the brand without a promotion/growth sign."""

GOALS = {
    "niche": "brands selling products in the creator's categories",
    "promotion": "brands doing influencer / YouTuber marketing or creator programs",
    "growth": "newer or growing brands (funding, launches, D2C startups)",
}


def _format_results(results: List[dict], max_chars: int) -> str:
    blocks = []
    for i, r in enumerate(results):
        md = (r.get("markdown") or "")[:max_chars]
        blocks.append(
            f"[{i}] {r.get('title', '')}\nURL: {r.get('url', '')}\n"
            f"Snippet: {r.get('description', '')}\n"
            + (f"Page text:\n{md}\n" if md else "")
        )
    return "\n---\n".join(blocks) or "(no results)"


def extract_companies(
    llm: LLMClient, model: str, group: str, query: str, results: List[dict],
    categories: List[str], max_chars_per_page: int = 4000, max_companies: int = 15,
) -> List[dict]:
    if not results:
        return []
    user = USER_TEMPLATE.format(
        goal=GOALS.get(group, group), query=query, categories=categories,
        results=_format_results(results, max_chars_per_page),
        max_companies=max_companies, signals=SIGNALS,
    )
    out = llm.chat_json(model=model, system=SYSTEM_PROMPT, user=user, max_tokens=2500)
    companies = []
    for c in out.get("companies") or []:
        if not isinstance(c, dict) or not str(c.get("name") or "").strip():
            continue
        if c.get("signal") not in SIGNALS:
            c["signal"] = "none"
        companies.append(c)
    return companies
