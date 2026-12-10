"""Step 6a — Find a company's official website when Step 5 didn't get one.

1 Firecrawl search (2 credits). Rule-based pick first; a small LLM call only if unclear.
"""
from __future__ import annotations

from typing import List, Optional

from agent1.llm import LLMClient
from .candidates import domain_of, name_key
from .firecrawl_client import FirecrawlClient, FirecrawlError

PICK_SYSTEM = """You identify a brand's OFFICIAL website from search results.
Not marketplaces (Amazon, Flipkart), not social media, not review or news sites.
Answer ONLY with one JSON object."""

PICK_USER = """Brand: {name} ({what})
Results:
{lines}

Return {{"domain": "official domain like 'brand.com', or null if none of the results is official"}}"""


def _blocked(dom: str, exclude_domains: List[str]) -> bool:
    return any(dom == d or dom.endswith("." + d) for d in exclude_domains)


def find_website(
    fc: FirecrawlClient, llm: LLMClient, model: str, company: dict,
    exclude_domains: List[str], country: str = "IN",
) -> Optional[str]:
    name = company["name"]
    try:
        results = fc.search(f"{name} official website", limit=5, country=country, scrape=False)
    except FirecrawlError as e:
        print(f"      website search failed: {e}")
        return None

    candidates = []
    for r in results:
        dom = domain_of(r.get("url"))
        if dom and not _blocked(dom, exclude_domains):
            candidates.append((dom, r))
    if not candidates:
        return None

    # Rule: the domain's name part STARTS WITH the brand name
    #   'fireboltt.com' for Fire-Boltt  -> yes
    #   'carrompool.co' for Arrom       -> no (the name is only inside the word)
    key = name_key(name)
    if len(key) >= 3:
        for dom, _ in candidates:
            label = dom.split(".")[0].replace("-", "")
            if label.startswith(key):
                return dom

    # Unclear -> let the LLM choose
    lines = "\n".join(f"- {dom} | {r.get('title', '')} | {r.get('description', '')[:150]}"
                      for dom, r in candidates)
    try:
        out = llm.chat_json(model=model, system=PICK_SYSTEM, max_tokens=200,
                            user=PICK_USER.format(name=name, what=company.get("what_they_sell") or "?",
                                                  lines=lines))
    except Exception:
        return None
    return domain_of(out.get("domain"))