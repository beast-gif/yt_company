"""Step 5f — Relevance check: drop companies that don't fit the creator's niche
BEFORE Step 6 spends Firecrawl credits on them (1 cheap LLM call per 60 companies).
"""
from __future__ import annotations

from typing import List, Tuple

from agent1.llm import LLMClient

SYSTEM_PROMPT = """You screen companies for an influencer-marketing team.
The question for each company: would a sponsored video about this company's products feel
natural on this creator's channel?

KEEP a company if its products belong to the creator's PRIMARY NICHE, even if they are not in
the brand-fit list. The brand-fit categories are EXAMPLES, not a complete list. Products the
audience would buy alongside the creator's usual topics also count (for a tech/gadgets creator:
phones, audio, earbuds, wearables, chargers, cables, cases, storage, peripherals, smart home).
Sub-brands are fine (e.g. CMF by Nothing, Pova by Tecno).

DROP:
- companies from a clearly different industry (e.g. finance, food, fashion, appliances for a
  phone/gadget creator)
- B2B suppliers that do not sell to consumers: raw-material / ingredient / chemical / API
  manufacturers, contract or white-label manufacturers, biotech or research firms, wholesalers,
  pharma companies (e.g. 'XYZ Lifesciences', 'ABC Biosciences', 'Chemkart', a probiotic-strain lab).
  A sponsored YouTube video only makes sense for a brand that ordinary customers can buy.
- generic software/products that are not a company (e.g. 'ChatGPT', 'Android')
- marketplaces, retailers, and entries that are not real companies

A missing website is NEVER a reason to drop. When unsure whether a real CONSUMER brand fits, KEEP.
Answer ONLY with one JSON object."""

USER_TEMPLATE = """CREATOR
Primary niche: {primary}
Sub-niche themes: {themes}
Brand-fit categories: {fit}
Audience buying power: {buying}

COMPANIES:
{lines}

Return {{"results": [{{"i": 0, "relevant": true/false, "reason": "max 10 words"}}, ...]}}
with one item per company."""


def check_relevance(
    llm: LLMClient, model: str, items: List[dict], profile: dict, batch_size: int = 60
) -> Tuple[List[dict], List[dict]]:
    """Returns (kept, dropped). Dropped items get item['drop_reason']."""
    m = profile["metrics"]
    buying = ((profile.get("audience") or {}).get("buying_power") or {}).get("value")
    kept, dropped = [], []

    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        lines = "\n".join(
            f"{i}. {c['name']} ({c.get('website') or 'no site'}) - "
            f"{c.get('what_they_sell') or '?'} | seen as: "
            f"{(c['evidence'][0]['text'] if c.get('evidence') else '-')[:100]}"
            for i, c in enumerate(batch)
        )
        user = USER_TEMPLATE.format(
            primary=m["niche"]["primary_niche"],
            themes=m["niche"].get("sub_niche_themes") or m["niche"].get("top_sub_niches"),
            fit=profile.get("brand_fit_categories") or [],
            buying=buying or "unknown",
            lines=lines,
        )
        try:
            out = llm.chat_json(model=model, system=SYSTEM_PROMPT, user=user, max_tokens=3000)
            by_i = {r.get("i"): r for r in out.get("results") or [] if isinstance(r, dict)}
        except Exception as e:
            print(f"  relevance check failed for a batch, keeping all of it: {e}")
            by_i = {}

        for i, c in enumerate(batch):
            r = by_i.get(i)
            if r is not None and r.get("relevant") is False:
                c["drop_reason"] = r.get("reason") or "not relevant"
                dropped.append(c)
            else:  # relevant, or no answer -> keep
                kept.append(c)
    return kept, dropped