"""Step 5e — Rough company-size guess for all candidates (1 cheap LLM call per 60 companies).

This is ONLY used to reserve slots per size so big brands can't crowd out small ones.
Step 6 confirms the real size with evidence (employees, funding, website).
"""
from __future__ import annotations

from typing import List

from agent1.llm import LLMClient

SIZES = ["small", "medium", "big", "unknown"]

SYSTEM_PROMPT = """You give ROUGH size guesses for brands selling in India, from general knowledge.
big     = household name, large/listed company, or major global brand (e.g. Xiaomi, Samsung, boAt)
medium  = well known within its product category, but not a household name
small   = startup or little-known brand
unknown = you don't recognize it
Answer ONLY with one JSON object."""

USER_TEMPLATE = """Companies:
{lines}

Return {{"sizes": [{{"i": 0, "size": one of {sizes}}}, ...]}} with one item per company."""


def guess_sizes(llm: LLMClient, model: str, items: List[dict], batch_size: int = 60) -> None:
    """Sets item['likely_size'] on every item in place."""
    for start in range(0, len(items), batch_size):
        batch = items[start : start + batch_size]
        lines = "\n".join(
            f"{i}. {c['name']} ({c.get('website') or 'no site'}) - {c.get('what_they_sell') or '?'}"
            for i, c in enumerate(batch)
        )
        try:
            out = llm.chat_json(model=model, system=SYSTEM_PROMPT,
                                user=USER_TEMPLATE.format(lines=lines, sizes=SIZES), max_tokens=2000)
            by_i = {s.get("i"): s.get("size") for s in out.get("sizes") or [] if isinstance(s, dict)}
        except Exception as e:
            print(f"  size guess failed for a batch: {e}")
            by_i = {}
        for i, c in enumerate(batch):
            size = by_i.get(i)
            c["likely_size"] = size if size in SIZES else "unknown"