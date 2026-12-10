"""Step 7 — Match Score for creator -> companies.

  Match Score = 100 x (wN*N + wP*P + wA*A)        default weights 0.45 / 0.30 / 0.25

  N = cosine similarity of creator niche text vs company products text (local embeddings)
  P = promotion intent from Step 6 (1.0 / 0.6 / 0.2)
  A = 0.5 x price_fit + 0.5 x audience_fit
      price_fit    : overlap of creator buying power and company price range (code)
      audience_fit : creator audience vs company target customers (LLM, 0-1)
"""
from __future__ import annotations

import json
import re
from typing import List, Optional, Tuple

from agent1.llm import LLMClient

_NUM_RE = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(k|K|lakh|lac|L)?\b")


# ---------------------------------------------------------------- price fit

def parse_inr_range(text: Optional[str]) -> Optional[Tuple[float, float]]:
    """'Rs 1,500 - 5,000' -> (1500, 5000); 'Rs 300-3k' -> (300, 3000); '1,29,999' -> 129999."""
    if not text:
        return None
    nums = []
    for value, unit in _NUM_RE.findall(str(text)):
        v = float(value.replace(",", ""))
        if unit and unit.lower() == "k":
            v *= 1_000
        elif unit and unit.lower() in ("lakh", "lac", "l"):
            v *= 100_000
        if v >= 50:  # ignore stray small numbers like '2' in 'top 2'
            nums.append(v)
    if not nums:
        return None
    return min(nums), max(nums)


def company_price_range(c: dict) -> Optional[Tuple[float, float]]:
    lo, hi = c.get("price_min_inr"), c.get("price_max_inr")
    if isinstance(lo, (int, float)) and isinstance(hi, (int, float)) and lo > 0 and hi >= lo:
        return float(lo), float(hi)
    return parse_inr_range(c.get("price_range"))


def price_fit(creator: Optional[Tuple[float, float]], company: Optional[Tuple[float, float]],
              unknown: float = 0.5) -> float:
    """max(overlap / company range width, overlap / creator range width).

    The second part means: a company with a very wide range (Rs 999 - 52,999) still fits
    if it covers most of the audience's budget.
    e.g. creator 300-3000, HAYLOU 1500-5000: overlap 1500 -> max(1500/3500, 1500/2700) = 0.56
    """
    if not creator or not company:
        return unknown
    c1, c2 = creator
    p1, p2 = company
    if p1 == p2:  # single price point
        if c1 <= p1 <= c2:
            return 1.0
        dist = (c1 - p1) if p1 < c1 else (p1 - c2)
        return round(max(0.0, 1 - dist / max(c2, 1)), 3)
    overlap = max(0.0, min(c2, p2) - max(c1, p1))
    parts = [overlap / (p2 - p1)]
    if c2 > c1:
        parts.append(overlap / (c2 - c1))
    return round(min(1.0, max(parts)), 3)


# ---------------------------------------------------------------- texts for N

def creator_text(profile: dict) -> str:
    n = profile["metrics"]["niche"]
    themes = n.get("sub_niche_themes") or n.get("top_sub_niches") or []
    fit = profile.get("brand_fit_categories") or []
    return f"{n['primary_niche']}: {', '.join(themes)}. Products: {', '.join(fit)}."


def company_text(c: dict) -> str:
    cats = c.get("product_categories") or []
    return f"{c.get('what_they_sell') or c['name']}. Products: {', '.join(cats)}."


# ---------------------------------------------------------------- audience fit (LLM)

AUD_SYSTEM = """You judge how well a YouTube creator's audience matches each company's target
customers, for influencer marketing. Consider age/life stage, language/region, interests and
buying power. Answer ONLY with one JSON object."""

AUD_USER = """CREATOR AUDIENCE:
{audience}

COMPANIES:
{lines}

Return {{"results": [{{"i": 0, "audience_fit": 0.0-1.0,
  "why": "one short line on why this company fits (or doesn't) this creator"}}, ...]}}
with one item per company.
Scale: 0.9+ same people; 0.6-0.8 big overlap; 0.3-0.5 partial; below 0.3 different people."""


def audience_fit_batch(llm: LLMClient, model: str, profile: dict, companies: List[dict],
                       batch_size: int = 30) -> List[Tuple[float, str]]:
    aud = profile.get("audience") or {}
    audience = {k: (aud.get(k) or {}).get("value") for k in
                ("primary_language", "region", "age_group", "life_stage", "gender_skew", "buying_power")}
    audience["interests"] = aud.get("interests")
    audience["niche"] = profile["metrics"]["niche"]["primary_niche"]

    out: List[Tuple[float, str]] = []
    for start in range(0, len(companies), batch_size):
        batch = companies[start : start + batch_size]
        lines = "\n".join(
            f"{i}. {c['name']}: sells {c.get('what_they_sell') or '?'}; targets "
            f"{c.get('target_customers') or '?'}; markets {c.get('markets') or '?'}; "
            f"prices {c.get('price_range') or '?'}"
            for i, c in enumerate(batch)
        )
        try:
            res = llm.chat_json(model=model, system=AUD_SYSTEM, max_tokens=3000,
                                user=AUD_USER.format(audience=json.dumps(audience, ensure_ascii=False),
                                                     lines=lines))
            by_i = {r.get("i"): r for r in res.get("results") or [] if isinstance(r, dict)}
        except Exception as e:
            print(f"  audience-fit batch failed, using neutral 0.5: {e}")
            by_i = {}
        for i in range(len(batch)):
            r = by_i.get(i) or {}
            try:
                fit = min(1.0, max(0.0, float(r.get("audience_fit"))))
            except (TypeError, ValueError):
                fit = 0.5
            out.append((fit, r.get("why") or ""))
    return out


# ---------------------------------------------------------------- N rescaling

def rescale_n(cos: float, low: float, high: float) -> float:
    """This embedding model gives ~0.2 for unrelated texts and ~0.6 for very similar ones.
    Stretch that band to 0-1:  N = (cos - low) / (high - low), capped to [0, 1].
    e.g. low 0.20, high 0.60:  0.26 -> 0.15,  0.40 -> 0.50,  0.56 -> 0.90"""
    if high <= low:
        return cos
    return round(min(1.0, max(0.0, (cos - low) / (high - low))), 3)


# ---------------------------------------------------------------- size consistency

_EMP_RE = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(k|K)?\s*(\+)?")


def employee_count(c: dict) -> Optional[int]:
    """Largest employee number mentioned: '1,001-5,000' -> 5000, 'more than 500' -> 500, '10K' -> 10000."""
    texts = [str(c.get("employees") or "")]
    ev = str(c.get("size_evidence") or "")
    if "employee" in ev.lower():
        texts.append(ev.lower().split("employee")[0][-40:])  # the part just before 'employees'
    best = None
    for t in texts:
        t = re.sub(r"\(.*?\)", " ", t)                       # drop '(as of Apr 2026)' etc.
        t = re.sub(r"\b(?:19[9]\d|20[0-3]\d)\b", " ", t)     # drop years, so 2026 isn't read as staff
        for value, k, _ in _EMP_RE.findall(t):
            v = float(value.replace(",", ""))
            if k:
                v *= 1000
            if 1 <= v <= 5_000_000:
                best = max(best or 0, int(v))
    return best


def final_size(c: dict) -> Tuple[str, Optional[str]]:
    """Checked size from Step 6, corrected by two rules. Returns (size, note or None).
      1. 500+ employees in the evidence -> big (the size rule itself)
      2. Step 5 recognized it as a big / household brand -> never lower than big
         (catches local offices like '128 employees' for OnePlus, or sub-brands like POCO)"""
    size = c.get("size_tier")
    likely = (c.get("discovery") or {}).get("likely_size")
    if size not in ("small", "medium", "big"):
        size = likely if likely in ("small", "medium", "big") else "small"
    emp = employee_count(c)
    if size != "big" and emp is not None and emp >= 500:
        return "big", f"{emp}+ employees in evidence -> big"
    if size != "big" and likely == "big":
        return "big", "recognized as a big / household brand (sub-brand or local office figure)"
    return size, None


# ---------------------------------------------------------------- low data flag

def is_low_data(c: dict) -> bool:
    return (len(c.get("pages_scraped") or []) < 2
            or (not c.get("price_range") and not c.get("product_categories")))