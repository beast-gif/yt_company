"""Step 5d — Merge, de-duplicate, filter and rank candidate companies.

The ranking here is only a PRE-score to decide which companies are worth enriching
(Firecrawl credits). The real Match Score comes in Step 7.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional
from urllib.parse import urlparse

_SUFFIXES = re.compile(
    r"\b(pvt|private|ltd|limited|inc|llp|llc|co|corp|corporation|technologies|technology|"
    r"tech|india|electronics|industries|enterprises|official|store|brand)\b"
)

SOURCE_WEIGHT = {
    "youtube_sponsor": 3.0,        # sponsors similar creators
    "youtuber_past_sponsor": 3.0,  # already sponsored this creator
    "web_promotion": 2.0,
    "web_growth": 1.5,
    "web_niche": 1.0,
    "youtuber_mentioned": 1.0,
}
SIGNAL_WEIGHT = {
    "sponsors_creators": 2.0, "creator_program": 2.0, "influencer_marketing": 1.5,
    "hiring_marketing": 1.0, "funding": 1.0, "product_launch": 1.0, "none": 0.0,
}


def name_key(name: str) -> str:
    k = re.sub(r"[^a-z0-9 ]", " ", (name or "").lower())
    k = _SUFFIXES.sub(" ", k)
    return re.sub(r"\s+", "", k)


_JUNK_NAME = re.compile(
    r"sponsor|collab|enquir|inquir|business\s*mail|contact|e-?mail|giveaway|promo\s*code|"
    r"discount\s*code|link\s*in|subscribe|channel|paid\s*partnership"
)


def domain_of(website: Optional[str]) -> Optional[str]:
    """'https://www.mivi.in/about' -> 'mivi.in'. Emails, mailto: and non-domains -> None."""
    if not website:
        return None
    w = str(website).strip().lower()
    if w in ("null", "none", "") or w.startswith("mailto:") or "@" in w:
        return None
    if "://" not in w:
        w = "http://" + w
    host = urlparse(w).netloc.split(":")[0]
    host = host[4:] if host.startswith("www.") else host
    if "." not in host or " " in host:
        return None
    return host


def is_junk_name(name: str) -> bool:
    n = (name or "").strip().lower()
    return (not n) or len(n) > 50 or bool(_JUNK_NAME.search(n))


class CandidatePool:
    def __init__(self, exclude_domains: List[str], exclude_names: List[str]):
        self.items: List[dict] = []
        self._by_name: Dict[str, dict] = {}
        self._by_domain: Dict[str, dict] = {}
        self.exclude_domains = {d.lower() for d in exclude_domains}
        self.exclude_names = {name_key(n) for n in exclude_names}

    def _excluded(self, nk: str, dom: Optional[str], raw_name: str = "") -> bool:
        if is_junk_name(raw_name):
            return True
        if not nk or nk in self.exclude_names:
            return True
        if dom and any(dom == d or dom.endswith("." + d) for d in self.exclude_domains):
            return True
        return False

    def add(self, c: dict, source: str) -> None:
        nk, dom = name_key(c.get("name", "")), domain_of(c.get("website"))
        if self._excluded(nk, dom, c.get("name", "")):
            return
        item = (self._by_domain.get(dom) if dom else None) or self._by_name.get(nk)
        if item is None:
            item = {
                "name": c["name"].strip(), "website": dom, "what_they_sell": None,
                "sources": [], "signals": [], "evidence": [], "mentions": 0,
            }
            self.items.append(item)
        item["mentions"] += 1
        if dom and not item["website"]:
            item["website"] = dom
        if c.get("what_they_sell") and not item["what_they_sell"]:
            item["what_they_sell"] = c["what_they_sell"]
        if source not in item["sources"]:
            item["sources"].append(source)
        sig = c.get("signal") or "none"
        if sig != "none" and sig not in item["signals"]:
            item["signals"].append(sig)
        if c.get("evidence") and len(item["evidence"]) < 8:
            item["evidence"].append({"source": source, "text": c["evidence"], "url": c.get("source_url")})
        self._by_name[nk] = item
        if item["website"]:
            self._by_domain[item["website"]] = item

    def score_all(self) -> None:
        for it in self.items:
            it["pre_score"] = round(
                sum(SOURCE_WEIGHT.get(s, 1.0) for s in it["sources"])
                + sum(SIGNAL_WEIGHT.get(s, 0.0) for s in it["signals"])
                + 0.1 * min(it["mentions"], 5),   # small bonus, so article-heavy big brands don't dominate
                2,
            )

    def ranked(self, max_candidates: int, size_shares: dict) -> List[dict]:
        self.score_all()
        return select_by_size(self.items, max_candidates, size_shares)


SIZE_ORDER = ["small", "medium", "big"]


def size_bucket(item: dict) -> str:
    """Bucket used for slot reservation. 'unknown' = the LLM didn't recognize it -> treated as small."""
    s = item.get("size_tier") or item.get("likely_size") or "unknown"
    return s if s in SIZE_ORDER else "small"


def slot_quotas(n: int, shares: dict) -> dict:
    """Split n slots by shares; leftover slots go to the largest fractional parts.
    e.g. n=25, 40/35/25 -> 10.0, 8.75, 6.25 -> 10, 9, 6"""
    raw = {s: n * float(shares.get(s, 0)) for s in SIZE_ORDER}
    quotas = {s: int(raw[s]) for s in SIZE_ORDER}
    left = n - sum(quotas.values())
    for s in sorted(SIZE_ORDER, key=lambda s: raw[s] - quotas[s], reverse=True)[:left]:
        quotas[s] += 1
    return quotas


def select_by_size(items: List[dict], n: int, shares: dict) -> List[dict]:
    """Reserve slots per size, fill each by pre_score; unused slots go to the best remaining.
    Output is ordered small -> medium -> big, each by pre_score."""
    quotas = slot_quotas(n, shares)
    by_score = sorted(items, key=lambda x: x.get("pre_score", 0), reverse=True)
    chosen, chosen_ids = [], set()
    for s in SIZE_ORDER:
        for it in [x for x in by_score if size_bucket(x) == s][: quotas[s]]:
            chosen.append(it)
            chosen_ids.add(id(it))
    for it in by_score:  # fill slots a size group couldn't use
        if len(chosen) >= n:
            break
        if id(it) not in chosen_ids:
            chosen.append(it)
            chosen_ids.add(id(it))
    return sorted(chosen, key=lambda x: (SIZE_ORDER.index(size_bucket(x)), -x.get("pre_score", 0)))