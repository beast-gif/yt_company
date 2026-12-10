"""Rank creators against a brief (Mode 1) — reused later for company -> YouTubers (Mode 4).

  Score = 100 x (wN*N + wQ*Q + wA*A)          default 0.45 / 0.30 / 0.25
    N = niche match (brief niche text vs creator niche text, embeddings, rescaled)
    Q = creator quality = 0.5*e + 0.3*v + 0.2*u
          e = min(engagement rate / 6%, 1)
          v = min(view-to-sub ratio / 0.5, 1)
          u = min(uploads per week / 3, 1)
    A = audience fit vs the brief's audience requirements (LLM, 0-1)
  Language: exact match / mixed (shown) / no match (not ranked)
  Budget  : estimated cost per video = median views / 1000 x rate  (only if a rate is set)
"""
from __future__ import annotations

import json
from typing import List, Optional, Tuple

from agent1.llm import LLMClient


def quality(metrics: dict, qcfg: dict) -> Tuple[float, dict]:
    eng = metrics["engagement"].get("engagement_rate_median") or 0.0
    vsr = metrics["reach"].get("view_to_sub_ratio") or 0.0
    upw = metrics["activity"].get("uploads_per_week") or 0.0
    e = min(eng / qcfg["engagement_full"], 1.0)
    v = min(vsr / qcfg["view_sub_full"], 1.0)
    u = min(upw / qcfg["uploads_full"], 1.0)
    w = qcfg["weights"]
    q = round(w["e"] * e + w["v"] * v + w["u"] * u, 3)
    return q, {"engagement_rate": eng, "view_to_sub": vsr, "uploads_per_week": upw,
               "e": round(e, 3), "v": round(v, 3), "u": round(u, 3)}


def language_match(profile: dict, language: Optional[str]) -> str:
    """'exact' | 'mixed' | 'none'  (always 'exact' if the brief has no language)."""
    if not language:
        return "exact"
    lang = language.strip().lower()
    names = [str(((profile.get("audience") or {}).get("primary_language") or {}).get("value") or "")]
    names += list(profile["metrics"]["content"].get("spoken_languages", {}).keys())
    names = [n.lower() for n in names if n]
    if any(n == lang or n.replace(" ", "") == lang for n in names):
        return "exact"
    if any(lang in n for n in names):
        return "mixed"   # e.g. brief 'English', creator 'Telugu-English mix'
    return "none"


def estimated_cost(metrics: dict, rate_per_1000: Optional[float]) -> Optional[float]:
    if not rate_per_1000:
        return None
    return round(metrics["reach"]["median_views"] / 1000 * rate_per_1000)


FIT_SYSTEM = """You judge how well each YouTube creator's audience matches what a brand needs.
Answer ONLY with one JSON object."""

FIT_USER = """BRAND NEEDS:
{needs}

CREATORS:
{lines}

Return {{"results": [{{"i": 0, "audience_fit": 0.0-1.0, "why": "one short line"}}, ...]}}
one item per creator. Scale: 0.9+ exactly the wanted viewers; 0.6-0.8 big overlap;
0.3-0.5 partial; below 0.3 different viewers."""


def audience_fit_vs_needs(llm: LLMClient, model: str, needs: dict, profiles: List[dict]) -> List[Tuple[float, str]]:
    lines = []
    for i, p in enumerate(profiles):
        aud = p.get("audience") or {}
        brief_aud = {k: (aud.get(k) or {}).get("value") for k in
                     ("primary_language", "region", "age_group", "life_stage", "gender_skew", "buying_power")}
        lines.append(f"{i}. {p['channel']['title']}: niche {p['metrics']['niche']['primary_niche']}; "
                     f"audience {json.dumps(brief_aud, ensure_ascii=False)}")
    try:
        res = llm.chat_json(model=model, system=FIT_SYSTEM, max_tokens=2500,
                            user=FIT_USER.format(needs=json.dumps(needs, ensure_ascii=False),
                                                 lines="\n".join(lines)))
        by_i = {r.get("i"): r for r in res.get("results") or [] if isinstance(r, dict)}
    except Exception as e:
        print(f"  audience-fit call failed, using neutral 0.5: {e}")
        by_i = {}
    out = []
    for i in range(len(profiles)):
        r = by_i.get(i) or {}
        try:
            fit = min(1.0, max(0.0, float(r.get("audience_fit"))))
        except (TypeError, ValueError):
            fit = 0.5
        out.append((fit, r.get("why") or ""))
    return out