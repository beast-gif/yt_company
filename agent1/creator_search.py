"""Shared by Mode 1 (brief -> YouTubers) and Mode 4 (company -> YouTubers).

  find_creators(): YouTube search per query -> channels in the size range -> Agent 1 on each
  rank_creators(): Score = 100 x (wN*N + wQ*Q + wA*A)
                   A = audience fit (LLM), or in Mode 4: 0.5*audience fit + 0.5*price fit
"""
from __future__ import annotations

import os
from typing import List, Optional, Tuple

from agent1.creator_ranker import audience_fit_vs_needs, estimated_cost, language_match, quality
from agent1.llm import LLMClient
from agent1.pipeline import analyze_channel, make_fetcher
from agent1.tiers import parse_tier
from agent1.youtube_client import YouTubeClient
from agent2.embeddings import cosine_to_one
from agent2.scorer import creator_text, parse_inr_range, price_fit, rescale_n


def find_creators(f: dict, size: str, cfg: dict, llm: LLMClient, max_channels: int,
                  no_whisper: bool = False) -> Tuple[List[dict], YouTubeClient, str]:
    """f = parsed brief (search_queries, region, relevance_language). Returns (profiles, client, size_range)."""
    mcfg = cfg["find_youtubers"]
    lo, hi = parse_tier(size, cfg["tiers"], cfg["single_value_tolerance"])
    size_range = f"{lo:,} - {hi:,}" if hi else f"{lo:,}+"

    client = YouTubeClient(api_key=os.getenv(cfg["youtube"]["api_key_env"]),
                           shorts_max_seconds=cfg["shorts_max_seconds"],
                           region_code=f.get("region") or cfg["youtube"].get("region_code"),
                           relevance_language=f.get("relevance_language"))
    found, hits = {}, {}
    for q in f["search_queries"]:
        try:
            for ch in client.search_channels_by_context(q, lo, hi, max_results=cfg["youtube"]["context_search_results"]):
                found.setdefault(ch.channel_id, ch)
                hits[ch.channel_id] = hits.get(ch.channel_id, 0) + 1
        except Exception as e:
            print(f"  search failed for '{q}': {e}")
        print(f"  '{q}': {len(found)} channels in range so far")
    if not found:
        return [], client, size_range

    chosen = sorted(found.values(), key=lambda c: -hits[c.channel_id])[:max_channels]  # found by more queries first
    print(f"  Analyzing {len(chosen)} of {len(found)} channels: " + ", ".join(c.title for c in chosen))

    fetcher = make_fetcher(cfg, no_whisper)
    profiles = []
    for ch in chosen:
        try:
            p = analyze_channel(client, fetcher, llm, cfg, ch, mcfg["profile_cache_days"])
        except Exception as e:
            print(f"  failed on {ch.title}: {e}")
            p = None
        if p:
            profiles.append(p)
    return profiles, client, size_range


def rank_creators(f: dict, profiles: List[dict], cfg: dict, llm: LLMClient,
                  company_price: Optional[Tuple[float, float]] = None) -> dict:
    """Returns {'youtubers', 'off_niche', 'language_mismatch', 'over_budget'} (each a list of rows)."""
    mcfg, scfg = cfg["find_youtubers"], cfg["scoring"]
    w, rate, budget = mcfg["weights"], mcfg.get("rate_inr_per_1000_views"), f.get("campaign_budget_inr")

    n_raw = cosine_to_one(f.get("niche_text") or "", [creator_text(p) for p in profiles], scfg["embedding_model"])
    needs = {k: f.get(k) for k in ("niche_text", "language", "audience_requirements", "audience_buying_power")}
    fits = audience_fit_vs_needs(llm, cfg["llm"]["models"]["creator_fit"], needs, profiles)

    out = {"youtubers": [], "off_niche": [], "language_mismatch": [], "over_budget": []}
    for p, cos, (afit, why) in zip(profiles, n_raw, fits):
        m = p["metrics"]
        # brief/company text and creator text are written alike, so raw cosines run high -> shifted range
        n = rescale_n(cos, mcfg.get("n_cos_low", scfg["n_cos_low"]), mcfg.get("n_cos_high", scfg["n_cos_high"]))
        q, qf = quality(m, cfg["quality"])
        lang_m = language_match(p, f.get("language"))
        cost = estimated_cost(m, rate)

        pfit = None
        if company_price:  # Mode 4: can this creator's audience afford the company's products?
            buying = ((p.get("audience") or {}).get("buying_power") or {}).get("value")
            pfit = price_fit(parse_inr_range(buying), company_price, scfg["price_unknown"])
        A = round(0.5 * afit + 0.5 * pfit, 3) if pfit is not None else round(afit, 3)

        row = {
            "title": p["channel"]["title"], "handle": p["channel"].get("handle"), "url": p["channel"]["url"],
            "channel_id": p["channel"]["channel_id"],
            "score": round(100 * (w["N"] * n + w["Q"] * q + w["A"] * A), 1),
            "N": n, "N_raw_cosine": round(cos, 3), "Q": q, "A": A,
            "audience_fit": round(afit, 2), "price_fit": pfit, "quality_factors": qf,
            "language": ((p.get("audience") or {}).get("primary_language") or {}).get("value"),
            "language_match": lang_m, "subscribers": p["channel"].get("subscribers"),
            "median_views": m["reach"]["median_views"], "est_cost_inr": cost,
            "buying_power": ((p.get("audience") or {}).get("buying_power") or {}).get("value"),
            "why": why, "summary": p.get("summary"),
        }
        if n < scfg["min_N"]:
            out["off_niche"].append(row)
        elif lang_m == "none":
            out["language_mismatch"].append(row)
        elif budget and cost is not None and cost > budget:
            out["over_budget"].append(row)
        else:
            out["youtubers"].append(row)
    out["youtubers"].sort(key=lambda r: -r["score"])
    return out