"""Step 5 runner — discover candidate companies for a YouTuber profile.

Reads : data/profiles/<channel_id>.json            (Agent 1 output)
Writes: data/companies/candidates_<channel_id>.json

Sources:
  1. Firecrawl web search  (niche / promotion / growth queries planned by the LLM)
  2. YouTube sponsor mining (brands sponsoring similar creators)
  3. Brands the YouTuber already mentions or was sponsored by

Usage:
  python -u run_step5.py --channel-id UCtGi_nXJvHpqNRgDg4luBbA
  python -u run_step5.py --channel-id UCtGi_nXJvHpqNRgDg4luBbA --no-youtube
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml
from dotenv import load_dotenv

from agent1.llm import LLMClient
from agent1.youtube_client import YouTubeClient
from agent2.candidates import CandidatePool, size_bucket
from agent2.company_extractor import extract_companies
from agent2.firecrawl_client import FirecrawlClient, FirecrawlError
from agent2.query_planner import plan_queries
from agent2.relevance_checker import check_relevance
from agent2.size_guesser import guess_sizes
from agent2.sponsor_miner import mine_sponsors


def load_config(path: str = "config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def discover(profile: dict, cfg: dict, llm: LLMClient, fc: FirecrawlClient,
             use_youtube: bool = True, shares: dict = None) -> dict:
    """Step 5 for one profile (a real creator's, or a 'virtual' one built from a brief).
    Saves and returns the candidates dict."""
    fcfg, dcfg = cfg["firecrawl"], cfg["discovery"]
    models = cfg["llm"]["models"]
    ch = profile["channel"]
    print(f"=== Finding companies for {ch['title']} ({ch.get('handle') or ch['channel_id']}) ===")

    # ---- 1. plan queries ----
    queries = plan_queries(llm, models["query_planning"], profile, dcfg["query_counts"])
    for k, qs in queries.items():
        print(f"  {k}:")
        for q in qs:
            print(f"    - {q}")

    pool = CandidatePool(dcfg["exclude_domains"], dcfg["exclude_names"] + [ch["title"]])
    categories = profile.get("brand_fit_categories") or []

    # ---- 2. seed from the YouTuber's own data ----
    brands = profile["metrics"]["brands"]
    for b in brands["past_sponsors"]:
        pool.add({"name": b, "signal": "sponsors_creators",
                  "evidence": f"already sponsored {ch['title']}"}, "youtuber_past_sponsor")
    for b in brands["brands_mentioned"]:
        pool.add({"name": b, "evidence": f"mentioned in {ch['title']}'s videos"}, "youtuber_mentioned")

    # ---- 3. Firecrawl web search + extraction ----
    group_tbs = {"niche": None, "promotion": dcfg.get("recent_tbs"), "growth": dcfg.get("recent_tbs")}
    for group in ("niche", "promotion", "growth"):
        for q in queries[f"{group}_queries"]:
            try:
                results = fc.search(q, limit=dcfg["results_per_query"], country=fcfg["country"],
                                    tbs=group_tbs[group], scrape=dcfg["scrape_search_results"])
            except FirecrawlError as e:
                print(f"  [{group}] search failed: {q} -> {e}")
                if "credits" in str(e):
                    break
                continue
            try:
                found = extract_companies(llm, models["company_extraction"], group, q, results,
                                          categories, dcfg["max_chars_per_page"])
            except Exception as e:
                print(f"  [{group}] extraction failed: {q} -> {e}")
                continue
            for c in found:
                pool.add(c, f"web_{group}")
            print(f"  [{group:<9}] {len(results)} results -> {len(found):>2} companies | {q}")

    # ---- 4. YouTube sponsor mining ----
    if use_youtube and queries["youtube_queries"]:
        yt_key = os.getenv(cfg["youtube"]["api_key_env"])
        if not yt_key:
            print("  skipping sponsor mining: no YOUTUBE_API_KEY")
        else:
            yt = YouTubeClient(api_key=yt_key, region_code=cfg["youtube"].get("region_code"),
                               relevance_language=cfg["youtube"].get("relevance_language"))
            sponsors = mine_sponsors(yt, llm, models["sponsor_extraction"], queries["youtube_queries"],
                                     exclude_channel_id=ch["channel_id"],
                                     videos_per_query=dcfg["sponsor_videos_per_query"])
            for s in sponsors:
                pool.add(s, "youtube_sponsor")
            print(f"  sponsor mining: {len(sponsors)} sponsorships found | YouTube quota used: {yt.units_used}")

    # ---- 5. relevance check: drop off-niche companies before they cost Firecrawl credits ----
    total_found = len(pool.items)
    kept, dropped = check_relevance(llm, models["relevance_check"], pool.items, profile)
    pool.items = kept
    print(f"\n  Relevance check: {len(kept)} kept, {len(dropped)} dropped")
    for c in dropped:
        print(f"    - dropped {c['name'][:28]:<28} ({c['drop_reason']})")

    # ---- 6. rough size guess, then rank with reserved slots per size ----
    guess_sizes(llm, models["size_guess"], pool.items)
    creator_tier = profile["metrics"].get("size_tier") or "small"   # hidden subs -> treat as small
    if shares is None:
        shares = dcfg["size_shares"].get(creator_tier) or dcfg["size_shares"]["small"]
    print(f"\n  Creator tier: {creator_tier} -> company slots "
          f"small {shares['small']:.0%} / medium {shares['medium']:.0%} / big {shares['big']:.0%}")
    ranked = pool.ranked(dcfg["max_candidates"], shares)
    out_dir = Path(dcfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"candidates_{ch['channel_id']}.json"
    cand = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "channel_id": ch["channel_id"],
            "channel_title": ch["title"],
            "creator_tier": creator_tier,
            "size_shares": shares,
            "queries": queries,
            "total_found": total_found,
            "candidates": ranked,
            "dropped": [{"name": c["name"], "website": c.get("website"), "reason": c["drop_reason"]}
                        for c in dropped],
        }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(cand, f, ensure_ascii=False, indent=2)

    print(f"\n  {total_found} unique companies found, {len(pool.items)} relevant, {len(ranked)} kept:")
    current = None
    for i, c in enumerate(ranked, 1):
        bucket = size_bucket(c)
        if bucket != current:
            current = bucket
            print(f"\n  {bucket.upper()} (rough guess)")
        sig = ",".join(c["signals"]) or "-"
        print(f"  {i:>2}. {c['name'][:28]:<28} {str(c['website'] or '-')[:24]:<24} "
              f"pre {c['pre_score']:>5} | {c['likely_size']:<7} | {sig[:35]}")
    print(f"\n  Saved -> {out_path}")
    print(f"Firecrawl: {fc.requests_made} requests, ~{fc.credits_used} credits | "
          f"LLM calls: {llm.calls}, tokens in {llm.prompt_tokens:,}, out {llm.completion_tokens:,}")
    return cand


def main() -> None:
    ap = argparse.ArgumentParser(description="Agent 2 — Step 5: discover candidate companies")
    ap.add_argument("--channel-id", required=True, help="Profile to find companies for")
    ap.add_argument("--no-youtube", action="store_true", help="Skip YouTube sponsor mining (saves ~200 quota)")
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()

    load_dotenv()
    cfg = load_config(args.config)
    lcfg, fcfg, dcfg = cfg["llm"], cfg["firecrawl"], cfg["discovery"]

    profile_path = Path(cfg["profile"]["output_dir"]) / f"{args.channel_id}.json"
    if not profile_path.exists():
        sys.exit(f"Not found: {profile_path} (run Agent 1 Steps 1-4 first)")
    with open(profile_path, "r", encoding="utf-8") as f:
        profile = json.load(f)

    for env in (lcfg["api_key_env"], fcfg["api_key_env"]):
        if not os.getenv(env):
            sys.exit(f"Missing {env} in .env")

    llm = LLMClient(base_url=lcfg["base_url"], api_key=os.getenv(lcfg["api_key_env"]),
                    temperature=lcfg["temperature"], max_retries=lcfg["max_retries"],
                    timeout_s=lcfg["timeout_s"])
    fc = FirecrawlClient(api_key=os.getenv(fcfg["api_key_env"]), base_url=fcfg["base_url"],
                         min_interval_s=fcfg["min_interval_s"])

    discover(profile, cfg, llm, fc, use_youtube=not args.no_youtube)


if __name__ == "__main__":
    from agent1.runner import run
    run(main)