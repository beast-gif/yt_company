"""Mode 4 — Company -> ranked YouTubers (Agent 2 first, then Agent 1).

  python -u run_company_to_youtubers.py mivi.in
  python -u run_company_to_youtubers.py naturaltein.in --language Hindi --creator-size medium
  python -u run_company_to_youtubers.py "Fire-Boltt" --max-channels 3 --no-whisper

What happens:
  1. Research the company (Step 6 enricher; cached companies cost 0 Firecrawl credits)
  2. Turn the company into a YouTuber brief (what they sell, prices, customers) -> search filters
  3. Find creators in the size range and run Agent 1 on each (cached profiles reused)
  4. Rank: Score = 100 x (0.45 N + 0.30 Q + 0.25 A),  A = 0.5 audience fit + 0.5 price fit
           price fit = can the creator's audience afford this company's products?
Writes: data/reports/youtubers_for_<company>.json and .csv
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

import run_step6
from agent1.brief_parser import parse_youtuber_brief
from agent1.creator_search import find_creators, rank_creators
from agent1.llm import LLMClient
from agent1.youtuber_report import print_youtuber_report
from agent2.candidates import domain_of
from agent2.firecrawl_client import FirecrawlClient
from agent2.scorer import company_price_range
from run_find_youtubers import budget_note, save_youtuber_report, slugify


def load_config(path: str = "config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def company_brief_text(rec: dict, language: str = None) -> str:
    parts = [f"YouTube creators whose viewers would buy from {rec['name']}."]
    if rec.get("what_they_sell"):
        parts.append(f"{rec['name']} sells {rec['what_they_sell']}.")
    if rec.get("product_categories"):
        parts.append(f"Products: {', '.join(rec['product_categories'])}.")
    if rec.get("price_range"):
        parts.append(f"Price range {rec['price_range']}.")
    if rec.get("target_customers"):
        parts.append(f"Target customers: {rec['target_customers']}.")
    if rec.get("markets"):
        parts.append(f"Markets: {rec['markets']}.")
    if language:
        parts.append(f"Videos must be in {language}.")
    return " ".join(parts)


def main() -> None:
    ap = argparse.ArgumentParser(description="Mode 4: company -> ranked YouTubers")
    ap.add_argument("company", help="Company website (mivi.in) or name (Mivi)")
    ap.add_argument("--name", help="Company name, if you gave a website and want a nicer name")
    ap.add_argument("--language", help="Only creators in this language, e.g. Hindi, Telugu, English")
    ap.add_argument("--creator-size", help="small | medium | large | 100K | 50K-500K (default: small + medium)")
    ap.add_argument("--max-channels", type=int, help="How many channels to fully analyze")
    ap.add_argument("--no-whisper", action="store_true", help="Captions only (much faster)")
    ap.add_argument("--refresh", action="store_true", help="Re-research the company even if cached")
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()

    load_dotenv()
    cfg = load_config(args.config)
    lcfg, fcfg, ccfg = cfg["llm"], cfg["firecrawl"], cfg["company_to_youtubers"]
    for env in (lcfg["api_key_env"], fcfg["api_key_env"], cfg["youtube"]["api_key_env"]):
        if not os.getenv(env):
            sys.exit(f"Missing {env} in .env")
    llm = LLMClient(base_url=lcfg["base_url"], api_key=os.getenv(lcfg["api_key_env"]),
                    temperature=lcfg["temperature"], max_retries=lcfg["max_retries"], timeout_s=lcfg["timeout_s"])
    fc = FirecrawlClient(api_key=os.getenv(fcfg["api_key_env"]), base_url=fcfg["base_url"],
                         min_interval_s=fcfg["min_interval_s"])

    # ---- 1. research the company (cache first) ----
    website = domain_of(args.company) if "." in args.company else None
    name = args.name or (website.split(".")[0].capitalize() if website else args.company)
    company = {"name": name, "website": website, "sources": [], "signals": [], "evidence": [],
               "pre_score": 0, "likely_size": None}
    cand = {"channel_id": f"company-{slugify(name)}", "channel_title": name,
            "candidates": [company], "size_shares": cfg["discovery"]["size_shares"]["small"]}
    results = run_step6.enrich_all(cand, cfg, llm, fc, refresh=args.refresh)
    rec = results[0] if results else {}
    if rec.get("status") != "ok":
        sys.exit(f"Could not research {name}: {rec.get('status')}. "
                 "Try the website instead of the name, or add it to enrichment.website_overrides.")
    print(f"\n  {rec['name']}: {rec.get('what_they_sell')} | {rec.get('price_range') or 'price unknown'} | "
          f"targets {rec.get('target_customers') or '?'} | size {rec.get('size_tier')}")

    # ---- 2. company -> YouTuber filters ----
    brief = company_brief_text(rec, args.language)
    f = parse_youtuber_brief(llm, lcfg["models"]["brief_parsing"], brief, cfg["find_youtubers"]["queries"])
    if args.language:
        f["language"] = args.language
        f["language_source"] = "given by you"
    elif f.get("language"):
        f["language_source"] = "assumed by the AI from the company's details; use --language to set it"
    size = args.creator_size or ccfg["default_creator_size"]
    print(json.dumps({**f, "size_used": size}, indent=2, ensure_ascii=False))

    # ---- 3. find + analyze creators ----
    profiles, client, size_range = find_creators(f, size, cfg, llm, args.max_channels or ccfg["max_channels"],
                                                 args.no_whisper)
    if not profiles:
        sys.exit("No creators in that size range could be found/analyzed. Try --creator-size or --language.")

    # ---- 4. rank (A includes price fit against this company's prices) ----
    w = cfg["find_youtubers"]["weights"]
    company_price = company_price_range(rec)
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "request": f"Company -> YouTubers: {rec['name']} ({rec.get('website')})",
        "company": {k: rec.get(k) for k in ("name", "website", "what_they_sell", "product_categories",
                                            "price_range", "target_customers", "markets", "size_tier", "P",
                                            "P_reason")} | {"best_email": (rec.get("contacts") or {}).get("best_email")},
        "filters": f, "size_range": size_range,
        "formula": (f"100 x ({w['N']}*N + {w['Q']}*Q + {w['A']}*A),  A = 0.5*audience fit + 0.5*price fit"
                    if company_price else
                    f"100 x ({w['N']}*N + {w['Q']}*Q + {w['A']}*A),  A = audience fit (company price unknown)"),
        **rank_creators(f, profiles, cfg, llm, company_price=company_price),
        "budget_note": budget_note(f, cfg),
    }

    base = Path(cfg["find_youtubers"]["output_dir"]) / f"youtubers_for_{slugify(rec['name'])}"
    save_youtuber_report(report, base)
    print_youtuber_report(report)
    print(f"\n  Saved -> {base}.json\n  Saved -> {base}.csv")
    print(f"YouTube quota: {client.units_used} units | Firecrawl: ~{fc.credits_used} credits | "
          f"LLM calls: {llm.calls}, tokens in {llm.prompt_tokens:,}, out {llm.completion_tokens:,}")


if __name__ == "__main__":
    from agent1.runner import run
    run(main)