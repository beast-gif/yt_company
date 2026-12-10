"""Mode 1 — Brief -> ranked YouTubers (Agent 1 on its own).

  python -u run_find_youtubers.py "gym YouTuber who makes videos in English, medium size, campaign budget Rs 50,000"
  python -u run_find_youtubers.py "budget tech reviewer in Telugu, 50K-150K subscribers" --max-channels 3

What happens:
  1. LLM turns the brief into filters (niche, queries, language, size, budget, audience needs)
  2. YouTube search per query -> channels inside the size range        (101 quota units / query)
  3. Each channel goes through Agent 1 Steps 1-4 (cached profiles reused)
  4. Rank: Score = 100 x (0.45*N + 0.30*Q + 0.25*A); quality factors shown for everyone
Writes: data/reports/youtubers_<slug>.json and .csv
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml
from dotenv import load_dotenv

from agent1.brief_parser import parse_youtuber_brief
from agent1.creator_search import find_creators, rank_creators
from agent1.llm import LLMClient
from agent1.youtuber_report import print_youtuber_report

CSV_COLUMNS = ["rank", "title", "handle", "url", "score", "N", "N_raw_cosine", "Q", "A", "audience_fit",
               "price_fit", "language", "language_match", "subscribers", "median_views", "engagement_rate",
               "view_to_sub", "uploads_per_week", "est_cost_inr", "buying_power", "why", "summary"]


def load_config(path: str = "config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def slugify(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:50] or "brief"


def save_youtuber_report(report: dict, base: Path) -> None:
    base.parent.mkdir(parents=True, exist_ok=True)
    with open(f"{base}.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    with open(f"{base}.csv", "w", encoding="utf-8-sig", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        wr.writeheader()
        for i, r in enumerate(report["youtubers"], 1):
            wr.writerow({**r, **r["quality_factors"], "rank": i})


def budget_note(f: dict, cfg: dict):
    if f.get("campaign_budget_inr") and not cfg["find_youtubers"].get("rate_inr_per_1000_views"):
        return ("Campaign budget given, but no cost rule is set yet "
                "(find_youtubers.rate_inr_per_1000_views in config.yaml), so nobody was filtered by budget.")
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description="Mode 1: brief -> ranked YouTubers")
    ap.add_argument("brief", help="What kind of YouTuber you need, in plain words")
    ap.add_argument("--max-channels", type=int, help="How many channels to fully analyze")
    ap.add_argument("--no-whisper", action="store_true", help="Captions only (much faster)")
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()

    load_dotenv()
    cfg = load_config(args.config)
    lcfg, mcfg = cfg["llm"], cfg["find_youtubers"]
    for env in (lcfg["api_key_env"], cfg["youtube"]["api_key_env"]):
        if not os.getenv(env):
            sys.exit(f"Missing {env} in .env")
    llm = LLMClient(base_url=lcfg["base_url"], api_key=os.getenv(lcfg["api_key_env"]),
                    temperature=lcfg["temperature"], max_retries=lcfg["max_retries"], timeout_s=lcfg["timeout_s"])

    # 1. brief -> filters
    f = parse_youtuber_brief(llm, lcfg["models"]["brief_parsing"], args.brief, mcfg["queries"])
    if f.get("language"):
        f["language_source"] = "from your brief"
    size = f.get("size") or mcfg["default_size"]
    print(json.dumps({**f, "size_used": size}, indent=2, ensure_ascii=False))

    # 2-3. find + analyze
    profiles, client, size_range = find_creators(f, size, cfg, llm, args.max_channels or mcfg["max_channels"],
                                                 args.no_whisper)
    if not profiles:
        sys.exit("No channel in that size range could be found/analyzed. Try a broader brief or another size.")

    # 4. rank
    w = mcfg["weights"]
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "request": args.brief, "filters": f, "size_range": size_range,
        "formula": f"100 x ({w['N']}*N + {w['Q']}*Q + {w['A']}*A),  Q = 0.5*engagement + 0.3*view/sub + 0.2*uploads",
        **rank_creators(f, profiles, cfg, llm),
        "budget_note": budget_note(f, cfg),
    }

    base = Path(mcfg["output_dir"]) / f"youtubers_{slugify(args.brief)}"
    save_youtuber_report(report, base)
    print_youtuber_report(report)
    print(f"\n  Saved -> {base}.json\n  Saved -> {base}.csv")
    print(f"YouTube quota: {client.units_used} units | LLM calls: {llm.calls}, "
          f"tokens in {llm.prompt_tokens:,}, out {llm.completion_tokens:,}")


if __name__ == "__main__":
    from agent1.runner import run
    run(main)