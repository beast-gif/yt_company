"""Step 6 runner — enrich candidate companies (website, size, prices, promotion signals, emails).

Reads : data/companies/candidates_<channel_id>.json        (Step 5)
Writes: data/enriched/companies/<domain or name>.json       (per-company cache, reused 30 days)
        data/enriched/enriched_<channel_id>.json            (all companies for this creator)

Usage:
  python -u run_step6.py --channel-id UCtGi_nXJvHpqNRgDg4luBbA
  python -u run_step6.py --channel-id UCtGi_nXJvHpqNRgDg4luBbA --max-companies 15
  python -u run_step6.py --channel-id UCtGi_nXJvHpqNRgDg4luBbA --refresh   # ignore cache
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml
from dotenv import load_dotenv

from agent1.llm import LLMClient
from agent2.candidates import domain_of, name_key, select_by_size
from agent2.enricher import enrich_company
from agent2.firecrawl_client import FirecrawlClient, FirecrawlError, FirecrawlOutOfCredits

SIZE_ORDER = ["small", "medium", "big"]


def load_config(path: str = "config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def cache_path(cache_dir: Path, company: dict) -> Path:
    key = company.get("website") or f"name-{name_key(company['name'])}"
    return cache_dir / f"{key.replace('/', '_')}.json"


def build_name_index(cache_dir: Path) -> dict:
    """name_key -> cache file, so companies that had no website in Step 5
    still find their cached result (which is saved under the website found later)."""
    index = {}
    for p in cache_dir.glob("*.json"):
        try:
            with open(p, "r", encoding="utf-8") as f:
                index[name_key(json.load(f).get("name", ""))] = p
        except (json.JSONDecodeError, OSError):
            continue
    return index


FAILED_STATUSES = ("no_data", "website_not_found", "llm_failed")


def load_cached(path: Path, max_age_days: int):
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        rec = json.load(f)
    if rec.get("status") in FAILED_STATUSES:
        return None  # failed research (e.g. ran out of credits) is always retried, never reused
    try:
        age = datetime.now(timezone.utc) - datetime.fromisoformat(rec["enriched_at"])
        return rec if age <= timedelta(days=max_age_days) else None
    except (KeyError, ValueError):
        return None


def enrich_all(cand: dict, cfg: dict, llm: LLMClient, fc: FirecrawlClient, max_companies: int = None,
               refresh: bool = False, refresh_only_names: str = None) -> list:
    """Step 6 for one candidates dict. Saves enriched_<id>.json and returns the company records."""
    lcfg, fcfg, ecfg, dcfg = cfg["llm"], cfg["firecrawl"], cfg["enrichment"], cfg["discovery"]
    companies = cand["candidates"]
    if max_companies and max_companies < len(companies):
        companies = select_by_size(companies, max_companies, cand["size_shares"])
    print(f"=== Enriching {len(companies)} companies for {cand['channel_title']} ===")

    cache_dir = Path(ecfg["cache_dir"])
    cache_dir.mkdir(parents=True, exist_ok=True)
    results = []
    name_index = build_name_index(cache_dir)
    refresh_only = {name_key(n) for n in (refresh_only_names or "").split(",") if n.strip()}

    overrides = {name_key(k): v for k, v in (ecfg.get("website_overrides") or {}).items()}

    for i, c in enumerate(companies, 1):
        nk = name_key(c["name"])
        overridden = nk in overrides
        if overridden:
            if overrides[nk] is None:  # excluded by you
                print(f"  [{i:>2}/{len(companies)}] excluded {c['name']} (website_overrides)")
                results.append({"name": c["name"], "website": None, "status": "excluded_by_override",
                                "discovery": {k: c.get(k) for k in ("sources", "signals", "evidence",
                                                                     "pre_score", "likely_size")}})
                continue
            c = {**c, "website": domain_of(overrides[nk]) or overrides[nk]}

        cp = cache_path(cache_dir, c)
        if not overridden and not cp.exists() and nk in name_index:
            cp = name_index[nk]
        force = refresh or nk in refresh_only
        rec = None if force else load_cached(cp, ecfg["cache_days"])
        if rec:
            print(f"  [{i:>2}/{len(companies)}] cached   {c['name']}")
        else:
            print(f"  [{i:>2}/{len(companies)}] {c['name']} ({c.get('website') or 'no website yet'})")
            try:
                rec = enrich_company(fc, llm, lcfg["models"], c, ecfg, dcfg["exclude_domains"], fcfg["country"])
            except FirecrawlOutOfCredits as e:
                print(f"\n  STOPPED: {e}. Companies done so far are saved; nothing half-done is cached.")
                break
            except FirecrawlError as e:
                print(f"      stopped: {e}")
                if "credits" in str(e):
                    print("  Out of Firecrawl credits; saving what we have.")
                    break
                continue
            # cache under the (possibly newly found) website; remove an old file for the same company
            new_cp = cache_path(cache_dir, {**c, "website": rec.get("website")})
            if cp.exists() and cp != new_cp:
                cp.unlink()
            with open(new_cp, "w", encoding="utf-8") as f:
                json.dump(rec, f, ensure_ascii=False, indent=2)

        results.append({
            **rec,
            "discovery": {k: c.get(k) for k in ("sources", "signals", "evidence", "pre_score", "likely_size")},
        })

    out_dir = Path(ecfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"enriched_{cand["channel_id"]}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "channel_id": cand["channel_id"],
            "channel_title": cand["channel_title"],
            "companies": results,
        }, f, ensure_ascii=False, indent=2)

    # ---- summary, grouped by the CHECKED size ----
    def size_of(r):
        return r.get("size_tier") or (r["discovery"].get("likely_size") if r["discovery"].get("likely_size") in SIZE_ORDER else "small")

    ok = [r for r in results if r.get("status") == "ok"]
    for size in SIZE_ORDER:
        group = sorted([r for r in ok if size_of(r) == size], key=lambda r: -r.get("P", 0))
        if not group:
            continue
        print(f"\n  {size.upper()}")
        for r in group:
            print(f"   {r['name'][:22]:<22} {str(r.get('website') or '-')[:22]:<22} "
                  f"size:{str(r.get('size_confidence') or '-')[:6]:<6} P {r.get('P', 0):.1f} | "
                  f"{str(r.get('price_range') or '-')[:20]:<20} | "
                  f"{(r.get('contacts') or {}).get('best_email') or '-'}")
            print(f"   {'':<22} P because: {r.get('P_reason', '-')}")

    skipped = [r for r in results if r.get("status") != "ok"]
    if skipped:
        print("\n  Not enriched:")
        for r in skipped:
            extra = ""
            if r["status"] == "website_mismatch":
                extra = f" ({r.get('website')}: {r.get('mismatch_reason')})"
            elif r["status"] == "website_placeholder":
                extra = f" ({r.get('website')}: {r.get('placeholder_reason')})"
            print(f"   {r['name'][:28]:<28} {r['status']}{extra}")

    print(f"\n  Saved -> {out_path}")
    print(f"Firecrawl: {fc.requests_made} requests, ~{fc.credits_used} credits | "
          f"LLM calls: {llm.calls}, tokens in {llm.prompt_tokens:,}, out {llm.completion_tokens:,}")
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description="Agent 2 — Step 6: enrich companies")
    ap.add_argument("--channel-id")
    ap.add_argument("--max-companies", type=int, help="Enrich only N (keeps the small/medium/big split)")
    ap.add_argument("--refresh", action="store_true", help="Ignore the company cache")
    ap.add_argument("--refresh-only", help='Re-research only these companies, e.g. "Arrom,MONJAY,AI+"')
    ap.add_argument("--clear-failed", action="store_true",
                    help="Delete cached companies whose research failed (no_data / website_not_found / "
                         "llm_failed) and exit, so the next run researches them again")
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()

    load_dotenv()
    cfg = load_config(args.config)
    lcfg, fcfg, ecfg, dcfg = cfg["llm"], cfg["firecrawl"], cfg["enrichment"], cfg["discovery"]

    if args.clear_failed:
        removed = 0
        for p in Path(ecfg["cache_dir"]).glob("*.json"):
            try:
                with open(p, "r", encoding="utf-8") as f:
                    status = json.load(f).get("status")
            except (json.JSONDecodeError, OSError):
                continue
            if status in FAILED_STATUSES:
                p.unlink()
                removed += 1
                print(f"  removed {p.name} ({status})")
        print(f"Cleared {removed} failed cache entries.")
        return

    if not args.channel_id:
        sys.exit("--channel-id is required (unless using --clear-failed)")
    cand_path = Path(dcfg["output_dir"]) / f"candidates_{args.channel_id}.json"
    if not cand_path.exists():
        sys.exit(f"Not found: {cand_path} (run Step 5 first)")
    with open(cand_path, "r", encoding="utf-8") as f:
        cand = json.load(f)

    for env in (lcfg["api_key_env"], fcfg["api_key_env"]):
        if not os.getenv(env):
            sys.exit(f"Missing {env} in .env")

    llm = LLMClient(base_url=lcfg["base_url"], api_key=os.getenv(lcfg["api_key_env"]),
                    temperature=lcfg["temperature"], max_retries=lcfg["max_retries"], timeout_s=lcfg["timeout_s"])
    fc = FirecrawlClient(api_key=os.getenv(fcfg["api_key_env"]), base_url=fcfg["base_url"],
                         min_interval_s=fcfg["min_interval_s"])

    enrich_all(cand, cfg, llm, fc, args.max_companies, args.refresh, args.refresh_only)


if __name__ == "__main__":
    from agent1.runner import run
    run(main)