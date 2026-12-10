"""Mode 2 — Brief -> companies (Agent 2 on its own, no creator needed).

  python -u run_find_companies.py "small fitness supplement brands in India looking for promotion"
  python -u run_find_companies.py "budget audio brands, customers spend Rs 1,000-3,000" --max-companies 10

What happens:
  1. LLM turns the brief into a 'virtual profile' (niche, product categories, size, promotion-only...)
  2. Step 5: discover companies (Firecrawl search + optional YouTube sponsor mining)
  3. Step 6: research them (website, size, prices, promotion signals, emails) — cache reused
  4. Score:  with an audience budget : 100 x (0.45 N + 0.30 P + 0.25 A),  A = price fit
             without                 : 100 x (0.60 N + 0.40 P)
Writes: data/reports/companies_<slug>.json and .csv
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import yaml
from dotenv import load_dotenv

import run_step5
import run_step6
from agent1.llm import LLMClient
from agent2.company_brief import parse_company_brief, slugify, virtual_profile
from agent2.embeddings import cosine_to_one
from agent2.firecrawl_client import FirecrawlClient
from agent2.relevance_checker import check_relevance
from agent2.report_printer import print_report
from agent2.scorer import (company_price_range, company_text, creator_text, final_size, is_low_data,
                           parse_inr_range, price_fit, rescale_n)
from run_step7 import CSV_COLUMNS

SIZE_ORDER = ["small", "medium", "big"]


def load_config(path: str = "config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    ap = argparse.ArgumentParser(description="Mode 2: brief -> companies")
    ap.add_argument("brief", help="What kind of companies you want, in plain words")
    ap.add_argument("--max-companies", type=int, help="How many to research in Step 6 (credits!)")
    ap.add_argument("--no-youtube", action="store_true", help="Skip YouTube sponsor mining")
    ap.add_argument("--reuse-candidates", action="store_true",
                    help="Skip discovery and reuse the saved Step 5 list for this same brief (saves ~120 credits)")
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()

    load_dotenv()
    cfg = load_config(args.config)
    lcfg, fcfg, scfg, mcfg = cfg["llm"], cfg["firecrawl"], cfg["scoring"], cfg["find_companies"]
    for env in (lcfg["api_key_env"], fcfg["api_key_env"]):
        if not os.getenv(env):
            sys.exit(f"Missing {env} in .env")

    llm = LLMClient(base_url=lcfg["base_url"], api_key=os.getenv(lcfg["api_key_env"]),
                    temperature=lcfg["temperature"], max_retries=lcfg["max_retries"], timeout_s=lcfg["timeout_s"])
    fc = FirecrawlClient(api_key=os.getenv(fcfg["api_key_env"]), base_url=fcfg["base_url"],
                         min_interval_s=fcfg["min_interval_s"])

    # ---- 1. brief -> virtual profile ----
    parsed = parse_company_brief(llm, lcfg["models"]["company_brief"], args.brief)
    print(json.dumps(parsed, indent=2, ensure_ascii=False))
    vprof = virtual_profile(parsed, args.brief)

    # size wanted -> all discovery slots for that size; otherwise the usual small-first split
    size = parsed["company_size"]
    shares = ({s: (1.0 if s == size else 0.0) for s in SIZE_ORDER} if size
              else cfg["discovery"]["size_shares"]["small"])

    # ---- 2. discover (Step 5) ----
    cand_path = Path(cfg["discovery"]["output_dir"]) / f"candidates_{vprof['channel']['channel_id']}.json"
    if args.reuse_candidates and cand_path.exists():
        with open(cand_path, "r", encoding="utf-8") as fh:
            cand = json.load(fh)
        print(f"  Reusing {len(cand['candidates'])} saved candidates from {cand_path}")
        # re-check relevance with the current rules (LLM only, no Firecrawl credits)
        kept, dropped = check_relevance(llm, lcfg["models"]["relevance_check"], cand["candidates"], vprof)
        print(f"  Relevance re-check: {len(kept)} kept, {len(dropped)} dropped")
        for c in dropped:
            print(f"    - dropped {c['name'][:28]:<28} ({c['drop_reason']})")
        cand["candidates"] = kept
    else:
        use_yt = mcfg["use_youtube_sponsors"] and not args.no_youtube and bool(os.getenv(cfg["youtube"]["api_key_env"]))
        cand = run_step5.discover(vprof, cfg, llm, fc, use_youtube=use_yt, shares=shares)

    # ---- 3. research (Step 6) ----
    max_n = args.max_companies or mcfg["max_enrich"]
    results = run_step6.enrich_all(cand, cfg, llm, fc, max_companies=max_n)

    # ---- 4. score ----
    ok = [c for c in results if c.get("status") == "ok"]
    not_scored = [{"name": c["name"], "status": c.get("status")} for c in results if c.get("status") != "ok"]
    c_text = creator_text(vprof)
    n_raw = cosine_to_one(c_text, [company_text(c) for c in ok], scfg["embedding_model"]) if ok else []
    buying = parsed.get("audience_buying_power")
    want_range = parse_inr_range(buying)
    w = mcfg["weights_with_price"] if want_range else mcfg["weights_no_price"]

    scored, off_niche, other_sizes, no_promo = [], [], [], []
    for c, cos in zip(ok, n_raw):
        # brief text and company text are written alike, so Mode 2 uses its own (higher) N range
        n = rescale_n(cos, mcfg.get("n_cos_low", scfg["n_cos_low"]), mcfg.get("n_cos_high", scfg["n_cos_high"]))
        P = float(c.get("P", 0.2))
        A = price_fit(want_range, company_price_range(c), scfg["price_unknown"]) if want_range else None
        score = 100 * (w["N"] * n + w["P"] * P + (w.get("A", 0) * A if A is not None else 0))
        fsize, note = final_size(c)
        row = {
            "name": c["name"], "size_tier": fsize, "size_note": note, "score": round(score, 1),
            "N": n, "N_raw_cosine": round(cos, 3), "P": P, "A": A,
            "price_fit": A, "audience_fit": None,
            "website": c.get("website"),
            "best_email": (c.get("contacts") or {}).get("best_email"),
            "contact_page": (c.get("contacts") or {}).get("contact_page"),
            "all_emails": "; ".join(e["email"] for e in (c.get("contacts") or {}).get("emails", [])),
            "price_range": c.get("price_range"), "what_they_sell": c.get("what_they_sell"),
            "why_fit": c.get("summary") or c.get("what_they_sell"),
            "P_reason": c.get("P_reason"), "size_evidence": c.get("size_evidence"),
            "size_confidence": c.get("size_confidence"), "low_data": is_low_data(c),
        }
        if n < scfg["min_N"]:
            off_niche.append(row)
        elif size and fsize != size:
            other_sizes.append(row)
        elif parsed["promotion_only"] and P < 0.6:
            no_promo.append(row)
        else:
            scored.append(row)

    groups = {s: sorted([r for r in scored if r["size_tier"] == s], key=lambda r: -r["score"])
              for s in SIZE_ORDER}
    ordered = []
    for s in SIZE_ORDER:
        for rank, r in enumerate(groups[s], 1):
            r["rank_in_group"] = rank
            ordered.append(r)

    formula = (f"100 x ({w['N']}*N + {w['P']}*P + {w['A']}*A),  A = price fit vs '{buying}'"
               if want_range else f"100 x ({w['N']}*N + {w['P']}*P)  (no audience budget in the brief)")
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "request": args.brief,
        "filters": {**parsed, "niche_text": c_text},
        "formula": formula,
        "companies": ordered,
        "off_niche": off_niche,
        "other_sizes": other_sizes,
        "no_promotion_signal": no_promo,
        "not_scored": not_scored,
    }

    out_dir = Path(mcfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    base = out_dir / f"companies_{slugify(args.brief)}"
    with open(f"{base}.json", "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    with open(f"{base}.csv", "w", encoding="utf-8-sig", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(ordered)

    print_report(report, groups)
    print(f"\n  Saved -> {base}.json\n  Saved -> {base}.csv")
    print(f"Firecrawl: ~{fc.credits_used} credits | LLM calls: {llm.calls}, "
          f"tokens in {llm.prompt_tokens:,}, out {llm.completion_tokens:,}")


if __name__ == "__main__":
    from agent1.runner import run
    run(main)