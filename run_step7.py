"""Step 7 runner — score companies for a creator and write the final report.

Reads : data/profiles/<channel_id>.json                 (Agent 1)
        data/enriched/enriched_<channel_id>.json        (Step 6)
Writes: data/reports/report_<channel_id>.json
        data/reports/report_<channel_id>.csv            (open in Excel / Google Sheets)

Usage:
  python -u run_step7.py --channel-id UCtGi_nXJvHpqNRgDg4luBbA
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

from agent1.llm import LLMClient
from agent2.embeddings import cosine_to_one
from agent2.report_printer import print_report
from agent2.scorer import (audience_fit_batch, company_price_range, company_text, creator_text,
                           final_size, is_low_data, parse_inr_range, price_fit, rescale_n)

SIZE_ORDER = ["small", "medium", "big"]

CSV_COLUMNS = [
    "size_tier", "rank_in_group", "name", "score", "N", "P", "A", "price_fit", "audience_fit",
    "website", "best_email", "contact_page", "price_range", "what_they_sell", "why_fit",
    "P_reason", "size_evidence", "size_confidence", "size_note", "low_data", "N_raw_cosine",
    "all_emails",
]


def load_config(path: str = "config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> None:
    ap = argparse.ArgumentParser(description="Agent 2 — Step 7: Match Score + report")
    ap.add_argument("--channel-id", required=True)
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()

    load_dotenv()
    cfg = load_config(args.config)
    lcfg, scfg = cfg["llm"], cfg["scoring"]
    w = scfg["weights"]

    prof_path = Path(cfg["profile"]["output_dir"]) / f"{args.channel_id}.json"
    enr_path = Path(cfg["enrichment"]["output_dir"]) / f"enriched_{args.channel_id}.json"
    for p in (prof_path, enr_path):
        if not p.exists():
            sys.exit(f"Not found: {p}")
    with open(prof_path, "r", encoding="utf-8") as f:
        profile = json.load(f)
    with open(enr_path, "r", encoding="utf-8") as f:
        enriched = json.load(f)

    if not os.getenv(lcfg["api_key_env"]):
        sys.exit(f"Missing {lcfg['api_key_env']} in .env")
    llm = LLMClient(base_url=lcfg["base_url"], api_key=os.getenv(lcfg["api_key_env"]),
                    temperature=lcfg["temperature"], max_retries=lcfg["max_retries"], timeout_s=lcfg["timeout_s"])

    ch = profile["channel"]
    ok = [c for c in enriched["companies"] if c.get("status") == "ok"]
    not_scored = [{"name": c["name"], "status": c.get("status")} for c in enriched["companies"]
                  if c.get("status") != "ok"]
    print(f"=== Scoring {len(ok)} companies for {ch['title']} ===")

    # ---- N: niche match ----
    c_text = creator_text(profile)
    print(f"  creator niche text: {c_text}")
    n_scores = cosine_to_one(c_text, [company_text(c) for c in ok], scfg["embedding_model"])

    # ---- A: price fit + audience fit ----
    buying = ((profile.get("audience") or {}).get("buying_power") or {}).get("value")
    creator_range = parse_inr_range(buying)
    print(f"  creator buying power: {buying} -> {creator_range}")
    aud = audience_fit_batch(llm, lcfg["models"]["audience_fit"], profile, ok)

    scored, off_niche = [], []
    for c, cos, (afit, why) in zip(ok, n_scores, aud):
        n = rescale_n(cos, scfg["n_cos_low"], scfg["n_cos_high"])
        pfit = price_fit(creator_range, company_price_range(c), scfg["price_unknown"])
        A = round(0.5 * pfit + 0.5 * afit, 3)
        P = float(c.get("P", 0.2))
        score = round(100 * (w["N"] * n + w["P"] * P + w["A"] * A), 1)
        size, size_note = final_size(c)
        row = {
            "name": c["name"],
            "size_tier": size,
            "size_note": size_note,
            "score": score, "N": n, "N_raw_cosine": round(cos, 3), "P": P, "A": A,
            "price_fit": pfit, "audience_fit": round(afit, 2),
            "website": c.get("website"),
            "best_email": (c.get("contacts") or {}).get("best_email"),
            "contact_page": (c.get("contacts") or {}).get("contact_page"),
            "all_emails": "; ".join(e["email"] for e in (c.get("contacts") or {}).get("emails", [])),
            "price_range": c.get("price_range"),
            "what_they_sell": c.get("what_they_sell"),
            "why_fit": why,
            "P_reason": c.get("P_reason"),
            "size_evidence": c.get("size_evidence"),
            "size_confidence": c.get("size_confidence"),
            "low_data": is_low_data(c),
        }
        (off_niche if n < scfg["min_N"] else scored).append(row)

    # ---- group small -> medium -> big, sort by score ----
    groups = {s: sorted([r for r in scored if r["size_tier"] == s], key=lambda r: -r["score"])
              for s in SIZE_ORDER}
    ordered = []
    for s in SIZE_ORDER:
        for rank, r in enumerate(groups[s], 1):
            r["rank_in_group"] = rank
            ordered.append(r)

    # ---- save JSON + CSV ----
    out_dir = Path(scfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / f"report_{ch['channel_id']}.json"
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "creator": {**ch, "size_tier": profile["metrics"].get("size_tier"),
                    "niche_text": c_text, "buying_power": buying},
        "formula": f"100 x ({w['N']}*N + {w['P']}*P + {w['A']}*A),  A = 0.5*price_fit + 0.5*audience_fit",
        "companies": ordered,
        "off_niche": sorted(off_niche, key=lambda r: -r["N"]),
        "not_scored": not_scored,
    }
    csv_path = out_dir / f"report_{ch['channel_id']}.csv"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    # utf-8-sig so Excel shows the Rupee symbol correctly
    with open(csv_path, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(ordered)

    # ---- pretty print ----
    print_report(report, groups)

    print(f"\n  Saved -> {json_path}\n  Saved -> {csv_path}")
    print(f"LLM calls: {llm.calls}, tokens in {llm.prompt_tokens:,}, out {llm.completion_tokens:,}")


if __name__ == "__main__":
    from agent1.runner import run
    run(main)