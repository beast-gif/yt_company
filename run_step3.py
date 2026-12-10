"""Step 3 runner — LLM analysis of each video.

Reads : data/transcribed/<channel_id>.json
Writes: data/analyzed/<channel_id>.json   (same data + "analysis" on each video)

Usage:
  python -u run_step3.py
  python -u run_step3.py --channel-id UCtGi_nXJvHpqNRgDg4luBbA
  python -u run_step3.py --redo        # re-analyze even if already done
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml
from dotenv import load_dotenv

from agent1.llm import LLMClient
from agent1.video_analyzer import analyze_video


def load_config(path: str = "config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def process_file(in_path: Path, out_dir: Path, llm: LLMClient, model: str, cfg: dict, redo: bool) -> None:
    acfg = cfg["analysis"]
    out_path = out_dir / in_path.name
    source = out_path if (out_path.exists() and not redo) else in_path
    with open(source, "r", encoding="utf-8") as f:
        bundle = json.load(f)

    ch = bundle["channel"]
    print(f"\n=== {ch['title']} ({ch['handle'] or ch['channel_id']}) ===")

    todo = [v for v in bundle["videos"] if redo or not v.get("analysis")]
    print(f"  {len(bundle['videos']) - len(todo)} cached, {len(todo)} to analyze")

    save_lock = threading.Lock()

    def save():
        with save_lock, open(out_path, "w", encoding="utf-8") as f:
            json.dump(bundle, f, ensure_ascii=False, indent=2)

    def work(v):
        try:
            v["analysis"] = analyze_video(llm, model, v, acfg["categories"], acfg)
            v.pop("analysis_error", None)
        except Exception as e:
            v["analysis_error"] = str(e)
        save()
        return v

    with ThreadPoolExecutor(max_workers=acfg["max_workers"]) as pool:
        futures = [pool.submit(work, v) for v in todo]
        for fut in as_completed(futures):
            v = fut.result()
            a = v.get("analysis")
            if a:
                sp = "SPONSORED" if a["sponsored"]["is_sponsored"] else ""
                print(f"  {a['category'][:22]:<22} {a['format']:<13} {sp:<9} | {v['title'][:55]}")
            else:
                print(f"  ERROR  | {v['title'][:55]}\n         {v.get('analysis_error')}")

    save()

    done = [v["analysis"] for v in bundle["videos"] if v.get("analysis")]
    cats = Counter(a["category"] for a in done)
    sponsors = Counter(b for a in done for b in a["sponsored"]["sponsor_brands"])
    print(f"  Categories: {dict(cats.most_common())}")
    if sponsors:
        print(f"  Sponsors  : {dict(sponsors.most_common())}")
    print(f"  Saved -> {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Agent 1 — Step 3: per-video LLM analysis")
    ap.add_argument("--channel-id")
    ap.add_argument("--redo", action="store_true", help="Re-analyze videos that already have an analysis")
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()

    load_dotenv()
    cfg = load_config(args.config)
    lcfg, acfg = cfg["llm"], cfg["analysis"]

    api_key = os.getenv(lcfg["api_key_env"])
    if not api_key:
        sys.exit(f"Missing {lcfg['api_key_env']} in .env")

    in_dir = Path(cfg["transcripts"]["output_dir"])
    out_dir = Path(acfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.channel_id:
        files = [in_dir / f"{args.channel_id}.json"]
        if not files[0].exists():
            sys.exit(f"Not found: {files[0]} (run Step 2 first)")
    else:
        files = sorted(in_dir.glob("*.json"))
        if not files:
            sys.exit(f"No files in {in_dir} (run Step 2 first)")

    llm = LLMClient(
        base_url=lcfg["base_url"],
        api_key=api_key,
        temperature=lcfg["temperature"],
        max_retries=lcfg["max_retries"],
        timeout_s=lcfg["timeout_s"],
    )
    model = lcfg["models"]["video_analysis"]
    print(f"Model: {model} via {lcfg['base_url']}")

    for path in files:
        process_file(path, out_dir, llm, model, cfg, args.redo)

    print(f"\nLLM calls: {llm.calls} | tokens in: {llm.prompt_tokens:,} | tokens out: {llm.completion_tokens:,}")


if __name__ == "__main__":
    from agent1.runner import run
    run(main)