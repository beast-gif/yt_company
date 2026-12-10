"""Step 2 runner — add transcripts to the channel files saved by Step 1.

Reads : data/raw/<channel_id>.json
Writes: data/transcribed/<channel_id>.json   (same data + "transcript" on each video)

Usage:
  python run_step2.py                          # every channel in data/raw
  python run_step2.py --channel-id UCmO1FjLj6ayiQ4rMR7a_gXQ
  python run_step2.py --no-whisper             # captions only (fast)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

import yaml
from dotenv import load_dotenv

from agent1.transcripts import TranscriptFetcher


def load_config(path: str = "config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def process_file(in_path: Path, out_dir: Path, fetcher: TranscriptFetcher) -> None:
    out_path = out_dir / in_path.name

    # Resume: if an output file already exists, reuse transcripts we already have
    source_path = out_path if out_path.exists() else in_path
    with open(source_path, "r", encoding="utf-8") as f:
        bundle = json.load(f)

    ch = bundle["channel"]
    print(f"\n=== {ch['title']} ({ch['handle'] or ch['channel_id']}) ===")

    for i, v in enumerate(bundle["videos"], 1):
        existing = v.get("transcript")
        if existing and existing.get("text"):
            print(f"  [{i:>2}] cached   | {v['title'][:60]}")
            continue

        t = fetcher.get(v["video_id"], v["duration_seconds"])
        v["transcript"] = t
        label = t["source"] if t["text"] else "NONE"
        lang = t["language"] or "-"
        print(f"  [{i:>2}] {label:<15} {lang:<5} {t['char_count']:>6} chars | {v['title'][:50]}")
        if not t["text"] and t["error"]:
            print(f"        reason: {t['error']}")

        # save after every video so a crash doesn't lose progress
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(bundle, f, ensure_ascii=False, indent=2)

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(bundle, f, ensure_ascii=False, indent=2)

    sources = Counter((v.get("transcript") or {}).get("source", "none") for v in bundle["videos"])
    print(f"  Summary: {dict(sources)}")
    print(f"  Saved -> {out_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Agent 1 — Step 2: transcripts")
    ap.add_argument("--channel-id", help="Only process this channel (default: all in raw dir)")
    ap.add_argument("--no-whisper", action="store_true", help="Captions only, skip Whisper fallback")
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()

    load_dotenv()
    cfg = load_config(args.config)
    tcfg = cfg["transcripts"]

    raw_dir = Path(cfg["output_dir"])
    out_dir = Path(tcfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.channel_id:
        files = [raw_dir / f"{args.channel_id}.json"]
        if not files[0].exists():
            sys.exit(f"Not found: {files[0]} (run Step 1 first)")
    else:
        files = sorted(raw_dir.glob("*.json"))
        if not files:
            sys.exit(f"No files in {raw_dir} (run Step 1 first)")

    fetcher = TranscriptFetcher(
        preferred_languages=tcfg["preferred_languages"],
        proxy_url=os.getenv(tcfg["proxy_url_env"]) or None,
        whisper_enabled=tcfg["whisper"]["enabled"] and not args.no_whisper,
        whisper_model=tcfg["whisper"]["model"],
        whisper_device=tcfg["whisper"]["device"],
        whisper_compute_type=tcfg["whisper"]["compute_type"],
        whisper_max_minutes=tcfg["whisper"]["max_video_minutes"],
        request_delay_seconds=tcfg["request_delay_seconds"],
    )

    for path in files:
        process_file(path, out_dir, fetcher)

    if fetcher.blocked:
        print("\nWARNING: YouTube blocked caption requests from this IP during the run.")
        print("Set TRANSCRIPT_PROXY_URL in .env, or wait a while and re-run (cached ones are kept).")


if __name__ == "__main__":
    main()