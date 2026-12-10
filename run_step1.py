"""Step 1 runner — fetch channel + last 12 videos + top comments, save as JSON.

Usage:
  python run_step1.py --name "@TechWithRaju"
  python run_step1.py --name "Tech With Raju"
  python run_step1.py --context "budget phone review telugu" --tier small
  python run_step1.py --context "home workout for beginners" --tier 100K
  python run_step1.py --context "personal finance hindi" --tier 1-2M
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import yaml
from dotenv import load_dotenv

from agent1.tiers import parse_tier
from agent1.youtube_client import ChannelInfo, YouTubeClient


def load_config(path: str = "config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def fetch_channel_bundle(client: YouTubeClient, channel: ChannelInfo, cfg: dict) -> dict:
    yt_cfg = cfg["youtube"]
    videos = client.get_recent_videos(channel, n=yt_cfg["videos_per_channel"])
    for v in videos:
        v.comments, v.comments_disabled = client.get_top_comments(
            v.video_id, max_comments=yt_cfg["comments_per_video"]
        )
    return {
        "fetched_at": datetime.now(timezone.utc).isoformat(),
        "channel": asdict(channel),
        "videos": [asdict(v) for v in videos],
    }


def print_summary(bundle: dict) -> None:
    ch, vids = bundle["channel"], bundle["videos"]
    subs = ch["subscribers"]
    shorts = sum(v["is_short"] for v in vids)
    avg_views = sum(v["views"] for v in vids) / len(vids) if vids else 0
    n_comments = sum(len(v["comments"]) for v in vids)
    print(f"\n=== {ch['title']} ({ch['handle'] or ch['channel_id']}) ===")
    print(f"Subscribers : {subs:,}" if subs is not None else "Subscribers : hidden")
    print(f"Videos      : {len(vids)} fetched ({shorts} Shorts, {len(vids) - shorts} long-form)")
    print(f"Avg views   : {avg_views:,.0f}")
    print(f"Comments    : {n_comments} collected")
    for v in vids:
        tag = "SHORT" if v["is_short"] else "LONG "
        print(f"  [{tag}] {v['views']:>9,} views | {v['title'][:70]}")


def save_bundle(bundle: dict, out_dir: str) -> Path:
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    path = Path(out_dir) / f"{bundle['channel']['channel_id']}.json"
    with open(path, "w", encoding="utf-8") as f:
        json.dump(bundle, f, ensure_ascii=False, indent=2)
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description="Agent 1 — Step 1: fetch YouTube data")
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--name", help="YouTuber name, @handle, or channel ID")
    group.add_argument("--context", help="Description of the kind of YouTuber you want")
    ap.add_argument("--tier", default="small", help="small | medium | large | 100K | 1-2M (used with --context)")
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()

    load_dotenv()
    cfg = load_config(args.config)
    yt_cfg = cfg["youtube"]

    api_key = os.getenv(yt_cfg["api_key_env"])
    if not api_key:
        sys.exit(f"Missing {yt_cfg['api_key_env']} in environment / .env")

    client = YouTubeClient(
        api_key=api_key,
        shorts_max_seconds=cfg["shorts_max_seconds"],
        region_code=yt_cfg.get("region_code"),
        relevance_language=yt_cfg.get("relevance_language"),
    )

    if args.name:
        channel = client.resolve_channel(args.name)
        if not channel:
            sys.exit(f"No channel found for '{args.name}'")
        channels = [channel]
    else:
        lo, hi = parse_tier(args.tier, cfg["tiers"], cfg["single_value_tolerance"])
        hi_txt = f"{hi:,}" if hi is not None else "∞"
        print(f"Searching '{args.context}' for channels with {lo:,} – {hi_txt} subscribers...")
        matches = client.search_channels_by_context(
            args.context, lo, hi, max_results=yt_cfg["context_search_results"]
        )
        if not matches:
            sys.exit("No channels in that size range. Try a broader context or another tier.")
        print(f"Found {len(matches)} matching channels:")
        for c in matches:
            print(f"  - {c.title}: {c.subscribers:,} subs")
        channels = matches[: yt_cfg["max_channels_from_context"]]

    for ch in channels:
        bundle = fetch_channel_bundle(client, ch, cfg)
        if not bundle["videos"]:
            print(f"\nSkipping {ch.title} ({ch.handle or ch.channel_id}): no public videos.")
            continue
        print_summary(bundle)
        path = save_bundle(bundle, cfg["output_dir"])
        print(f"Saved -> {path}")

    print(f"\nQuota used this run: {client.units_used} units (daily limit 10,000)")


if __name__ == "__main__":
    main()