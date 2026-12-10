"""Agent 1 as one function: channel -> profile (Steps 1-4 in a row).

Used by the brief mode (find YouTubers) and the reverse mode (company -> YouTubers).
A profile newer than `cache_days` is reused instead of re-analyzing the channel.
"""
from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import run_step1
import run_step2
import run_step3
import run_step4
from agent1.llm import LLMClient
from agent1.transcripts import TranscriptFetcher
from agent1.youtube_client import ChannelInfo, YouTubeClient


def make_fetcher(cfg: dict, no_whisper: bool = False) -> TranscriptFetcher:
    tcfg = cfg["transcripts"]
    return TranscriptFetcher(
        preferred_languages=tcfg["preferred_languages"],
        proxy_url=os.getenv(tcfg["proxy_url_env"]) or None,
        whisper_enabled=tcfg["whisper"]["enabled"] and not no_whisper,
        whisper_model=tcfg["whisper"]["model"],
        whisper_device=tcfg["whisper"]["device"],
        whisper_compute_type=tcfg["whisper"]["compute_type"],
        whisper_max_minutes=tcfg["whisper"]["max_video_minutes"],
        request_delay_seconds=tcfg["request_delay_seconds"],
    )


def cached_profile(cfg: dict, channel_id: str, cache_days: int) -> Optional[dict]:
    path = Path(cfg["profile"]["output_dir"]) / f"{channel_id}.json"
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        prof = json.load(f)
    try:
        age = datetime.now(timezone.utc) - datetime.fromisoformat(prof["generated_at"])
    except (KeyError, ValueError):
        return None
    return prof if age <= timedelta(days=cache_days) else None


def analyze_channel(
    client: YouTubeClient, fetcher: TranscriptFetcher, llm: LLMClient, cfg: dict,
    channel: ChannelInfo, cache_days: int = 14,
) -> Optional[dict]:
    prof = cached_profile(cfg, channel.channel_id, cache_days)
    if prof:
        print(f"\n=== {channel.title}: using cached profile ===")
        return prof

    subs = f"{channel.subscribers:,}" if isinstance(channel.subscribers, int) else "hidden"
    print(f"\n######## Analyzing {channel.title} ({subs} subs) ########")

    # Step 1: channel + videos + comments
    bundle = run_step1.fetch_channel_bundle(client, channel, cfg)
    if not bundle["videos"]:
        print("  skipped: no public videos")
        return None
    raw_path = run_step1.save_bundle(bundle, cfg["output_dir"])

    # Step 2: transcripts
    t_dir = Path(cfg["transcripts"]["output_dir"])
    t_dir.mkdir(parents=True, exist_ok=True)
    run_step2.process_file(raw_path, t_dir, fetcher)

    # Step 3: per-video analysis
    a_dir = Path(cfg["analysis"]["output_dir"])
    a_dir.mkdir(parents=True, exist_ok=True)
    run_step3.process_file(t_dir / raw_path.name, a_dir, llm, cfg["llm"]["models"]["video_analysis"], cfg, False)

    # Step 4: profile
    return run_step4.build_profile(a_dir / raw_path.name, llm, cfg, relabel=False)