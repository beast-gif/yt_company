"""Step 4 runner — comment labeling + aggregation + final channel profile.

Reads : data/analyzed/<channel_id>.json
Writes: data/analyzed/<channel_id>.json   (adds "comment_labels" per video, as a cache)
        data/profiles/<channel_id>.json   (final Agent 1 output)

Usage:
  python -u run_step4.py
  python -u run_step4.py --channel-id UCtGi_nXJvHpqNRgDg4luBbA
  python -u run_step4.py --relabel     # re-label comments even if cached
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import yaml
from dotenv import load_dotenv

from agent1.aggregator import aggregate
from agent1.comment_labeler import label_batch
from agent1.llm import LLMClient
from agent1.profile_writer import write_profile


def load_config(path: str = "config.yaml") -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def label_comments(bundle: dict, llm: LLMClient, model: str, pcfg: dict, relabel: bool) -> list:
    """Label up to max_comments_per_channel comments, spread evenly over videos. Cached per video."""
    videos_with = [v for v in bundle["videos"] if v.get("comments")]
    if not videos_with:
        return []
    per_video = math.ceil(pcfg["max_comments_per_channel"] / len(videos_with))
    bs = pcfg["comment_batch_size"]

    jobs = []  # (video, start, texts)
    for v in videos_with:
        texts = v["comments"][:per_video]
        cached = v.get("comment_labels")
        if cached and cached.get("n") == len(texts) and not relabel:
            continue
        v["comment_labels"] = {"n": len(texts), "labels": [None] * len(texts)}
        for start in range(0, len(texts), bs):
            jobs.append((v, start, texts[start : start + bs]))

    print(f"  comments: {sum(len(v['comments'][:per_video]) for v in videos_with)} to use, "
          f"{len(jobs)} new batches to label")

    def work(job):
        v, start, texts = job
        try:
            labels = label_batch(llm, model, texts)
        except Exception as e:
            print(f"    batch failed ({v['title'][:40]}): {e}")
            labels = [None] * len(texts)
        v["comment_labels"]["labels"][start : start + len(texts)] = labels

    with ThreadPoolExecutor(max_workers=pcfg["max_workers"]) as pool:
        list(pool.map(work, jobs))

    all_labels = []
    for v in videos_with:
        all_labels.extend(l for l in v["comment_labels"]["labels"] if l)
    return all_labels


def print_profile(p: dict) -> None:
    ch, m, aud = p["channel"], p["metrics"], p["audience"]
    subs = f"{ch['subscribers']:,}" if ch["subscribers"] is not None else "hidden"
    eng = m["engagement"]["engagement_rate_median"]
    print(f"  Tier          : {m['size_tier']} ({subs} subs)")
    print(f"  Primary niche : {m['niche']['primary_niche']} (consistency {m['niche']['niche_consistency']})")
    print(f"  Sub-niches    : {', '.join(m['niche']['sub_niche_themes'])}")
    print(f"  Median views  : {m['reach']['median_views']:,} | view/sub {m['reach']['view_to_sub_ratio']}")
    print(f"  Engagement    : {f'{eng:.2%}' if eng is not None else '-'} ({m['engagement']['engagement_label']})")
    print(f"  Uploads/week  : {m['activity']['uploads_per_week']}")
    print(f"  Sponsors      : {m['brands']['past_sponsors'] or 'none detected'}")
    ca = m["comment_audience"]
    print(f"  Comments      : {ca.get('comments_labeled', 0)} labeled ({ca.get('confidence')} confidence)")
    for k in ("primary_language", "region", "age_group", "life_stage", "buying_power"):
        f = aud.get(k) or {}
        print(f"  {k:<14}: {f.get('value')} [{f.get('confidence')}]")
    print(f"  Summary       : {p.get('summary')}")


def build_profile(path: Path, llm: LLMClient, cfg: dict, relabel: bool = False) -> Optional[dict]:
    """Step 4 for ONE analyzed channel file -> saves and returns the profile (None if not possible).
    Used by this script and by the brief / reverse-mode pipelines."""
    pcfg = cfg["profile"]
    out_dir = Path(pcfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    label_model = cfg["llm"]["models"]["comment_labeling"]
    writer_model = cfg["llm"]["models"]["profile_writer"]

    with open(path, "r", encoding="utf-8") as f:
        bundle = json.load(f)
    ch = bundle["channel"]
    print(f"\n=== {ch['title']} ({ch['handle'] or ch['channel_id']}) ===")

    if not any(v.get("analysis") for v in bundle["videos"]):
        print("  skipped: no analyzed videos (run Step 3)")
        return None

    labels = label_comments(bundle, llm, label_model, pcfg, relabel)
    with open(path, "w", encoding="utf-8") as f:  # save label cache
        json.dump(bundle, f, ensure_ascii=False, indent=2)

    metrics = aggregate(bundle, labels, cfg)

    try:
        written = write_profile(llm, writer_model, bundle, metrics)
    except Exception as e:
        print(f"  profile writer failed: {e}")
        written = {"audience": {}, "error": str(e)}

    # Grouped themes replace exact-text counting (falls back if the LLM gave none)
    themes = written.get("sub_niche_themes")
    metrics["niche"]["sub_niche_themes"] = (
        themes if isinstance(themes, list) and themes else metrics["niche"]["top_sub_niches"]
    )

    profile = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "models": {"comment_labeling": label_model, "profile_writer": writer_model},
        "channel": {
            "channel_id": ch["channel_id"],
            "title": ch["title"],
            "handle": ch.get("handle"),
            "url": f"https://www.youtube.com/channel/{ch['channel_id']}",
            "country": ch.get("country"),
            "subscribers": ch.get("subscribers"),
        },
        "metrics": metrics,
        "audience": written.get("audience", {}),
        "content_summary": written.get("content_summary"),
        "brand_fit_categories": written.get("brand_fit_categories", []),
        "strengths": written.get("strengths", []),
        "risks": written.get("risks", []),
        "summary": written.get("summary"),
    }
    out_path = out_dir / f"{ch['channel_id']}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(profile, f, ensure_ascii=False, indent=2)

    print_profile(profile)
    print(f"  Saved -> {out_path}")
    return profile


def main() -> None:
    ap = argparse.ArgumentParser(description="Agent 1 — Step 4: audience + channel profile")
    ap.add_argument("--channel-id")
    ap.add_argument("--relabel", action="store_true", help="Re-label comments even if cached")
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()

    load_dotenv()
    cfg = load_config(args.config)
    lcfg, pcfg = cfg["llm"], cfg["profile"]

    api_key = os.getenv(lcfg["api_key_env"])
    if not api_key:
        sys.exit(f"Missing {lcfg['api_key_env']} in .env")

    in_dir = Path(cfg["analysis"]["output_dir"])
    out_dir = Path(pcfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.channel_id:
        files = [in_dir / f"{args.channel_id}.json"]
        if not files[0].exists():
            sys.exit(f"Not found: {files[0]} (run Step 3 first)")
    else:
        files = sorted(in_dir.glob("*.json"))
        if not files:
            sys.exit(f"No files in {in_dir} (run Step 3 first)")

    llm = LLMClient(
        base_url=lcfg["base_url"], api_key=api_key, temperature=lcfg["temperature"],
        max_retries=lcfg["max_retries"], timeout_s=lcfg["timeout_s"],
    )
    for path in files:
        build_profile(path, llm, cfg, args.relabel)

    print(f"\nLLM calls: {llm.calls} | tokens in: {llm.prompt_tokens:,} | tokens out: {llm.completion_tokens:,}")


if __name__ == "__main__":
    from agent1.runner import run
    run(main)