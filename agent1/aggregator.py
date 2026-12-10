"""Step 4b — Aggregate per-video analyses + comment labels into channel metrics.

Pure Python: no LLM here. Every number in the final profile comes from this file.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime
from statistics import mean, median
from typing import List, Optional

from .tiers import in_range


def _share(counter: Counter, total: int, top: Optional[int] = None) -> dict:
    if total == 0:
        return {}
    items = counter.most_common(top)
    return {k: round(v / total, 3) for k, v in items}


def _median_or_none(xs: List[float]) -> Optional[float]:
    return round(median(xs), 4) if xs else None


def _parse_dt(s: str) -> Optional[datetime]:
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        return None


def engagement_label(rate: Optional[float]) -> Optional[str]:
    if rate is None:
        return None
    if rate < 0.01:
        return "weak"
    if rate < 0.03:
        return "normal"
    if rate < 0.06:
        return "good"
    return "excellent"


def size_tier(subs: Optional[int], tiers_cfg: dict) -> Optional[str]:
    for name, (lo, hi) in tiers_cfg.items():
        if in_range(subs, int(lo), int(hi) if hi is not None else None):
            return name
    return None


def comment_confidence(n: int, thresholds: dict) -> str:
    if n >= thresholds["high"]:
        return "high"
    if n >= thresholds["medium"]:
        return "medium"
    return "low"


# ---------------------------------------------------------------------------

def niche_metrics(analyses: List[dict], secondary_min_videos: int) -> dict:
    n = len(analyses)
    cats = Counter(a["category"] for a in analyses)
    primary, primary_count = cats.most_common(1)[0] if cats else (None, 0)
    secondary = [c for c, k in cats.most_common() if c != primary and k >= secondary_min_videos]
    subs = Counter((a.get("sub_niche") or "").strip().lower() for a in analyses if a.get("sub_niche"))
    return {
        "primary_niche": primary,
        "secondary_niches": secondary,
        "niche_consistency": round(primary_count / n, 3) if n else 0.0,
        "category_counts": dict(cats.most_common()),
        "category_share": _share(cats, n),
        "top_sub_niches": [s for s, _ in subs.most_common(3)],
    }


def content_metrics(videos: List[dict], analyses: List[dict]) -> dict:
    n = len(videos)
    shorts = sum(1 for v in videos if v.get("is_short"))
    formats = Counter(a["format"] for a in analyses)
    langs = Counter(a.get("spoken_language") or "unknown" for a in analyses)
    levels = Counter(a.get("audience_level") or "unknown" for a in analyses)
    return {
        "videos_analyzed": n,
        "shorts": shorts,
        "long_form": n - shorts,
        "shorts_share": round(shorts / n, 3) if n else 0.0,
        "format_counts": dict(formats.most_common()),
        "spoken_languages": dict(langs.most_common()),
        "audience_level": dict(levels.most_common()),
    }


def reach_metrics(videos: List[dict], subscribers: Optional[int]) -> dict:
    views = [v["views"] for v in videos]
    short_views = [v["views"] for v in videos if v.get("is_short")]
    long_views = [v["views"] for v in videos if not v.get("is_short")]
    med = median(views) if views else 0
    return {
        "mean_views": round(mean(views)) if views else 0,
        "median_views": round(med),
        "median_views_shorts": round(median(short_views)) if short_views else None,
        "median_views_long_form": round(median(long_views)) if long_views else None,
        "max_views": max(views) if views else 0,
        "view_to_sub_ratio": round(med / subscribers, 3) if subscribers else None,
    }


def engagement_metrics(videos: List[dict]) -> dict:
    rates = []
    for v in videos:
        if v.get("likes") is None or not v.get("views"):
            continue  # hidden likes or zero views
        rates.append((v["likes"] + (v.get("comment_count") or 0)) / v["views"])
    rate = _median_or_none(rates)
    return {
        "engagement_rate_median": rate,
        "engagement_label": engagement_label(rate),
        "videos_with_engagement_data": len(rates),
    }


def activity_metrics(videos: List[dict]) -> dict:
    dates = sorted(d for d in (_parse_dt(v.get("published_at", "")) for v in videos) if d)
    if len(dates) < 2:
        return {"uploads_per_week": None, "span_days": None, "latest_upload": None}
    span_days = (dates[-1] - dates[0]).total_seconds() / 86400
    per_week = round((len(dates) - 1) / span_days * 7, 2) if span_days > 0 else None
    return {
        "uploads_per_week": per_week,
        "span_days": round(span_days, 1),
        "latest_upload": dates[-1].isoformat(),
    }


def brand_metrics(analyses: List[dict]) -> dict:
    n = len(analyses)
    sponsored = [a for a in analyses if a["sponsored"]["is_sponsored"]]
    sponsors = Counter(b.strip() for a in sponsored for b in a["sponsored"]["sponsor_brands"] if b.strip())
    brands = Counter(b.strip() for a in analyses for b in a.get("brands_mentioned", []) if b.strip())
    affiliate = sum(1 for a in analyses if a.get("has_affiliate_links"))
    prices = sorted({a["price_range_discussed"] for a in analyses if a.get("price_range_discussed")})
    return {
        "sponsored_videos": len(sponsored),
        "sponsorship_rate": round(len(sponsored) / n, 3) if n else 0.0,
        "past_sponsors": dict(sponsors.most_common()),
        "brands_mentioned": dict(brands.most_common(10)),
        "affiliate_link_share": round(affiliate / n, 3) if n else 0.0,
        "price_ranges_discussed": prices,
    }


def comment_metrics(labels: List[dict], thresholds: dict) -> dict:
    labels = [l for l in labels if not l.get("missing")]
    n = len(labels)
    if n == 0:
        return {"comments_labeled": 0, "confidence": "low"}
    langs = Counter(l["language"] for l in labels)
    stages = Counter(l["life_stage"] for l in labels)
    known_stage = sum(k for s, k in stages.items() if s != "unknown")
    sentiment = Counter(l["sentiment"] for l in labels)
    interests = Counter(i for l in labels for i in l["interests"])
    regions = Counter(l["region_hint"] for l in labels if l["region_hint"])
    return {
        "comments_labeled": n,
        "confidence": comment_confidence(n, thresholds),
        "language_share": _share(langs, n),
        # share of ALL comments, so "student: 0.18" = 18% of comments carried a student cue
        "life_stage_share": _share(Counter({s: k for s, k in stages.items() if s != "unknown"}), n),
        "life_stage_cue_coverage": round(known_stage / n, 3),
        "purchase_intent_share": round(sum(l["purchase_intent"] for l in labels) / n, 3),
        "sentiment_share": _share(sentiment, n),
        "top_interests": dict(interests.most_common(8)),
        "region_mentions": dict(regions.most_common(5)),
    }


def aggregate(bundle: dict, comment_labels: List[dict], cfg: dict) -> dict:
    pcfg = cfg["profile"]
    ch = bundle["channel"]
    videos = [v for v in bundle["videos"] if v.get("analysis")]
    analyses = [v["analysis"] for v in videos]
    return {
        "niche": niche_metrics(analyses, pcfg["secondary_min_videos"]),
        "content": content_metrics(videos, analyses),
        "reach": reach_metrics(videos, ch.get("subscribers")),
        "engagement": engagement_metrics(videos),
        "activity": activity_metrics(videos),
        "brands": brand_metrics(analyses),
        "comment_audience": comment_metrics(comment_labels, pcfg["comment_confidence"]),
        "size_tier": size_tier(ch.get("subscribers"), cfg["tiers"]),
        "target_viewer_hints": [a.get("target_viewer_hint") for a in analyses if a.get("target_viewer_hint")],
    }