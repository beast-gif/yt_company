"""Step 5c — Sponsor mining: brands that sponsor OTHER creators in the same niche.

Search YouTube for similar videos, read titles + descriptions, and let the LLM pick out
sponsor brands ("sponsored by", "use code", "paid partnership", brand promo links).
A brand found here already pays creators like ours -> strongest promotion signal.

Quota: search.list 100 + videos.list 1 per query.
"""
from __future__ import annotations

from typing import List, Optional

from agent1.llm import LLMClient
from agent1.youtube_client import YouTubeClient

SYSTEM_PROMPT = """You find PAID SPONSORS in YouTube video titles and descriptions.
A sponsor is a brand that paid for the video or a segment: "sponsored by", "in collaboration
with", "paid partnership", "use code X for discount", a dedicated promo link for one brand.
Ordinary affiliate shopping links (Amazon/Flipkart store links for many products) are NOT
sponsorships. Marketplaces (Amazon, Flipkart) are never sponsors here.
Answer ONLY with one JSON object."""

USER_TEMPLATE = """VIDEOS:
{videos}

Return:
{{"sponsors": [{{"i": <video number>, "brand": "brand name",
  "website": "brand domain if a link shows it, else null",
  "evidence": "short quote or reason"}}]}}
Return an empty list if no video is sponsored."""


def _search_videos(yt: YouTubeClient, query: str, n: int) -> List[str]:
    params = dict(part="snippet", q=query, type="video", maxResults=min(n, 50), order="relevance")
    if yt.region_code:
        params["regionCode"] = yt.region_code
    if yt.relevance_language:
        params["relevanceLanguage"] = yt.relevance_language
    resp = yt.yt.search().list(**params).execute()
    yt._spend("search.list")
    return [it["id"]["videoId"] for it in resp.get("items", []) if it.get("id", {}).get("videoId")]


def _video_details(yt: YouTubeClient, ids: List[str]) -> List[dict]:
    if not ids:
        return []
    resp = yt.yt.videos().list(part="snippet", id=",".join(ids[:50]), maxResults=50).execute()
    yt._spend("videos.list")
    out = []
    for it in resp.get("items", []):
        sn = it["snippet"]
        out.append({
            "video_id": it["id"],
            "title": sn.get("title", ""),
            "description": sn.get("description", ""),
            "channel_id": sn.get("channelId"),
            "channel_title": sn.get("channelTitle", ""),
        })
    return out


def mine_sponsors(
    yt: YouTubeClient,
    llm: LLMClient,
    model: str,
    queries: List[str],
    exclude_channel_id: Optional[str],
    videos_per_query: int = 25,
    batch_size: int = 10,
    max_desc_chars: int = 1200,
) -> List[dict]:
    """Returns [{name, website, evidence, source_url, creator}] — one row per sponsorship found."""
    videos, seen = [], set()
    for q in queries:
        try:
            ids = _search_videos(yt, q, videos_per_query)
            for v in _video_details(yt, ids):
                if v["video_id"] in seen or v["channel_id"] == exclude_channel_id:
                    continue
                seen.add(v["video_id"])
                videos.append(v)
        except Exception as e:
            print(f"    YouTube search failed for '{q}': {e}")
    print(f"  sponsor mining: {len(videos)} similar videos from other creators")

    found = []
    for start in range(0, len(videos), batch_size):
        batch = videos[start : start + batch_size]
        text = "\n\n".join(
            f"[{i}] {v['title']} (channel: {v['channel_title']})\n{v['description'][:max_desc_chars]}"
            for i, v in enumerate(batch)
        )
        try:
            out = llm.chat_json(model=model, system=SYSTEM_PROMPT,
                                user=USER_TEMPLATE.format(videos=text), max_tokens=1500)
        except Exception as e:
            print(f"    sponsor batch failed: {e}")
            continue
        for s in out.get("sponsors") or []:
            i = s.get("i")
            if not isinstance(i, int) or not (0 <= i < len(batch)) or not s.get("brand"):
                continue
            v = batch[i]
            found.append({
                "name": str(s["brand"]).strip(),
                "website": s.get("website"),
                "what_they_sell": None,
                "signal": "sponsors_creators",
                "evidence": f"sponsored '{v['title'][:60]}' by {v['channel_title']}: {s.get('evidence', '')}",
                "source_url": f"https://www.youtube.com/watch?v={v['video_id']}",
                "creator": v["channel_title"],
            })
    return found
