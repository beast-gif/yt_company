"""Step 1 — YouTube Data API v3 client for Agent 1.

Quota cost per call (free daily limit = 10,000 units):
    channels.list         1
    search.list         100
    playlistItems.list    1
    videos.list           1
    commentThreads.list   1
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

QUOTA_COST = {
    "channels.list": 1,
    "search.list": 100,
    "playlistItems.list": 1,
    "videos.list": 1,
    "commentThreads.list": 1,
}

_DURATION_RE = re.compile(
    r"P(?:(?P<d>\d+)D)?(?:T(?:(?P<h>\d+)H)?(?:(?P<m>\d+)M)?(?:(?P<s>\d+)S)?)?"
)


def parse_duration(iso: str) -> int:
    """'PT12M34S' -> 754 seconds."""
    m = _DURATION_RE.fullmatch(iso or "")
    if not m:
        return 0
    d, h, mi, s = (int(m.group(k) or 0) for k in ("d", "h", "m", "s"))
    return d * 86400 + h * 3600 + mi * 60 + s


def _int_or_none(x) -> Optional[int]:
    return int(x) if x is not None else None


@dataclass
class ChannelInfo:
    channel_id: str
    title: str
    handle: Optional[str]
    description: str
    country: Optional[str]
    subscribers: Optional[int]          # None if the channel hides it
    total_views: int
    video_count: int
    uploads_playlist_id: str
    published_at: str


@dataclass
class VideoInfo:
    video_id: str
    title: str
    description: str
    tags: List[str]
    published_at: str
    duration_seconds: int
    is_short: bool
    views: int
    likes: Optional[int]                # None if likes are hidden
    comment_count: Optional[int]        # None if comments are disabled
    default_language: Optional[str]
    default_audio_language: Optional[str]
    comments: List[str] = field(default_factory=list)
    comments_disabled: bool = False


class YouTubeClient:
    def __init__(
        self,
        api_key: str,
        shorts_max_seconds: int = 60,
        region_code: Optional[str] = None,
        relevance_language: Optional[str] = None,
    ):
        self.yt = build("youtube", "v3", developerKey=api_key, cache_discovery=False)
        self.shorts_max_seconds = shorts_max_seconds
        self.region_code = region_code
        self.relevance_language = relevance_language
        self.units_used = 0

    def _spend(self, op: str) -> None:
        self.units_used += QUOTA_COST[op]

    # ---------- channels ----------

    @staticmethod
    def _to_channel(item: dict) -> ChannelInfo:
        sn, st, cd = item["snippet"], item.get("statistics", {}), item["contentDetails"]
        hidden = st.get("hiddenSubscriberCount", False)
        return ChannelInfo(
            channel_id=item["id"],
            title=sn.get("title", ""),
            handle=sn.get("customUrl"),
            description=sn.get("description", ""),
            country=sn.get("country"),
            subscribers=None if hidden else _int_or_none(st.get("subscriberCount")),
            total_views=int(st.get("viewCount", 0)),
            video_count=int(st.get("videoCount", 0)),
            uploads_playlist_id=cd["relatedPlaylists"]["uploads"],
            published_at=sn.get("publishedAt", ""),
        )

    def get_channels(self, channel_ids: List[str]) -> List[ChannelInfo]:
        """Batch-fetch up to 50 channels per call (1 unit per call)."""
        out: List[ChannelInfo] = []
        for i in range(0, len(channel_ids), 50):
            batch = channel_ids[i : i + 50]
            resp = (
                self.yt.channels()
                .list(part="snippet,statistics,contentDetails", id=",".join(batch), maxResults=50)
                .execute()
            )
            self._spend("channels.list")
            by_id = {it["id"]: self._to_channel(it) for it in resp.get("items", [])}
            out.extend(by_id[c] for c in batch if c in by_id)  # keep input order
        return out

    def _get_by_handle(self, handle: str) -> Optional[ChannelInfo]:
        resp = (
            self.yt.channels()
            .list(part="snippet,statistics,contentDetails", forHandle=handle)
            .execute()
        )
        self._spend("channels.list")
        items = resp.get("items", [])
        return self._to_channel(items[0]) if items else None

    def resolve_channel(self, name: str) -> Optional[ChannelInfo]:
        """Name / @handle / channel ID -> ChannelInfo.

        Order (cheapest first):
          1. Channel ID (UC..., 24 chars)        -> 1 unit
          2. Handle (@name, or a name without spaces) -> 1 unit
          3. Fallback: channel search             -> 100 + 1 units
        """
        s = name.strip()

        if s.startswith("UC") and len(s) == 24:
            found = self.get_channels([s])
            return found[0] if found else None

        if s.startswith("@") or " " not in s:
            handle = s if s.startswith("@") else "@" + s
            ch = self._get_by_handle(handle)
            if ch:
                return ch

        resp = (
            self.yt.search()
            .list(part="snippet", q=s, type="channel", maxResults=1)
            .execute()
        )
        self._spend("search.list")
        items = resp.get("items", [])
        if not items:
            return None
        found = self.get_channels([items[0]["snippet"]["channelId"]])
        return found[0] if found else None

    def search_channels_by_context(
        self,
        context: str,
        min_subs: int,
        max_subs: Optional[int],
        max_results: int = 50,
    ) -> List[ChannelInfo]:
        """Context ("budget phone reviews in Telugu") -> channels in the size range.

        Searches VIDEOS (not channel names), because a video search matches
        what creators actually make. Cost: 100 (search) + 1 (channel stats).
        """
        params = dict(
            part="snippet",
            q=context,
            type="video",
            maxResults=min(max_results, 50),
            order="relevance",
        )
        if self.region_code:
            params["regionCode"] = self.region_code
        if self.relevance_language:
            params["relevanceLanguage"] = self.relevance_language

        resp = self.yt.search().list(**params).execute()
        self._spend("search.list")

        # unique channel IDs, preserving relevance order
        seen, channel_ids = set(), []
        for it in resp.get("items", []):
            cid = it["snippet"]["channelId"]
            if cid not in seen:
                seen.add(cid)
                channel_ids.append(cid)

        channels = self.get_channels(channel_ids)

        from .tiers import in_range

        return [c for c in channels if in_range(c.subscribers, min_subs, max_subs)]

    # ---------- videos ----------

    def get_recent_videos(self, channel: ChannelInfo, n: int = 12) -> List[VideoInfo]:
        """Last n uploads (newest first). Cost: 1 (playlist) + 1 (video details)."""
        try:
            resp = (
                self.yt.playlistItems()
                .list(part="contentDetails", playlistId=channel.uploads_playlist_id, maxResults=min(n, 50))
                .execute()
            )
            self._spend("playlistItems.list")
        except HttpError as e:
            self._spend("playlistItems.list")
            # Channels with no public uploads return 404 playlistNotFound
            if e.resp.status == 404 and "playlistNotFound" in str(e):
                return []
            raise
        video_ids = [it["contentDetails"]["videoId"] for it in resp.get("items", [])][:n]
        if not video_ids:
            return []

        resp = (
            self.yt.videos()
            .list(part="snippet,statistics,contentDetails", id=",".join(video_ids), maxResults=50)
            .execute()
        )
        self._spend("videos.list")

        by_id = {}
        for it in resp.get("items", []):
            sn, st, cd = it["snippet"], it.get("statistics", {}), it["contentDetails"]
            dur = parse_duration(cd.get("duration", ""))
            by_id[it["id"]] = VideoInfo(
                video_id=it["id"],
                title=sn.get("title", ""),
                description=sn.get("description", ""),
                tags=sn.get("tags", []),
                published_at=sn.get("publishedAt", ""),
                duration_seconds=dur,
                is_short=0 < dur <= self.shorts_max_seconds,
                views=int(st.get("viewCount", 0)),
                likes=_int_or_none(st.get("likeCount")),
                comment_count=_int_or_none(st.get("commentCount")),
                default_language=sn.get("defaultLanguage"),
                default_audio_language=sn.get("defaultAudioLanguage"),
            )
        # private / deleted videos are silently missing from videos.list
        return [by_id[v] for v in video_ids if v in by_id]

    # ---------- comments ----------

    def get_top_comments(self, video_id: str, max_comments: int = 50) -> Tuple[List[str], bool]:
        """Top-level comments ordered by relevance. Returns (comments, comments_disabled)."""
        try:
            resp = (
                self.yt.commentThreads()
                .list(
                    part="snippet",
                    videoId=video_id,
                    maxResults=min(max_comments, 100),
                    order="relevance",
                    textFormat="plainText",
                )
                .execute()
            )
            self._spend("commentThreads.list")
        except HttpError as e:
            self._spend("commentThreads.list")
            if e.resp.status == 403 and "commentsDisabled" in str(e):
                return [], True
            raise

        comments = [
            it["snippet"]["topLevelComment"]["snippet"].get("textDisplay", "").strip()
            for it in resp.get("items", [])
        ]
        return [c for c in comments if c], False