"""Step 2 — Transcript fetching for Agent 1.

Fallback chain per video:
  1. YouTube captions via youtube-transcript-api (free, no API quota)
       a. manually created captions in a preferred language
       b. auto-generated captions in a preferred language
       c. any caption track the video has
  2. yt-dlp (audio only) + faster-whisper (local speech-to-text)
  3. Nothing -> source = "none" (later steps use title/description/tags only)
"""
from __future__ import annotations

import tempfile
import time
from pathlib import Path
from typing import List, Optional

from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import (
    CouldNotRetrieveTranscript,
    NoTranscriptFound,
    TranscriptsDisabled,
    VideoUnavailable,
)

try:  # these exist in youtube-transcript-api >= 1.0
    from youtube_transcript_api._errors import IpBlocked, RequestBlocked

    _BLOCK_ERRORS = (RequestBlocked, IpBlocked)
except ImportError:  # pragma: no cover
    _BLOCK_ERRORS = tuple()


def _decode_audio(path: str, sampling_rate: int = 16000):
    """Decode any audio file to a 16 kHz mono float32 numpy array.

    We do this ourselves instead of letting faster-whisper do it, because
    faster-whisper's built-in decoder passes an argument ('metadata_errors')
    that PyAV 15+ no longer accepts.
    """
    import av
    import numpy as np

    resampler = av.AudioResampler(format="s16", layout="mono", rate=sampling_rate)
    chunks = []
    with av.open(path, mode="r") as container:
        stream = container.streams.audio[0]
        for frame in container.decode(stream):
            for out in resampler.resample(frame):
                chunks.append(out.to_ndarray().reshape(-1))
        for out in resampler.resample(None):  # flush remaining samples
            chunks.append(out.to_ndarray().reshape(-1))

    if not chunks:
        return np.zeros(0, dtype=np.float32)
    # int16 -> float32 in [-1, 1]
    return np.concatenate(chunks).astype(np.float32) / 32768.0


def _empty(source: str = "none", error: Optional[str] = None) -> dict:
    return {"text": "", "source": source, "language": None, "is_generated": None,
            "char_count": 0, "error": error}


class TranscriptFetcher:
    def __init__(
        self,
        preferred_languages: List[str],
        proxy_url: Optional[str] = None,
        whisper_enabled: bool = True,
        whisper_model: str = "small",
        whisper_device: str = "auto",
        whisper_compute_type: str = "int8",
        whisper_max_minutes: int = 20,
        request_delay_seconds: float = 1.0,
    ):
        proxy_config = None
        if proxy_url:
            from youtube_transcript_api.proxies import GenericProxyConfig

            proxy_config = GenericProxyConfig(http_url=proxy_url, https_url=proxy_url)

        self.api = YouTubeTranscriptApi(proxy_config=proxy_config)
        self.languages = preferred_languages
        self.whisper_enabled = whisper_enabled
        self.whisper_model_name = whisper_model
        self.whisper_device = whisper_device
        self.whisper_compute_type = whisper_compute_type
        self.whisper_max_seconds = whisper_max_minutes * 60
        self.delay = request_delay_seconds
        self._whisper = None          # loaded lazily, only if needed
        self.blocked = False          # set True once YouTube blocks caption requests

    # ---------- 1. captions ----------

    def _from_captions(self, video_id: str) -> dict:
        if self.blocked:
            return _empty(error="caption requests blocked earlier in this run")

        try:
            tlist = self.api.list(video_id)
            transcript = None
            for finder in (tlist.find_manually_created_transcript, tlist.find_generated_transcript):
                try:
                    transcript = finder(self.languages)
                    break
                except NoTranscriptFound:
                    continue
            if transcript is None:  # any language at all
                transcript = next(iter(tlist), None)
            if transcript is None:
                return _empty(error="no caption tracks")

            fetched = transcript.fetch()
            text = " ".join(s.text.replace("\n", " ").strip() for s in fetched.snippets).strip()
            return {
                "text": text,
                "source": "captions_auto" if transcript.is_generated else "captions_manual",
                "language": transcript.language_code,
                "is_generated": transcript.is_generated,
                "char_count": len(text),
                "error": None,
            }

        except _BLOCK_ERRORS as e:
            self.blocked = True
            return _empty(error=f"blocked by YouTube: {type(e).__name__}")
        except (TranscriptsDisabled, NoTranscriptFound) as e:
            return _empty(error=type(e).__name__)
        except VideoUnavailable as e:
            return _empty(error=type(e).__name__)
        except CouldNotRetrieveTranscript as e:
            return _empty(error=f"{type(e).__name__}")
        finally:
            time.sleep(self.delay)

    # ---------- 2. whisper ----------

    def _load_whisper(self):
        if self._whisper is None:
            from faster_whisper import WhisperModel

            print(f"    loading Whisper model '{self.whisper_model_name}' (first time only)...")
            self._whisper = WhisperModel(
                self.whisper_model_name,
                device=self.whisper_device,
                compute_type=self.whisper_compute_type,
            )
        return self._whisper

    def _from_whisper(self, video_id: str, duration_seconds: int) -> dict:
        if duration_seconds > self.whisper_max_seconds:
            return _empty(error=f"too long for Whisper ({duration_seconds // 60} min)")

        import yt_dlp

        with tempfile.TemporaryDirectory() as tmp:
            opts = {
                "format": "bestaudio/best",
                "outtmpl": str(Path(tmp) / "%(id)s.%(ext)s"),
                "quiet": True,
                "no_warnings": True,
                "noplaylist": True,
            }
            try:
                with yt_dlp.YoutubeDL(opts) as ydl:
                    info = ydl.extract_info(f"https://www.youtube.com/watch?v={video_id}", download=True)
                    audio_path = ydl.prepare_filename(info)
            except Exception as e:
                return _empty(error=f"yt-dlp failed: {type(e).__name__}")

            try:
                audio = _decode_audio(audio_path)
                if audio.size == 0:
                    return _empty(error="decoded audio is empty")
                model = self._load_whisper()
                segments, info = model.transcribe(audio, beam_size=1, vad_filter=True)
                text = " ".join(seg.text.strip() for seg in segments).strip()
            except Exception as e:
                return _empty(error=f"whisper failed: {type(e).__name__}: {e}")

        return {
            "text": text,
            "source": "whisper",
            "language": info.language,
            "is_generated": True,
            "char_count": len(text),
            "error": None,
        }

    # ---------- public ----------

    def get(self, video_id: str, duration_seconds: int) -> dict:
        result = self._from_captions(video_id)
        if result["text"]:
            return result

        caption_error = result["error"]
        if self.whisper_enabled:
            w = self._from_whisper(video_id, duration_seconds)
            if w["text"]:
                return w
            return _empty(error=f"captions: {caption_error} | whisper: {w['error']}")

        return _empty(error=f"captions: {caption_error}")