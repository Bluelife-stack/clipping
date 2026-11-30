"""Download a YouTube video and get a word-level transcript for it."""
from __future__ import annotations

import json
import os
import re
import shutil
import ipaddress
import socket
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urljoin, urlsplit, unquote

import requests
from typing import Callable

import numpy as np
import yt_dlp

from . import config

Progress = Callable[[float, str], None]


@dataclass
class Word:
    text: str
    start: float
    end: float


@dataclass
class Source:
    video_path: Path
    title: str
    duration: float
    language: str
    words: list[Word]
    transcript_source: str  # "youtube-captions" or "whisper"


def _ydl_base() -> dict:
    opts = {"quiet": True, "no_warnings": True, "noplaylist": True, "remote_components": ["ejs:github"]}
    cookie_file = os.environ.get("YOUTUBE_COOKIES_FILE")
    if not cookie_file or not os.path.isfile(cookie_file):
        cookie_file = os.path.abspath(
            os.path.join(os.path.dirname(__file__), "..", "cookies.txt")
        )
    if os.path.isfile(cookie_file):
        opts["cookiefile"] = cookie_file
    # yt-dlp needs a JavaScript runtime for YouTube; it finds Deno itself,
    # Node has to be enabled explicitly.
    if not shutil.which("deno") and shutil.which("node"):
        opts["js_runtimes"] = {"node": {}}
    return opts




_DIRECT_EXTS = {".mp4", ".mov", ".mkv", ".webm"}
_DIRECT_MAX_BYTES = 8 * 1024**3
_DIRECT_MIME_EXT = {
    "video/mp4": ".mp4",
    "video/quicktime": ".mov",
    "video/x-matroska": ".mkv",
    "video/webm": ".webm",
    "application/mp4": ".mp4",
}


def _check_direct_url(url: str) -> None:
    """Allow public HTTP(S) hosts only; reject local/private destinations."""
    parsed = urlsplit(url)
    if parsed.scheme.lower() not in ("http", "https"):
        raise ValueError("Video URLs must start with https:// or http://.")
    if not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("That video URL is invalid.")
    try:
        port = parsed.port or (443 if parsed.scheme.lower() == "https" else 80)
        addresses = {
            item[4][0]
            for item in socket.getaddrinfo(
                parsed.hostname, port, type=socket.SOCK_STREAM
            )
        }
    except (OSError, ValueError):
        raise ValueError("Could not resolve the video host.") from None
    if not addresses:
        raise ValueError("Could not resolve the video host.")
    for address in addresses:
        ip = ipaddress.ip_address(address.split("%")[0])
        if not ip.is_global:
            raise ValueError("Downloads from private or local network addresses are blocked.")


def download_direct(url: str, workdir: Path, progress: Progress) -> Source:
    """Stream a directly accessible video file, then use the normal file pipeline."""
    progress(2, "Checking video URL")
    current = url.strip()
    response = None

    for redirect_count in range(6):
        _check_direct_url(current)
        try:
            response = requests.get(
                current,
                stream=True,
                allow_redirects=False,
                timeout=(15, 90),
                headers={"User-Agent": "Clipsmith/1.0"},
            )
        except requests.RequestException as exc:
            raise RuntimeError(f"Could not reach the video URL: {exc}") from None

        if response.status_code in (301, 302, 303, 307, 308):
            location = response.headers.get("Location")
            response.close()
            response = None
            if not location or redirect_count == 5:
                raise ValueError("The video URL has too many or invalid redirects.")
            current = urljoin(current, location)
            continue

        try:
            response.raise_for_status()
        except requests.RequestException:
            response.close()
            raise ValueError("The video host refused the download.") from None
        break
    else:
        raise ValueError("Could not follow the video URL.")

    try:
        content_type = response.headers.get("Content-Type", "").split(";")[0].strip().lower()
        parsed_path = unquote(urlsplit(current).path)
        ext = Path(parsed_path).suffix.lower()

        if ext not in _DIRECT_EXTS:
            ext = _DIRECT_MIME_EXT.get(content_type, "")

        if ext not in _DIRECT_EXTS:
            raise ValueError(
                "That link does not appear to be a supported video file. "
                "Use a direct MP4, MOV, MKV or WebM URL."
            )

        if not (
            content_type.startswith("video/")
            or content_type in ("application/octet-stream", "application/mp4")
        ):
            raise ValueError("The link did not return a video file.")

        total_header = response.headers.get("Content-Length")
        total = int(total_header) if total_header and total_header.isdigit() else 0
        if total > _DIRECT_MAX_BYTES:
            raise ValueError("The video exceeds the 8 GB download limit.")

        workdir.mkdir(parents=True, exist_ok=True)
        target = workdir / f"source{ext}"
        downloaded = 0

        try:
            with target.open("wb") as output:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if not chunk:
                        continue
                    downloaded += len(chunk)
                    if downloaded > _DIRECT_MAX_BYTES:
                        raise ValueError("The video exceeds the 8 GB download limit.")
                    output.write(chunk)
                    if total:
                        progress(
                            min(25, 3 + 22 * downloaded / total),
                            "Downloading video",
                        )
                    else:
                        progress(12, "Downloading video")

            if downloaded == 0:
                raise ValueError("The video host returned an empty file.")
        except BaseException:
            target.unlink(missing_ok=True)
            raise

        title = Path(parsed_path).stem or "Direct video"
        progress(26, "Preparing video for transcription")
        return from_local_file(target, workdir, progress, title=title)
    finally:
        response.close()


def download(url: str, workdir: Path, progress: Progress) -> Source:
    if not re.match(r"^https?://(?:www\.|m\.)?(?:youtube\.com|youtu\.be)/", url.strip(), re.I):
        return download_direct(url, workdir, progress)
    progress(2, "Reading video details")
    with yt_dlp.YoutubeDL(_ydl_base()) as ydl:
        info = ydl.extract_info(url, download=False)

    duration = float(info.get("duration") or 0)
    if duration and duration > config.MAX_VIDEO_HOURS * 3600:
        raise ValueError(f"Video is longer than {config.MAX_VIDEO_HOURS} hours.")
    if info.get("is_live"):
        raise ValueError("Live streams can't be clipped until they finish.")

    lang = (info.get("language") or "en").split("-")[0]

    def hook(d: dict) -> None:
        if d.get("status") == "downloading":
            total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            if total:
                progress(3 + 22 * d.get("downloaded_bytes", 0) / total, "Downloading video")

    opts = _ydl_base() | {
        "format": "bv*[height<=1080][ext=mp4]+ba[ext=m4a]/bv*[height<=1080]+ba/b[height<=1080]/b",
        "merge_output_format": "mp4",
        "outtmpl": str(workdir / "source.%(ext)s"),
        "retries": 5,
        "progress_hooks": [hook],
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([url])

    video_path = workdir / "source.mp4"
    if not video_path.exists():
        found = [p for p in workdir.glob("source.*") if p.suffix in (".mkv", ".webm", ".mp4")]
        if not found:
            raise RuntimeError("Download finished but no video file was produced.")
        video_path = found[0]

    words: list[Word] = []
    transcript_source = "youtube-captions"
    track = pick_caption_track(info, lang)
    if track:
        progress(25, "Getting captions")
        words = _fetch_captions(url, workdir, track)
    if not words:
        progress(26, "No captions from YouTube, transcribing audio (slower)")
        words = whisper_transcribe(video_path, workdir, progress)
        transcript_source = "whisper"
    if not words:
        raise RuntimeError("Could not get any speech from this video.")

    return Source(
        video_path=video_path,
        title=info.get("title") or "Untitled",
        duration=duration or words[-1].end,
        language=lang,
        words=words,
        transcript_source=transcript_source,
    )


def pick_caption_track(info: dict, lang: str) -> str | None:
    """The one caption track worth fetching: manual captions beat automatic ones,
    and the video's own language beats English. Asking YouTube for a single track
    (not every variant) keeps us clear of its rate limit."""
    manual = info.get("subtitles") or {}
    auto = info.get("automatic_captions") or {}
    for pool, codes in ((manual, [lang, "en"]), (auto, [f"{lang}-orig", lang, "en-orig", "en"])):
        for code in codes:
            if code in pool:
                return code
    return None


def _fetch_captions(url: str, workdir: Path, track: str) -> list[Word]:
    """Captions are a shortcut, not a requirement: if YouTube refuses them
    (e.g. HTTP 429 Too Many Requests), return nothing and let Whisper transcribe."""
    opts = _ydl_base() | {
        "skip_download": True,
        "writesubtitles": True,
        "writeautomaticsub": True,
        "subtitleslangs": [track],
        "subtitlesformat": "json3",
        "outtmpl": str(workdir / "source.%(ext)s"),
        "retries": 3,
    }
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([url])
    except yt_dlp.utils.DownloadError:
        return []
    sub = workdir / f"source.{track}.json3"
    return parse_json3(sub) if sub.exists() else []


def from_local_file(path: Path, workdir: Path, progress: Progress, title: str | None = None) -> Source:
    """An uploaded video: no captions to fetch, so transcribe it with Whisper."""
    progress(2, "Reading video details")
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=nw=1:nk=1", str(path)],
        capture_output=True, text=True,
    )
    try:
        duration = float(out.stdout.strip())
    except ValueError:
        raise ValueError("That file doesn't look like a video ffmpeg can read.") from None
    if duration > config.MAX_VIDEO_HOURS * 3600:
        raise ValueError(f"Video is longer than {config.MAX_VIDEO_HOURS} hours.")

    progress(26, "Transcribing audio")
    words = whisper_transcribe(path, workdir, progress)
    if not words:
        raise RuntimeError("Could not get any speech from this video.")
    return Source(
        video_path=path,
        title=title or path.stem or "Untitled",
        duration=duration or words[-1].end,
        language="",
        words=words,
        transcript_source="whisper",
    )


# A token of only dashes is a speaker-change mark in manual captions ("- Joe's dish").
_NOISE = re.compile(r"^\[.*\]$|^\(.*\)$|^>>+$|^♪+$|^[-–—]+$")


def _clean(token: str) -> str:
    token = token.replace("\n", " ").strip()
    token = token.replace(">>", "").strip()
    return "" if _NOISE.match(token) else token


def parse_json3(path: Path) -> list[Word]:
    """YouTube json3 captions -> words. Auto captions carry per-word offsets;
    manual captions carry whole lines, which are spread evenly across the line."""
    data = json.loads(path.read_text(encoding="utf-8"))
    words: list[Word] = []
    for ev in data.get("events", []):
        segs = ev.get("segs")
        if not segs:
            continue
        ev_start = ev.get("tStartMs", 0) / 1000
        ev_end = ev_start + ev.get("dDurationMs", 0) / 1000
        timed = any("tOffsetMs" in s for s in segs[1:])
        if not timed:
            # Manual captions: the whole line, possibly split over several segs
            # with no offsets. Joined and spread evenly below; giving every word
            # the line's start time made them zero-length, so they were skipped.
            # Each seg is cleaned first so a multi-word tag like "[Music playing]"
            # is still dropped whole rather than split into caption words.
            segs = [{"utf8": " ".join(_clean(s.get("utf8", "")) for s in segs)}]
        if timed:
            for s in segs:
                tok = _clean(s.get("utf8", ""))
                if not tok:
                    continue
                start = ev_start + s.get("tOffsetMs", 0) / 1000
                for part in tok.split():
                    words.append(Word(part, start, ev_end))
        else:
            parts = [p for p in (_clean(t) for t in segs[0].get("utf8", "").split()) if p]
            if not parts:
                continue
            step = max(ev_end - ev_start, 0.2) / len(parts)
            for i, part in enumerate(parts):
                words.append(Word(part, ev_start + i * step, ev_start + (i + 1) * step))

    words.sort(key=lambda w: w.start)
    # A word ends when the next one starts (captions overlap), capped so
    # a word before a pause doesn't linger on screen.
    for i, w in enumerate(words):
        nxt = words[i + 1].start if i + 1 < len(words) else w.start + 0.6
        w.end = max(w.start + 0.08, min(nxt, w.start + 0.9))
    return words


def read_wav_16k(path: Path) -> np.ndarray:
    """Mono 16-bit 16 kHz WAV (as ffmpeg writes it above) -> float32 in [-1, 1)."""
    with wave.open(str(path), "rb") as w:
        data = w.readframes(w.getnframes())
    return np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0


def whisper_transcribe(video_path: Path, workdir: Path, progress: Progress) -> list[Word]:
    from faster_whisper import WhisperModel

    wav = workdir / "audio.wav"
    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", str(video_path), "-vn", "-ac", "1", "-ar", "16000", str(wav)],
        check=True,
    )
    model = WhisperModel(
        config.WHISPER_MODEL, device="cpu", compute_type="int8", download_root=str(config.MODELS_DIR / "whisper")
    )
    # Pass samples, not the path: faster-whisper's own decoder breaks on PyAV >= 15.
    segments, info = model.transcribe(read_wav_16k(wav), word_timestamps=True, vad_filter=True)
    total = info.duration or 1
    words: list[Word] = []
    for seg in segments:
        for w in seg.words or []:
            tok = w.word.strip()
            if tok:
                words.append(Word(tok, float(w.start), float(w.end)))
        progress(26 + 14 * min(seg.end / total, 1), "Transcribing audio")
    wav.unlink(missing_ok=True)
    return words
