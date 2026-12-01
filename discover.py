"""Discover recent target-game uploads from configured YouTube channels via yt-dlp."""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Any


def load_json(path: Path, default: Any = None) -> Any:
    """Load JSON from path, returning default if the file does not exist."""
    if not path.exists():
        return default
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _channel_videos_url(handle_or_url: str) -> str:
    """Normalize a YouTube handle or channel URL to its /videos tab URL."""
    raw = handle_or_url.strip()
    if raw.startswith(("http://", "https://")):
        return raw.rstrip("/") + ("/videos" if not raw.rstrip("/").endswith("/videos") else "")
    handle = raw if raw.startswith("@") else f"@{raw}"
    return f"https://www.youtube.com/{handle}/videos"


def _build_keyword_patterns(target_games: list[dict[str, Any]]) -> list[tuple[str, str, re.Pattern[str]]]:
    """Compile boundary-aware case-insensitive regexes for all configured keywords."""
    patterns: list[tuple[str, str, re.Pattern[str]]] = []
    for game in target_games:
        game_name = game.get("name", "Unknown")
        for kw in game.get("keywords", []):
            kw_clean = kw.strip()
            if not kw_clean:
                continue
            regex = re.compile(rf"(?<!\w){re.escape(kw_clean)}(?!\w)", re.IGNORECASE)
            patterns.append((game_name, kw_clean, regex))
    return patterns


def _yt_dlp_cookie_args() -> list[str]:
    """Return --cookies args if cookies.txt exists in the project root."""
    cookies_path = Path(__file__).resolve().parent / "cookies.txt"
    if cookies_path.exists() and cookies_path.stat().st_size > 0:
        return ["--cookies", str(cookies_path)]
    return []


def _fetch_channel_entries(handle: str, limit: int = 10) -> list[dict[str, Any]]:
    """Fetch up to `limit` latest upload metadata entries from a channel using yt-dlp."""
    url = _channel_videos_url(handle)
    cmd = [
        sys.executable,
        "-m",
        "yt_dlp",
        *_yt_dlp_cookie_args(),
        "--flat-playlist",
        "--dump-json",
        "--playlist-end",
        str(limit),
        "--ignore-errors",
        "--no-warnings",
        url,
    ]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
    )
    if proc.returncode != 0 and not proc.stdout.strip():
        print(f"[discover] Warning: yt-dlp failed for {handle}: {proc.stderr.strip()}")
        return []

    entries: list[dict[str, Any]] = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            entries.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return entries


def _normalize_video_url(entry: dict[str, Any], video_id: str) -> str:
    """Resolve a full YouTube watch URL from a flat-playlist entry."""
    candidate = entry.get("webpage_url") or entry.get("url") or ""
    if isinstance(candidate, str) and candidate.startswith(("http://", "https://")):
        return candidate
    return f"https://www.youtube.com/watch?v={video_id}"


def discover_videos(
    config: dict[str, Any],
    state: dict[str, Any],
    limit_per_channel: int = 10,
) -> list[dict[str, Any]]:
    """
    Scan configured channels for unseen videos matching target game keywords.

    Returns candidates ranked by combined view count and recency.
    """
    processed_ids = set(state.get("processed_video_ids", []))
    patterns = _build_keyword_patterns(config.get("target_games", []))
    clip_bounds = config.get("clip_duration_sec", [40, 58])
    min_clip_sec = float(clip_bounds[0]) if clip_bounds else 40.0
    priority_set = {
        (h.strip() if h.strip().startswith("@") else f"@{h.strip()}").lower()
        for h in config.get("priority_channels", [])
        if h.strip()
    }

    seen_in_run: set[str] = set()
    candidates: list[dict[str, Any]] = []

    for handle in config.get("channels", []):
        norm_handle = handle if handle.startswith("@") else f"@{handle}"
        is_priority = 1 if norm_handle.lower() in priority_set else 0
        print(f"[discover] Checking latest {limit_per_channel} uploads from {handle}...")
        entries = _fetch_channel_entries(handle, limit=limit_per_channel)
        print(f"[discover]   Fetched {len(entries)} entries from {handle}")

        for idx, entry in enumerate(entries, start=1):
            video_id = entry.get("id")
            if not video_id or video_id in processed_ids or video_id in seen_in_run:
                continue

            title = entry.get("title") or ""
            description = entry.get("description") or ""
            duration = entry.get("duration")
            if duration is not None and float(duration) < min_clip_sec:
                continue

            haystack = f"{title}\n{description}"
            matched_games: list[str] = []
            matched_keywords: list[str] = []
            for game_name, kw, pattern in patterns:
                if pattern.search(haystack):
                    if game_name not in matched_games:
                        matched_games.append(game_name)
                    if kw not in matched_keywords:
                        matched_keywords.append(kw)

            if not matched_keywords:
                continue

            seen_in_run.add(video_id)
            playlist_index = int(entry.get("playlist_index") or idx)
            view_count = int(entry.get("view_count") or 0)
            candidates.append(
                {
                    "video_id": video_id,
                    "title": title,
                    "description": description,
                    "url": _normalize_video_url(entry, video_id),
                    "channel_handle": norm_handle,
                    "channel_name": entry.get("channel") or entry.get("uploader") or handle,
                    "priority": is_priority,
                    "view_count": view_count,
                    "duration": float(duration) if duration is not None else None,
                    "upload_date": entry.get("upload_date") or "",
                    "playlist_index": playlist_index,
                    "matched_games": matched_games,
                    "matched_keywords": matched_keywords,
                }
            )

    if not candidates:
        return []

    max_log_views = max(math.log10(max(c["view_count"], 1)) for c in candidates) or 1.0
    for c in candidates:
        view_norm = math.log10(max(c["view_count"], 1)) / max_log_views
        recency_norm = max(0.0, (limit_per_channel + 1 - min(c["playlist_index"], limit_per_channel)) / limit_per_channel)
        c["score"] = round(0.6 * view_norm + 0.4 * recency_norm, 4)

    candidates.sort(
        key=lambda c: (c["priority"], c["score"], c["view_count"], -c["playlist_index"]),
        reverse=True,
    )
    return candidates


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    cfg = load_json(root / "config.json", {})
    st = load_json(root / "state.json", {"processed_video_ids": []})
    matches = discover_videos(cfg, st)
    print(json.dumps(matches, indent=2, ensure_ascii=False))
