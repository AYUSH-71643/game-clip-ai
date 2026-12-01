"""Deliver finished 9:16 MP4 and ready-to-post captions via Telegram Bot API."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import requests

TELEGRAM_CAPTION_LIMIT = 1024


def format_delivery_text(clip_bundle: dict[str, Any]) -> str:
    """Format YouTube Shorts title, IG/FB caption, hashtags, and creator credit."""
    hashtags_str = " ".join(clip_bundle.get("hashtags", []))
    return (
        f"YouTube Shorts Title:\n{clip_bundle['yt_title']}\n\n"
        f"IG / FB Reels Caption:\n{clip_bundle['ig_fb_caption']}\n\n"
        f"Hashtags:\n{hashtags_str}\n\n"
        f"Credit: {clip_bundle['channel_handle']} ({clip_bundle['video_url']})"
    )


def send_clip_to_telegram(mp4_path: Path, clip_bundle: dict[str, Any]) -> dict[str, Any]:
    """Send the rendered MP4 and copy-paste captions to TELEGRAM_CHAT_ID."""
    token = os.getenv("TELEGRAM_BOT_TOKEN")
    chat_id = os.getenv("TELEGRAM_CHAT_ID")
    if not token or not chat_id:
        raise RuntimeError("TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID must be set in .env")

    full_text = format_delivery_text(clip_bundle)
    short_caption = (
        f"{clip_bundle['yt_title']}\nCredit: {clip_bundle['channel_handle']}"
        if len(full_text) > TELEGRAM_CAPTION_LIMIT
        else full_text
    )

    send_video_url = f"https://api.telegram.org/bot{token}/sendVideo"
    print(f"[deliver] Uploading {mp4_path.name} to Telegram chat {chat_id}...")
    with mp4_path.open("rb") as video_file:
        resp = requests.post(
            send_video_url,
            data={
                "chat_id": chat_id,
                "caption": short_caption[:TELEGRAM_CAPTION_LIMIT],
                "width": 1080,
                "height": 1920,
                "duration": int(round(float(clip_bundle.get("clip_duration", 45)))),
                "supports_streaming": "true",
            },
            files={"video": (mp4_path.name, video_file, "video/mp4")},
            timeout=300,
        )
    resp.raise_for_status()
    result = resp.json()
    if not result.get("ok"):
        raise RuntimeError(f"Telegram sendVideo error: {result}")

    if len(full_text) > TELEGRAM_CAPTION_LIMIT:
        msg_resp = requests.post(
            f"https://api.telegram.org/bot{token}/sendMessage",
            json={"chat_id": chat_id, "text": full_text, "disable_web_page_preview": True},
            timeout=30,
        )
        msg_resp.raise_for_status()

    print("[deliver] Sent MP4 and captions to Telegram successfully.")
    return result
