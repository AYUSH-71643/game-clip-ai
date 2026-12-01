"""Orchestrate discover -> clipper -> editor -> deliver for GTA 6 vertical Shorts/Reels."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from clipper import fetch_video_metadata, prepare_clip
from deliver import send_clip_to_telegram
from discover import discover_videos, load_json
from editor import render_vertical_short


def _prioritize_heatmap_candidates(
    candidates: list[dict[str, Any]],
    max_clips: int,
    prefer_heatmap: bool,
    require_heatmap: bool,
) -> list[dict[str, Any]]:
    """Pre-check candidate metadata to prioritize videos that have YouTube Most Replayed graphs."""
    if not (prefer_heatmap or require_heatmap) or not candidates:
        return candidates

    target_heatmap_count = max(max_clips * 2, 3)
    with_heatmap: list[dict[str, Any]] = []
    without_heatmap: list[dict[str, Any]] = []
    remaining_unchecked: list[dict[str, Any]] = []

    print("[main] Checking candidates for YouTube Most Replayed graph (heatmap)...")
    for idx, c in enumerate(candidates):
        if not require_heatmap and len(with_heatmap) >= target_heatmap_count:
            remaining_unchecked = candidates[idx:]
            break
        try:
            meta = fetch_video_metadata(c["url"])
            c["_metadata"] = meta
            has_hm = bool(meta.get("heatmap"))
            print(f"[main]   {c['video_id']} ({c['channel_handle']}): {'heatmap OK' if has_hm else 'no heatmap'}")
            if has_hm:
                with_heatmap.append(c)
            else:
                without_heatmap.append(c)
        except Exception as exc:
            print(f"[main]   {c['video_id']} metadata check failed: {exc}")
            without_heatmap.append(c)

    if require_heatmap:
        return with_heatmap
    return with_heatmap + without_heatmap + remaining_unchecked


def save_state(state_path: Path, state: dict[str, Any]) -> None:
    """Persist processed video IDs and history atomically to state.json."""
    tmp_path = state_path.with_suffix(".json.tmp")
    with tmp_path.open("w", encoding="utf-8") as fh:
        json.dump(state, fh, indent=2, ensure_ascii=False)
        fh.write("\n")
    tmp_path.replace(state_path)


def cleanup_temp_files(tmp_dir: Path) -> None:
    """Remove temporary working files created during clipping and rendering."""
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)


def print_dry_run_report(candidates: list[dict[str, Any]], max_clips: int) -> None:
    """Display discovered matching videos without downloading or rendering."""
    print("\n=== DRY RUN: DISCOVERED TARGET VIDEOS ===")
    if not candidates:
        print("No unseen matching videos found across configured channels.")
        return

    for idx, c in enumerate(candidates, start=1):
        marker = "[WILL PROCESS]" if idx <= max_clips else "[QUEUED]"
        prio = " [PRIORITY]" if c.get("priority") else ""
        dur = f"{int(c['duration'])}s" if c.get("duration") is not None else "unknown"
        print(
            f"{idx}. {marker}{prio} {c['title']}\n"
            f"   ID: {c['video_id']} | Channel: {c['channel_handle']} | Views: {c['view_count']:,} | "
            f"Duration: {dur} | Score: {c['score']}\n"
            f"   Matched keywords: {', '.join(c['matched_keywords'])}\n"
            f"   URL: {c['url']}"
        )


def run_pipeline(dry_run: bool = False, max_clips_override: int | None = None) -> int:
    """Run the full pipeline (or discovery-only when dry_run=True)."""
    project_root = Path(__file__).resolve().parent
    load_dotenv(project_root / ".env")

    config = load_json(project_root / "config.json")
    if not config:
        raise RuntimeError("config.json not found or empty")

    state_path = project_root / "state.json"
    state = load_json(state_path, {"processed_video_ids": [], "history": {}})
    state.setdefault("processed_video_ids", [])
    state.setdefault("history", {})

    output_dir = project_root / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = output_dir / "tmp"

    max_clips = max_clips_override if max_clips_override is not None else int(config.get("max_clips_per_run", 2))
    limit_per_channel = int(config.get("discover_limit_per_channel", 10))
    candidates = discover_videos(config, state, limit_per_channel=limit_per_channel)

    if dry_run:
        print_dry_run_report(candidates, max_clips)
        return 0

    if not candidates:
        print("[main] No unseen target-game videos found.")
        return 0

    candidates = _prioritize_heatmap_candidates(
        candidates,
        max_clips=max_clips,
        prefer_heatmap=bool(config.get("prefer_heatmap", True)),
        require_heatmap=bool(config.get("require_heatmap", False)),
    )
    if not candidates:
        print("[main] No candidates with YouTube heatmap found (require_heatmap=true).")
        return 0

    cookies_path = project_root / "cookies.txt"
    if cookies_path.exists() and cookies_path.stat().st_size > 0:
        print("[main] Using cookies.txt for YouTube authentication.")

    clips_delivered = 0
    had_errors = False
    for candidate in candidates:
        if clips_delivered >= max_clips:
            break

        video_id = candidate["video_id"]
        print(f"\n[main] Processing {video_id}: {candidate['title']}")
        try:
            clip_bundle = prepare_clip(
                candidate,
                config,
                output_dir,
                prefetched_metadata=candidate.get("_metadata"),
            )
            if clip_bundle is None:
                state["processed_video_ids"].append(video_id)
                state["history"][video_id] = {
                    "status": "skipped_not_target_game",
                    "title": candidate["title"],
                    "channel": candidate["channel_handle"],
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                }
                save_state(state_path, state)
                continue

            mp4_path = render_vertical_short(clip_bundle, config, output_dir, project_root)
            send_clip_to_telegram(mp4_path, clip_bundle)

            state["processed_video_ids"].append(video_id)
            state["history"][video_id] = {
                "status": "delivered",
                "title": candidate["title"],
                "yt_title": clip_bundle["yt_title"],
                "channel": candidate["channel_handle"],
                "clip_range": [clip_bundle["start_sec"], clip_bundle["end_sec"]],
                "output_file": str(mp4_path.relative_to(project_root)),
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            save_state(state_path, state)
            clips_delivered += 1
        except Exception as exc:
            had_errors = True
            print(f"[main] Error processing {video_id}: {exc}")
        finally:
            cleanup_temp_files(tmp_dir)

    print(f"\n[main] Run complete. Delivered {clips_delivered} clip(s).")
    if had_errors and clips_delivered == 0:
        return 1
    return 0


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="GTA 6 YouTube-to-Shorts/Reels automation pipeline")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run channel discovery and keyword matching without clipping, rendering, or sending.",
    )
    parser.add_argument(
        "--max-clips",
        type=int,
        default=None,
        help="Override max_clips_per_run from config.json.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(line_buffering=True)
    args = parse_args()
    raise SystemExit(run_pipeline(dry_run=args.dry_run, max_clips_override=args.max_clips))
