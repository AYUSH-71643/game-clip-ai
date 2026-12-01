"""Generate edge-tts voiceover + word timings, animated .ass captions, and render 9:16 60fps MP4."""

from __future__ import annotations

import asyncio
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any

import edge_tts

TICKS_PER_SECOND = 10_000_000.0
TELEGRAM_MAX_BYTES = 45 * 1024 * 1024


def _probe_media(path: Path) -> dict[str, Any]:
    """Inspect video/audio stream metadata using ffprobe."""
    proc = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration:stream=codec_type,width,height",
            "-of",
            "json",
            str(path),
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return {"duration": 0.0, "width": 1920, "height": 1080, "has_audio": True}

    info = json.loads(proc.stdout)
    duration = float((info.get("format") or {}).get("duration") or 0.0)
    streams = info.get("streams") or []
    width, height = 1920, 1080
    has_audio = False
    for stream in streams:
        if stream.get("codec_type") == "video":
            width = int(stream.get("width") or 1920)
            height = int(stream.get("height") or 1080)
        elif stream.get("codec_type") == "audio":
            has_audio = True
    return {"duration": duration, "width": width, "height": height, "has_audio": has_audio}


async def _synthesize_edge_tts(
    script: str,
    voice: str,
    vo_mp3_path: Path,
) -> list[dict[str, Any]]:
    """Synthesize commentary MP3 and capture WordBoundary timings from edge-tts."""
    communicate = edge_tts.Communicate(text=script, voice=voice, boundary="WordBoundary")
    timings: list[dict[str, Any]] = []

    with vo_mp3_path.open("wb") as audio_file:
        async for chunk in communicate.stream():
            ctype = chunk.get("type")
            if ctype == "audio":
                data = chunk.get("data")
                if data:
                    audio_file.write(data)
            elif ctype == "WordBoundary":
                word = (chunk.get("text") or "").strip()
                if not word:
                    continue
                start_s = float(chunk.get("offset", 0.0)) / TICKS_PER_SECOND
                dur_s = float(chunk.get("duration", 0.0)) / TICKS_PER_SECOND
                timings.append(
                    {
                        "word": word,
                        "start": start_s,
                        "end": max(start_s + 0.08, start_s + dur_s),
                    }
                )
    return timings


def _fallback_word_timings(script: str, duration_sec: float) -> list[dict[str, Any]]:
    """Estimate proportional word timings if a voice emits no WordBoundary events."""
    words = [w for w in script.split() if w.strip()]
    if not words or duration_sec <= 0:
        return []
    weights = [max(len(re.sub(r"\W+", "", w)), 1) for w in words]
    total_w = sum(weights) or len(words)
    cursor = 0.05
    usable = max(0.5, duration_sec - 0.1)
    timings: list[dict[str, Any]] = []
    for word, weight in zip(words, weights):
        span = usable * (weight / total_w)
        timings.append({"word": word, "start": cursor, "end": cursor + span})
        cursor += span
    return timings


def _format_ass_time(seconds: float) -> str:
    """Format seconds as H:MM:SS.cs for ASS dialogue timestamps."""
    cs_total = max(0, int(round(seconds * 100)))
    hours = cs_total // 360000
    rem = cs_total % 360000
    minutes = rem // 6000
    rem %= 6000
    secs = rem // 100
    cs = rem % 100
    return f"{hours}:{minutes:02d}:{secs:02d}.{cs:02d}"


def _escape_ass(text: str) -> str:
    """Escape curly braces and backslashes for ASS dialogue text."""
    return text.replace("\\", r"\\").replace("{", r"\{").replace("}", r"\}")


def _build_ass_subtitles(
    word_timings: list[dict[str, Any]],
    ass_path: Path,
    speed_factor: float = 1.0,
) -> None:
    """Create animated 3-word-chunk ASS captions with yellow highlight on active words."""
    header = """[Script Info]
Title: Game Clip AI Shorts Captions
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,66,&H00FFFFFF,&H0000FFFF,&H00000000,&H64000000,-1,0,0,0,100,100,0,0,1,6,2,2,70,70,540,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    scaled = [
        {
            "word": w["word"],
            "start": w["start"] / speed_factor,
            "end": w["end"] / speed_factor,
        }
        for w in word_timings
    ]

    groups: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []
    for item in scaled:
        if current:
            gap = item["start"] - current[-1]["end"]
            prev_ends_sentence = current[-1]["word"].endswith((".", "!", "?"))
            if len(current) >= 3 or gap > 0.55 or prev_ends_sentence:
                groups.append(current)
                current = []
        current.append(item)
    if current:
        groups.append(current)

    events: list[str] = []
    for g_idx, group in enumerate(groups):
        next_group_start = groups[g_idx + 1][0]["start"] if g_idx + 1 < len(groups) else None
        for idx, active in enumerate(group):
            t_start = active["start"]
            if idx + 1 < len(group):
                t_end = max(active["end"], group[idx + 1]["start"])
            else:
                t_end = active["end"] + 0.12
                if next_group_start is not None:
                    t_end = min(t_end, next_group_start)
            if t_end <= t_start:
                t_end = t_start + 0.08

            parts: list[str] = []
            for j, token in enumerate(group):
                safe = _escape_ass(token["word"].upper())
                if j == idx:
                    parts.append(r"{\c&H0000FFFF&\fscx108\fscy108}" + safe + r"{\c&H00FFFFFF&\fscx100\fscy100}")
                else:
                    parts.append(r"{\c&H00FFFFFF&\fscx100\fscy100}" + safe)

            line_text = " ".join(parts)
            events.append(
                f"Dialogue: 0,{_format_ass_time(t_start)},{_format_ass_time(t_end)},Default,,0,0,0,,{line_text}"
            )

    ass_path.write_text(header + "\n".join(events) + "\n", encoding="utf-8")


def _compute_video_bitrate_kbps(duration_sec: float, target_mb: float = 41.0, audio_kbps: int = 128) -> int:
    """Compute video bitrate (kbps) to fit comfortably under Telegram's 45 MB limit."""
    total_kbps = int((target_mb * 1024 * 8) / max(duration_sec, 1.0))
    return max(900, min(6000, total_kbps - audio_kbps))


def _render_ffmpeg(
    raw_clip_path: Path,
    vo_mp3_path: Path | None,
    ass_path: Path | None,
    final_mp4_path: Path,
    clip_duration: float,
    src_width: int,
    src_height: int,
    has_audio: bool,
    vo_speed_factor: float,
    project_root: Path,
    target_mb: float = 41.0,
) -> None:
    """Run single FFmpeg filter_complex command to compose 9:16 video, optional audio ducking, and optional captions."""
    fg_h = max(2, int(round((1080 * src_height / max(src_width, 1)) / 2.0)) * 2)
    fg_h = min(1920, fg_h)

    climax_start = round(clip_duration * 0.62, 2)
    climax_dur = max(2.5, round(clip_duration * 0.22, 2))
    climax_end = round(min(clip_duration - 0.5, climax_start + climax_dur), 2)
    climax_dur = max(0.5, round(climax_end - climax_start, 2))

    ass_chain = ""
    if ass_path is not None:
        rel_ass = os.path.relpath(ass_path, project_root).replace("\\", "/").replace(":", r"\:")
        ass_chain = f",ass='{rel_ass}'"

    video_filter = (
        "[0:v]fps=60,split=2[bg_src][fg_src];"
        "[bg_src]scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,gblur=sigma=32[bg];"
        f"[fg_src]scale=1080:{fg_h}:force_original_aspect_ratio=increase,crop=1080:{fg_h},"
        f"scale=w='if(between(t,{climax_start},{climax_end}),trunc(1080*(1+0.08*sin(PI*(t-{climax_start})/{climax_dur}))/2)*2,1080)':"
        f"h=-2:eval=frame,crop=1080:{fg_h}:(iw-1080)/2:(ih-{fg_h})/2[fg];"
        f"[bg][fg]overlay=(W-w)/2:(H-h)/2{ass_chain}[vout]"
    )

    if vo_mp3_path is not None:
        atempo_chain = f",atempo={vo_speed_factor:.3f}" if vo_speed_factor > 1.01 else ""
        if has_audio:
            audio_filter = (
                "[0:a]aformat=sample_rates=48000:channel_layouts=stereo[game_a];"
                f"[1:a]aformat=sample_rates=48000:channel_layouts=stereo{atempo_chain},apad,asplit=2[vo_sc][vo_mix];"
                "[game_a][vo_sc]sidechaincompress=threshold=0.015:ratio=6:attack=30:release=350:makeup=1[game_ducked];"
                "[game_ducked][vo_mix]amix=inputs=2:duration=first:dropout_transition=2:normalize=0[aout]"
            )
        else:
            audio_filter = f"[1:a]aformat=sample_rates=48000:channel_layouts=stereo{atempo_chain},apad[aout]"
    elif has_audio:
        audio_filter = "[0:a]aformat=sample_rates=48000:channel_layouts=stereo[aout]"
    else:
        audio_filter = "anullsrc=r=48000:cl=stereo[aout]"

    filter_complex = f"{video_filter};{audio_filter}"
    v_kbps = _compute_video_bitrate_kbps(clip_duration, target_mb=target_mb, audio_kbps=128)
    max_kbps = int(v_kbps * 1.2)
    buf_kbps = v_kbps * 2

    inputs = ["-i", str(raw_clip_path)]
    if vo_mp3_path is not None:
        inputs.extend(["-i", str(vo_mp3_path)])

    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "warning",
        *inputs,
        "-filter_complex",
        filter_complex,
        "-map",
        "[vout]",
        "-map",
        "[aout]",
        "-c:v",
        "libx264",
        "-b:v",
        f"{v_kbps}k",
        "-maxrate",
        f"{max_kbps}k",
        "-bufsize",
        f"{buf_kbps}k",
        "-preset",
        "medium",
        "-pix_fmt",
        "yuv420p",
        "-r",
        "60",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        "-movflags",
        "+faststart",
        "-t",
        f"{clip_duration:.3f}",
        str(final_mp4_path),
    ]
    proc = subprocess.run(
        cmd,
        cwd=str(project_root),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=600,
    )
    if proc.returncode != 0 or not final_mp4_path.exists():
        raise RuntimeError(f"FFmpeg render failed: {proc.stderr.strip()}")


def render_vertical_short(
    clip_bundle: dict[str, Any],
    config: dict[str, Any],
    output_dir: Path,
    project_root: Path,
) -> Path:
    """
    Render final 1080x1920 60fps MP4 under 45 MB (with optional voiceover and .ass captions).
    """
    tmp_dir = output_dir / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    video_id = clip_bundle["video_id"]
    raw_clip_path = Path(clip_bundle["raw_clip_path"])
    final_mp4_path = output_dir / f"{video_id}_short.mp4"

    raw_info = _probe_media(raw_clip_path)
    clip_duration = raw_info["duration"] or float(clip_bundle["clip_duration"])

    enable_voiceover = bool(config.get("enable_voiceover", False))
    enable_captions = bool(config.get("enable_captions", False))

    vo_mp3_path: Path | None = None
    ass_path: Path | None = None
    vo_speed_factor = 1.0

    if enable_voiceover:
        vo_mp3_path = tmp_dir / f"{video_id}_vo.mp3"
        voice = config.get("voice", "en-IN-PrabhatNeural")
        script = clip_bundle["commentary_script"]

        print(f"[editor] Synthesizing voiceover ({voice}) with edge-tts...")
        word_timings = asyncio.run(_synthesize_edge_tts(script, voice, vo_mp3_path))

        vo_info = _probe_media(vo_mp3_path)
        vo_duration = vo_info["duration"] or 1.0
        if not word_timings:
            word_timings = _fallback_word_timings(script, vo_duration)

        if vo_duration > max(1.0, clip_duration - 0.5):
            vo_speed_factor = min(1.30, vo_duration / max(1.0, clip_duration - 0.5))

        if enable_captions and word_timings:
            ass_path = tmp_dir / f"{video_id}_subs.ass"
            print(f"[editor] Generating animated .ass captions ({len(word_timings)} words)...")
            _build_ass_subtitles(word_timings, ass_path, speed_factor=vo_speed_factor)

    mode_desc = "voiceover + captions" if vo_mp3_path and ass_path else ("voiceover" if vo_mp3_path else "original audio, no on-screen captions")
    print(f"[editor] Rendering 1080x1920 60fps MP4 ({mode_desc})...")

    for target_mb in (41.0, 36.0):
        _render_ffmpeg(
            raw_clip_path=raw_clip_path,
            vo_mp3_path=vo_mp3_path,
            ass_path=ass_path,
            final_mp4_path=final_mp4_path,
            clip_duration=clip_duration,
            src_width=raw_info["width"],
            src_height=raw_info["height"],
            has_audio=raw_info["has_audio"],
            vo_speed_factor=vo_speed_factor,
            project_root=project_root,
            target_mb=target_mb,
        )
        if final_mp4_path.stat().st_size <= TELEGRAM_MAX_BYTES:
            break
        print("[editor] Output exceeded 45 MB; re-encoding with tighter bitrate...")

    size_mb = final_mp4_path.stat().st_size / (1024 * 1024)
    print(f"[editor] Finished {final_mp4_path.name} ({size_mb:.2f} MB)")
    return final_mp4_path
