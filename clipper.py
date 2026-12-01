"""Extract replay/audio peaks, transcribe with Groq Whisper, analyze with Gemini, and slice 1080p clip."""

from __future__ import annotations

import json
import math
import os
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types
from groq import Groq
from pydantic import BaseModel, Field


class ClipAnalysis(BaseModel):
    """Structured JSON output expected from Gemini 2.5 Flash."""

    confirm_game: bool = Field(description="True only if the video is genuinely about the target game.")
    start_sec: float = Field(description="Clip start timestamp in seconds.")
    end_sec: float = Field(description="Clip end timestamp in seconds.")
    commentary_script: str = Field(
        description="65-85 words of energetic, original breakdown/hook narration."
    )
    yt_title: str = Field(description="Punchy YouTube Shorts title under 90 characters.")
    ig_fb_caption: str = Field(
        description="Engaging Instagram/Facebook Reels caption including credit to the original channel handle."
    )
    hashtags: list[str] = Field(description="Relevant hashtags (each starting with #).")


def _run_yt_dlp(args: list[str], timeout: int = 300) -> subprocess.CompletedProcess[str]:
    """Run yt-dlp via the active Python interpreter and terminate the process tree on timeout."""
    cmd = [
        sys.executable,
        "-m",
        "yt_dlp",
        "--socket-timeout",
        "20",
        "--retries",
        "3",
        "--fragment-retries",
        "3",
        *args,
    ]
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                timeout=10,
            )
        else:
            proc.kill()
        stdout, stderr = proc.communicate()
        return subprocess.CompletedProcess(cmd, 1, stdout or "", f"{stderr or ''}\nTimed out after {timeout}s".strip())
    return subprocess.CompletedProcess(cmd, proc.returncode, stdout, stderr)


def fetch_video_metadata(video_url: str) -> dict[str, Any]:
    """Fetch full yt-dlp metadata JSON (including heatmap and captions) without downloading."""
    proc = _run_yt_dlp(["--dump-json", "--no-playlist", "--no-warnings", video_url], timeout=120)
    if proc.returncode != 0 or not proc.stdout.strip():
        raise RuntimeError(f"yt-dlp --dump-json failed for {video_url}: {proc.stderr.strip()}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def _select_non_overlapping_peaks(
    scored_windows: list[tuple[float, float, float]],
    top_k: int = 2,
    min_separation_sec: float = 45.0,
) -> list[dict[str, float]]:
    """Select up to top_k distinct peaks sorted by score descending."""
    ordered = sorted(scored_windows, key=lambda x: x[2], reverse=True)
    selected: list[dict[str, float]] = []
    for start, end, score in ordered:
        center = 0.5 * (start + end)
        if any(abs(center - p["center"]) < min_separation_sec for p in selected):
            continue
        selected.append({"start": start, "end": end, "center": center, "score": score})
        if len(selected) >= top_k:
            break
    return selected


def _extract_heatmap_peaks(metadata: dict[str, Any], top_k: int = 2) -> list[dict[str, float]]:
    """Return top replay peaks from YouTube's heatmap metadata if available."""
    heatmap = metadata.get("heatmap") or []
    if not heatmap:
        return []
    windows = [
        (float(seg["start_time"]), float(seg["end_time"]), float(seg.get("value", 0.0)))
        for seg in heatmap
        if "start_time" in seg and "end_time" in seg
    ]
    return _select_non_overlapping_peaks(windows, top_k=top_k)


def _detect_audio_spikes_ffmpeg(
    video_url: str,
    duration: float,
    tmp_dir: Path,
    video_id: str,
    top_k: int = 2,
) -> list[dict[str, float]]:
    """Download low-bitrate audio (capped at 7 min) and locate top RMS energy spikes using FFmpeg."""
    audio_template = tmp_dir / f"{video_id}_full_audio.%(ext)s"
    yt_args = [
        "-f",
        "worstaudio[ext=webm]/worstaudio/bestaudio",
        "-o",
        str(audio_template),
        "--no-playlist",
        "--no-warnings",
    ]
    if duration > 420:
        yt_args.extend(["--download-sections", "*0-420"])
    yt_args.append(video_url)

    proc = _run_yt_dlp(yt_args, timeout=75)
    all_temp = sorted(tmp_dir.glob(f"{video_id}_full_audio.*"))
    downloaded = [p for p in all_temp if p.suffix not in (".part", ".ytdl")]
    if proc.returncode != 0 or not downloaded:
        for p in all_temp:
            p.unlink(missing_ok=True)
        center = min(max(duration * 0.5, 30.0), max(duration - 30.0, 30.0))
        return [{"start": max(0.0, center - 15.0), "end": min(duration, center + 15.0), "center": center, "score": 0.5}]

    audio_path = downloaded[0]
    try:
        sample_rate = 8000
        ff_proc = subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-i",
                str(audio_path),
                "-ac",
                "1",
                "-ar",
                str(sample_rate),
                "-f",
                "s16le",
                "-",
            ],
            capture_output=True,
            timeout=180,
        )
        pcm = ff_proc.stdout
        if ff_proc.returncode != 0 or len(pcm) < sample_rate * 2:
            center = duration * 0.5
            return [{"start": max(0.0, center - 15.0), "end": min(duration, center + 15.0), "center": center, "score": 0.5}]

        total_samples = len(pcm) // 2
        samples = struct.unpack(f"<{total_samples}h", pcm[: total_samples * 2])
        win_samples = sample_rate * 5
        step_samples = int(sample_rate * 2.5)
        scored: list[tuple[float, float, float]] = []

        for offset in range(0, max(1, total_samples - win_samples + 1), step_samples):
            chunk = samples[offset : offset + win_samples]
            if not chunk:
                continue
            rms = math.sqrt(sum(s * s for s in chunk) / len(chunk))
            start_s = offset / sample_rate
            end_s = (offset + len(chunk)) / sample_rate
            scored.append((start_s, end_s, rms))

        return _select_non_overlapping_peaks(scored, top_k=top_k)
    finally:
        for p in downloaded:
            p.unlink(missing_ok=True)


def _download_audio_window(
    video_url: str,
    window_start: float,
    window_end: float,
    tmp_dir: Path,
    video_id: str,
) -> Path:
    """Download a 2-minute low-bitrate MP3 slice around the target peak for Groq transcription."""
    raw_out = tmp_dir / f"{video_id}_peak_raw.%(ext)s"
    mp3_out = tmp_dir / f"{video_id}_peak_window.mp3"
    for p in tmp_dir.glob(f"{video_id}_peak_raw.*"):
        p.unlink(missing_ok=True)
    mp3_out.unlink(missing_ok=True)

    section = f"*{window_start:.2f}-{window_end:.2f}"
    proc = _run_yt_dlp(
        [
            "--download-sections",
            section,
            "-f",
            "worstaudio[ext=webm]/worstaudio/bestaudio",
            "-o",
            str(raw_out),
            "--no-playlist",
            "--no-warnings",
            video_url,
        ],
        timeout=120,
    )
    downloaded = sorted(tmp_dir.glob(f"{video_id}_peak_raw.*"))
    if proc.returncode != 0 or not downloaded:
        raise RuntimeError(f"Failed to download audio window {section}: {proc.stderr.strip()}")

    src_audio = downloaded[0]
    try:
        ff = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-v",
                "error",
                "-i",
                str(src_audio),
                "-ac",
                "1",
                "-ar",
                "16000",
                "-b:a",
                "48k",
                str(mp3_out),
            ],
            capture_output=True,
            text=True,
            timeout=120,
        )
        if ff.returncode != 0 or not mp3_out.exists():
            raise RuntimeError(f"FFmpeg audio conversion failed: {ff.stderr}")
    finally:
        for p in downloaded:
            p.unlink(missing_ok=True)

    return mp3_out


def _transcribe_with_groq(audio_path: Path, window_start: float) -> str:
    """Transcribe the 2-minute audio slice with Groq Whisper and offset timestamps."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is missing from environment/.env")

    client = Groq(api_key=api_key)
    with audio_path.open("rb") as fh:
        transcription = client.audio.transcriptions.create(
            model="whisper-large-v3-turbo",
            file=fh,
            response_format="verbose_json",
            timestamp_granularities=["word", "segment"],
        )

    data = transcription.model_dump() if hasattr(transcription, "model_dump") else dict(transcription)
    segments = data.get("segments") or []
    words = data.get("words") or []

    lines: list[str] = []
    if segments:
        for seg in segments:
            s_t = window_start + float(seg.get("start", 0.0))
            e_t = window_start + float(seg.get("end", 0.0))
            text = (seg.get("text") or "").strip()
            if text:
                lines.append(f"[{s_t:.1f}s - {e_t:.1f}s] {text}")
    elif words:
        chunk_words: list[str] = []
        chunk_start = window_start + float(words[0].get("start", 0.0))
        for idx, w in enumerate(words, start=1):
            chunk_words.append((w.get("word") or "").strip())
            if idx % 10 == 0 or idx == len(words):
                chunk_end = window_start + float(w.get("end", 0.0))
                lines.append(f"[{chunk_start:.1f}s - {chunk_end:.1f}s] {' '.join(chunk_words)}")
                chunk_words = []
                if idx < len(words):
                    chunk_start = window_start + float(words[idx].get("start", 0.0))

    if not lines:
        raw_text = (data.get("text") or "").strip()
        return f"[{window_start:.1f}s] {raw_text}" if raw_text else "[No spoken dialogue detected in window]"
    return "\n".join(lines)


def _clamp_clip_bounds(
    start_sec: float,
    end_sec: float,
    duration: float,
    min_len: float,
    max_len: float,
    fallback_center: float,
) -> tuple[float, float]:
    """Ensure the chosen clip window fits within video duration and [min_len, max_len]."""
    start = max(0.0, float(start_sec))
    end = min(duration, float(end_sec))
    if end <= start:
        half = 0.5 * min(max_len, max(min_len, 48.0))
        start = max(0.0, fallback_center - half)
        end = min(duration, start + 2 * half)

    clip_len = end - start
    if clip_len > max_len:
        end = start + max_len
    elif clip_len < min_len and duration >= min_len:
        deficit = min_len - clip_len
        add_after = min(deficit, duration - end)
        end += add_after
        remaining = deficit - add_after
        if remaining > 0:
            start = max(0.0, start - remaining)

    return round(start, 2), round(end, 2)


def _analyze_with_gemini(
    candidate: dict[str, Any],
    metadata: dict[str, Any],
    peaks: list[dict[str, float]],
    window_start: float,
    window_end: float,
    transcript: str,
    config: dict[str, Any],
) -> ClipAnalysis:
    """Use Gemini 2.5 Flash to validate the game, choose tight timestamps, and write captions/script."""
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing from environment/.env")

    clip_min, clip_max = config.get("clip_duration_sec", [40, 58])
    voice = config.get("voice", "en-IN-PrabhatNeural")
    is_hindi = voice.lower().startswith("hi-")
    lang_instruction = (
        "Write commentary_script in energetic conversational Hindi (Devanagari script) suitable for Hindi voiceover."
        if is_hindi
        else "Write commentary_script in energetic, punchy English suitable for Indian/global gaming Shorts narration."
    )
    target_names = ", ".join(g.get("name", "GTA 6") for g in config.get("target_games", []))
    duration = float(metadata.get("duration") or candidate.get("duration") or window_end)
    subtitle_langs = sorted(
        set(list((metadata.get("subtitles") or {}).keys()) + list((metadata.get("automatic_captions") or {}).keys()))
    )

    prompt = f"""You are a viral gaming Shorts/Reels producer.
Analyze this YouTube video segment and return strict JSON matching the schema.

Target Game(s): {target_names}
Video Title: {metadata.get('title') or candidate.get('title')}
Channel Handle: {candidate.get('channel_handle')} ({metadata.get('channel') or candidate.get('channel_name')})
Video Duration: {duration:.1f}s
Available Subtitle Languages: {', '.join(subtitle_langs[:10]) if subtitle_langs else 'none'}
Top Engagement Peaks (seconds): {json.dumps(peaks)}
Analyzed Transcript Window: {window_start:.1f}s to {window_end:.1f}s
Video Description Snippet: {(metadata.get('description') or '')[:600]}

Timestamped Transcript:
{transcript}

Requirements:
1. confirm_game: true ONLY if this video is genuinely about {target_names} (news, trailer, leak breakdown, gameplay, or mod/roleplay explicitly framed as GTA 6 / Vice City / Rockstar GTA VI). Set false if unrelated clickbait.
2. start_sec & end_sec: Pick a tight {clip_min}-{clip_max} second arc inside [0, {duration:.1f}] (strongly prefer inside or overlapping the best peak window {window_start:.1f}s-{window_end:.1f}s) with an immediate hook in the first 3 seconds and a clear payoff at the end.
3. commentary_script: 65 to 85 words of original, energetic breakdown/hook narration that adds transformative context (do NOT quote stage directions or timestamps; write clean spoken sentences only). {lang_instruction}
4. yt_title: Catchy YouTube Shorts title under 90 chars.
5. ig_fb_caption: Engaging Reels caption crediting {candidate.get('channel_handle')}.
6. hashtags: 5-8 relevant hashtags starting with # (include #GTA6 and a credit/creator tag).
"""

    client = genai.Client(api_key=api_key)
    gen_config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=ClipAnalysis,
        temperature=0.5,
    )
    response = None
    last_err: Exception | None = None
    candidate_models = (
        "gemini-2.5-flash",
        "gemini-3.7-flash",
        "gemini-3.8-flash",
        "gemini-3.6-flash",
        "gemini-3.5-flash",
        "gemini-2.5-flash-lite",
    )
    for model_name in candidate_models:
        try:
            response = client.models.generate_content(
                model=model_name,
                contents=prompt,
                config=gen_config,
            )
            print(f"[clipper] Analyzed successfully with {model_name}")
            break
        except Exception as exc:
            last_err = exc
            err_str = str(exc)
            if any(code in err_str for code in ("404", "NOT_FOUND", "503", "UNAVAILABLE", "429", "RESOURCE_EXHAUSTED")):
                print(f"[clipper] {model_name} unavailable ({err_str.splitlines()[0][:100]}), trying next...")
                continue
            raise

    analysis: ClipAnalysis | None = None
    if response is not None:
        if getattr(response, "parsed", None) is not None:
            parsed = response.parsed
            analysis = ClipAnalysis(**parsed) if isinstance(parsed, dict) else parsed
        else:
            analysis = ClipAnalysis.model_validate_json(response.text)
    else:
        groq_key = os.getenv("GROQ_API_KEY")
        if not groq_key:
            raise last_err or RuntimeError("All Gemini models failed")
        print("[clipper] Falling back to Groq llama-3.3-70b-versatile for JSON analysis...")
        groq_client = Groq(api_key=groq_key)
        schema_json = json.dumps(ClipAnalysis.model_json_schema())
        chat = groq_client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {
                    "role": "system",
                    "content": f"Return ONLY valid JSON matching this JSON Schema:\n{schema_json}",
                },
                {"role": "user", "content": prompt},
            ],
            response_format={"type": "json_object"},
            temperature=0.5,
        )
        analysis = ClipAnalysis.model_validate_json(chat.choices[0].message.content)

    s_sec, e_sec = _clamp_clip_bounds(
        analysis.start_sec,
        analysis.end_sec,
        duration=duration,
        min_len=float(clip_min),
        max_len=float(clip_max),
        fallback_center=peaks[0]["center"],
    )
    analysis.start_sec = s_sec
    analysis.end_sec = e_sec
    return analysis


def _download_clip_slice(
    video_url: str,
    start_sec: float,
    end_sec: float,
    tmp_dir: Path,
    video_id: str,
) -> Path:
    """Download ONLY the exact 1080p clip section via yt-dlp --download-sections."""
    out_template = tmp_dir / f"{video_id}_raw_clip.%(ext)s"
    for p in tmp_dir.glob(f"{video_id}_raw_clip.*"):
        p.unlink(missing_ok=True)

    section = f"*{start_sec:.2f}-{end_sec:.2f}"
    proc = _run_yt_dlp(
        [
            "--download-sections",
            section,
            "--force-keyframes-at-cuts",
            "-f",
            "bv*[height<=1080][ext=mp4]+ba[ext=m4a]/bv*[height<=1080]+ba/b[height<=1080]/b",
            "--merge-output-format",
            "mp4",
            "-o",
            str(out_template),
            "--no-playlist",
            "--no-warnings",
            video_url,
        ],
        timeout=360,
    )
    files = sorted(tmp_dir.glob(f"{video_id}_raw_clip.*"))
    if proc.returncode != 0 or not files:
        raise RuntimeError(f"Failed to download 1080p clip slice {section}: {proc.stderr.strip()}")
    return files[0]


def prepare_clip(
    candidate: dict[str, Any],
    config: dict[str, Any],
    output_dir: Path,
) -> dict[str, Any] | None:
    """
    Analyze a discovered candidate video and download the exact 1080p clip slice.

    Returns a clip bundle dict for editor.py, or None if Gemini rejects confirm_game.
    """
    tmp_dir = output_dir / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    video_id = candidate["video_id"]
    video_url = candidate["url"]

    print(f"[clipper] Fetching metadata & heatmap for {video_id} ({candidate['title'][:60]})...")
    metadata = fetch_video_metadata(video_url)
    duration = float(metadata.get("duration") or candidate.get("duration") or 0.0)
    if duration <= 0:
        raise RuntimeError(f"Invalid video duration for {video_id}")

    peaks = _extract_heatmap_peaks(metadata, top_k=2)
    if peaks:
        print(f"[clipper] Found {len(peaks)} YouTube heatmap peak(s): {[round(p['center'], 1) for p in peaks]}")
    else:
        print("[clipper] No YouTube heatmap available; running FFmpeg audio-spike fallback...")
        peaks = _detect_audio_spikes_ffmpeg(video_url, duration, tmp_dir, video_id, top_k=2)
        print(f"[clipper] Detected {len(peaks)} audio spike(s): {[round(p['center'], 1) for p in peaks]}")

    best_center = peaks[0]["center"]
    window_start = max(0.0, best_center - 60.0)
    window_end = min(duration, window_start + 120.0)
    if window_end - window_start < 120.0 and duration >= 120.0:
        window_start = max(0.0, window_end - 120.0)

    print(f"[clipper] Downloading 2-min audio window ({window_start:.1f}s - {window_end:.1f}s)...")
    audio_window_path = _download_audio_window(video_url, window_start, window_end, tmp_dir, video_id)
    try:
        print("[clipper] Transcribing audio window with Groq Whisper (whisper-large-v3-turbo)...")
        transcript = _transcribe_with_groq(audio_window_path, window_start)
    finally:
        audio_window_path.unlink(missing_ok=True)

    print("[clipper] Analyzing transcript & peaks with Gemini 2.5 Flash...")
    analysis = _analyze_with_gemini(
        candidate=candidate,
        metadata=metadata,
        peaks=peaks,
        window_start=window_start,
        window_end=window_end,
        transcript=transcript,
        config=config,
    )

    if not analysis.confirm_game:
        print(f"[clipper] Gemini marked confirm_game=False for {video_id}. Skipping.")
        return None

    print(f"[clipper] Downloading 1080p clip slice {analysis.start_sec:.2f}s - {analysis.end_sec:.2f}s...")
    raw_clip_path = _download_clip_slice(video_url, analysis.start_sec, analysis.end_sec, tmp_dir, video_id)

    return {
        "video_id": video_id,
        "video_url": video_url,
        "original_title": metadata.get("title") or candidate["title"],
        "channel_handle": candidate["channel_handle"],
        "channel_name": metadata.get("channel") or candidate["channel_name"],
        "start_sec": analysis.start_sec,
        "end_sec": analysis.end_sec,
        "clip_duration": round(analysis.end_sec - analysis.start_sec, 2),
        "raw_clip_path": raw_clip_path,
        "commentary_script": analysis.commentary_script.strip(),
        "yt_title": analysis.yt_title.strip(),
        "ig_fb_caption": analysis.ig_fb_caption.strip(),
        "hashtags": [h if h.startswith("#") else f"#{h}" for h in analysis.hashtags],
    }
