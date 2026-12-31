import json
import subprocess
import tempfile
from pathlib import Path
from typing import Callable

from .analyze import select_clips
from .errors import ClipFarmerError
from .models import ClipSuggestion
from .hardware import select_encoder, speech_device
from .credentials import DEFAULT_TRANSCRIPTION_MODELS
from .cache import fingerprint, load_cached, store_cached
from .render import render_clip, save_clip_plan
from .transcribe import (
    transcribe_gemini,
    transcribe_groq,
    transcribe_local,
    transcribe_openai,
)

MIN_CLIP_SECONDS = 20


def video_duration(path: Path) -> float:
    try:
        result = subprocess.run(
            [
                "ffprobe", "-v", "error", "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1", str(path),
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        return float(result.stdout.strip())
    except FileNotFoundError as exc:
        raise ClipFarmerError("FFprobe is required. Install FFmpeg and ensure ffprobe is on PATH.") from exc
    except (subprocess.CalledProcessError, ValueError) as exc:
        raise ClipFarmerError(f"Could not read the video duration: {path}") from exc


def farm_video(
    video_path: Path,
    output_dir: Path,
    *,
    provider: str,
    model: str | None,
    transcription: str,
    count: int,
    min_seconds: int,
    max_seconds: int,
    progress: Callable[[str], None] | None = None,
    transcription_model: str | None = None,
    device: str = "auto",
    face_interval: int = 5,
    layout: str = "auto",
    gemini_workers: int = 2,
    refresh_transcript: bool = False,
) -> list[Path]:
    if face_interval < 1:
        raise ClipFarmerError("--face-interval must be positive.")
    if min_seconds < MIN_CLIP_SECONDS:
        raise ClipFarmerError(f"--min-seconds cannot be less than {MIN_CLIP_SECONDS}.")
    if max_seconds < min_seconds:
        raise ClipFarmerError("--max-seconds must be greater than or equal to --min-seconds.")
    if count < 1:
        raise ClipFarmerError("--clips must be at least 1.")
    if not video_path.is_file():
        raise ClipFarmerError(f"Input video does not exist: {video_path}")

    if progress is not None:
        progress("Inspecting video...")
    duration = video_duration(video_path)
    if duration < min_seconds:
        raise ClipFarmerError(
            f"Video is {duration:.1f}s, shorter than --min-seconds ({min_seconds})."
        )
    output_dir.mkdir(parents=True, exist_ok=True)

    if transcription not in DEFAULT_TRANSCRIPTION_MODELS:
        raise ClipFarmerError(f"Unsupported transcription method: {transcription}")
    backend = speech_device(device) if transcription == "local" else ""
    effective_model = transcription_model or DEFAULT_TRANSCRIPTION_MODELS[transcription]
    if progress:
        progress("Checking transcript cache...")
    key = fingerprint(video_path, transcription, effective_model, backend)
    segments = None if refresh_transcript else load_cached(output_dir, key)
    if segments is not None:
        if progress:
            progress("Reusing cached transcript...")
    else:
        if transcription == "local":
            if progress:
                progress(f"Transcribing locally with {backend.upper()}...")
            segments = transcribe_local(video_path, backend)
        else:
            if progress:
                progress(f"Transcribing audio with {transcription}...")
            transcribers = {
                "openai": transcribe_openai,
                "groq": transcribe_groq,
                "gemini": transcribe_gemini,
            }
            with tempfile.TemporaryDirectory(prefix="clipfarmer-") as temp:
                options = {"workers": gemini_workers} if transcription == "gemini" else {}
                segments = transcribers[transcription](
                    video_path, Path(temp), model=effective_model, **options
                )
        store_cached(output_dir, key, segments)

    if progress is not None:
        progress("Analyzing the transcript and selecting clip moments...")
    clips = select_clips(
        segments,
        duration,
        count,
        min_seconds,
        max_seconds,
        provider,
        model,
    )
    plan_path = output_dir / "clip-plan.json"
    save_clip_plan(clips, plan_path)

    outputs = []
    encoder = select_encoder(device)
    for index, clip in enumerate(clips, start=1):
        output_path = output_dir / f"clip-{index:02d}.mp4"
        if progress is not None:
            progress(f"Making clip {index} of {len(clips)}: {clip.title}")
        render_clip(video_path, output_path, clip, index, progress=progress, encoder=encoder,
                    face_interval=face_interval, layout=layout)
        outputs.append(output_path)

    return outputs


def write_summary(paths: list[Path], output_dir: Path) -> None:
    summary = {"clips": [str(path) for path in paths]}
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
