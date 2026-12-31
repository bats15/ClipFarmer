import json
import subprocess
import tempfile
from pathlib import Path
from typing import Callable

from .analyze import select_clips
from .errors import ClipFarmerError
from .models import ClipSuggestion
from .hardware import select_encoder
from .render import render_clip, save_clip_plan
from .transcribe import (
    save_transcript,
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
    device: str = "cpu",
) -> list[Path]:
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

    with tempfile.TemporaryDirectory(prefix="clipfarmer-") as temp_name:
        temp_dir = Path(temp_name)
        if transcription in ("openai", "groq", "gemini"):
            if progress is not None:
                labels = {
                    "openai": "OpenAI Whisper",
                    "groq": "Groq Whisper",
                    "gemini": "Gemini Transcribe",
                }
                progress(f"Transcribing audio with {labels[transcription]}...")
            transcribers = {
                "openai": transcribe_openai,
                "groq": transcribe_groq,
                "gemini": transcribe_gemini,
            }
            segments = transcribers[transcription](
                video_path,
                temp_dir,
                model=transcription_model or None,
            )
        elif transcription == "local":
            if progress is not None:
                progress("Transcribing audio locally...")
            segments = transcribe_local(video_path, device)
        else:
            raise ClipFarmerError(f"Unsupported transcription method: {transcription}")

        transcript_path = output_dir / "transcript.json"
        save_transcript(segments, transcript_path)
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
            render_clip(video_path, output_path, clip, index, progress=progress, encoder=encoder)
            outputs.append(output_path)

    return outputs


def write_summary(paths: list[Path], output_dir: Path) -> None:
    summary = {"clips": [str(path) for path in paths]}
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
