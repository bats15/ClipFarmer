import json
import os
import subprocess
from pathlib import Path
from typing import Any

from .errors import ClipFarmerError
from .models import TranscriptSegment

CHUNK_SECONDS = 600


def _run(command: list[str]) -> None:
    try:
        subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    except FileNotFoundError as exc:
        raise ClipFarmerError("FFmpeg is required. Install FFmpeg and ensure ffmpeg is on PATH.") from exc
    except subprocess.CalledProcessError as exc:
        raise ClipFarmerError(f"FFmpeg failed: {exc.stderr.strip()}") from exc


def transcribe_openai(video_path: Path, work_dir: Path) -> list[TranscriptSegment]:
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise ClipFarmerError(
            "OpenAI transcription requires the OpenAI extra. Install with: pip install 'clipfarmer[openai]'"
        ) from exc

    if not os.environ.get("OPENAI_API_KEY"):
        raise ClipFarmerError("Set OPENAI_API_KEY to use OpenAI transcription.")

    audio_pattern = work_dir / "audio-%03d.mp3"
    _run([
        "ffmpeg", "-y", "-i", str(video_path), "-vn", "-ac", "1", "-ar", "16000",
        "-b:a", "32k", "-f", "segment", "-segment_time", str(CHUNK_SECONDS),
        "-reset_timestamps", "1", str(audio_pattern),
    ])

    client = OpenAI()
    segments: list[TranscriptSegment] = []
    chunks = sorted(work_dir.glob("audio-*.mp3"))
    if not chunks:
        raise ClipFarmerError("FFmpeg did not extract any audio. Check that the input video has an audio track.")

    for index, chunk_path in enumerate(chunks):
        with chunk_path.open("rb") as audio_file:
            response = client.audio.transcriptions.create(
                model="whisper-1",
                file=audio_file,
                response_format="verbose_json",
                timestamp_granularities=["segment"],
            )
        chunk_offset = index * CHUNK_SECONDS
        raw_segments = getattr(response, "segments", None)
        if not raw_segments:
            raise ClipFarmerError(
                "OpenAI transcription returned no timestamps. The clip-selection step needs timestamped segments."
            )
        for segment in raw_segments:
            start = _field(segment, "start")
            end = _field(segment, "end")
            text = _field(segment, "text")
            if isinstance(start, (int, float)) and isinstance(end, (int, float)) and isinstance(text, str):
                if text.strip() and end > start:
                    segments.append(TranscriptSegment(chunk_offset + start, chunk_offset + end, text.strip()))

    if not segments:
        raise ClipFarmerError("Transcription returned no usable speech segments.")
    return segments


def transcribe_local(video_path: Path) -> list[TranscriptSegment]:
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise ClipFarmerError(
            "Local transcription requires faster-whisper. Install with: pip install 'clipfarmer[local-transcription]'"
        ) from exc

    model = WhisperModel("small", device="cpu", compute_type="int8")
    try:
        segments_iter, _ = model.transcribe(str(video_path), vad_filter=True)
        segments = [
            TranscriptSegment(float(segment.start), float(segment.end), segment.text.strip())
            for segment in segments_iter
            if segment.text.strip() and segment.end > segment.start
        ]
    except (OSError, RuntimeError) as exc:
        raise ClipFarmerError(f"Local transcription failed: {exc}") from exc
    if not segments:
        raise ClipFarmerError("Transcription returned no usable speech segments.")
    return segments


def save_transcript(segments: list[TranscriptSegment], path: Path) -> None:
    path.write_text(
        json.dumps(
            [{"start": s.start, "end": s.end, "text": s.text} for s in segments],
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )


def _field(value: Any, name: str) -> Any:
    if isinstance(value, dict):
        return value.get(name)
    return getattr(value, name, None)
