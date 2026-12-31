from concurrent.futures import ThreadPoolExecutor
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

from .credentials import DEFAULT_TRANSCRIPTION_MODELS, get_transcription_api_key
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


def transcribe_openai(
    video_path: Path,
    work_dir: Path,
    model: str | None = None,
) -> list[TranscriptSegment]:
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise ClipFarmerError(
            "OpenAI transcription requires the OpenAI extra. Install with: pip install 'clipfarmer[openai]'"
        ) from exc

    api_key = get_transcription_api_key("openai")
    if not api_key:
        raise ClipFarmerError("No OpenAI API key configured. Run `clipfarmer setup` first.")
    model = model or DEFAULT_TRANSCRIPTION_MODELS["openai"]

    client = OpenAI(api_key=api_key)
    segments: list[TranscriptSegment] = []
    chunks = _extract_audio_chunks(video_path, work_dir)
    for index, chunk_path in enumerate(chunks):
        with chunk_path.open("rb") as audio_file:
            response = client.audio.transcriptions.create(
                model=model,
                file=audio_file,
                response_format="verbose_json",
                timestamp_granularities=["segment"],
            )
        raw_segments = _field(response, "segments")
        if not raw_segments:
            raise ClipFarmerError(
                "OpenAI transcription returned no timestamps. The clip-selection step needs timestamped segments."
            )
        segments.extend(_timestamped_segments(raw_segments, index * CHUNK_SECONDS))

    if not segments:
        raise ClipFarmerError("Transcription returned no usable speech segments.")
    return segments


def transcribe_groq(
    video_path: Path,
    work_dir: Path,
    model: str | None = None,
) -> list[TranscriptSegment]:
    try:
        from groq import Groq
    except ImportError as exc:
        raise ClipFarmerError(
            "Groq transcription requires the Groq extra. Install with: "
            "pip install 'clipfarmer[groq]'"
        ) from exc

    api_key = get_transcription_api_key("groq")
    if not api_key:
        raise ClipFarmerError(
            "No Groq API key configured. Run `clipfarmer setup` or `clipfarmer config transcription`."
        )
    model = model or DEFAULT_TRANSCRIPTION_MODELS["groq"]

    client = Groq(api_key=api_key)
    segments: list[TranscriptSegment] = []
    chunks = _extract_audio_chunks(video_path, work_dir)
    for index, chunk_path in enumerate(chunks):
        with chunk_path.open("rb") as audio_file:
            response = client.audio.transcriptions.create(
                model=model,
                file=audio_file,
                response_format="verbose_json",
                timestamp_granularities=["segment"],
            )
        raw_segments = _field(response, "segments")
        if not raw_segments:
            raise ClipFarmerError(
                "Groq transcription returned no timestamps. The clip-selection step needs timestamped segments."
            )
        segments.extend(_timestamped_segments(raw_segments, index * CHUNK_SECONDS))

    if not segments:
        raise ClipFarmerError("Groq transcription returned no usable speech segments.")
    return segments


def transcribe_gemini(
    video_path: Path,
    work_dir: Path,
    model: str | None = None,
    *, workers: int = 2,
) -> list[TranscriptSegment]:
    try:
        from google import genai
    except ImportError as exc:
        raise ClipFarmerError(
            "Gemini transcription requires the Gemini extra. Install with: "
            "pip install 'clipfarmer[gemini]'"
        ) from exc

    api_key = get_transcription_api_key("gemini")
    if not api_key:
        raise ClipFarmerError(
            "No Gemini API key configured. Run `clipfarmer setup` or `clipfarmer config transcription`."
        )
    model = model or DEFAULT_TRANSCRIPTION_MODELS["gemini"]

    chunks = _extract_audio_chunks(video_path, work_dir)

    def process(item):
        index, chunk_path = item
        client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
        try:
            return transcribe_chunk(client, index, chunk_path)
        except Exception as exc:
            raise ClipFarmerError(f"Gemini chunk {index + 1} failed: {exc}") from exc
        finally:
            if hasattr(client, "close"):
                client.close()

    def transcribe_chunk(client, index, chunk_path):
        audio_file = client.files.upload(file=str(chunk_path))
        try:
            response = client.interactions.create(
                model=model,
                input=[{
                    "type": "audio",
                    "uri": audio_file.uri,
                    "mime_type": audio_file.mime_type,
                }],
                generation_config={
                    "transcription_config": {
                        "mode": {
                            "type": "verbatim",
                            "timestamp_granularities": ["word"],
                        }
                    }
                },
            )
        finally:
            client.files.delete(name=audio_file.name)

        words = _gemini_word_annotations(response)
        chunk_segments = _group_word_annotations(words, index * CHUNK_SECONDS)
        if not chunk_segments:
            raise ClipFarmerError(
                "Gemini transcription returned no word timestamps. "
                "The clip-selection step needs timestamped segments."
            )
        return chunk_segments

    # map preserves input order even when a later chunk finishes first.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        segments = [s for group in pool.map(process, enumerate(chunks)) for s in group]

    if not segments:
        raise ClipFarmerError("Gemini transcription returned no usable speech segments.")
    return segments


def transcribe_local(video_path: Path, device: str = "cpu") -> list[TranscriptSegment]:
    if device in ("amd", "nvidia"):
        try:
            if device == "amd":
                return _transcribe_rocm(video_path)
            return _faster_whisper(video_path, "cuda")
        except (ImportError, OSError, RuntimeError, ValueError, ClipFarmerError) as exc:
            print(f"{device.upper()} transcription unavailable ({exc}). Retrying on CPU.",
                  file=sys.stderr)
    return _faster_whisper(video_path, "cpu")


def _transcribe_rocm(video_path: Path) -> list[TranscriptSegment]:
    import torch
    import whisper

    # PyTorch exposes HIP devices through the torch.cuda API.
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("AMD requires ROCm-enabled PyTorch and a supported GPU")
    model = whisper.load_model("small", device="cuda")
    result = model.transcribe(str(video_path), verbose=None)
    segments = _timestamped_segments(result["segments"], 0)
    if not segments:
        raise ClipFarmerError("Transcription returned no usable speech segments.")
    return segments


def _faster_whisper(video_path: Path, device: str) -> list[TranscriptSegment]:
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise ClipFarmerError(
            "Local transcription requires faster-whisper. Install with: pip install 'clipfarmer[local-transcription]'"
        ) from exc

    try:
        precision = "float16" if device == "cuda" else "int8"
        model = WhisperModel("small", device=device, compute_type=precision)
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


def _extract_audio_chunks(video_path: Path, work_dir: Path) -> list[Path]:
    audio_pattern = work_dir / "audio-%03d.mp3"
    _run([
        "ffmpeg", "-y", "-i", str(video_path), "-vn", "-ac", "1", "-ar", "16000",
        "-b:a", "32k", "-f", "segment", "-segment_time", str(CHUNK_SECONDS),
        "-reset_timestamps", "1", str(audio_pattern),
    ])
    chunks = sorted(work_dir.glob("audio-*.mp3"))
    if not chunks:
        raise ClipFarmerError("FFmpeg did not extract any audio. Check that the input video has an audio track.")
    return chunks


def _timestamped_segments(raw_segments: Any, chunk_offset: float) -> list[TranscriptSegment]:
    segments = []
    for raw in raw_segments:
        start = _field(raw, "start")
        end = _field(raw, "end")
        text = _field(raw, "text")
        if (
            isinstance(start, (int, float))
            and not isinstance(start, bool)
            and isinstance(end, (int, float))
            and not isinstance(end, bool)
            and math.isfinite(start)
            and math.isfinite(end)
            and isinstance(text, str)
            and text.strip()
            and end > start
        ):
            segments.append(
                TranscriptSegment(chunk_offset + start, chunk_offset + end, text.strip())
            )
    return segments


def _gemini_word_annotations(response: Any) -> list[tuple[float, float, str]]:
    words = []
    for step in _field(response, "steps") or []:
        for content in _field(step, "content") or []:
            for annotation in _field(content, "annotations") or []:
                if _field(annotation, "type") != "word_info":
                    continue
                start = _parse_offset(_field(annotation, "start_offset"))
                end = _parse_offset(_field(annotation, "end_offset"))
                text = _field(annotation, "text")
                if start is not None and end is not None and end > start and isinstance(text, str):
                    if text.strip():
                        words.append((start, end, text.strip()))
    return words


def _group_word_annotations(
    words: list[tuple[float, float, str]],
    chunk_offset: float,
) -> list[TranscriptSegment]:
    if not words:
        return []

    segments = []
    current: list[tuple[float, float, str]] = []

    def save_current() -> None:
        if current:
            segments.append(
                TranscriptSegment(
                    chunk_offset + current[0][0],
                    chunk_offset + current[-1][1],
                    " ".join(word for _, _, word in current),
                )
            )
            current.clear()

    for word in sorted(words, key=lambda item: item[0]):
        if current and (
            word[0] - current[0][0] >= 8
            or current[-1][2].endswith((".", "?", "!"))
        ):
            save_current()
        current.append(word)
        if word[2].endswith((".", "?", "!")):
            save_current()
    save_current()
    return segments


def _parse_offset(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value) if math.isfinite(value) else None
    if not isinstance(value, str):
        return None
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)s\s*", value)
    return float(match.group(1)) if match else None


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
