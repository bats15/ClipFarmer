"""Output-local transcript reuse. No credentials or source paths are stored."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .models import TranscriptSegment
from .transcribe import _timestamped_segments, save_transcript


def fingerprint(video: Path, provider: str, model: str, backend: str) -> dict:
    digest = hashlib.sha256()
    with video.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return dict(version=1, video=digest.hexdigest(), provider=provider, model=model, backend=backend)


def load_cached(directory: Path, key: dict) -> list[TranscriptSegment] | None:
    try:
        metadata = json.loads((directory / ".transcript-cache.json").read_bytes())
        if not isinstance(metadata, dict) or metadata.get("key") != key:
            return None
        data = (directory / "transcript.json").read_bytes()
        if hashlib.sha256(data).hexdigest() != metadata.get("digest"):
            return None
        rows = json.loads(data)
        if isinstance(rows, list) and rows and all(isinstance(row, dict) for row in rows):
            segments = _timestamped_segments(rows, 0)
            if len(segments) == len(rows):
                return segments
    except (OSError, ValueError, OverflowError):
        pass
    return None


def store_cached(directory: Path, key: dict, segments: list[TranscriptSegment]) -> None:
    with TemporaryDirectory(dir=directory) as temp:
        transcript = Path(temp) / "transcript.json"
        save_transcript(segments, transcript)
        metadata = Path(temp) / ".transcript-cache.json"
        digest = hashlib.sha256(transcript.read_bytes()).hexdigest()
        metadata.write_text(json.dumps(dict(key=key, digest=digest)), encoding="utf-8")
        transcript.replace(directory / transcript.name)
        metadata.replace(directory / metadata.name)
