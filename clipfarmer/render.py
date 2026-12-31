import json
import os
import shutil
import subprocess
from pathlib import Path
from contextlib import contextmanager
from tempfile import NamedTemporaryFile, TemporaryDirectory, TemporaryFile
from typing import Callable
from urllib.error import URLError
from urllib.request import urlopen

import cv2

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import mediapipe as mp

from .layout import DocumentTracker, compose
from .hardware import CPU, Encoder
from .errors import ClipFarmerError
from .models import ClipSuggestion

OUTPUT_WIDTH = 1080
OUTPUT_HEIGHT = 1920
SMOOTHING = 0.85
FACE_MODEL_URL = (
    "https://huggingface.co/litert-community/MediaPipe-FaceDetector-BlazeFace-Short-Range/"
    "resolve/main/blaze_face_short_range.tflite"
)


def render_clip(
    video_path: Path,
    output_path: Path,
    clip: ClipSuggestion,
    index: int,
    progress: Callable[[str], None] | None = None,
    encoder: Encoder = CPU,
    face_interval: int = 5,
    layout: str = "auto",
) -> None:
    if face_interval < 1:
        raise ClipFarmerError("--face-interval must be positive.")
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ClipFarmerError(f"Could not open video for rendering: {video_path}")

    fps = capture.get(cv2.CAP_PROP_FPS)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if fps <= 0 or width <= 0 or height <= 0:
        capture.release()
        raise ClipFarmerError("Video metadata is invalid; could not determine frame rate or dimensions.")

    frame_start = max(0, round(clip.start * fps))
    frame_end = max(frame_start + 1, round(clip.end * fps))
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_start)
    crop_width, crop_height = _crop_size(width, height)
    detector = None
    try:
        if layout != "fit":
            detector = _create_face_detector(progress)
        tracker = DocumentTracker()
        scan_interval = max(1, round(fps / 2))
        if progress:
            progress(f"Tracking and encoding clip {index} with {encoder.name}...")
        with TemporaryDirectory(dir=output_path.parent, prefix=".clipfarmer-") as work:
            # Only replace a previous result after FFmpeg has finalized the MP4.
            result = Path(work) / "result.mp4"
            command = [
                "ffmpeg", "-v", "error", "-nostdin", *encoder.inputs,
                "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{crop_width}x{crop_height}",
                "-framerate", str(fps), "-i", "pipe:0", "-ss", f"{clip.start:.6f}",
                "-i", str(video_path), "-map", "0:v:0", "-map", "1:a:0?",
                "-c:v", encoder.name, *encoder.video_options(OUTPUT_WIDTH, OUTPUT_HEIGHT),
                "-c:a", "aac", "-t", f"{(frame_end - frame_start) / fps:.8f}",
                "-movflags", "+faststart", str(result),
            ]
            with _encoder_pipe(command, index) as pipe:
                x, y = width // 2, height // 2
                target_x, target_y = x, y
                for offset in range(frame_end - frame_start):
                    ok, frame = capture.read()
                    if not ok:
                        raise ClipFarmerError(f"Unexpected end of video in clip {index}.")
                    if layout == "auto" and offset % scan_interval == 0:
                        tracker.update(frame)
                    if layout == "fit" or tracker.box is not None:
                        pipe.write(compose(frame, tracker.box, crop_width, crop_height).tobytes())
                        continue
                    if offset % face_interval == 0:
                        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                        results = detector.detect_for_video(image, round(offset * 1000 / fps))
                        target_x, target_y = _largest_face_center(results.detections) or (x, y)
                    # Interpolate toward the last detection without buffering full frames.
                    x += (target_x - x) * (1 - SMOOTHING)
                    y += (target_y - y) * (1 - SMOOTHING)
                    left = _clamp(round(x) - crop_width // 2, 0, width - crop_width)
                    top = _clamp(round(y) - crop_height // 2, 0, height - crop_height)
                    crop = frame[top:top + crop_height, left:left + crop_width]
                    pipe.write(crop.tobytes())
            result.replace(output_path)
    finally:
        capture.release()
        if detector is not None:
            detector.close()


@contextmanager
def _encoder_pipe(command: list[str], index: int):
    # Spool errors separately so full stderr buffers cannot block stdin.
    with TemporaryFile() as errors:
        try:
            process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=errors)
        except FileNotFoundError as exc:
            raise ClipFarmerError("FFmpeg is required on PATH.") from exc
        with process:
            try:
                with process.stdin as pipe:
                    yield pipe
            except BrokenPipeError:
                pass
            except BaseException:
                process.kill()
                raise
            if process.wait():
                errors.seek(0)
                detail = errors.read(4096).decode(errors="replace").strip()
                raise ClipFarmerError(f"FFmpeg failed encoding clip {index}: {detail}")


def _create_face_detector(progress: Callable[[str], None] | None = None):
    model_path = _cached_face_model(progress)
    try:
        options = mp.tasks.vision.FaceDetectorOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            min_detection_confidence=0.6,
        )
        return mp.tasks.vision.FaceDetector.create_from_options(options)
    except AttributeError as exc:
        raise ClipFarmerError(
            "This MediaPipe version does not provide the Face Detector Tasks API. "
            "Upgrade MediaPipe with `python -m pip install --upgrade mediapipe`."
        ) from exc
    except (RuntimeError, ValueError) as exc:
        raise ClipFarmerError(f"Could not initialize the MediaPipe face detector: {exc}") from exc


def _cached_face_model(progress: Callable[[str], None] | None = None) -> Path:
    cache_dir = Path.home() / ".cache" / "clipfarmer" / "models"
    model_path = cache_dir / "blaze_face_short_range.tflite"
    if model_path.is_file() and model_path.stat().st_size > 0:
        return model_path

    if progress is not None:
        progress("Downloading the face-tracking model (first run)...")
    cache_dir.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with NamedTemporaryFile(dir=cache_dir, prefix="face-model-", suffix=".tmp", delete=False) as temp_file:
            temp_path = Path(temp_file.name)
            with urlopen(FACE_MODEL_URL, timeout=60) as response:
                shutil.copyfileobj(response, temp_file)
        if temp_path.stat().st_size == 0:
            raise ClipFarmerError("The face detector model download was empty.")
        temp_path.replace(model_path)
    except (OSError, URLError) as exc:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        raise ClipFarmerError(
            "Could not download the MediaPipe face detector model. Check your internet connection and retry."
        ) from exc
    except ClipFarmerError:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
        raise
    return model_path


def _largest_face_center(detections) -> tuple[int, int] | None:
    if not detections:
        return None
    face = max(
        detections,
        key=lambda detection: detection.bounding_box.width * detection.bounding_box.height,
    )
    box = face.bounding_box
    return (
        round(box.origin_x + box.width / 2),
        round(box.origin_y + box.height / 2),
    )


def save_clip_plan(clips: list[ClipSuggestion], path: Path) -> None:
    path.write_text(
        json.dumps(
            [
                {
                    "start": clip.start,
                    "end": clip.end,
                    "title": clip.title,
                    "hook": clip.hook,
                    "reason": clip.reason,
                    "description": clip.description,
                }
                for clip in clips
            ],
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )


def _crop_size(width: int, height: int) -> tuple[int, int]:
    target_ratio = OUTPUT_WIDTH / OUTPUT_HEIGHT
    if width / height >= target_ratio:
        return max(1, round(height * target_ratio)), height
    return width, max(1, round(width / target_ratio))


def _clamp(value: int, lower: int, upper: int) -> int:
    return max(lower, min(value, upper))
