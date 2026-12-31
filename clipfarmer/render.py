import json
import os
import shutil
import subprocess
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Callable
from urllib.error import URLError
from urllib.request import urlopen

import cv2

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import mediapipe as mp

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
) -> None:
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
    temp_video = output_path.with_name(f".{output_path.stem}-silent.mp4")
    writer = cv2.VideoWriter(
        str(temp_video),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (OUTPUT_WIDTH, OUTPUT_HEIGHT),
    )
    if not writer.isOpened():
        capture.release()
        raise ClipFarmerError(f"Could not create temporary video: {temp_video}")

    detector = None
    previous_x, previous_y = width // 2, height // 2
    frame_index = frame_start
    completed = False
    try:
        detector = _create_face_detector(progress)
        if progress is not None:
            progress(f"Tracking the subject in clip {index}...")
        while frame_index < frame_end:
            ok, frame = capture.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = round((frame_index - frame_start) * 1000 / fps)
            results = detector.detect_for_video(image, timestamp_ms)
            center_x, center_y = previous_x, previous_y
            face_center = _largest_face_center(results.detections)
            if face_center is not None:
                center_x, center_y = face_center
            center_x = round(SMOOTHING * previous_x + (1 - SMOOTHING) * center_x)
            center_y = round(SMOOTHING * previous_y + (1 - SMOOTHING) * center_y)
            previous_x, previous_y = center_x, center_y

            crop_width, crop_height = _crop_size(width, height)
            left = _clamp(center_x - crop_width // 2, 0, width - crop_width)
            top = _clamp(center_y - crop_height // 2, 0, height - crop_height)
            cropped = frame[top:top + crop_height, left:left + crop_width]
            portrait = cv2.resize(cropped, (OUTPUT_WIDTH, OUTPUT_HEIGHT), interpolation=cv2.INTER_AREA)
            writer.write(portrait)
            frame_index += 1
        completed = True
    finally:
        capture.release()
        writer.release()
        if detector is not None:
            detector.close()
        if not completed:
            temp_video.unlink(missing_ok=True)

    if frame_index == frame_start:
        temp_video.unlink(missing_ok=True)
        raise ClipFarmerError(f"No video frames could be read for clip {index}.")

    if progress is not None:
        progress(f"Encoding clip {index} with {encoder.name}...")
    try:
        subprocess.run(
            [
                "ffmpeg", "-y", *encoder.inputs, "-i", str(temp_video), "-ss", f"{clip.start:.3f}",
                "-i", str(video_path), "-t", f"{clip.end - clip.start:.3f}",
                "-map", "0:v:0", "-map", "1:a:0?", "-c:v", encoder.name, *encoder.options,
                "-c:a", "aac", "-shortest", "-movflags", "+faststart",
                str(output_path),
            ],
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
    except FileNotFoundError as exc:
        raise ClipFarmerError("FFmpeg is required. Install FFmpeg and ensure ffmpeg is on PATH.") from exc
    except subprocess.CalledProcessError as exc:
        raise ClipFarmerError(f"FFmpeg failed while encoding to clip {index}: {exc.stderr.strip()}") from exc
    finally:
        temp_video.unlink(missing_ok=True)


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
