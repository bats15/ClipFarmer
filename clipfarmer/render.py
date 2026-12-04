import json
import subprocess
from pathlib import Path

import cv2
import mediapipe as mp

from .errors import ClipFarmerError
from .models import ClipSuggestion

OUTPUT_WIDTH = 1080
OUTPUT_HEIGHT = 1920
SMOOTHING = 0.85


def render_clip(video_path: Path, output_path: Path, clip: ClipSuggestion, index: int) -> None:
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
        detector = mp.solutions.face_detection.FaceDetection(
            model_selection=0,
            min_detection_confidence=0.6,
        )
        while frame_index < frame_end:
            ok, frame = capture.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = detector.process(rgb)
            center_x, center_y = previous_x, previous_y
            detections = results.detections or []
            if detections:
                face = max(
                    detections,
                    key=lambda detection: detection.location_data.relative_bounding_box.width
                    * detection.location_data.relative_bounding_box.height,
                )
                box = face.location_data.relative_bounding_box
                center_x = round((box.xmin + box.width / 2) * width)
                center_y = round((box.ymin + box.height / 2) * height)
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

    try:
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(temp_video), "-ss", f"{clip.start:.3f}",
                "-i", str(video_path), "-t", f"{clip.end - clip.start:.3f}",
                "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "libx264", "-crf", "20",
                "-preset", "medium", "-c:a", "aac", "-shortest", "-movflags", "+faststart",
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
        raise ClipFarmerError(f"FFmpeg failed while adding audio to clip {index}: {exc.stderr.strip()}") from exc
    finally:
        temp_video.unlink(missing_ok=True)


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
