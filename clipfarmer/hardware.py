"""Select an H.264 encoder by actually encoding a portrait frame."""
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

from .errors import ClipFarmerError


@dataclass(frozen=True)
class Encoder:
    name: str
    options: tuple[str, ...]
    inputs: tuple[str, ...] = ()

    def video_options(self, width: int, height: int) -> tuple[str, ...]:
        scale = f"scale={width}:{height}:flags=bilinear,setsar=1"
        if self.options[:1] == ("-vf",):
            return ("-vf", f"{scale},{self.options[1]}", *self.options[2:])
        return ("-vf", f"{scale},format=yuv420p", *self.options)


CPU = Encoder("libx264", ("-crf", "20", "-preset", "medium"))
NVENC = Encoder("h264_nvenc", ("-rc", "vbr", "-cq", "20", "-b:v", "0"))
AMF = Encoder("h264_amf", ("-b:v", "8M"))


def candidates(device: str):
    if device == "auto":
        yield from candidates("nvidia")
        yield from candidates("amd")
    elif device == "nvidia":
        yield NVENC
    elif device == "amd":
        for node in sorted(Path("/dev/dri").glob("renderD*")):
            vendor = Path("/sys/class/drm") / node.name / "device/vendor"
            try:
                if vendor.read_text().strip() != "0x1002":
                    continue
            except OSError:
                continue
            yield Encoder("h264_vaapi", ("-vf", "format=nv12,hwupload", "-qp", "20"),
                          ("-vaapi_device", str(node)))
        yield AMF


def select_encoder(device: str) -> Encoder:
    for encoder in candidates(device):
        try:
            subprocess.run([
                "ffmpeg", "-v", "error", *encoder.inputs, "-f", "lavfi", "-i",
                "color=size=1080x1920", "-frames:v", "1", "-c:v", encoder.name,
                *encoder.options, "-f", "null", "-"
            ], check=True, capture_output=True, timeout=12)
            return encoder
        except (OSError, subprocess.SubprocessError):
            continue
    if device not in ("cpu", "auto"):
        print(f"No usable {device.upper()} H.264 encoder. Check FFmpeg and drivers. "
              "Using CPU encoding.", file=sys.stderr)
    return CPU


def speech_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() and "float16" in ctranslate2.get_supported_compute_types("cuda"):
            return "nvidia"
    except (ImportError, OSError, RuntimeError, ValueError):
        pass
    try:
        import torch
        import whisper

        if torch.version.hip and torch.cuda.is_available() and hasattr(whisper, "load_model"):
            return "amd"
    except (ImportError, OSError, RuntimeError, ValueError):
        pass
    return "cpu"
