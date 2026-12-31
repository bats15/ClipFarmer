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


CPU = Encoder("libx264", ("-crf", "20", "-preset", "medium"))
NVENC = Encoder("h264_nvenc", ("-rc", "vbr", "-cq", "20", "-b:v", "0"))
AMF = Encoder("h264_amf", ("-b:v", "8M"))


def candidates(device: str):
    if device == "nvidia":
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
    if device != "cpu":
        print(f"No usable {device.upper()} H.264 encoder. Check FFmpeg and drivers. "
              "Using CPU encoding.", file=sys.stderr)
    return CPU
