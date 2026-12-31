"""Local, credential-free checks for the production encoding and speech backends."""
import subprocess
import sys
from pathlib import Path
from time import perf_counter

from . import __version__
from .errors import ClipFarmerError
from .hardware import CPU, Encoder, candidates
from .transcribe import _faster_whisper, _transcribe_rocm

FRAMES = 60


def adapters() -> list[str]:
    if sys.platform == "win32":
        result = subprocess.run([
            "powershell.exe", "-NoProfile", "-NonInteractive", "-Command",
            "Get-CimInstance Win32_VideoController | ForEach-Object "
            "{ $_.Name + ' / driver ' + $_.DriverVersion }",
        ], capture_output=True, text=True, check=True, timeout=10)
        return result.stdout.splitlines()

    devices = []
    for node in sorted(Path("/sys/bus/pci/devices").glob("*")):
        try:
            if not (node / "class").read_text().startswith("0x03"):
                continue
            vendor = (node / "vendor").read_text().strip()
            name = {"0x10de": "NVIDIA", "0x1002": "AMD", "0x8086": "Intel"}.get(vendor, vendor)
            driver = node / "driver"
            devices.append(f"{name} / driver {driver.resolve().name if driver.exists() else 'unbound'}")
        except OSError:
            continue
    return devices


def benchmark(encoder: Encoder) -> float:
    start = perf_counter()
    subprocess.run([
        "ffmpeg", "-nostdin", "-v", "error", *encoder.inputs, "-f", "lavfi",
        "-i", "testsrc2=size=1080x1920:rate=30", "-frames:v", str(FRAMES),
        "-c:v", encoder.name, *encoder.options, "-f", "null", "-"
    ], capture_output=True, text=True, check=True, timeout=90)
    return FRAMES / (perf_counter() - start)


def check_encoding() -> None:
    print(f"H.264 benchmark ({FRAMES} synthetic 1080x1920 frames, including startup)")
    baseline = None
    for device in ("cpu", "nvidia", "amd"):
        for encoder in ([CPU] if device == "cpu" else candidates(device)):
            try:
                fps = benchmark(encoder)
            except subprocess.CalledProcessError as exc:
                reason = (exc.stderr or "encoder failed").splitlines()[0]
                print(f"  {encoder.name} unavailable: {reason[:180]}")
                continue
            except subprocess.TimeoutExpired:
                print(f"  {encoder.name} timed out")
                continue
            except FileNotFoundError as exc:
                raise ClipFarmerError("Install FFmpeg and put it on PATH.") from exc
            ratio = f" ({fps / baseline:.2f}x CPU)" if baseline else ""
            print(f"  {encoder.name}: {fps:.1f} fps{ratio}")
            if device == "cpu":
                baseline = fps
            break
        else:
            if baseline:
                print(f"  {device.upper()} fallback: CPU encoding verified")
    if baseline is None:
        raise ClipFarmerError("CPU fallback failed. Check FFmpeg for libx264 support.")


def check_speech(audio: Path | None) -> None:
    print("Local Whisper")
    for device in ("CPU", "NVIDIA", "AMD"):
        try:
            if audio is not None:
                # Call each backend directly so a CPU retry cannot hide a GPU failure.
                if device == "AMD":
                    segments = _transcribe_rocm(audio)
                else:
                    segments = _faster_whisper(audio, "cuda" if device == "NVIDIA" else "cpu")
                print(f"  {device}: transcribed {len(segments)} segments")
                continue
            if device == "AMD":
                import torch
                import whisper

                if not torch.version.hip or not torch.cuda.is_available():
                    raise RuntimeError("ROCm GPU unavailable")
                if not hasattr(whisper, "load_model"):
                    raise RuntimeError("Install openai-whisper")
            else:
                import ctranslate2
                from faster_whisper import WhisperModel

                backend = "cpu" if device == "CPU" else "cuda"
                precision = "int8" if device == "CPU" else "float16"
                if precision not in ctranslate2.get_supported_compute_types(backend):
                    raise RuntimeError(f"{backend} {precision} unavailable")
            print(f"  {device}: runtime detected")
        except Exception as exc:
            # Optional native libraries and model loaders raise vendor-specific errors.
            print(f"  {device} unavailable: {str(exc).splitlines()[0] if str(exc) else type(exc).__name__}")
    if audio is None:
        print("  Inference skipped. Use --audio speech.wav to test a short recording.")


def diagnose(audio: Path | None = None) -> None:
    if audio is not None and not audio.is_file():
        raise ClipFarmerError("Provide an existing speech file with --audio.")
    print(f"ClipFarmer {__version__} ({sys.platform})")
    try:
        print("Display adapters:", ", ".join(adapters()) or "none visible")
    except (OSError, subprocess.SubprocessError):
        print("Display adapter inventory unavailable")
    check_encoding()
    check_speech(audio)
