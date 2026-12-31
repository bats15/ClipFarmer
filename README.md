# ClipFarmer

[![PyPI version](https://img.shields.io/pypi/v/clipfarmer)](https://pypi.org/project/clipfarmer/)
[![Python >=3.10](https://img.shields.io/badge/Python-3.10%2B-blue)](https://pypi.org/project/clipfarmer/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

ClipFarmer is a command-line tool that turns a long video into several short,
vertical clips. It transcribes the audio, finds coherent moments with an AI
provider, tracks faces locally to reframe the video to 9:16, and exports MP4s.

## What it does

- Transcribes speech with OpenAI Whisper, Groq Whisper, Gemini Transcribe, or a
  local Whisper model.
- Uses OpenAI or Anthropic to select distinct moments from the transcript.
- Enforces the requested clip count and duration. Clips must be at least
  20 seconds.
- Tracks faces on your computer and reframes each clip to portrait 9:16.
- Supports experimental NVIDIA and AMD acceleration for H.264 export and local Whisper.
- Shows changing progress messages while it transcribes, analyzes, and renders.
- Saves the transcript, clip plan, and finished videos for later use.

ClipFarmer analyzes spoken content; it does not send video frames to the AI
analysis provider.

## 1. Install the prerequisites

You need **Python 3.10 or newer** and **FFmpeg**, which includes FFprobe. Check
that both `ffmpeg` and `ffprobe` work in a new terminal after installation.

| Operating system | Install FFmpeg |
| --- | --- |
| Fedora | `sudo dnf install ffmpeg` (enable RPM Fusion first if the package is unavailable) |
| Ubuntu / Debian | `sudo apt update && sudo apt install ffmpeg` |
| macOS with Homebrew | `brew install ffmpeg` |
| Windows with WinGet | `winget install Gyan.FFmpeg` |

ClipFarmer also needs an API key for **analysis**: OpenAI or Anthropic. The
transcription provider may use a separate key. Setup stores keys in your
operating system's credential store, so you do not have to export them every
time.

## 2. Install ClipFarmer

### Install v2.4 from source

From the source directory, activate a virtual environment and run
the following commands. This example uses OpenAI for analysis.

```bash
python -m pip install ".[openai]"
clipfarmer doctor
```

No GPU or API key is required for diagnostics. For local speech recognition,
choose the install command for your hardware in [GPU acceleration](#gpu-acceleration-experimental).
If your installed version lacks `doctor`, check that your shell is using the
virtual environment where you installed this build.

### Install the published version from PyPI

**Recommended: use pipx.** It installs ClipFarmer in an isolated environment
and makes the `clipfarmer` command available from any folder.

```bash
pipx install "clipfarmer[openai]"
```

This includes OpenAI analysis and OpenAI Whisper transcription. To install
different providers, choose the matching extras:

| Extra | Adds |
| --- | --- |
| `openai` | OpenAI analysis and OpenAI Whisper transcription |
| `anthropic` | Anthropic Claude analysis |
| `groq` | Groq-hosted Whisper transcription |
| `gemini` | Gemini Transcribe |
| `local-transcription` | Local `faster-whisper` transcription |
| `amd-transcription` | AMD local Whisper and faster-whisper CPU fallback (GPU build) |
| `all` | Hosted provider clients and faster-whisper. AMD Whisper requires a separate install. |

For example, OpenAI analysis with Gemini transcription:

```bash
pipx install "clipfarmer[openai,gemini]"
```

Or install every optional provider:

```bash
pipx install "clipfarmer[all]"
```

If ClipFarmer is already installed with pipx, add provider clients without
reinstalling the app:

```bash
pipx inject clipfarmer groq google-genai
```

If you do not have pipx yet, follow the
[pipx installation guide](https://pipx.pypa.io/stable/installation/).
After installing pipx, run `pipx ensurepath` if the `clipfarmer` command is
not found, then open a new terminal.

### Alternative: install with pip

Use a virtual environment so the dependencies stay separate from your system
Python:

```bash
python -m venv .venv
```

Activate it, then install ClipFarmer:

```bash
# Linux or macOS
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install "clipfarmer[openai]"
```

On Windows PowerShell, activate the environment and install:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install "clipfarmer[openai]"
```

Replace `openai` with the extras you want, for example
`"clipfarmer[openai,groq]"` or `"clipfarmer[all]"`.

## 3. Choose providers and hardware

Run the interactive setup once:

```bash
clipfarmer setup
```

Setup configures:

1. Your analysis API key and model (OpenAI by default; select Anthropic with
   `--provider anthropic`).
2. Your transcription provider and, if needed, its separate API key and model.
3. Preferred hardware (Auto by default, CPU, NVIDIA or AMD).

API keys are entered without being echoed and saved to the system credential
store. You can also configure providers explicitly. For example, use OpenAI for
analysis and Groq for transcription:

```bash
clipfarmer setup \
  --provider openai \
  --transcription-provider groq \
  --transcription-model whisper-large-v3-turbo
```

This still prompts securely for any required API keys. Environment variables
are supported as alternatives and take precedence over saved keys:

- Analysis: `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`
- Transcription: `OPENAI_API_KEY`, `GROQ_API_KEY`, `GEMINI_API_KEY` or
  `GOOGLE_API_KEY`

Provider quotas, pricing, and terms can change; check them before sending long
videos.

### GPU acceleration (experimental)

Auto selects the first usable backend in order of NVIDIA, AMD and CPU.
Encoding and local speech are checked separately. Existing saved preferences
are retained. Run `clipfarmer config device` and choose Auto to opt in.

Choose interactively or use `clipfarmer setup --device nvidia` or
`clipfarmer setup --device amd`. Existing users can run `clipfarmer config device`
without re-entering keys. Check the saved preference with `clipfarmer config info`.
Override it once with `clipfarmer farm video.mp4 --device cpu`.

| Device | Final H.264 encoding | Local transcription only |
| --- | --- | --- |
| CPU | libx264 | faster-whisper INT8 |
| NVIDIA | NVENC | faster-whisper FP16 with CUDA, cuBLAS and cuDNN compatible with CTranslate2 |
| AMD | VAAPI on Linux with an accessible AMD render node, otherwise AMF | OpenAI Whisper with ROCm-enabled PyTorch |

**For video encoding**, install a driver and FFmpeg build that support the
encoder above. AMD encoding works without ROCm. Setup and each job probe the
selected GPU with one frame. If the probe fails, ClipFarmer warns you and uses
CPU encoding. Face tracking and cropping stay on CPU. FFmpeg receives raw crops directly.

**For local speech recognition**, run one command from the source
directory. For AMD, install ROCm-enabled PyTorch in the same environment first.

```bash
# CPU or NVIDIA
python -m pip install ".[openai,local-transcription]"

# AMD with ROCm
python -m pip install ".[openai,amd-transcription]"
```

Select `local` during setup or pass `--transcription local` when farming.
Local Whisper can retry on CPU independently of video encoding. Hosted
transcription does not use your GPU.

### Hardware diagnostics

Run `clipfarmer doctor` without API keys or setup. It lists visible adapters
and drivers on Linux and Windows, tests local Whisper runtime support, and
encodes 60 synthetic portrait frames per backend. The FPS comparison includes
startup and excludes face tracking and cropping. Missing GPUs are informational.
A failed CPU encoding baseline returns a nonzero exit code.

For actual inference, run `clipfarmer doctor --audio speech.wav` with a short
spoken recording. This may download Whisper models. Each backend runs separately
so CPU fallback cannot mask a GPU failure. No audio is sent to a transcription
API. Review error messages for local paths before sharing output.

## 4. Farm a video

Run this from any folder:

```bash
clipfarmer farm video.mp4
```

Quote paths that contain spaces:

```bash
clipfarmer farm "my long video.mp4"
```

By default, ClipFarmer creates three clips between 20 and 60 seconds and saves
them beside the source video in a `<video-name>_clips` folder.

### Framing and transcription

- `--layout auto` checks landscape footage twice a second for aligned text rows.
  It places a full shot above an enlarged text region and otherwise follows faces.
  Detection runs locally. It can miss small text or mistake patterns for documents.
- `--layout face` keeps the portrait face crop throughout.
- `--layout fit` keeps the entire frame visible with padding. Use it for slides
  or screen recordings where every corner matters.
- Gemini processes up to two ten-minute chunks concurrently and merges them in
  source order. Use `--gemini-workers 1` if your account hits rate limits.

### Performance controls

```bash
clipfarmer farm video.mp4 --device auto
clipfarmer farm video.mp4 --face-interval 1
clipfarmer farm video.mp4 --refresh-transcript
```

The renderer checks for faces every five frames and smooths the crop position
on every frame. Use `--face-interval 1` for rapid movement or frequent cuts.
Frames go straight to FFmpeg, avoiding an intermediate video encode. Each
finished clip replaces its destination only after encoding succeeds.

Reusing the same output directory skips transcription when the video contents,
transcription provider, model and selected local backend match. Changing the
clip count or analysis model still reuses the transcript. Analysis runs again
and can incur API charges. Use `--refresh-transcript` to force transcription.
Each directory holds one cached transcript. Removing or editing the transcript
or deleting its metadata causes a fresh transcription.

### Useful options

```bash
# Choose the output folder and make five clips
clipfarmer farm video.mp4 --clips 5 --output clips

# Set clip duration limits (minimum is always 20 seconds)
clipfarmer farm video.mp4 --min-seconds 25 --max-seconds 45

# Choose analysis and transcription providers independently
clipfarmer farm video.mp4 --provider anthropic --transcription gemini

# Override saved models for this run only
clipfarmer farm video.mp4 --model gpt-4o-mini --transcription-model whisper-large-v3

# Override hardware for one job without changing the saved device
clipfarmer farm video.mp4 --device nvidia

# Use local transcription
clipfarmer farm video.mp4 --transcription local
```

`--provider` and `--model` control transcript analysis. `--transcription` and
`--transcription-model` control speech transcription. These settings are
independent. Options and defaults are listed with:

```bash
clipfarmer farm --help
```

ClipFarmer checks transcript boundaries for punctuation, pauses and sentence
continuations. It shortlists up to 40 passages (more if explicitly requesting
over 40 clips), then sends each ID alongside its actual text for ranking.
Missing or unusable rankings fall back to local scoring.

Analysis uses one ranking request plus one separate title and description request
per final clip (four requests by default). These calls can add cost and latency
even when transcription is cached. Each metadata request sees only its clip.
Unsupported metadata falls back to transcript excerpts. Check the results before
publishing, especially if the source transcript has punctuation errors.

## Change settings later

Open the configuration menu:

```bash
clipfarmer config
```

The menu provides:

- **Info** — show analysis and transcription providers, models, key status and saved device.
- **Model** — change the OpenAI or Anthropic analysis model.
- **Provider** — change the analysis provider.
- **Transcription** — change the transcription provider, model, or API key.
- **Device** — choose Auto, CPU, NVIDIA or AMD without re-entering API keys.

You can open a specific option directly, for example:

```bash
clipfarmer config info
clipfarmer config transcription
clipfarmer config device
```

## Output files

By default, files are saved in `<video-name>_clips/` next to the input video:

- `clip-01.mp4`, `clip-02.mp4`, … — portrait clips with audio.
- `transcript.json` — timestamped transcript.
- `.transcript-cache.json` — video and transcript checksums and transcription settings.
- `clip-plan.json` — selected timestamps, titles, and explanations.
- `summary.json` — paths to the rendered clips.

The face detector model is downloaded on first use and cached under
`~/.cache/clipfarmer/models/`.

## Privacy and API usage

Video rendering and face tracking happen locally. With a hosted transcription
provider, ClipFarmer extracts audio and sends it to that provider; it then sends
the transcript to your selected analysis provider. With local transcription,
audio is processed on your computer, but the transcript is still sent to the
analysis provider. Check each provider's privacy terms and usage limits.

Local transcription downloads the
`small` Whisper model on first use, and can be slower on a CPU.

## Troubleshooting

- **GPU selected but CPU used** — run `clipfarmer doctor`. A working encoder
  and a working Whisper runtime are separate checks. For bug reports, include
  the diagnostic output, OS and GPU model after removing personal details.

- **`clipfarmer: command not found`** — run `pipx ensurepath` and open a new
  terminal, or activate the virtual environment where you installed it.
- **FFmpeg or FFprobe is missing** — install FFmpeg and make sure both commands
  are on your `PATH`.
- **API key is missing** — run `clipfarmer setup` or
  `clipfarmer config transcription`.
- **Linux credential-store error** — unlock or configure a Secret Service or
  KWallet backend, then run setup again.
- **Optional provider client is missing** — add its extra during installation,
  or use `pipx inject clipfarmer <package>`.

## License

ClipFarmer is distributed under the [MIT License](LICENSE).
