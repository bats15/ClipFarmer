# ClipFarmer

[![PyPI version](https://img.shields.io/pypi/v/clipfarmer)](https://pypi.org/project/clipfarmer/)
[![Python versions](https://img.shields.io/pypi/pyversions/clipfarmer)](https://pypi.org/project/clipfarmer/)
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

## 2. Install ClipFarmer from PyPI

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
| `all` | All optional provider clients and local transcription |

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

## 3. Set up your API keys

Run the interactive setup once:

```bash
clipfarmer setup
```

Setup configures:

1. Your analysis API key and model (OpenAI by default; select Anthropic with
   `--provider anthropic`).
2. Your transcription provider and, if needed, its separate API key and model.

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

# Use local transcription
clipfarmer farm video.mp4 --transcription local
```

`--provider` and `--model` control transcript analysis. `--transcription` and
`--transcription-model` control speech transcription. These settings are
independent. Options and defaults are listed with:

```bash
clipfarmer farm --help
```

ClipFarmer validates AI-suggested timestamps. If a suggestion is invalid, it
requests one correction; a suggestion just under the minimum may be extended
with a small amount of surrounding context. Much shorter suggestions are not
padded.

## Change settings later

Open the configuration menu:

```bash
clipfarmer config
```

The menu provides:

- **Info** — show analysis and transcription providers, models, and key status.
- **Model** — change the OpenAI or Anthropic analysis model.
- **Provider** — change the analysis provider.
- **Transcription** — change the transcription provider, model, or API key.

You can open a specific option directly, for example:

```bash
clipfarmer config info
clipfarmer config transcription
```

## Output files

By default, files are saved in `<video-name>_clips/` next to the input video:

- `clip-01.mp4`, `clip-02.mp4`, … — portrait clips with audio.
- `transcript.json` — timestamped transcript.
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

Local transcription requires the `local-transcription` extra, downloads the
`small` Whisper model on first use, and can be slower on a CPU.

## Troubleshooting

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
