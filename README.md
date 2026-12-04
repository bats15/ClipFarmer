# ClipFarmer CLI

ClipFarmer CLI turns a local long-form video into several short, vertical clips.
It transcribes speech, asks an AI provider to identify complete and engaging
moments, then uses MediaPipe face detection to follow the subject while cropping
to 9:16. FFmpeg encodes the clips and preserves their audio.

## Requirements

- Python 3.10 or newer
- FFmpeg and FFprobe installed and available on `PATH`
- An OpenAI API key, or an Anthropic API key for Claude clip analysis
- Optional OpenAI, Groq, or Gemini transcription API credentials, depending on
  the selected transcription provider
- An OS credential store (for example macOS Keychain, Windows Credential Manager,
  or a Linux Secret Service/KWallet backend)
- OpenCV/MediaPipe dependencies (installed by the package)

The face detector model is downloaded from the model source linked by MediaPipe
on first use and cached under `~/.cache/clipfarmer/models/`.

## Install from this source folder

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install '.[openai]'
```

On Windows, activate the environment with `.venv\Scripts\activate`.

Save your API key and analysis model once using the interactive setup command.
API keys are entered without being echoed and stored in your operating system's
credential store. Setup also asks which transcription provider and model to
save. Press Enter to keep the displayed defaults:

```bash
clipfarmer setup

# To set up Claude instead:
clipfarmer setup --provider anthropic
```

You can provide the model ID directly instead of using the prompt:

```bash
clipfarmer setup --provider openai --model gpt-4o-mini
```

You do not need to re-enter the key each time the terminal or computer restarts.
Environment variables (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GROQ_API_KEY`,
`GEMINI_API_KEY`, or `GOOGLE_API_KEY`) are also supported and take precedence
over saved keys.

To install the optional hosted transcription clients from this source folder:

```bash
python -m pip install '.[groq,gemini]'
```

For an existing pipx installation, install both clients into its environment:

```bash
pipx inject clipfarmer groq google-genai
```

Gemini offers a dedicated timestamped transcription model. Groq provides
hosted Whisper models. Free-tier access and limits depend on each provider and
may change; check their current terms.

## Usage

```bash
clipfarmer farm video.mp4
```

The default selects three 20–60 second clips using the saved transcription
provider and the configured analysis provider. Add options to change the output
folder, number/duration of clips, model, or provider:

```bash
clipfarmer farm video.mp4 --clips 5 --min-seconds 25 --max-seconds 50 -o output
clipfarmer farm video.mp4 --provider anthropic --transcription local
clipfarmer farm video.mp4 --transcription groq
clipfarmer farm video.mp4 --transcription gemini
clipfarmer farm video.mp4 --model gpt-4o-mini
clipfarmer farm video.mp4 --transcription-model whisper-large-v3
clipfarmer farm --help
```

While processing, the terminal shows an animated status line that changes from
transcription and clip analysis to rendering each clip.

Saved setup models are used automatically. `farm --model` and
`farm --transcription-model` override them for that run only. Clips must be at
least 20 seconds; `--min-seconds` cannot be set below 20, even if an AI response
suggests a shorter segment.
If the AI returns invalid timestamps, ClipFarmer requests one corrected selection
before reporting an error. A clip that is less than five seconds short of the
minimum can be extended with up to five seconds of surrounding context; much
shorter suggestions are not padded.

View or change the saved settings from the config menu:

```bash
clipfarmer config
```

Choose **Info** to view both analysis and transcription settings, **Model** to
change the analysis model, **Provider** to switch between OpenAI and Anthropic,
or **Transcription** to choose OpenAI Whisper, Groq Whisper, Gemini Transcribe,
or local Whisper. ClipFarmer prompts for a provider key if one is not already
saved.

For Claude analysis, install its optional client and save its key:

```bash
python -m pip install '.[anthropic,local-transcription]'
clipfarmer setup --provider anthropic
```

Claude does not provide speech transcription through the text API, so this
setup uses local transcription. It downloads a Whisper model on first use.

You can also use local transcription with OpenAI analysis:

```bash
python -m pip install '.[openai,local-transcription]'
clipfarmer farm video.mp4 --transcription local
```

Outputs are written to `<video-name>_clips/` by default:

- `clip-01.mp4`, `clip-02.mp4`, … — portrait clips with audio
- `transcript.json` — timestamped speech
- `clip-plan.json` — chosen timestamps and AI explanations
- `summary.json` — output clip paths

With a hosted transcription provider, extracted audio chunks are sent to that
provider, and the resulting transcript is sent to the selected analysis
provider. With local transcription, only the transcript is sent for AI clip
analysis. This tool analyzes spoken content; it does not ask the AI provider to
inspect video frames.

## Publish to PyPI

The package is configured for Hatchling and uses the `clipfarmer` console
script. To publish an open-source release:

1. Pick a unique project name on PyPI and update `name` in `pyproject.toml` if
   needed. Add a license file and choose a license (for example MIT) before
   publishing.
2. Test the install in a clean virtual environment, build distributions and
   validate them:

   ```bash
   python -m pip install --upgrade build twine
   python -m build
   python -m twine check dist/*
   ```

3. Create a PyPI account, configure a PyPI API token, then upload:

   ```bash
   python -m twine upload dist/*
   ```

4. Users install it with `python -m pip install 'clipfarmer[openai]'`.

Do not commit API keys, passwords, or PyPI tokens. ClipFarmer stores setup keys
in the OS credential store, not in project files. PyPI publishing is a release
step; this repository change does not upload anything.
