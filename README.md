# ClipFarmer CLI

ClipFarmer CLI turns a local long-form video into several short, vertical clips.
It transcribes speech, asks an AI provider to identify complete and engaging
moments, then uses MediaPipe face detection to follow the subject while cropping
to 9:16. FFmpeg encodes the clips and preserves their audio.

## Requirements

- Python 3.10 or newer
- FFmpeg and FFprobe installed and available on `PATH`
- An OpenAI API key, or an Anthropic API key for Claude clip analysis
- OpenCV/MediaPipe dependencies (installed by the package)

## Install from this source folder

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install '.[openai]'
```

On Windows, activate the environment with `.venv\Scripts\activate`.

Set the OpenAI key before running:

```bash
# macOS/Linux
export OPENAI_API_KEY="your-key"

# PowerShell
$env:OPENAI_API_KEY = "your-key"
```

## Usage

```bash
clipfarmer farm video.mp4
```

The default selects three 20–60 second clips using OpenAI transcription and
OpenAI clip analysis. Add options to change the output folder, number/duration
of clips, model, or provider:

```bash
clipfarmer farm video.mp4 --clips 5 --min-seconds 25 --max-seconds 50 -o output
clipfarmer farm video.mp4 --provider anthropic --transcription local
clipfarmer farm --help
```

For Claude analysis, install its optional client and set its key:

```bash
python -m pip install '.[anthropic]'
export ANTHROPIC_API_KEY="your-key"
```

Claude does not provide speech transcription through the text API. The example
uses local transcription, which requires the optional package and downloads a
Whisper model on first use:

```bash
python -m pip install '.[local-transcription]'
```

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

With OpenAI transcription, extracted audio chunks are sent to OpenAI, and the
resulting transcript is sent to the selected analysis provider. With local
transcription, only the transcript is sent for AI clip analysis. This tool
analyzes spoken content; it does not ask the AI provider to inspect video frames.

## Publish to PyPI

The package is configured for setuptools and uses the `clipfarmer` console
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

Do not commit API keys, passwords, or PyPI tokens. Keep keys in environment
variables or a local secrets manager. PyPI publishing is a release step; this
repository change does not upload anything.
