import argparse
import getpass
import os
import sys
from pathlib import Path

from . import __version__
from .credentials import (
    DEVICES, get_device, set_device,
    DEFAULT_MODELS,
    DEFAULT_TRANSCRIPTION_MODELS,
    TRANSCRIPTION_PROVIDERS,
    configure_api_key,
    configure_transcription_api_key,
    get_analysis_model,
    get_default_transcription_provider,
    get_api_key,
    get_default_provider,
    get_transcription_api_key,
    get_transcription_model,
    set_analysis_model,
    set_default_provider,
    set_default_transcription_provider,
    set_transcription_model,
)
from .errors import ClipFarmerError
from .progress import StatusLine

PROVIDER_LABELS = {"openai": "OpenAI", "anthropic": "Anthropic"}
TRANSCRIPTION_PROVIDER_LABELS = {
    "openai": "OpenAI Whisper",
    "groq": "Groq Whisper API",
    "gemini": "Gemini Transcribe",
    "local": "Local Whisper",
}
TRANSCRIPTION_MODEL_OPTIONS = {
    "openai": ("whisper-1",),
    "groq": ("whisper-large-v3-turbo", "whisper-large-v3"),
    "gemini": ("gemini-3.5-transcribe",),
}
MODEL_OPTIONS = {
    "openai": ("gpt-4o-mini", "gpt-4o", "gpt-4.1-mini", "gpt-4.1"),
    "anthropic": (
        "claude-haiku-4-5-20251001",
        "claude-sonnet-4-5-20250929",
        "claude-opus-4-1-20250805",
    ),
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="clipfarmer",
        description="Turn long videos into AI-selected, face-tracked vertical clips.",
        epilog="Run `clipfarmer setup` once to save an API key in your system credential store.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    doctor = commands.add_parser("doctor", help="Check hardware and benchmark encoding without API keys.")
    doctor.add_argument("--audio", type=Path, help="Test local Whisper on a short speech file (may download models).")

    setup = commands.add_parser("setup", help="Save an AI provider API key securely for future runs.")
    setup.add_argument("--device", choices=DEVICES, help="Preferred hardware for encoding and local speech.")
    setup.add_argument("--provider", choices=("openai", "anthropic"), default="openai")
    setup.add_argument("--model", help="Analysis model ID (prompted if omitted).")
    setup.add_argument("--transcription-provider", choices=TRANSCRIPTION_PROVIDERS)
    setup.add_argument("--transcription-model", help="Transcription model ID (prompted if omitted).")

    config = commands.add_parser("config", help="View or change saved provider and model settings.")
    config_commands = config.add_subparsers(dest="config_action")
    config_commands.add_parser("info", help="Show the active provider and analysis model.")
    config_commands.add_parser("model", help="Choose the analysis model.")
    config_commands.add_parser("provider", help="Choose the AI provider.")
    config_commands.add_parser("transcription", help="Choose transcription provider and model.")

    config_commands.add_parser("device", help="Change preferred hardware.")
    farm = commands.add_parser("farm", help="Transcribe, find strong moments, and render clips.")
    farm.add_argument("--gemini-workers", type=int, choices=(1, 2), default=2,
                      help="Concurrent Gemini audio requests (default 2).")
    farm.add_argument("--layout", choices=("auto", "face", "fit"), default="auto",
                      help="Detect text panels, track faces only, or fit the full frame.")
    farm.add_argument("--face-interval", type=int, default=5, help="Detect faces every N frames (default 5).")
    farm.add_argument("--refresh-transcript", action="store_true", help="Replace the cached transcript.")
    farm.add_argument("--device", choices=DEVICES, help="Override hardware for this run.")
    farm.add_argument("video", type=Path, help="Path to a local video file.")
    farm.add_argument("-o", "--output", type=Path, help="Output folder (default: <video>_clips).")
    farm.add_argument("--provider", choices=("openai", "anthropic"))
    farm.add_argument("--model", help="Override the saved analysis model for this run.")
    farm.add_argument(
        "--transcription",
        choices=TRANSCRIPTION_PROVIDERS,
        help="Override the saved transcription provider for this run.",
    )
    farm.add_argument("--transcription-model", help="Override the saved transcription model for this run.")
    farm.add_argument("--clips", type=int, default=3, help="Number of clips to select (default: 3).")
    farm.add_argument(
        "--min-seconds",
        type=int,
        default=20,
        help="Minimum clip duration (must be at least 20 seconds; default: 20).",
    )
    farm.add_argument("--max-seconds", type=int, default=60, help="Maximum clip duration (default: 60).")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    try:
        if args.command == "doctor":
            from .doctor import diagnose

            diagnose(args.audio)
            return

        if args.command == "setup":
            provider_name = PROVIDER_LABELS[args.provider]
            api_key = getpass.getpass(f"Enter your {provider_name} API key: ")
            model = args.model
            if model is None:
                model = _prompt_model(args.provider)
            configure_api_key(args.provider, api_key, model)
            transcription_provider = (
                args.transcription_provider or _prompt_transcription_provider()
            )
            _configure_transcription(
                transcription_provider,
                args.transcription_model,
            )
            _configure_device(args.device)
            print(f"Saved {provider_name} credentials, analysis model, and transcription settings.")
            return

        if args.command == "config":
            action = args.config_action or _show_config_menu()
            if action == "info":
                _show_config()
            elif action == "device":
                _configure_device()
            elif action == "model":
                _change_model()
            elif action == "provider":
                _change_provider()
            elif action == "transcription":
                _change_transcription()
            return

        if args.provider:
            provider = args.provider
        elif os.environ.get("OPENAI_API_KEY"):
            provider = "openai"
        elif os.environ.get("ANTHROPIC_API_KEY"):
            provider = "anthropic"
        else:
            provider = get_default_provider() or "openai"

        provider_key = get_api_key(provider)
        if not provider_key:
            raise ClipFarmerError(
                f"No {PROVIDER_LABELS[provider]} API key configured. Run `clipfarmer setup` "
                f"or `clipfarmer setup --provider {provider}`."
            )

        model = args.model or get_analysis_model(provider)
        transcription = args.transcription or get_default_transcription_provider()
        transcription_model = args.transcription_model
        if transcription == "local" and transcription_model:
            raise ClipFarmerError("Local transcription does not support --transcription-model.")
        if transcription != "local" and transcription_model is None:
            transcription_model = get_transcription_model(transcription)

        video_path = args.video.expanduser().resolve()
        output_dir = (
            args.output.expanduser().resolve()
            if args.output
            else video_path.with_name(f"{video_path.stem}_clips")
        )
        from .pipeline import farm_video, write_summary

        with StatusLine(f"Preparing {video_path.name}...") as status:
            outputs = farm_video(
                video_path,
                output_dir,
                provider=provider,
                model=model,
                transcription=transcription,
                count=args.clips,
                min_seconds=args.min_seconds,
                max_seconds=args.max_seconds,
                progress=status.update,
                device=args.device or get_device(),
                face_interval=args.face_interval,
                layout=args.layout,
                gemini_workers=args.gemini_workers,
                refresh_transcript=args.refresh_transcript,
                transcription_model=transcription_model,
            )
            status.update("Saving clip results...")
            write_summary(outputs, output_dir)
    except (ClipFarmerError, OSError) as exc:
        print(f"clipfarmer: error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    print("\n✓ Finished. Clips:")
    for output in outputs:
        print(f"  {output}")


def _configured_provider() -> str:
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic"
    return get_default_provider() or "openai"


def _show_config_menu() -> str:
    actions = ("info", "model", "provider", "transcription", "device")
    print("ClipFarmer configuration")
    for index, action in enumerate(actions, start=1):
        print(f"{index}. {action.title()}")
    choice = _read_choice("Select a command: ", 1, len(actions))
    return actions[choice - 1]


def _configure_device(device: str | None = None) -> None:
    from .hardware import select_encoder

    if device is None:
        default = DEVICES.index(get_device()) + 1
        print("Hardware for H.264 encoding and local Whisper")
        print("1. CPU\n2. NVIDIA (NVENC / CUDA)\n3. AMD (VAAPI or AMF / ROCm)\n4. Auto (NVIDIA, AMD, then CPU)")
        try:
            choice = _read_choice(f"Select device [{default}]: ", 1, len(DEVICES), default)
        except EOFError:
            choice = default
        device = DEVICES[choice - 1]
    encoder = select_encoder(device)
    set_device(device)
    print(f"Saved device: {device.upper()}. Available encoder: {encoder.name}.")


def _show_config() -> None:
    print(f"Preferred device: {get_device().upper()}")
    provider = _configured_provider()
    model = get_analysis_model(provider)
    key_saved = get_api_key(provider) is not None
    transcription_provider = get_default_transcription_provider()
    transcription_model = get_transcription_model(transcription_provider)
    transcription_key = get_transcription_api_key(transcription_provider)
    print(f"Provider: {PROVIDER_LABELS[provider]}")
    print(f"Analysis model: {model}")
    print(f"API key: {'configured' if key_saved else 'not configured'}")
    print(f"Transcription provider: {TRANSCRIPTION_PROVIDER_LABELS[transcription_provider]}")
    print(f"Transcription model: {transcription_model}")
    key_status = "not required" if transcription_provider == "local" else (
        "configured" if transcription_key else "not configured"
    )
    print(f"Transcription API key: {key_status}")


def _change_model() -> None:
    provider = _configured_provider()
    current_model = get_analysis_model(provider)
    options = MODEL_OPTIONS[provider]
    print(f"Models for {PROVIDER_LABELS[provider]} (current: {current_model})")
    for index, model in enumerate(options, start=1):
        current_marker = " (current)" if model == current_model else ""
        default_marker = " (default)" if model == DEFAULT_MODELS[provider] else ""
        print(f"{index}. {model}{default_marker}{current_marker}")
    print(f"{len(options) + 1}. Enter a custom model ID")
    print("0. Keep current model")
    choice = _read_choice("Select a model: ", 0, len(options) + 1)
    if choice == 0:
        return
    if choice == len(options) + 1:
        model = input("Enter model ID: ").strip()
    else:
        model = options[choice - 1]
    set_analysis_model(provider, model)
    print(f"Saved {PROVIDER_LABELS[provider]} model: {model}")


def _change_provider() -> None:
    current_provider = _configured_provider()
    print(f"Current provider: {PROVIDER_LABELS[current_provider]}")
    for index, provider in enumerate(("openai", "anthropic"), start=1):
        key_status = "key saved" if get_api_key(provider) else "key not set"
        current_marker = " (current)" if provider == current_provider else ""
        print(f"{index}. {PROVIDER_LABELS[provider]} ({key_status}){current_marker}")
    choice = _read_choice("Select a provider: ", 1, 2)
    provider = ("openai", "anthropic")[choice - 1]
    if provider == current_provider:
        print(f"{PROVIDER_LABELS[provider]} is already selected.")
        return

    api_key = get_api_key(provider)
    if not api_key:
        provider_name = PROVIDER_LABELS[provider]
        api_key = getpass.getpass(f"Enter your {provider_name} API key: ")
        configure_api_key(provider, api_key, _prompt_model(provider))
    else:
        set_default_provider(provider)
    print(f"Active provider set to {PROVIDER_LABELS[provider]}.")


def _change_transcription() -> None:
    provider = _prompt_transcription_provider()
    _configure_transcription(provider, None)
    print(f"Transcription set to {TRANSCRIPTION_PROVIDER_LABELS[provider]}.")


def _prompt_transcription_provider() -> str:
    providers = TRANSCRIPTION_PROVIDERS
    current_provider = get_default_transcription_provider()
    print(f"Transcription providers (current: {TRANSCRIPTION_PROVIDER_LABELS[current_provider]})")
    for index, provider in enumerate(providers, start=1):
        key_status = (
            "key not required"
            if provider == "local"
            else "key configured" if get_transcription_api_key(provider) else "key not set"
        )
        current_marker = " (current)" if provider == current_provider else ""
        print(
            f"{index}. {TRANSCRIPTION_PROVIDER_LABELS[provider]} "
            f"({key_status}){current_marker}"
        )
    default_choice = providers.index(current_provider) + 1
    choice = _read_choice(
        "Select a transcription provider: ",
        1,
        len(providers),
        default=default_choice,
    )
    return providers[choice - 1]


def _configure_transcription(provider: str, model: str | None) -> None:
    if provider not in TRANSCRIPTION_PROVIDERS:
        raise ClipFarmerError(f"Unsupported transcription provider: {provider}")
    if provider == "local":
        if model:
            raise ClipFarmerError("Local transcription does not use a remote model ID.")
    else:
        if not get_transcription_api_key(provider):
            api_key = getpass.getpass(
                f"Enter your {TRANSCRIPTION_PROVIDER_LABELS[provider]} API key: "
            )
            configure_transcription_api_key(provider, api_key)
        selected_model = model or _prompt_transcription_model(provider)
        set_transcription_model(provider, selected_model)
    set_default_transcription_provider(provider)


def _prompt_transcription_model(provider: str) -> str:
    current_model = get_transcription_model(provider)
    options = TRANSCRIPTION_MODEL_OPTIONS[provider]
    print(f"Models for {TRANSCRIPTION_PROVIDER_LABELS[provider]} (current: {current_model})")
    for index, option in enumerate(options, start=1):
        current_marker = " (current)" if option == current_model else ""
        default_marker = (
            " (default)" if option == DEFAULT_TRANSCRIPTION_MODELS[provider] else ""
        )
        print(f"{index}. {option}{default_marker}{current_marker}")
    custom_choice = len(options) + 1
    print(f"{custom_choice}. Enter a custom model ID")
    choice = _read_choice(
        "Select a transcription model (0 keeps current): ",
        0,
        custom_choice,
        default=0,
    )
    if choice == 0:
        return current_model
    if choice == custom_choice:
        model = input("Enter model ID: ").strip()
        if not model:
            raise ClipFarmerError("The transcription model cannot be empty.")
        return model
    return options[choice - 1]


def _prompt_model(provider: str) -> str:
    return input(f"Analysis model [{DEFAULT_MODELS[provider]}]: ").strip() or DEFAULT_MODELS[provider]


def _read_choice(
    prompt: str,
    minimum: int,
    maximum: int,
    default: int | None = None,
) -> int:
    while True:
        choice = input(prompt).strip()
        if not choice and default is not None:
            return default
        if choice.isdigit() and minimum <= int(choice) <= maximum:
            return int(choice)
        print(f"Enter a number from {minimum} to {maximum}.")


if __name__ == "__main__":
    main()
