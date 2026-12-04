import argparse
import os
import sys
from pathlib import Path

from . import __version__
from .errors import ClipFarmerError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="clipfarmer",
        description="Turn long videos into AI-selected, face-tracked vertical clips.",
        epilog="API keys are read from OPENAI_API_KEY or ANTHROPIC_API_KEY environment variables.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    farm = commands.add_parser("farm", help="Transcribe, find strong moments, and render clips.")
    farm.add_argument("video", type=Path, help="Path to a local video file.")
    farm.add_argument("-o", "--output", type=Path, help="Output folder (default: <video>_clips).")
    farm.add_argument("--provider", choices=("openai", "anthropic"), default="openai")
    farm.add_argument("--model", help="Override the default analysis model for the chosen provider.")
    farm.add_argument(
        "--transcription", choices=("openai", "local"), default="openai",
        help="Use OpenAI Whisper (default) or local faster-whisper transcription.",
    )
    farm.add_argument("--clips", type=int, default=3, help="Number of clips to select (default: 3).")
    farm.add_argument("--min-seconds", type=int, default=20, help="Minimum clip duration (default: 20).")
    farm.add_argument("--max-seconds", type=int, default=60, help="Maximum clip duration (default: 60).")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.command != "farm":
        parser.error("Choose a supported command.")

    video_path = args.video.expanduser().resolve()
    output_dir = args.output.expanduser().resolve() if args.output else video_path.with_name(f"{video_path.stem}_clips")
    if args.provider == "openai" and not os.environ.get("OPENAI_API_KEY"):
        parser.error("Set OPENAI_API_KEY before using --provider openai.")
    if args.provider == "anthropic" and not os.environ.get("ANTHROPIC_API_KEY"):
        parser.error("Set ANTHROPIC_API_KEY before using --provider anthropic.")
    if args.transcription == "openai" and not os.environ.get("OPENAI_API_KEY"):
        parser.error("OpenAI transcription requires OPENAI_API_KEY; use --transcription local otherwise.")

    try:
        from .pipeline import farm_video, write_summary

        print(f"Analyzing {video_path}")
        outputs = farm_video(
            video_path,
            output_dir,
            provider=args.provider,
            model=args.model,
            transcription=args.transcription,
            count=args.clips,
            min_seconds=args.min_seconds,
            max_seconds=args.max_seconds,
        )
        write_summary(outputs, output_dir)
    except (ClipFarmerError, OSError) as exc:
        print(f"clipfarmer: error: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    print("\nFinished. Clips:")
    for output in outputs:
        print(f"  {output}")


if __name__ == "__main__":
    main()
