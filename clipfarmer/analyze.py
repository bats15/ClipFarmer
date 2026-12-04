import json
import os
from typing import Any

from .errors import ClipFarmerError
from .models import ClipSuggestion, TranscriptSegment


def select_clips(
    segments: list[TranscriptSegment],
    duration: float,
    count: int,
    min_seconds: int,
    max_seconds: int,
    provider: str,
    model: str | None = None,
) -> list[ClipSuggestion]:
    transcript = "\n".join(f"[{s.start:.2f}-{s.end:.2f}] {s.text}" for s in segments)
    prompt = f"""You are selecting compelling, self-contained short-form video moments.
Analyze the timestamped transcript and return exactly {count} distinct clip candidates.
Choose moments with a strong hook, a complete thought or story, useful insight, humor,
surprise, emotion, or a clear payoff. Do not select solely for loudness. Avoid starting
mid-sentence or ending before the thought finishes.
Each clip must be between {min_seconds} and {max_seconds} seconds and within the
{duration:.2f}-second source. Prefer clips that make sense without extra context.
Return only a JSON object with a "clips" array. Each item must have numeric "start"
and "end" seconds plus short string fields "title", "hook", and "reason".

Transcript:
{transcript}"""

    if provider == "openai":
        content = _openai_completion(prompt, model or "gpt-4o-mini")
    elif provider == "anthropic":
        content = _anthropic_completion(prompt, model or "claude-haiku-4-5-20251001")
    else:
        raise ClipFarmerError(f"Unsupported AI provider: {provider}")

    return parse_suggestions(content, duration, count, min_seconds, max_seconds)


def parse_suggestions(
    content: str,
    duration: float,
    count: int,
    min_seconds: int,
    max_seconds: int,
) -> list[ClipSuggestion]:
    try:
        data = json.loads(_json_object(content))
    except (json.JSONDecodeError, ValueError) as exc:
        raise ClipFarmerError(f"The AI provider returned invalid JSON: {exc}") from exc

    raw_clips = data.get("clips") if isinstance(data, dict) else None
    if not isinstance(raw_clips, list):
        raise ClipFarmerError('The AI response must contain a "clips" array.')

    suggestions: list[ClipSuggestion] = []
    for index, raw in enumerate(raw_clips):
        if not isinstance(raw, dict):
            raise ClipFarmerError(f"AI clip {index + 1} is not a JSON object.")
        start, end = raw.get("start"), raw.get("end")
        if (
            isinstance(start, bool) or isinstance(end, bool)
            or not isinstance(start, (int, float)) or not isinstance(end, (int, float))
        ):
            raise ClipFarmerError(f"AI clip {index + 1} has invalid start/end timestamps.")
        length = end - start
        if start < 0 or end > duration or length < min_seconds or length > max_seconds:
            raise ClipFarmerError(
                f"AI clip {index + 1} falls outside the video or requested duration "
                f"({start:.2f}s to {end:.2f}s). Try adjusting --min-seconds / --max-seconds."
            )
        suggestions.append(
            ClipSuggestion(
                start=float(start),
                end=float(end),
                title=_string_field(raw, "title", index),
                hook=_string_field(raw, "hook", index),
                reason=_string_field(raw, "reason", index),
            )
        )
    if len(suggestions) != count:
        raise ClipFarmerError(f"AI returned {len(suggestions)} clips; requested {count}. Please try again.")
    return suggestions


def _string_field(raw: dict[str, Any], name: str, index: int) -> str:
    value = raw.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ClipFarmerError(f"AI clip {index + 1} is missing the {name!r} field.")
    return value.strip()


def _json_object(content: str) -> str:
    start = content.find("{")
    end = content.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("No JSON object found")
    return content[start:end + 1]


def _openai_completion(prompt: str, model: str) -> str:
    try:
        from openai import OpenAI
    except ImportError as exc:
        raise ClipFarmerError(
            "OpenAI analysis requires the OpenAI extra. Install with: pip install 'clipfarmer[openai]'"
        ) from exc
    if not os.environ.get("OPENAI_API_KEY"):
        raise ClipFarmerError("Set OPENAI_API_KEY to use OpenAI clip analysis.")
    response = OpenAI().chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "Return valid JSON only, following the requested schema."},
            {"role": "user", "content": prompt},
        ],
        response_format={"type": "json_object"},
    )
    content = response.choices[0].message.content
    if not content:
        raise ClipFarmerError("OpenAI returned an empty clip analysis.")
    return content


def _anthropic_completion(prompt: str, model: str) -> str:
    try:
        import anthropic
    except ImportError as exc:
        raise ClipFarmerError(
            "Claude analysis requires the Anthropic extra. Install with: pip install 'clipfarmer[anthropic]'"
        ) from exc
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise ClipFarmerError("Set ANTHROPIC_API_KEY to use Claude clip analysis.")
    response = anthropic.Anthropic().messages.create(
        model=model,
        max_tokens=4096,
        messages=[{"role": "user", "content": prompt}],
    )
    text_blocks = [block.text for block in response.content if getattr(block, "type", None) == "text"]
    if not text_blocks:
        raise ClipFarmerError("Claude returned an empty clip analysis.")
    return "\n".join(text_blocks)
