from dataclasses import dataclass


@dataclass(frozen=True)
class TranscriptSegment:
    start: float
    end: float
    text: str


@dataclass(frozen=True)
class ClipSuggestion:
    start: float
    end: float
    title: str
    hook: str
    reason: str
    description: str = ""

