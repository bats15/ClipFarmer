from pathlib import Path
import sys
import tempfile
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

from clipfarmer.transcribe import (
    _gemini_word_annotations,
    _group_word_annotations,
    _timestamped_segments,
    transcribe_gemini,
    transcribe_groq,
)


class TranscriptionParsingTests(unittest.TestCase):
    def test_gemini_word_timestamps_become_timestamped_transcript_segments(self) -> None:
        response = SimpleNamespace(
            steps=[
                SimpleNamespace(
                    content=[
                        SimpleNamespace(
                            annotations=[
                                SimpleNamespace(
                                    type="word_info",
                                    start_offset="0.100s",
                                    end_offset="0.400s",
                                    text="Hello",
                                ),
                                SimpleNamespace(
                                    type="word_info",
                                    start_offset="0.500s",
                                    end_offset="1.000s",
                                    text="world.",
                                ),
                                SimpleNamespace(
                                    type="word_info",
                                    start_offset="2.000s",
                                    end_offset="2.400s",
                                    text="Another",
                                ),
                                SimpleNamespace(
                                    type="word_info",
                                    start_offset="2.500s",
                                    end_offset="2.900s",
                                    text="thought?",
                                ),
                            ]
                        )
                    ]
                )
            ]
        )

        words = _gemini_word_annotations(response)
        segments = _group_word_annotations(words, chunk_offset=600)

        self.assertEqual(len(segments), 2)
        self.assertEqual(segments[0].text, "Hello world.")
        self.assertAlmostEqual(segments[0].start, 600.1)
        self.assertAlmostEqual(segments[0].end, 601.0)
        self.assertEqual(segments[1].text, "Another thought?")
        self.assertAlmostEqual(segments[1].start, 602.0)

    def test_groq_segments_keep_chunk_offsets(self) -> None:
        segments = _timestamped_segments(
            [{"start": 2.0, "end": 3.5, "text": "A sentence."}],
            chunk_offset=600,
        )

        self.assertEqual(len(segments), 1)
        self.assertEqual((segments[0].start, segments[0].end), (602, 603.5))
        self.assertEqual(segments[0].text, "A sentence.")

    def test_groq_transcriber_uses_saved_model_and_timestamp_segments(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            audio_path = Path(temp_dir) / "audio-000.mp3"
            audio_path.write_bytes(b"audio")
            response = SimpleNamespace(
                segments=[SimpleNamespace(start=1.0, end=2.0, text="Hello there.")]
            )
            create = Mock(return_value=response)
            client = SimpleNamespace(
                audio=SimpleNamespace(transcriptions=SimpleNamespace(create=create))
            )
            groq_module = ModuleType("groq")
            groq_module.Groq = Mock(return_value=client)  # type: ignore[attr-defined]
            with (
                patch.dict(sys.modules, {"groq": groq_module}),
                patch("clipfarmer.transcribe.get_transcription_api_key", return_value="groq-key"),
                patch("clipfarmer.transcribe._extract_audio_chunks", return_value=[audio_path]),
            ):
                segments = transcribe_groq(
                    Path("video.mp4"),
                    Path(temp_dir),
                    model="whisper-large-v3",
                )

        self.assertEqual(segments[0].text, "Hello there.")
        self.assertEqual(create.call_args.kwargs["model"], "whisper-large-v3")
        self.assertEqual(create.call_args.kwargs["response_format"], "verbose_json")

    def test_gemini_transcriber_uploads_and_deletes_audio(self) -> None:
        audio_file = SimpleNamespace(
            name="files/audio-123",
            uri="https://generativelanguage.googleapis.com/files/audio-123",
            mime_type="audio/mpeg",
        )
        upload = Mock(return_value=audio_file)
        delete = Mock()
        response = SimpleNamespace(
            steps=[
                SimpleNamespace(
                    content=[
                        SimpleNamespace(
                            annotations=[
                                SimpleNamespace(
                                    type="word_info",
                                    start_offset="1.000s",
                                    end_offset="1.500s",
                                    text="Transcript.",
                                )
                            ]
                        )
                    ]
                )
            ]
        )
        create = Mock(return_value=response)
        client = SimpleNamespace(
            files=SimpleNamespace(upload=upload, delete=delete),
            interactions=SimpleNamespace(create=create),
        )
        genai_module = ModuleType("google.genai")
        genai_module.Client = Mock(return_value=client)  # type: ignore[attr-defined]
        google_module = ModuleType("google")
        google_module.genai = genai_module  # type: ignore[attr-defined]

        with (
            patch.dict(sys.modules, {"google": google_module, "google.genai": genai_module}),
            patch("clipfarmer.transcribe.get_transcription_api_key", return_value="gemini-key"),
            patch(
                "clipfarmer.transcribe._extract_audio_chunks",
                return_value=[Path("audio-000.mp3")],
            ),
        ):
            segments = transcribe_gemini(Path("video.mp4"), Path("work"), model="custom-gemini")

        self.assertEqual(segments[0].text, "Transcript.")
        self.assertEqual(segments[0].start, 1)
        self.assertEqual(create.call_args.kwargs["model"], "custom-gemini")
        self.assertEqual(
            create.call_args.kwargs["input"],
            [{
                "type": "audio",
                "uri": audio_file.uri,
                "mime_type": audio_file.mime_type,
            }],
        )
        self.assertEqual(delete.call_args.kwargs["name"], "files/audio-123")


if __name__ == "__main__":
    unittest.main()
