import json
import sys
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np

from clipfarmer.analyze import select_clips
from clipfarmer.errors import ClipFarmerError
from clipfarmer.layout import DocumentTracker, compose
from clipfarmer.models import TranscriptSegment
from clipfarmer.transcribe import transcribe_gemini


class SelectionTests(unittest.TestCase):
    def setUp(self):
        self.segments = [TranscriptSegment(i, i + 5, f"Sentence {i}.") for i in range(0, 100, 5)]

    def select(self, rows, count=3, minimum=20, maximum=60):
        content = rows if isinstance(rows, str) else json.dumps({"clips": rows})
        with patch("clipfarmer.analyze._request_completion", return_value=content) as api:
            clips = select_clips(self.segments, 100, count, minimum, maximum, "openai")
        self.assertEqual(api.call_count, 1 + len(clips))
        self.assertEqual(len(clips), count)
        ordered = sorted(clips, key=lambda c: c.start)
        self.assertTrue(all(a.end <= b.start for a, b in zip(ordered, ordered[1:])))
        for c in clips:
            self.assertTrue(0 <= c.start < c.end <= 100)
            self.assertTrue(minimum <= c.end - c.start <= maximum)
            self.assertTrue(c.hook)
        return clips

    def test_legacy_invalid_third_boundary(self):
        clips = self.select([{"id":"C1","title":"First"}, {"id":"C2"},
                             {"start_id":1,"end_id":999}])
        self.assertNotEqual(clips[0].title, "First")
        self.assertEqual(clips[0].hook, "Sentence 0.")

    def test_malformed_json_and_bad_shapes(self):
        for response in ["not JSON", "{}", '{"clips":null}', [], [None, False, []]]:
            self.select(response)

    def test_invalid_ids_do_not_pick_arbitrary_titles(self):
        for value in [True, 1.2, -1, "C9999", None, {"id":1}]:
            clips = self.select([dict(id=value, title="Invalid")])
            self.assertNotIn("Invalid", [c.title for c in clips])

    def test_ranking_and_duplicate_ids(self):
        clips = self.select([dict(id="C1", title="First"), dict(id=1, title="Duplicate")])
        self.assertNotEqual(clips[0].title, "First")
        self.assertNotIn("Duplicate", [c.title for c in clips])

    def test_overlapping_and_incompatible_favorites(self):
        # Five clips fit only if the middle favorite is dropped.
        self.select([{"id":"C3"}, {"id":"C4"}], count=5)

    def test_exact_duration(self):
        self.select([], count=5, maximum=20)

    def test_brief_reaction_includes_context(self):
        self.segments = [TranscriptSegment(0, 1, "Wow."),
                         TranscriptSegment(1, 21, "Here is what happened.")]
        clip, = self.select([{"id":"C1","hook":"Made up"}], count=1)
        self.assertEqual(clip.hook, "Wow. Here is what happened.")

    def test_provider_error_surfaced(self):
        with patch("clipfarmer.analyze._request_completion", side_effect=ClipFarmerError("API key")):
            with self.assertRaisesRegex(ClipFarmerError, "API key"):
                select_clips(self.segments, 100, 3, 20, 60, "openai")


class LayoutTests(unittest.TestCase):
    def test_document_and_return_to_face(self):
        blank = np.zeros((720, 1280, 3), np.uint8)
        frame = blank.copy()
        for i in range(8):
            cv2.putText(frame, "Example of document text", (700, 200+i*32),
                        cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 255, 255), 1)
        tracker = DocumentTracker()
        tracker.update(frame)
        self.assertIsNotNone(tracker.box)
        output = compose(frame, tracker.box, 405, 720)
        self.assertTrue(output[300:].max() > 100)
        tracker.update(blank)
        self.assertIsNotNone(tracker.box)
        tracker.update(blank)
        self.assertIsNone(tracker.box)


class ParallelTests(unittest.TestCase):
    def test_gemini_order_and_cleanup(self):
        barrier = threading.Barrier(2, timeout=5)
        client = Mock()
        client.files.upload.side_effect = lambda file: Mock(uri=file, mime_type="audio/mpeg")
        def create(**kwargs):
            barrier.wait()
            return kwargs["input"][0]["uri"]
        client.interactions.create.side_effect = create
        google = Mock()
        google.genai.Client.return_value = client
        with (
            patch.dict(sys.modules, google=google),
            patch("clipfarmer.transcribe.get_transcription_api_key", return_value="test"),
            patch("clipfarmer.transcribe._extract_audio_chunks", return_value=[Path("a"), Path("b")]),
            patch("clipfarmer.transcribe._gemini_word_annotations", side_effect=lambda r: [(0, 1, r)]),
        ):
            result = transcribe_gemini(Path("in"), Path("work"))
        self.assertEqual([(s.start, s.text) for s in result], [(0, "a"), (600, "b")])
        self.assertEqual(client.files.delete.call_count, 2)
