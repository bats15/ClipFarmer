"""Optional offline regression using a local transcript, without committing user data."""
import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from clipfarmer.analyze import select_clips
from clipfarmer.models import TranscriptSegment


@unittest.skipUnless(os.environ.get("CLIPFARMER_TEST_TRANSCRIPT"), "requires a long transcript")
class TranscriptReplay(unittest.TestCase):
    def test_invalid_ranking_still_produces_three_distinct_clips(self):
        rows = json.loads(Path(os.environ["CLIPFARMER_TEST_TRANSCRIPT"]).read_text())
        segments = [TranscriptSegment(**row) for row in rows]
        for response in ["broken", '{"clips":[{"id":"C1"},{"id":"C1"},{"id":"C999999"}]}',
                         '{"clips":[{"start_id":1,"end_id":321}]}']:
            with self.subTest(response=response), patch(
                "clipfarmer.analyze._request_completion", return_value=response
            ) as api:
                clips = select_clips(segments, segments[-1].end, 3, 20, 60, "openai")
                self.assertEqual(api.call_count, 1 + len(clips))
                self.assertEqual(len(clips), 3)
                ordered = sorted(clips, key=lambda c: c.start)
                self.assertTrue(all(a.end <= b.start for a, b in zip(ordered, ordered[1:])))
                for clip in clips:
                    self.assertTrue(20 <= clip.end - clip.start <= 60)
                    self.assertIn(clip.start, {s.start for s in segments})
                    self.assertIn(clip.end, {s.end for s in segments})

    def test_shortlist_on_cached_footage(self):
        from clipfarmer.analyze import _candidates, _shortlist
        rows = json.loads(Path(os.environ["CLIPFARMER_TEST_TRANSCRIPT"]).read_text())
        segments = [TranscriptSegment(**row) for row in rows]
        windows = _shortlist(_candidates(segments, segments[-1].end, 20, 60), 3)
        self.assertLessEqual(len(windows), 40)
        if len(rows) == 321 and rows[-1]["end"] == 940.8:
            self.assertFalse({198, 252.2, 521.8} & {w.start for w in windows})
            self.assertFalse({272.2, 544.7} & {w.end for w in windows})
