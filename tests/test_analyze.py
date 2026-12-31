import json
import unittest
from unittest.mock import patch

from clipfarmer.analyze import parse_suggestions, select_clips
from clipfarmer.errors import ClipFarmerError
from clipfarmer.models import TranscriptSegment


class ParseSuggestionsTests(unittest.TestCase):
    def test_accepts_valid_json_and_clips(self) -> None:
        content = """{"clips":[{"start":10,"end":35,"title":"A story","hook":"Listen","reason":"Clear payoff"}]}"""

        clips = parse_suggestions(content, 100, 1, 20, 60)

        self.assertEqual(clips[0].start, 10)
        self.assertEqual(clips[0].end, 35)
        self.assertEqual(clips[0].title, "A story")

    def test_rejects_out_of_range_or_too_short_clips(self) -> None:
        clips = [
            {"start": -1, "end": 25, "title": "Title", "hook": "Hook", "reason": "Reason"},
            {"start": 80, "end": 110, "title": "Title", "hook": "Hook", "reason": "Reason"},
            {"start": 10, "end": 15, "title": "Title", "hook": "Hook", "reason": "Reason"},
        ]
        for clip in clips:
            with self.subTest(clip=clip), self.assertRaisesRegex(ClipFarmerError, "falls outside"):
                parse_suggestions(json.dumps({"clips": [clip]}), 100, 1, 20, 60)

    def test_extends_near_minimum_clip_with_small_context_padding(self) -> None:
        content = json.dumps({
            "clips": [
                {
                    "start": 35.86,
                    "end": 51.66,
                    "title": "A story",
                    "hook": "Listen",
                    "reason": "A clear payoff",
                },
                {
                    "start": 462.90,
                    "end": 478.46,
                    "title": "Another story",
                    "hook": "Listen",
                    "reason": "A clear payoff",
                },
            ]
        })

        clips = parse_suggestions(content, 503, 2, 20, 60)

        self.assertAlmostEqual(clips[0].end - clips[0].start, 20.5)
        self.assertLess(clips[0].start, 35.86)
        self.assertGreater(clips[0].end, 51.66)
        self.assertAlmostEqual(clips[1].end - clips[1].start, 20.5)
        self.assertLess(clips[1].start, 462.90)
        self.assertGreater(clips[1].end, 478.46)

    def test_rejects_wrong_number_of_clips(self) -> None:
        content = """{"clips":[{"start":10,"end":35,"title":"A story","hook":"Listen","reason":"Payoff"}]}"""

        with self.assertRaisesRegex(ClipFarmerError, "requested 2"):
            parse_suggestions(content, 100, 2, 20, 60)


class SelectClipsTests(unittest.TestCase):
    @patch("clipfarmer.analyze._request_completion")
    def test_repairs_four_point_six_second_third_clip(self, request):
        request.return_value = json.dumps({"clips": [
            dict(start=a, end=b, title="Topic", hook="Hook", reason="Reason")
            for a, b in [(0, 25), (30, 55), (75.4, 80)]
        ]})
        segments = [TranscriptSegment(i, i + 5, f"Sentence {i}.") for i in range(0, 80, 5)]
        clips = select_clips(segments, 80, 3, 20, 60, "openai")
        self.assertEqual([(c.start, c.end) for c in clips], [(0, 25), (30, 55), (60, 80)])
        self.assertEqual(clips[2].hook, "Sentence 60.")
        self.assertEqual(request.call_count, 2)

    def test_recovery_respects_other_clips_and_silence(self):
        content = json.dumps({"clips": [
            dict(start=0, end=30, title="First", hook="Hook", reason="Reason"),
            dict(start=32, end=36, title="Second", hook="Hook", reason="Reason")
        ]})
        for spans in [[(20, 30), (30, 36), (36, 45)], [(30, 36), (46, 55)]]:
            with self.assertRaisesRegex(ClipFarmerError, "No continuous"):
                parse_suggestions(content, 60, 2, 20, 60, recovery_segments=[
                    TranscriptSegment(a, b, "Speech.") for a, b in spans
                ])


    @patch("clipfarmer.analyze._openai_completion")
    def test_retries_once_when_ai_returns_invalid_timestamps(self, completion) -> None:
        invalid = json.dumps({
            "clips": [{
                "start": 492.86,
                "end": 503.14,
                "title": "Invalid moment",
                "hook": "A hook",
                "reason": "A reason",
            }]
        })
        valid = json.dumps({
            "clips": [{
                "start": 470,
                "end": 495,
                "title": "Valid moment",
                "hook": "A hook",
                "reason": "A reason",
            }]
        })
        completion.side_effect = [invalid, valid]

        clips = select_clips(
            [TranscriptSegment(470, 495, "A complete thought.")],
            503,
            1,
            20,
            60,
            "openai",
            "gpt-4o-mini",
        )

        self.assertEqual((clips[0].start, clips[0].end), (470, 495))
        self.assertEqual(completion.call_count, 2)
        self.assertIn("failed timestamp validation", completion.call_args_list[1].args[0])

    @patch("clipfarmer.analyze._openai_completion")
    def test_reports_error_if_retry_also_returns_invalid_timestamps(self, completion) -> None:
        invalid = json.dumps({
            "clips": [{
                "start": 90,
                "end": 100,
                "title": "Too short",
                "hook": "A hook",
                "reason": "A reason",
            }]
        })
        completion.return_value = invalid

        with self.assertRaisesRegex(ClipFarmerError, "after one retry"):
            select_clips(
                [TranscriptSegment(95, 100, "Only five seconds of speech.")],
                100,
                1,
                20,
                60,
                "openai",
                "gpt-4o-mini",
            )

        self.assertEqual(completion.call_count, 2)


if __name__ == "__main__":
    unittest.main()
