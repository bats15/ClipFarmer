import json
import unittest

from clipfarmer.analyze import parse_suggestions
from clipfarmer.errors import ClipFarmerError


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

    def test_rejects_wrong_number_of_clips(self) -> None:
        content = """{"clips":[{"start":10,"end":35,"title":"A story","hook":"Listen","reason":"Payoff"}]}"""

        with self.assertRaisesRegex(ClipFarmerError, "requested 2"):
            parse_suggestions(content, 100, 2, 20, 60)

if __name__ == "__main__":
    unittest.main()
