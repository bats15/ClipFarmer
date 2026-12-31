import json
import unittest
from unittest.mock import patch

from clipfarmer.analyze import _candidates, _metadata, _shortlist, select_clips
from clipfarmer.models import TranscriptSegment


class EditorialTests(unittest.TestCase):
    def test_dangling_words_and_false_stop(self):
        rows = [
            (0, 8, "We need precise"), (8, 9, "locations."),
            (9, 19, "That is the first idea."),
            (19, 29, "Who founded Correct."), (29.2, 34, "the institute."),
            (34, 49, "We finally got an answer."),
        ]
        windows = _candidates([TranscriptSegment(*r) for r in rows], 49, 20, 60)
        self.assertTrue(windows)
        self.assertFalse(any(w.start in (8, 29.2) or w.end in (8, 29) for w in windows))

    def test_shortlist_limit_and_spread(self):
        segments = [TranscriptSegment(i, i+5, f"Topic {i}.") for i in range(0, 900, 5)]
        windows = _shortlist(_candidates(segments, 900, 20, 60), 3)
        self.assertEqual(len(windows), 40)
        self.assertLess(windows[0].start, 60)
        self.assertGreater(windows[-1].end, 840)

    @patch("clipfarmer.analyze._request_completion")
    def test_metadata_sees_only_final_passage(self, api):
        passages = ["The cameras track precise locations.", "The institute studies distant stars."]
        segments = [TranscriptSegment(i*30, i*30+25, text) for i, text in enumerate(passages)]
        api.side_effect = [
            json.dumps({"clips": [{"id": "C2", "title": "Tesla"}, {"id": "C1"}]}),
            json.dumps(dict(title="Distant stars", description="The institute studies stars.",
                            evidence=passages[1])),
            json.dumps(dict(title="Tesla crash", description="Unrelated.", evidence=passages[0])),
        ]
        clips = select_clips(segments, 55, 2, 20, 30, "openai")
        prompts = [call.args[1] for call in api.call_args_list]
        choices = json.loads(prompts[0].split("Candidates:\n")[1])
        self.assertEqual(choices, [{"id": "C1", "speech": passages[0]},
                                   {"id": "C2", "speech": passages[1]}])
        self.assertEqual(prompts[1].split("Speech:\n")[1], passages[1])
        self.assertEqual(prompts[2].split("Speech:\n")[1], passages[0])
        self.assertEqual(clips[0].title, "Distant stars")
        self.assertEqual(clips[0].description, "The institute studies stars.")
        self.assertEqual(clips[1].description, passages[0])
        self.assertNotIn("Tesla", clips[1].title)

    @patch("clipfarmer.analyze._request_completion", side_effect=TimeoutError)
    def test_optional_metadata_failure(self, api):
        self.assertEqual(_metadata("openai", None, "A short passage.", "A short passage."),
                         ("A short passage.", "A short passage."))
