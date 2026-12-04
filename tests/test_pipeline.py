import unittest
from pathlib import Path

from clipfarmer.errors import ClipFarmerError
from clipfarmer.pipeline import farm_video


class PipelineValidationTests(unittest.TestCase):
    def test_rejects_clip_minimum_below_twenty_seconds(self) -> None:
        with self.assertRaisesRegex(ClipFarmerError, "cannot be less than 20"):
            farm_video(
                Path("missing.mp4"),
                Path("output"),
                provider="openai",
                model=None,
                transcription="openai",
                count=3,
                min_seconds=1,
                max_seconds=60,
            )


if __name__ == "__main__":
    unittest.main()
