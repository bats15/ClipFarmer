import io
import unittest

from clipfarmer.progress import StatusLine


class StatusLineTests(unittest.TestCase):
    def test_non_interactive_stream_prints_stage_updates(self) -> None:
        output = io.StringIO()

        with StatusLine("Preparing video...", output) as status:
            status.update("Analyzing moments...")
            status.update("Making clip 1 of 3...")

        self.assertEqual(
            output.getvalue().splitlines(),
            ["Preparing video...", "Analyzing moments...", "Making clip 1 of 3..."],
        )


if __name__ == "__main__":
    unittest.main()
