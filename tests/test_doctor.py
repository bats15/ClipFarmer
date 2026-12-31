import subprocess
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from clipfarmer import doctor
from clipfarmer.cli import main
from clipfarmer.errors import ClipFarmerError


class DoctorTests(unittest.TestCase):
    @patch("clipfarmer.doctor.diagnose")
    def test_command(self, diagnose):
        with patch("sys.argv", ["clipfarmer", "doctor", "--audio", "speech.wav"]):
            main()
        diagnose.assert_called_once_with(Path("speech.wav"))

    def test_compare_and_fallback(self):
        failure = subprocess.CalledProcessError(1, "ffmpeg", stderr="no driver")
        with (
            patch("clipfarmer.doctor.benchmark", side_effect=[30, 90, failure]),
            patch("clipfarmer.doctor.candidates", return_value=[doctor.CPU]),
            redirect_stdout(StringIO()) as output,
        ):
            doctor.check_encoding()
        self.assertIn("3.00x CPU", output.getvalue())
        self.assertIn("AMD fallback: CPU encoding verified", output.getvalue())

    def test_missing_ffmpeg(self):
        with patch("clipfarmer.doctor.benchmark", side_effect=FileNotFoundError), redirect_stdout(StringIO()):
            with self.assertRaisesRegex(ClipFarmerError, "FFmpeg"):
                doctor.check_encoding()

    def test_gpu_failure_is_not_hidden_by_cpu(self):
        with (
            patch("clipfarmer.doctor._faster_whisper", side_effect=[[1], RuntimeError("no CUDA")]),
            patch("clipfarmer.doctor._transcribe_rocm", return_value=[1]),
            redirect_stdout(StringIO()) as output,
        ):
            doctor.check_speech(Path("speech.wav"))
        self.assertIn("CPU: transcribed 1", output.getvalue())
        self.assertIn("NVIDIA unavailable: no CUDA", output.getvalue())
        self.assertIn("AMD: transcribed 1", output.getvalue())
