import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from clipfarmer.hardware import AMF, CPU, NVENC, select_encoder
from clipfarmer.transcribe import transcribe_local


class HardwareTests(unittest.TestCase):
    @patch("clipfarmer.hardware.subprocess.run")
    def test_encoder_selection(self, run):
        self.assertEqual(select_encoder("cpu"), CPU)
        run.assert_not_called()
        self.assertEqual(select_encoder("nvidia"), NVENC)
        self.assertIn("h264_nvenc", run.call_args.args[0])
        with patch.object(Path, "glob", return_value=[]):
            self.assertEqual(select_encoder("amd"), AMF)
        run.side_effect = OSError()
        with patch("sys.stderr"):
            self.assertEqual(select_encoder("nvidia"), CPU)

    @patch("clipfarmer.hardware.subprocess.run")
    def test_amd_render_node(self, run):
        node = Path("/dev/dri/renderD129")
        with patch.object(Path, "glob", return_value=[node]), patch.object(
            Path, "read_text", return_value="0x1002\n"
        ):
            self.assertEqual(select_encoder("amd").name, "h264_vaapi")
        self.assertIn(str(node), run.call_args.args[0])

    def test_nvidia_cpu_retry(self):
        model = Mock()
        cpu = Mock()
        cpu.transcribe.return_value = ([SimpleNamespace(start=0, end=1, text="hello")], None)
        model.side_effect = [RuntimeError("no CUDA"), cpu]
        with patch.dict(sys.modules, faster_whisper=SimpleNamespace(WhisperModel=model)), patch("sys.stderr"):
            self.assertEqual(transcribe_local(Path("test.mp4"), "nvidia")[0].text, "hello")
        self.assertEqual([c.kwargs["device"] for c in model.call_args_list], ["cuda", "cpu"])

    def test_amd_local(self):
        torch = Mock()
        whisper = Mock()
        whisper.load_model.return_value.transcribe.return_value = {
            "segments": [{"start": 0, "end": 1, "text": "hello"}]
        }
        with patch.dict(sys.modules, torch=torch, whisper=whisper):
            self.assertEqual(transcribe_local(Path("test.mp4"), "amd")[0].text, "hello")
        whisper.load_model.assert_called_once_with("small", device="cuda")
