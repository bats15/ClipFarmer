import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from clipfarmer import hardware, pipeline, render
from clipfarmer.cli import build_parser
from clipfarmer.errors import ClipFarmerError
from clipfarmer.models import ClipSuggestion, TranscriptSegment


class PerformanceTests(unittest.TestCase):
    def test_flags(self):
        args = build_parser().parse_args([
            "farm", "test.mp4", "--device", "auto", "--face-interval", "1", "--refresh-transcript"
        ])
        self.assertEqual(args.face_interval, 1)
        self.assertTrue(args.refresh_transcript)

    def test_auto_encoding(self):
        with patch("clipfarmer.hardware.subprocess.run") as probe:
            self.assertEqual(hardware.select_encoder("auto"), hardware.NVENC)
            probe.side_effect = [OSError(), None]
            self.assertTrue(hardware.select_encoder("auto").name in {"h264_vaapi", "h264_amf"})
            probe.side_effect = OSError()
            self.assertEqual(hardware.select_encoder("auto"), hardware.CPU)

    def test_auto_speech(self):
        cuda, torch = Mock(), Mock()
        cuda.get_supported_compute_types.return_value = {"float16"}
        with patch.dict("sys.modules", ctranslate2=cuda, torch=torch, whisper=Mock()):
            self.assertEqual(hardware.speech_device("auto"), "nvidia")
            cuda.get_cuda_device_count.return_value = 0
            self.assertEqual(hardware.speech_device("auto"), "amd")
            torch.version.hip = None
            self.assertEqual(hardware.speech_device("auto"), "cpu")

    def test_cache_reuse_refresh_and_invalidations(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(pipeline, "video_duration", return_value=60),
            patch.object(pipeline, "transcribe_openai", return_value=[TranscriptSegment(0, 1, "hello")]) as api,
            patch.object(pipeline, "select_clips", return_value=[]) as analyze,
        ):
            directory = Path(tmp)
            video = directory / "input.mp4"
            video.write_bytes(b"a")

            def run(**options):
                pipeline.farm_video(video, directory, provider="openai", model=None,
                                    transcription="openai", count=1, min_seconds=20,
                                    max_seconds=60, device="cpu", **options)

            run()
            run(face_interval=1)
            self.assertEqual(api.call_count, 1)
            self.assertEqual(analyze.call_count, 2)
            run(refresh_transcript=True)
            video.write_bytes(b"b")
            run()
            (directory / "transcript.json").write_text("[]")
            run()
            run(transcription_model="other")
            self.assertEqual(api.call_count, 5)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "requires FFmpeg")
    def test_stream_silent_video_and_protect_existing_output(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(render, "_create_face_detector") as create:
            video = Path(tmp) / "input.mp4"
            output = Path(tmp) / "clip.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                            "color=size=160x90:rate=10:duration=1", "-c:v", "mpeg4", str(video)], check=True)
            detector = create.return_value
            detector.detect_for_video.return_value.detections = []
            clip = ClipSuggestion(0, 1, "", "", "")
            render.render_clip(video, output, clip, 1)
            self.assertEqual(detector.detect_for_video.call_count, 2)
            info = subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(output)])
            stream, = json.loads(info)["streams"]
            self.assertEqual((stream["width"], stream["height"], stream["nb_frames"]), (1080, 1920, "10"))
            original = output.read_bytes()
            with self.assertRaises(ClipFarmerError):
                render.render_clip(video, output, clip, 1, encoder=hardware.Encoder("invalid_encoder", ()))
            self.assertEqual(output.read_bytes(), original)
            self.assertEqual(set(Path(tmp).iterdir()), {video, output})
