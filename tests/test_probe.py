"""Frame rates reported by probe_asset on generated media."""

import subprocess
import tempfile
import unittest
from pathlib import Path

import avtensor


def probe_variable_rate_video(extension):
    # Keep 10 frames in the first second and 5 in the second.
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / f"video.{extension}"
        subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=s=64x64:r=10:d=2",
                "-vf",
                "select='lt(n,10)+mod(n,2)'",
                "-fps_mode",
                "vfr",
                "-c:v",
                "mpeg4",
                str(path),
            ],
            check=True,
            timeout=20,
        )
        return avtensor.probe_asset(str(path))["video_streams"][0]


class ProbeTests(unittest.TestCase):
    def test_average_can_differ_from_fps(self):
        stream = probe_variable_rate_video("mp4")
        self.assertEqual(stream["fps"], 10.0)
        self.assertEqual(stream["avg_frame_rate"], 7.5)

    def test_missing_average_is_not_guessed(self):
        stream = probe_variable_rate_video("nut")
        self.assertEqual(stream["fps"], 10.0)
        self.assertIsNone(stream["avg_frame_rate"])
