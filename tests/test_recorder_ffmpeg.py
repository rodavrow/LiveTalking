"""The recorder against a real ffmpeg: skipped where ffmpeg is not installed."""
import json
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

from utils import recorder

FPS = 25
HALF = 16000 // FPS // 2


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "needs ffmpeg")
class FfmpegRecordingTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir, True)

    def record(self, seconds, width=250, height=180):
        store = recorder.RecordingStore(self.dir, recorder.FfmpegCodec("x264"), fps=FPS)
        rec = store.start("s1")
        tone = (np.sin(np.arange(HALF) / 5) * 8000).astype(np.int16)
        for i in range(int(seconds * FPS)):
            image = np.full((height, width, 3), i % 256, dtype=np.uint8)
            userdata = {"status": "start", "reply_id": "r1"} if i == FPS else {}
            rec.push(image, [(tone, userdata, True), (tone, {}, True)])
        rec.finish()
        self.assertTrue(rec.wait(60), "recording did not finish")
        return rec

    def probe(self, path):
        out = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format",
                              "-of", "json", path], capture_output=True, check=True)
        return json.loads(out.stdout)

    def test_file_has_one_h264_and_one_aac_stream(self):
        rec = self.record(3)

        streams = self.probe(rec.file_path)["streams"]

        self.assertEqual(sorted(s["codec_name"] for s in streams), ["aac", "h264"])

    def test_video_and_audio_last_as_long_as_the_frames_pushed(self):
        rec = self.record(3)

        streams = {s["codec_type"]: s for s in self.probe(rec.file_path)["streams"]}

        self.assertAlmostEqual(float(streams["video"]["duration"]), 3.0, delta=0.05)
        self.assertAlmostEqual(float(streams["audio"]["duration"]), 3.0, delta=0.1)

    def test_odd_frame_size_is_cropped_to_even(self):
        rec = self.record(1, width=251, height=181)

        video = next(s for s in self.probe(rec.file_path)["streams"]
                     if s["codec_type"] == "video")

        self.assertEqual((video["width"], video["height"]), (250, 180))

    def test_ready_with_cue(self):
        info = self.record(2).info()

        self.assertEqual(info["state"], "ready")
        self.assertEqual(info["cues"][0]["reply_id"], "r1")
        self.assertEqual(info["cues"][0]["start"], 1.0)


@unittest.skipUnless(shutil.which("ffmpeg"), "needs ffmpeg")
class ProbeTest(unittest.TestCase):
    def test_libx264_probes_true(self):
        self.assertTrue(recorder.probe_encoder("libx264"))

    def test_unknown_encoder_probes_false(self):
        self.assertFalse(recorder.probe_encoder("no_such_encoder"))


if __name__ == "__main__":
    unittest.main()
