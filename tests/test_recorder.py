"""Session recorder: bounded queue, gap padding, cues, finishing off the caller's thread, store."""
import json
import os
import shutil
import tempfile
import threading
import unittest
from unittest import mock

import numpy as np

from utils import recorder

FPS = 25
SAMPLES = 16000 // FPS          # audio samples per video frame
PCM_BYTES = SAMPLES * 2         # s16le mono


def frame(value=0, h=4, w=6):
    return np.full((h, w, 3), value, dtype=np.uint8)


def speech(userdata=None, value=1):
    """One 20 ms speech chunk, as process_frames hands it on."""
    return (np.full(SAMPLES // 2, value, dtype=np.int16), userdata or {}, True)


def silence(userdata=None):
    return (np.zeros(SAMPLES // 2, dtype=np.int16), userdata or {}, False)


class FakeEncoder:
    def __init__(self, path, width, height, gate=None, fail_on_write=False):
        self.path = path
        self.size = (width, height)
        self.frames = []
        self.gate = gate
        self.fail_on_write = fail_on_write

    def write(self, data):
        if self.gate is not None:
            self.gate.wait()
        if self.fail_on_write:
            raise BrokenPipeError("encoder went away")
        self.frames.append(data)

    def close(self):
        with open(self.path, "wb") as f:
            f.write(b"".join(self.frames))


class FakeCodec:
    """Stands in for ffmpeg: keeps what was written, 'muxes' by copying the video file."""

    def __init__(self, gate=None, fail_on_write=False, fail_mux=False):
        self.encoders = []
        self.gate = gate
        self.fail_on_write = fail_on_write
        self.fail_mux = fail_mux
        self.muxed = []

    def open_video(self, path, width, height, fps):
        enc = FakeEncoder(path, width, height, self.gate, self.fail_on_write)
        self.encoders.append(enc)
        return enc

    def mux(self, video_path, wav_path, out_path):
        if self.fail_mux:
            raise recorder.EncoderError("mux failed: boom")
        self.muxed.append((video_path, wav_path, out_path))
        shutil.copyfile(video_path, out_path)


class Clock:
    def __init__(self, now=1_000_000.0):
        self.now = now

    def __call__(self):
        return self.now


class RecorderTestCase(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.clock = Clock()

    def make_store(self, codec=None, **kwargs):
        self.codec = codec or FakeCodec()
        kwargs.setdefault("fps", FPS)
        kwargs.setdefault("clock", self.clock)
        return recorder.RecordingStore(self.dir, self.codec, **kwargs)

    def finished(self, rec):
        rec.finish()
        self.assertTrue(rec.wait(5), "recording did not finish")
        return rec.info()


class RecordingTest(RecorderTestCase):
    def test_new_recording_is_recording(self):
        rec = self.make_store().start("s1")

        self.assertEqual(rec.info()["state"], "recording")

    def test_recording_ids_are_32_hex_chars_and_unique(self):
        store = self.make_store()

        ids = {store.start(f"s{i}").id for i in range(5)}

        self.assertEqual(len(ids), 5)
        self.assertTrue(all(recorder.valid_recording_id(i) for i in ids))

    def test_finished_recording_is_ready_with_its_size_and_length(self):
        rec = self.make_store().start("s1")
        for _ in range(50):
            rec.push(frame(h=4, w=6), [silence(), silence()])

        info = self.finished(rec)

        self.assertEqual((info["state"], info["width"], info["height"], info["seconds"]),
                         ("ready", 6, 4, 2.0))

    def test_ready_recording_file_exists(self):
        rec = self.make_store().start("s1")
        rec.push(frame(), [silence(), silence()])

        self.finished(rec)

        self.assertTrue(os.path.isfile(rec.file_path))

    def test_started_is_wall_clock_of_first_frame(self):
        rec = self.make_store().start("s1")
        self.clock.now = 1_000_005.5
        rec.push(frame(), [silence(), silence()])
        self.clock.now = 1_000_009.0
        rec.push(frame(), [silence(), silence()])

        self.assertEqual(self.finished(rec)["started"], 1_000_005.5)

    def test_finish_returns_before_the_file_is_done(self):
        gate = threading.Event()
        rec = self.make_store(FakeCodec(gate=gate)).start("s1")
        rec.push(frame(), [silence(), silence()])

        rec.finish()

        self.assertEqual(rec.info()["state"], "finishing")
        gate.set()
        self.assertTrue(rec.wait(5))

    def test_finish_twice_is_harmless(self):
        rec = self.make_store().start("s1")
        rec.push(frame(), [silence(), silence()])
        rec.finish()

        self.assertEqual(self.finished(rec)["state"], "ready")

    def test_frames_after_finish_are_ignored(self):
        rec = self.make_store().start("s1")
        rec.push(frame(), [silence(), silence()])
        rec.finish()
        rec.push(frame(), [silence(), silence()])

        self.assertEqual(self.finished(rec)["seconds"], 1 / FPS)

    def test_recording_without_frames_fails(self):
        rec = self.make_store().start("s1")

        info = self.finished(rec)

        self.assertEqual(info["state"], "failed")
        self.assertIn("no frames", info["error"])

    def test_writes_audio_as_wav_beside_the_video(self):
        rec = self.make_store().start("s1")
        rec.push(frame(), [speech(value=7), speech(value=7)])

        self.finished(rec)

        _, wav_path, _ = self.codec.muxed[0]
        self.assertTrue(wav_path.endswith(".wav"))

    def test_temp_files_are_removed_once_ready(self):
        rec = self.make_store().start("s1")
        rec.push(frame(), [silence(), silence()])

        self.finished(rec)

        names = sorted(os.listdir(self.dir))
        self.assertEqual(names, [f"{rec.id}.json", f"{rec.id}.mp4"])


class DroppingTest(RecorderTestCase):
    def test_push_never_blocks_when_the_encoder_is_stuck(self):
        gate = threading.Event()
        rec = self.make_store(FakeCodec(gate=gate), queue_frames=3).start("s1")
        done = threading.Event()

        def produce():
            for _ in range(20):
                rec.push(frame(), [silence(), silence()])
            done.set()

        threading.Thread(target=produce, daemon=True).start()

        self.assertTrue(done.wait(2), "push blocked on a stuck encoder")
        gate.set()
        rec.finish()
        rec.wait(5)

    def test_dropped_frames_are_counted(self):
        gate = threading.Event()
        rec = self.make_store(FakeCodec(gate=gate), queue_frames=3).start("s1")
        for _ in range(20):
            rec.push(frame(), [silence(), silence()])
        gate.set()

        info = self.finished(rec)

        self.assertGreater(info["dropped_frames"], 0)

    def test_dropped_frames_are_filled_so_the_length_holds(self):
        gate = threading.Event()
        codec = FakeCodec(gate=gate)
        rec = self.make_store(codec, queue_frames=3).start("s1")
        for i in range(20):
            rec.push(frame(i), [silence(), silence()])
        gate.set()

        self.finished(rec)

        self.assertEqual(len(codec.encoders[0].frames), 20)

    def test_a_gap_repeats_the_last_frame_written(self):
        rec = self.make_store().start("s1")
        rec._write_item(0, frame(3).tobytes(), (4, 6), b"\0" * PCM_BYTES)
        rec._write_item(3, frame(9).tobytes(), (4, 6), b"\0" * PCM_BYTES)

        written = self.codec.encoders[0].frames

        self.assertEqual([w[0] for w in written], [3, 3, 3, 9])
        rec.finish()
        rec.wait(5)

    def test_frame_of_a_different_size_is_dropped(self):
        rec = self.make_store().start("s1")
        rec.push(frame(h=4, w=6), [silence(), silence()])
        rec.push(frame(h=8, w=8), [silence(), silence()])

        info = self.finished(rec)

        self.assertEqual((info["width"], info["height"], info["dropped_frames"]), (6, 4, 1))


class CueTest(RecorderTestCase):
    def push_reply(self, rec, reply_id, frames, status_end=True):
        for i in range(frames):
            first = {"status": "start"} if i == 0 else {}
            last = {"status": "end"} if (status_end and i == frames - 1) else {}
            a = dict(first, reply_id=reply_id) if reply_id else dict(first)
            b = dict(last, reply_id=reply_id) if reply_id else dict(last)
            rec.push(frame(), [speech(a), speech(b)])

    def test_reply_gives_one_cue_in_recording_time(self):
        rec = self.make_store().start("s1")
        for _ in range(25):
            rec.push(frame(), [silence(), silence()])
        self.push_reply(rec, "r1", 50)

        cues = self.finished(rec)["cues"]

        self.assertEqual(cues, [{"reply_id": "r1", "start": 1.0, "end": 3.0}])

    def test_reply_without_id_still_gets_a_cue(self):
        rec = self.make_store().start("s1")
        self.push_reply(rec, None, 25)

        cues = self.finished(rec)["cues"]

        self.assertEqual(cues, [{"reply_id": None, "start": 0.0, "end": 1.0}])

    def test_interrupted_reply_ends_at_its_last_speech(self):
        rec = self.make_store().start("s1")
        self.push_reply(rec, "r1", 10, status_end=False)
        for _ in range(25):
            rec.push(frame(), [silence(), silence()])

        cues = self.finished(rec)["cues"]

        self.assertEqual(cues, [{"reply_id": "r1", "start": 0.0, "end": 0.4}])

    def test_next_start_closes_an_open_cue(self):
        rec = self.make_store().start("s1")
        self.push_reply(rec, "r1", 10, status_end=False)
        self.push_reply(rec, "r2", 5)

        cues = self.finished(rec)["cues"]

        self.assertEqual([c["reply_id"] for c in cues], ["r1", "r2"])
        self.assertEqual((cues[0]["end"], cues[1]["start"]), (0.4, 0.4))

    def test_pause_inside_a_reply_keeps_one_cue(self):
        rec = self.make_store().start("s1")
        rec.push(frame(), [speech({"status": "start", "reply_id": "r1"}), speech({"reply_id": "r1"})])
        for _ in range(10):
            rec.push(frame(), [silence({"reply_id": "r1"}), silence({"reply_id": "r1"})])
        rec.push(frame(), [speech({"reply_id": "r1"}), speech({"status": "end", "reply_id": "r1"})])

        cues = self.finished(rec)["cues"]

        self.assertEqual(cues, [{"reply_id": "r1", "start": 0.0, "end": 0.48}])

    def test_end_in_the_first_half_of_a_frame_ends_mid_frame(self):
        rec = self.make_store().start("s1")
        rec.push(frame(), [speech({"status": "start"}), speech()])
        rec.push(frame(), [speech({"status": "end"}), silence()])

        cues = self.finished(rec)["cues"]

        self.assertEqual(cues[0]["end"], 0.06)

    def test_cue_open_at_finish_ends_at_its_last_speech(self):
        rec = self.make_store().start("s1")
        self.push_reply(rec, "r1", 5, status_end=False)

        cues = self.finished(rec)["cues"]

        self.assertEqual(cues, [{"reply_id": "r1", "start": 0.0, "end": 0.2}])

    def test_cues_are_visible_while_recording(self):
        rec = self.make_store().start("s1")
        self.push_reply(rec, "r1", 5)

        self.assertEqual(rec.info()["cues"], [{"reply_id": "r1", "start": 0.0, "end": 0.2}])
        rec.finish()
        rec.wait(5)


class FailureTest(RecorderTestCase):
    def test_encoder_failure_fails_the_recording(self):
        rec = self.make_store(FakeCodec(fail_on_write=True)).start("s1")
        rec.push(frame(), [silence(), silence()])

        self.assertTrue(rec.wait(5))
        info = rec.info()

        self.assertEqual(info["state"], "failed")
        self.assertIn("encoder went away", info["error"])

    def test_push_after_failure_is_ignored(self):
        rec = self.make_store(FakeCodec(fail_on_write=True)).start("s1")
        rec.push(frame(), [silence(), silence()])
        rec.wait(5)

        rec.push(frame(), [silence(), silence()])

        self.assertEqual(rec.info()["state"], "failed")

    def test_mux_failure_fails_and_cleans_up(self):
        rec = self.make_store(FakeCodec(fail_mux=True)).start("s1")
        rec.push(frame(), [silence(), silence()])

        info = self.finished(rec)

        self.assertEqual(info["state"], "failed")
        self.assertEqual(os.listdir(self.dir), [])

    def test_failure_is_logged(self):
        rec = self.make_store(FakeCodec(fail_mux=True)).start("s1")
        rec.push(frame(), [silence(), silence()])

        with self.assertLogs(level="ERROR"):
            self.finished(rec)


class FinalizeOrderTest(RecorderTestCase):
    def test_sidecar_failure_fails_without_ever_being_ready(self):
        rec = self.make_store().start("s1")
        rec.push(frame(), [silence(), silence()])
        states = []

        def broken_write(path, data):
            states.append(rec.state)
            raise OSError("disk full")

        with mock.patch.object(recorder, "_write_json", broken_write):
            info = self.finished(rec)

        self.assertEqual((states, info["state"]), (["finishing"], "failed"))
        self.assertEqual(os.listdir(self.dir), [])

    def test_sidecar_is_written_before_the_file_appears(self):
        rec = self.make_store().start("s1")
        rec.push(frame(), [silence(), silence()])
        file_there = []
        real_write = recorder._write_json

        def spying_write(path, data):
            file_there.append(os.path.exists(rec.file_path))
            real_write(path, data)

        with mock.patch.object(recorder, "_write_json", spying_write):
            self.finished(rec)

        self.assertEqual(file_there, [False])

    def test_delete_while_the_sidecar_is_written_is_refused(self):
        store = self.make_store()
        rec = store.start("s1")
        rec.push(frame(), [silence(), silence()])
        writing, release = threading.Event(), threading.Event()
        real_write = recorder._write_json

        def slow_write(path, data):
            writing.set()
            release.wait(5)
            real_write(path, data)

        with mock.patch.object(recorder, "_write_json", slow_write):
            rec.finish()
            self.assertTrue(writing.wait(5))
            result = store.delete(rec.id)
            release.set()
            rec.wait(5)

        self.assertEqual(result, "busy")
        self.assertEqual(rec.info()["state"], "ready")


class MaxLengthTest(RecorderTestCase):
    def test_recording_finishes_itself_at_the_maximum_length(self):
        rec = self.make_store(max_seconds=1).start("s1")
        for _ in range(40):
            rec.push(frame(), [silence(), silence()])

        self.assertTrue(rec.wait(5))
        info = rec.info()

        self.assertEqual((info["state"], info["seconds"]), ("ready", 1.0))


class IdleTest(RecorderTestCase):
    def test_recording_that_gets_no_frames_finishes_itself(self):
        # a session outputs frames even when idle, so silence means it is gone
        rec = self.make_store(idle_finish_s=0.2).start("s1")
        rec.push(frame(), [silence(), silence()])

        self.assertTrue(rec.wait(5))

        self.assertEqual(rec.info()["state"], "ready")

    def test_recording_that_never_got_a_frame_ends_as_failed(self):
        rec = self.make_store(idle_finish_s=0.2).start("s1")

        self.assertTrue(rec.wait(5))

        self.assertEqual(rec.info()["state"], "failed")


class StoreTest(RecorderTestCase):
    def ready_recording(self, store, sessionid="s1"):
        rec = store.start(sessionid)
        rec.push(frame(), [silence(), silence()])
        rec.finish()
        self.assertTrue(rec.wait(5))
        return rec

    def test_get_finds_a_recording(self):
        store = self.make_store()
        rec = store.start("s1")

        self.assertIs(store.get(rec.id), rec)
        rec.finish()
        rec.wait(5)

    def test_get_unknown_is_none(self):
        self.assertIsNone(self.make_store().get("0" * 32))

    def test_delete_removes_files_and_entry(self):
        store = self.make_store()
        rec = self.ready_recording(store)

        result = store.delete(rec.id)

        self.assertEqual(result, "deleted")
        self.assertIsNone(store.get(rec.id))
        self.assertEqual(os.listdir(self.dir), [])

    def test_delete_unknown(self):
        self.assertEqual(self.make_store().delete("0" * 32), "unknown")

    def test_delete_while_recording_is_refused(self):
        store = self.make_store()
        rec = store.start("s1")

        self.assertEqual(store.delete(rec.id), "busy")
        rec.finish()
        rec.wait(5)

    def test_delete_failed_recording(self):
        store = self.make_store()
        rec = store.start("s1")
        rec.finish()
        rec.wait(5)

        self.assertEqual(store.delete(rec.id), "deleted")

    def test_ready_recordings_survive_a_restart(self):
        rec = self.ready_recording(self.make_store())

        again = self.make_store().get(rec.id)

        self.assertEqual(again.info(), rec.info())
        self.assertEqual(again.file_path, rec.file_path)

    def test_sidecar_holds_the_info(self):
        rec = self.ready_recording(self.make_store())

        with open(os.path.join(self.dir, f"{rec.id}.json")) as f:
            self.assertEqual(json.load(f)["id"], rec.id)

    def test_restart_removes_leftovers_of_unfinished_recordings(self):
        leftover = os.path.join(self.dir, "a" * 32 + ".video.mp4")
        open(leftover, "wb").close()

        self.make_store()

        self.assertFalse(os.path.exists(leftover))

    def test_restart_ignores_foreign_files(self):
        foreign = os.path.join(self.dir, "old-session.mp4")
        open(foreign, "wb").close()

        self.make_store()

        self.assertTrue(os.path.exists(foreign))

    def test_restart_skips_a_sidecar_whose_file_is_gone(self):
        rec = self.ready_recording(self.make_store())
        os.remove(rec.file_path)

        self.assertIsNone(self.make_store().get(rec.id))

    def test_latest_for_session_is_newest_ready_one(self):
        store = self.make_store()
        self.ready_recording(store, "s1")
        self.clock.now += 10
        newer = self.ready_recording(store, "s1")
        self.ready_recording(store, "s2")

        self.assertIs(store.latest_ready_for_session("s1"), newer)

    def test_list_holds_every_recording_newest_first(self):
        store = self.make_store()
        first = self.ready_recording(store)
        self.clock.now += 10
        second = store.start("s2")

        self.assertEqual([r.id for r in store.list()], [second.id, first.id])
        second.finish()
        second.wait(5)

    def test_old_ready_recordings_are_pruned_on_start(self):
        store = self.make_store(keep_days=1)
        old = self.ready_recording(store)
        self.clock.now += 2 * 86400

        store.start("s2")

        self.assertIsNone(store.get(old.id))
        self.assertFalse(os.path.exists(old.file_path))

    def test_finish_all_finishes_active_recordings(self):
        store = self.make_store()
        rec = store.start("s1")
        rec.push(frame(), [silence(), silence()])

        store.finish_all(timeout=5)

        self.assertEqual(rec.info()["state"], "ready")


class IdTest(unittest.TestCase):
    def test_valid_id(self):
        self.assertTrue(recorder.valid_recording_id("0123456789abcdef" * 2))

    def test_rejects_path_tricks_and_wrong_shapes(self):
        for bad in ("../" + "a" * 29, "A" * 32, "a" * 31, "a" * 33, "", None, 5):
            with self.subTest(bad=bad):
                self.assertFalse(recorder.valid_recording_id(bad))


class FfmpegCommandTest(unittest.TestCase):
    def test_x264_command_reads_raw_bgr_from_stdin(self):
        cmd = recorder.video_command("libx264", "/r/x.video.mp4", 6, 4, 25)

        self.assertEqual(cmd[cmd.index("-i") + 1], "pipe:0")
        self.assertIn("bgr24", cmd)
        self.assertIn("6x4", cmd)
        self.assertIn("libx264", cmd)
        self.assertEqual(cmd[-1], "/r/x.video.mp4")

    def test_nvenc_command_uses_nvenc(self):
        cmd = recorder.video_command("h264_nvenc", "/r/x.video.mp4", 6, 4, 25)

        self.assertIn("h264_nvenc", cmd)

    def test_mux_command_copies_video_and_encodes_aac(self):
        cmd = recorder.mux_command("/r/v.mp4", "/r/a.wav", "/r/out.mp4")

        self.assertEqual(cmd[cmd.index("-c:v") + 1], "copy")
        self.assertEqual(cmd[cmd.index("-c:a") + 1], "aac")

    def test_commands_are_argument_lists_without_a_shell(self):
        cmd = recorder.video_command("libx264", "/r/x; rm -rf /.mp4", 6, 4, 25)

        self.assertIn("/r/x; rm -rf /.mp4", cmd)

    def test_codec_choice(self):
        self.assertEqual(recorder.choose_codec("x264", probe=lambda c: True), "libx264")
        self.assertEqual(recorder.choose_codec("nvenc", probe=lambda c: False), "h264_nvenc")
        self.assertEqual(recorder.choose_codec("auto", probe=lambda c: True), "h264_nvenc")
        self.assertEqual(recorder.choose_codec("auto", probe=lambda c: False), "libx264")

    def test_unknown_codec_choice_is_refused(self):
        with self.assertRaises(ValueError):
            recorder.choose_codec("vp9", probe=lambda c: True)


if __name__ == "__main__":
    unittest.main()
