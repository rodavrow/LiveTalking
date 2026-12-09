"""BaseAvatar hands every output frame to an attached recording and finishes it at session end."""
import threading
import unittest
from unittest.mock import patch

import numpy as np
from test_base_avatar_emotion import (
    FakeCrossFade,
    FakeOutput,
    ItemQueue,
    PastingAvatar,
    base,
    make_set,
    silence,
    speech,
)

from avatars.emotion import NEUTRAL


class FakeRecording:
    def __init__(self, state="recording"):
        self.state = state
        self.pushed = []
        self.finished = 0

    def push(self, video, audio):
        self.pushed.append((video.copy(), audio))

    def finish(self):
        self.finished += 1
        self.state = "finishing"


def bare_avatar():
    avatar = object.__new__(PastingAvatar)
    avatar.custom_index = {}
    avatar.custom_img_cycle = {}
    avatar._recording = None
    avatar.speaking = False
    avatar.pasted = []
    avatar.output = FakeOutput()
    return avatar


def run_process_frames(avatar, items):
    quit_event = threading.Event()
    avatar.res_frame_queue = ItemQueue(items, quit_event)
    with patch.object(base, "CrossFade", FakeCrossFade):
        avatar.process_frames(quit_event)


class ProcessFramesRecordingTest(unittest.TestCase):
    def setUp(self):
        self.neutral = make_set(NEUTRAL, 4)
        self.avatar = bare_avatar()
        self.rec = FakeRecording()
        self.avatar.attach_recording(self.rec)

    def test_each_output_frame_is_pushed(self):
        items = [(None, [silence()] * 2, i, self.neutral) for i in range(3)]

        run_process_frames(self.avatar, items)

        self.assertEqual(len(self.rec.pushed), 3)

    def test_pushed_frame_is_the_output_frame(self):
        run_process_frames(self.avatar, [(None, [silence()] * 2, 1, self.neutral)])

        np.testing.assert_array_equal(self.rec.pushed[0][0], self.avatar.output.video[0])

    def test_audio_chunks_carry_pcm_userdata_and_speech_flag(self):
        res = np.zeros((2, 2, 3))
        first = speech()
        first.userdata = {"status": "start", "reply_id": "r1"}
        run_process_frames(self.avatar, [(res, [first, silence()], 0, self.neutral)])

        audio = self.rec.pushed[0][1]

        self.assertEqual([(a[1], a[2]) for a in audio],
                         [({"status": "start", "reply_id": "r1"}, True), ({}, False)])
        self.assertEqual(audio[0][0].dtype, np.int16)

    def test_session_end_finishes_the_recording(self):
        run_process_frames(self.avatar, [])

        self.assertEqual(self.rec.finished, 1)
        self.assertIsNone(self.avatar.active_recording())


class RecordingStateTest(unittest.TestCase):
    def test_not_recording_without_a_recording(self):
        self.assertFalse(bare_avatar().recording)

    def test_recording_while_attached_recording_records(self):
        avatar = bare_avatar()
        avatar.attach_recording(FakeRecording())

        self.assertTrue(avatar.recording)

    def test_recording_that_ended_by_itself_is_not_active(self):
        avatar = bare_avatar()
        avatar.attach_recording(FakeRecording(state="ready"))

        self.assertIsNone(avatar.active_recording())
        self.assertFalse(avatar.recording)

    def test_detach_returns_and_forgets_the_recording(self):
        avatar = bare_avatar()
        rec = FakeRecording()
        avatar.attach_recording(rec)

        self.assertIs(avatar.detach_recording(), rec)
        self.assertIsNone(avatar.detach_recording())


if __name__ == "__main__":
    unittest.main()
