"""Face changes within a reply: parsing, the admin switch and FaceTimeline placement."""

import json
import math
import unittest

import numpy as np

from avatars.face_timeline import (
    MAX_FACE_CHANGES,
    FaceChange,
    FaceSwitch,
    FaceTimeline,
    parse_face_change,
    parse_face_changes,
)

LOUD = np.full(320, 0.1, dtype=np.float32)
QUIET = np.zeros(320, dtype=np.float32)
SHOWABLE = {"neutral", "happy", "sad", "laughing"}


def resolve(label):
    return label if label in SHOWABLE else None


class Collector:
    def __init__(self):
        self.frames = []

    def __call__(self, frame, eventpoint):
        self.frames.append((frame, eventpoint))

    @property
    def faces(self):
        return [eventpoint["emotion"] for _, eventpoint in self.frames]


def first_frame_of(faces, label):
    return faces.index(label)


class ParseFaceChangesTests(unittest.TestCase):
    def test_a_list_of_changes_is_parsed(self):
        changes = parse_face_changes([{"emotion": "Happy", "at_s": 1.5},
                                      {"emotion": "sad", "sentence": 2, "share": 0.5}])
        self.assertEqual(changes, (FaceChange("happy", at_s=1.5),
                                   FaceChange("sad", sentence=2, share=0.5)))

    def test_a_json_string_is_parsed(self):
        self.assertEqual(parse_face_changes('[{"emotion": "sad", "at_s": 0}]'),
                         (FaceChange("sad", at_s=0.0),))

    def test_unknown_keys_are_ignored(self):
        change = parse_face_change({"type": "face", "emotion": "sad", "at_s": 1, "x": "y"})
        self.assertEqual(change, FaceChange("sad", at_s=1.0))

    def test_an_empty_list_is_no_changes(self):
        self.assertEqual(parse_face_changes([]), ())

    def test_bad_lists_are_refused(self):
        too_many = [{"emotion": "sad", "at_s": 0}] * (MAX_FACE_CHANGES + 1)
        for raw in ("not json", '{"emotion": "sad"}', 3, None, too_many):
            with self.subTest(raw=str(raw)[:40]), self.assertRaises(ValueError):
                parse_face_changes(raw)

    def test_the_error_names_the_bad_change(self):
        with self.assertRaisesRegex(ValueError, r"faces\[1\]: at_s"):
            parse_face_changes([{"emotion": "sad", "at_s": 1}, {"emotion": "sad", "at_s": -1}])

    def test_bad_changes_are_refused(self):
        bad = [
            "sad",
            {"at_s": 1},
            {"emotion": "", "at_s": 1},
            {"emotion": 3, "at_s": 1},
            {"emotion": "sad"},
            {"emotion": "sad", "at_s": -0.1},
            {"emotion": "sad", "at_s": True},
            {"emotion": "sad", "at_s": "1"},
            {"emotion": "sad", "at_s": math.nan},
            {"emotion": "sad", "at_s": math.inf},
            {"emotion": "sad", "sentence": 0},
            {"emotion": "sad", "sentence": 1.0},
            {"emotion": "sad", "sentence": True},
            {"emotion": "sad", "share": 1.01},
            {"emotion": "sad", "share": -0.5},
        ]
        for item in bad:
            with self.subTest(item=item), self.assertRaises(ValueError):
                parse_face_change(item)

    def test_the_largest_list_is_accepted(self):
        raw = json.dumps([{"emotion": "sad", "at_s": i} for i in range(MAX_FACE_CHANGES)])
        self.assertEqual(len(parse_face_changes(raw)), MAX_FACE_CHANGES)


class FaceSwitchTests(unittest.TestCase):
    def test_switches_off_and_on(self):
        switch = FaceSwitch(True)
        self.assertEqual(switch.set_enabled(False), {"enabled": False, "unavailable": None})
        self.assertTrue(switch.set_enabled(True)["enabled"])

    def test_stays_off_where_faces_cannot_change(self):
        switch = FaceSwitch(True, unavailable="needs model wav2lip with emotion_enabled")
        self.assertFalse(switch.enabled)
        self.assertFalse(switch.set_enabled(True)["enabled"])


class StreamTimelineTests(unittest.TestCase):
    def setUp(self):
        self.sink = Collector()
        self.timeline = FaceTimeline(self.sink, "happy", resolve)

    def feed(self, *runs, hold_before=()):
        """runs of (frame, count); the stream holds before each frame index in hold_before."""
        for frame, count in runs:
            for _ in range(count):
                if len(self.sink.frames) in hold_before:
                    self.timeline.hold(len(self.sink.frames))
                self.timeline.put(frame, {"reply_id": "r1"})

    def test_without_changes_every_frame_shows_the_base_face(self):
        self.feed((LOUD, 10))
        self.assertEqual(set(self.sink.faces), {"happy"})

    def test_frames_keep_their_events_and_are_passed_straight_through(self):
        self.timeline.put(LOUD, {"status": "start", "reply_id": "r1"})
        self.assertEqual(self.sink.frames[0][1],
                         {"status": "start", "reply_id": "r1", "emotion": "happy"})

    def test_a_timed_change_applies_on_its_frame_and_lasts(self):
        self.timeline.add(FaceChange("sad", at_s=0.1))
        self.feed((LOUD, 20))
        self.assertEqual(self.sink.faces, ["happy"] * 5 + ["sad"] * 15)

    def test_a_late_change_applies_on_the_next_frame(self):
        self.feed((LOUD, 10))
        self.timeline.add(FaceChange("sad", at_s=0.0))
        self.feed((LOUD, 1))
        self.assertEqual(self.sink.faces[-2:], ["happy", "sad"])

    def test_of_changes_on_the_same_frame_the_last_given_wins(self):
        self.timeline.add(FaceChange("sad", at_s=0.1))
        self.timeline.add(FaceChange("laughing", at_s=0.1))
        self.feed((LOUD, 10))
        self.assertEqual(self.sink.faces[5], "laughing")

    def test_changes_apply_in_time_order_whatever_order_they_came_in(self):
        self.timeline.add(FaceChange("sad", at_s=0.2))
        self.timeline.add(FaceChange("laughing", at_s=0.1))
        self.feed((LOUD, 20))
        self.assertEqual(self.sink.faces[5], "laughing")
        self.assertEqual(self.sink.faces[10], "sad")

    def test_a_face_that_cannot_show_is_skipped_and_the_face_stays(self):
        self.timeline.add(FaceChange("sad", at_s=0.0))
        self.timeline.add(FaceChange("smirk", at_s=0.1))
        self.feed((LOUD, 10))
        self.assertEqual(set(self.sink.faces), {"sad"})
        self.assertIn("smirk (no set to show)", self.timeline.summary())

    def test_add_asks_for_the_set_so_a_lazy_one_starts_loading(self):
        asked = []
        timeline = FaceTimeline(Collector(), "happy", lambda label: asked.append(label))
        timeline.add(FaceChange("sad", at_s=3))
        self.assertEqual(asked, ["sad"])

    def test_a_change_by_sentence_applies_where_the_next_sentence_starts(self):
        self.timeline.add(FaceChange("sad", sentence=1))
        self.feed((LOUD, 10), (QUIET, 15), (LOUD, 10))
        self.assertEqual(first_frame_of(self.sink.faces, "sad"), 25)

    def test_a_shorter_quiet_is_not_a_break(self):
        self.timeline.add(FaceChange("sad", sentence=1))
        self.feed((LOUD, 10), (QUIET, 14), (LOUD, 10))
        self.assertNotIn("sad", self.sink.faces)
        self.assertIn("the reply has 0 breaks, not 1", self.timeline.summary())

    def test_quiet_before_the_first_sound_is_not_a_break(self):
        self.timeline.add(FaceChange("sad", sentence=1))
        self.feed((QUIET, 30), (LOUD, 10))
        self.assertNotIn("sad", self.sink.faces)

    def test_the_kth_break_takes_the_kth_sentence(self):
        self.timeline.add(FaceChange("sad", sentence=1))
        self.timeline.add(FaceChange("laughing", sentence=2))
        self.feed((LOUD, 5), (QUIET, 15), (LOUD, 5), (QUIET, 20), (LOUD, 5))
        self.assertEqual(first_frame_of(self.sink.faces, "sad"), 20)
        self.assertEqual(first_frame_of(self.sink.faces, "laughing"), 45)

    def test_a_hold_announced_ahead_of_its_frame_is_a_break_there(self):
        self.timeline.add(FaceChange("sad", sentence=1))
        self.feed((LOUD, 8))
        self.timeline.hold(10)  # frames 8 and 9 were still in the feeder's buffer
        self.timeline.hold(10)  # a repeated hold is the same break
        self.feed((LOUD, 10))
        self.assertEqual(first_frame_of(self.sink.faces, "sad"), 10)

    def test_a_hold_is_a_break_even_without_quiet(self):
        self.timeline.add(FaceChange("sad", sentence=1))
        self.feed((LOUD, 10), (LOUD, 10), hold_before={10})
        self.assertEqual(first_frame_of(self.sink.faces, "sad"), 10)

    def test_quiet_then_a_hold_is_one_break(self):
        self.timeline.add(FaceChange("sad", sentence=1))
        self.timeline.add(FaceChange("laughing", sentence=2))
        self.feed((LOUD, 10), (QUIET, 20), (LOUD, 10), hold_before={30})
        self.assertEqual(first_frame_of(self.sink.faces, "sad"), 30)
        self.assertNotIn("laughing", self.sink.faces)

    def test_a_change_for_a_sentence_already_heard_applies_on_the_next_frame(self):
        self.feed((LOUD, 5), (QUIET, 15), (LOUD, 5))
        self.timeline.add(FaceChange("sad", sentence=1))
        self.feed((LOUD, 1))
        self.assertEqual(self.sink.faces[-2:], ["happy", "sad"])

    def test_at_s_wins_over_sentence(self):
        self.timeline.add(FaceChange("sad", at_s=0.04, sentence=1))
        self.feed((LOUD, 5), (QUIET, 15), (LOUD, 5))
        self.assertEqual(first_frame_of(self.sink.faces, "sad"), 2)

    def test_a_share_alone_is_dropped_on_a_stream(self):
        self.timeline.add(FaceChange("sad", share=0.5))
        self.feed((LOUD, 10))
        self.assertNotIn("sad", self.sink.faces)
        self.assertIn("sad (a stream has no length", self.timeline.summary())

    def test_the_summary_lists_faces_and_unused_changes(self):
        self.timeline.add(FaceChange("sad", at_s=0.1))
        self.timeline.add(FaceChange("laughing", at_s=5.0))
        self.timeline.add(FaceChange("neutral", sentence=3))
        self.feed((LOUD, 10))
        self.assertEqual(self.timeline.summary(),
                         "face happy, sad at 0.10 s; skipped laughing (past the end of the "
                         "reply); neutral (the reply has 0 breaks, not 3)")

    def test_the_change_count_includes_skipped_ones(self):
        self.timeline.add(FaceChange("sad", share=0.5))
        self.timeline.add(FaceChange("sad", at_s=0))
        self.assertEqual(self.timeline.changes, 2)


class BatchTimelineTests(unittest.TestCase):
    def setUp(self):
        self.sink = Collector()
        self.timeline = FaceTimeline(self.sink, "happy", resolve, batch=True)

    def upload(self, *runs):
        """Put a clip of runs of (frame, count); the last frame carries 'end'."""
        frames = [frame for frame, count in runs for _ in range(count)]
        for index, frame in enumerate(frames):
            eventpoint = {"status": "end"} if index == len(frames) - 1 else {}
            self.timeline.put(frame, eventpoint)

    def test_frames_wait_for_the_end_of_the_clip(self):
        self.timeline.put(LOUD, {"status": "start"})
        self.assertEqual(self.sink.frames, [])
        self.timeline.put(LOUD, {"status": "end"})
        self.assertEqual([e["status"] for _, e in self.sink.frames], ["start", "end"])

    def test_flush_sends_a_clip_without_an_end_and_twice_is_harmless(self):
        self.timeline.put(LOUD, {})
        self.timeline.flush()
        self.timeline.flush()
        self.assertEqual(len(self.sink.frames), 1)

    def test_a_share_snaps_to_the_nearest_break(self):
        # 100 frames, a break at 60; half way is frame 50, 0.2 s from it
        self.timeline.add(FaceChange("sad", share=0.5))
        self.upload((LOUD, 40), (QUIET, 20), (LOUD, 40))
        self.assertEqual(first_frame_of(self.sink.faces, "sad"), 60)

    def test_a_share_with_no_break_near_stays_at_its_point(self):
        # 200 frames, the only break at 160, more than 1 s from frame 100
        self.timeline.add(FaceChange("sad", share=0.5))
        self.upload((LOUD, 140), (QUIET, 20), (LOUD, 40))
        self.assertEqual(first_frame_of(self.sink.faces, "sad"), 100)

    def test_a_snapped_change_never_lands_before_the_one_before_it(self):
        # 150 frames, breaks at 40 and 100. sad (point 90) snaps to 100. laughing's point, 66,
        # is nearer the break at 40, but that is before sad: it takes 100 too, and wins there.
        self.timeline.add(FaceChange("sad", share=0.6))
        self.timeline.add(FaceChange("laughing", share=0.44))
        self.upload((LOUD, 20), (QUIET, 20), (LOUD, 40), (QUIET, 20), (LOUD, 50))
        self.assertEqual(self.sink.faces, ["happy"] * 100 + ["laughing"] * 50)

    def test_a_share_of_one_lands_on_the_last_frame(self):
        self.timeline.add(FaceChange("sad", share=1.0))
        self.upload((LOUD, 10))
        self.assertEqual(self.sink.faces[-2:], ["happy", "sad"])

    def test_a_sentence_takes_the_kth_break_of_the_clip(self):
        self.timeline.add(FaceChange("sad", sentence=2))
        self.upload((LOUD, 10), (QUIET, 15), (LOUD, 10), (QUIET, 15), (LOUD, 10))
        self.assertEqual(first_frame_of(self.sink.faces, "sad"), 50)

    def test_a_sentence_past_the_last_break_is_skipped(self):
        self.timeline.add(FaceChange("sad", sentence=2))
        self.upload((LOUD, 10), (QUIET, 15), (LOUD, 10))
        self.assertNotIn("sad", self.sink.faces)
        self.assertIn("sad (the clip has 1 breaks)", self.timeline.summary())

    def test_timed_changes_apply_as_on_a_stream(self):
        self.timeline.add(FaceChange("sad", at_s=0.1, share=0.9))
        self.upload((LOUD, 20))
        self.assertEqual(first_frame_of(self.sink.faces, "sad"), 5)


class SettingsTests(unittest.TestCase):
    def test_break_s_must_be_whole_positive_frames(self):
        for break_s in (0, -0.02, 0.31):
            with self.subTest(break_s=break_s), self.assertRaises(ValueError):
                FaceTimeline(Collector(), "happy", resolve, break_s=break_s)

    def test_break_s_sets_the_quiet_needed(self):
        sink = Collector()
        timeline = FaceTimeline(sink, "happy", resolve, break_s=0.1)
        timeline.add(FaceChange("sad", sentence=1))
        for frame in [LOUD] * 5 + [QUIET] * 5 + [LOUD] * 5:
            timeline.put(frame, {})
        self.assertEqual(sink.faces.index("sad"), 10)


if __name__ == "__main__":
    unittest.main()
