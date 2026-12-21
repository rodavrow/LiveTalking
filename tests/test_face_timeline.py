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
    FaceTuning,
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


LEAD = 12  # FADE_S in frames: a switch starts this far ahead of its change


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


class FaceTuningTests(unittest.TestCase):
    def test_defaults(self):
        self.assertEqual(FaceTuning().as_dict(),
                         {"break_s": 0.3, "lead_s": 0.24, "min_pause_s": 0.06})

    def test_the_ends_of_each_range_are_allowed(self):
        FaceTuning(break_s=0.1, lead_s=0, min_pause_s=0.02)
        FaceTuning(break_s=2.0, lead_s=1.0, min_pause_s=0.5)

    def test_values_out_of_range_or_between_frames_are_refused(self):
        bad = {"break_s": (0.08, 2.02, 0.31), "lead_s": (-0.02, 1.02, 0.25),
               "min_pause_s": (0, 0.52), }
        for name, values in bad.items():
            for value in values:
                with self.subTest(name=name, value=value), \
                        self.assertRaisesRegex(ValueError, f"^{name} must be a multiple of 0.02"):
                    FaceTuning(**{name: value})

    def test_values_that_are_not_numbers_are_refused(self):
        for value in ("0.3", None, True):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "must be a number"):
                FaceTuning(break_s=value)  # pyright: ignore[reportArgumentType]


class FaceSwitchTests(unittest.TestCase):
    def test_switches_off_and_on(self):
        switch = FaceSwitch(True)
        self.assertFalse(switch.update({"enabled": False})["enabled"])
        self.assertTrue(switch.update({"enabled": True})["enabled"])

    def test_state_shows_the_timing(self):
        self.assertEqual(FaceSwitch(True, FaceTuning(lead_s=0.1)).state(),
                         {"enabled": True, "unavailable": None,
                          "break_s": 0.3, "lead_s": 0.1, "min_pause_s": 0.06})

    def test_timing_changes_without_touching_the_rest(self):
        switch = FaceSwitch(False)
        state = switch.update({"lead_s": 0.4, "min_pause_s": 0.1})
        self.assertEqual(switch.tuning, FaceTuning(lead_s=0.4, min_pause_s=0.1))
        self.assertFalse(state["enabled"])

    def test_a_bad_update_changes_nothing(self):
        switch = FaceSwitch(True)
        for values in ({"enabled": False, "lead_s": 5}, {"enabled": "no"}, {"fade": 1}, {}):
            with self.subTest(values=values), self.assertRaises(ValueError):
                switch.update(values)
        self.assertEqual((switch.enabled, switch.tuning), (True, FaceTuning()))

    def test_stays_off_where_faces_cannot_change(self):
        switch = FaceSwitch(True, unavailable="needs model wav2lip with emotion_enabled")
        self.assertFalse(switch.enabled)
        self.assertFalse(switch.update({"enabled": True})["enabled"])


class StreamTimelineTests(unittest.TestCase):
    def setUp(self):
        self.sink = Collector()
        self.timeline = FaceTimeline(self.sink, "happy", resolve)

    def feed(self, *runs):
        """Put runs of (frame, count)."""
        for frame, count in runs:
            for _ in range(count):
                self.timeline.put(frame, {"reply_id": "r1"})

    def test_without_changes_every_frame_shows_the_base_face_at_once(self):
        self.feed((LOUD, 10))
        self.assertEqual(self.sink.faces, ["happy"] * 10)

    def test_frames_keep_their_events(self):
        self.timeline.put(LOUD, {"status": "start", "reply_id": "r1"})
        self.assertEqual(self.sink.frames[0][1],
                         {"status": "start", "reply_id": "r1", "emotion": "happy"})

    def test_a_switch_leads_its_change_so_the_fade_is_done_on_time(self):
        self.timeline.add(FaceChange("sad", at_s=0.5))  # frame 25
        self.feed((LOUD, 40))
        self.assertEqual(self.sink.faces, ["happy"] * (25 - LEAD) + ["sad"] * (15 + LEAD))

    def test_frames_within_the_lead_wait_until_the_change_is_reached(self):
        self.timeline.add(FaceChange("sad", at_s=0.5))
        self.feed((LOUD, 24))
        self.assertEqual(len(self.sink.frames), 25 - LEAD)
        self.feed((LOUD, 1))
        self.assertEqual(len(self.sink.frames), 25)

    def test_a_change_far_ahead_holds_nothing_back(self):
        self.timeline.add(FaceChange("sad", at_s=10))
        self.feed((LOUD, 20))
        self.assertEqual(len(self.sink.frames), 20)

    def test_the_fade_starts_in_a_pause_within_the_lead(self):
        self.timeline.add(FaceChange("sad", at_s=0.5))
        self.feed((LOUD, 20), (QUIET, 5), (LOUD, 10))
        self.assertEqual(first_frame_of(self.sink.faces, "sad"), 20)

    def test_a_gap_shorter_than_a_pause_is_not_used(self):
        self.timeline.add(FaceChange("sad", at_s=0.5))
        self.feed((LOUD, 20), (QUIET, 2), (LOUD, 13))
        self.assertEqual(first_frame_of(self.sink.faces, "sad"), 25 - LEAD)

    def test_a_change_inside_its_lead_already_switches_as_soon_as_it_can(self):
        self.feed((LOUD, 20))
        self.timeline.add(FaceChange("sad", at_s=0.5))
        self.feed((LOUD, 10))
        self.assertEqual(first_frame_of(self.sink.faces, "sad"), 20)

    def test_a_late_change_switches_on_the_next_frame(self):
        self.feed((LOUD, 30))
        self.timeline.add(FaceChange("sad", at_s=0.0))
        self.feed((LOUD, 1))
        self.assertEqual(self.sink.faces[-2:], ["happy", "sad"])

    def test_of_changes_in_the_same_place_the_last_given_wins(self):
        self.timeline.add(FaceChange("sad", at_s=0.5))
        self.timeline.add(FaceChange("laughing", at_s=0.5))
        self.feed((LOUD, 30))
        self.assertNotIn("sad", self.sink.faces)
        self.assertEqual(first_frame_of(self.sink.faces, "laughing"), 25 - LEAD)

    def test_changes_apply_in_time_order_whatever_order_they_came_in(self):
        self.timeline.add(FaceChange("sad", at_s=1.0))
        self.timeline.add(FaceChange("laughing", at_s=0.5))
        self.feed((LOUD, 60))
        self.assertEqual(first_frame_of(self.sink.faces, "laughing"), 25 - LEAD)
        self.assertEqual(first_frame_of(self.sink.faces, "sad"), 50 - LEAD)

    def test_a_switch_never_comes_before_an_earlier_one(self):
        self.timeline.add(FaceChange("sad", at_s=0.5))
        self.timeline.add(FaceChange("laughing", at_s=0.54))
        self.feed((LOUD, 20), (QUIET, 3), (LOUD, 20))
        # sad switches at the pause (20); laughing's lead would reach back to 15
        self.assertEqual(first_frame_of(self.sink.faces, "laughing"), 20)

    def test_a_face_that_cannot_show_is_skipped_and_the_face_stays(self):
        self.timeline.add(FaceChange("sad", at_s=0.0))
        self.timeline.add(FaceChange("smirk", at_s=0.5))
        self.feed((LOUD, 30))
        self.assertEqual(set(self.sink.faces), {"sad"})
        self.assertIn("smirk (no set to show)", self.timeline.summary())

    def test_add_asks_for_the_set_so_a_lazy_one_starts_loading(self):
        asked = []
        timeline = FaceTimeline(Collector(), "happy", lambda label: asked.append(label))
        timeline.add(FaceChange("sad", at_s=3))
        self.assertEqual(asked, ["sad"])

    def test_a_change_by_sentence_fades_in_within_the_pause(self):
        # quiet 10-24 makes a pause placed at 25; its lead, 13-24, is all quiet
        self.timeline.add(FaceChange("sad", sentence=1))
        self.feed((LOUD, 10), (QUIET, 15), (LOUD, 10))
        self.assertEqual(self.sink.faces, ["happy"] * (25 - LEAD) + ["sad"] * (10 + LEAD))

    def test_a_shorter_quiet_is_not_a_pause_and_holds_nothing_for_long(self):
        self.timeline.add(FaceChange("sad", sentence=1))
        self.feed((LOUD, 10), (QUIET, 14), (LOUD, 1))
        self.assertEqual(len(self.sink.frames), 25)
        self.assertNotIn("sad", self.sink.faces)
        self.assertIn("the reply has 0 breaks, not 1", self.timeline.summary())

    def test_quiet_before_the_first_sound_is_not_a_pause(self):
        self.timeline.add(FaceChange("sad", sentence=1))
        self.feed((QUIET, 30), (LOUD, 10))
        self.assertNotIn("sad", self.sink.faces)

    def test_the_kth_pause_takes_the_kth_sentence(self):
        self.timeline.add(FaceChange("sad", sentence=1))
        self.timeline.add(FaceChange("laughing", sentence=2))
        # pauses placed at 20 (quiet 5-19) and 40 (quiet 25-44, long enough at 39)
        self.feed((LOUD, 5), (QUIET, 15), (LOUD, 5), (QUIET, 20), (LOUD, 5))
        self.assertEqual(first_frame_of(self.sink.faces, "sad"), 20 - LEAD)
        self.assertEqual(first_frame_of(self.sink.faces, "laughing"), 40 - LEAD)

    def test_a_hold_is_a_pause_and_switches_where_the_audio_resumes(self):
        self.timeline.add(FaceChange("sad", sentence=1))
        self.feed((LOUD, 10))
        self.timeline.hold(10)
        self.feed((LOUD, 10))
        self.assertEqual(self.sink.faces, ["happy"] * 10 + ["sad"] * 10)

    def test_a_hold_announced_ahead_of_its_frame_holds_nothing_back(self):
        self.timeline.add(FaceChange("sad", sentence=1))
        self.feed((LOUD, 8))
        self.timeline.hold(10)  # frames 8 and 9 were still in the feeder's buffer
        self.timeline.hold(10)  # a repeated hold is the same pause
        self.feed((LOUD, 2))
        self.assertEqual(len(self.sink.frames), 10)
        self.feed((LOUD, 10))
        self.assertEqual(first_frame_of(self.sink.faces, "sad"), 10)

    def test_a_hold_sends_the_frames_waiting_and_no_switch_crosses_it(self):
        self.timeline.add(FaceChange("sad", at_s=0.5))
        self.feed((LOUD, 20))
        self.timeline.hold(20)
        self.assertEqual(self.sink.faces, ["happy"] * 20)
        self.feed((LOUD, 10))
        self.assertEqual(first_frame_of(self.sink.faces, "sad"), 20)

    def test_a_pause_before_a_hold_is_not_used_for_a_change_after_it(self):
        self.timeline.add(FaceChange("sad", at_s=0.7))  # frame 35
        self.feed((LOUD, 10), (QUIET, 20))  # a pause, counted at 25
        self.timeline.hold(30)
        self.feed((LOUD, 10))
        self.assertEqual(self.sink.faces, ["happy"] * 30 + ["sad"] * 10)

    def test_quiet_then_a_hold_is_one_pause(self):
        self.timeline.add(FaceChange("sad", sentence=1))
        self.timeline.add(FaceChange("laughing", sentence=2))
        self.feed((LOUD, 10), (QUIET, 20))
        self.timeline.hold(30)
        self.feed((LOUD, 10))
        self.assertEqual(first_frame_of(self.sink.faces, "sad"), 25 - LEAD)
        self.assertNotIn("laughing", self.sink.faces)

    def test_a_change_for_a_pause_already_heard_switches_on_the_next_frame(self):
        self.feed((LOUD, 5), (QUIET, 15), (LOUD, 5))
        self.timeline.add(FaceChange("sad", sentence=1))
        self.feed((LOUD, 1))
        self.assertEqual(self.sink.faces[-2:], ["happy", "sad"])

    def test_at_s_wins_over_sentence(self):
        self.timeline.add(FaceChange("sad", at_s=0.3, sentence=1))
        self.feed((LOUD, 5), (QUIET, 15), (LOUD, 5))
        self.assertEqual(first_frame_of(self.sink.faces, "sad"), 5)  # the pause in its lead

    def test_a_share_alone_is_dropped_on_a_stream(self):
        self.timeline.add(FaceChange("sad", share=0.5))
        self.feed((LOUD, 10))
        self.assertNotIn("sad", self.sink.faces)
        self.assertIn("sad (a stream has no length", self.timeline.summary())

    def test_the_end_sends_every_frame_waiting(self):
        self.timeline.add(FaceChange("sad", at_s=0.5))
        self.feed((LOUD, 19))
        self.timeline.put(LOUD, {"status": "end"})
        self.assertEqual(self.sink.faces, ["happy"] * 20)
        self.assertIn("sad (past the end of the reply)", self.timeline.summary())

    def test_the_summary_lists_faces_and_unused_changes(self):
        self.timeline.add(FaceChange("sad", at_s=0.3))
        self.timeline.add(FaceChange("laughing", at_s=5.0))
        self.timeline.add(FaceChange("neutral", sentence=3))
        self.feed((LOUD, 30))
        self.timeline.flush()
        self.assertEqual(self.timeline.summary(),
                         "face happy, sad at 0.06 s; skipped laughing (past the end of the "
                         "reply); neutral (the reply has 0 breaks, not 3)")

    def test_the_change_count_includes_skipped_ones(self):
        self.timeline.add(FaceChange("sad", share=0.5))
        self.timeline.add(FaceChange("sad", at_s=0))
        self.assertEqual(self.timeline.changes, 2)


class ReadAheadTests(unittest.TestCase):
    """A stream's newest FADE_S waits, for changes that come with the audio they belong to."""

    def setUp(self):
        self.sink = Collector()
        self.timeline = FaceTimeline(self.sink, "happy", resolve, read_ahead=True)

    def feed(self, *runs):
        for frame, count in runs:
            for _ in range(count):
                self.timeline.put(frame, {})

    def test_the_newest_lead_of_audio_waits(self):
        self.feed((LOUD, 30))
        self.assertEqual(len(self.sink.frames), 30 - LEAD)

    def test_a_change_that_comes_with_its_audio_still_leads_into_the_audio_before(self):
        # the pause before the sentence is in the previous chunk: 20-24 quiet, then frame 25
        self.feed((LOUD, 20), (QUIET, 5))
        self.timeline.add(FaceChange("sad", at_s=0.5))
        self.feed((LOUD, 25))
        self.assertEqual(first_frame_of(self.sink.faces, "sad"), 20)

    def test_without_read_ahead_that_audio_has_gone(self):
        sink = Collector()
        timeline = FaceTimeline(sink, "happy", resolve)
        for frame in [LOUD] * 20 + [QUIET] * 5:
            timeline.put(frame, {})
        timeline.add(FaceChange("sad", at_s=0.5))
        for _ in range(25):
            timeline.put(LOUD, {})
        self.assertEqual(sink.faces.index("sad"), 25)

    def test_a_hold_and_the_end_send_what_waits(self):
        self.feed((LOUD, 20))
        self.timeline.hold(21)
        self.assertEqual(len(self.sink.frames), 20)
        self.feed((LOUD, 19))
        self.timeline.put(LOUD, {"status": "end"})
        self.assertEqual(len(self.sink.frames), 40)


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

    def test_a_share_goes_to_the_nearest_pause_and_fades_in_within_it(self):
        # 100 frames, quiet 40-59: a pause placed at 55, 0.1 s from half way
        self.timeline.add(FaceChange("sad", share=0.5))
        self.upload((LOUD, 40), (QUIET, 20), (LOUD, 40))
        self.assertEqual(first_frame_of(self.sink.faces, "sad"), 55 - LEAD)

    def test_a_share_with_no_pause_near_stays_at_its_point(self):
        # 200 frames, the only pause placed at 155, more than 1 s from frame 100
        self.timeline.add(FaceChange("sad", share=0.5))
        self.upload((LOUD, 140), (QUIET, 20), (LOUD, 40))
        self.assertEqual(first_frame_of(self.sink.faces, "sad"), 100 - LEAD)

    def test_a_snapped_change_never_lands_before_the_one_before_it(self):
        # 150 frames, pauses placed at 35 and 95. sad (point 90) goes to 95. laughing's
        # point, 66, is nearer 35, but that is before sad: it takes 95 too, and wins there.
        self.timeline.add(FaceChange("sad", share=0.6))
        self.timeline.add(FaceChange("laughing", share=0.44))
        self.upload((LOUD, 20), (QUIET, 20), (LOUD, 40), (QUIET, 20), (LOUD, 50))
        self.assertEqual(self.sink.faces, ["happy"] * (95 - LEAD) + ["laughing"] * (55 + LEAD))

    def test_a_share_of_one_aims_at_the_last_frame(self):
        self.timeline.add(FaceChange("sad", share=1.0))
        self.upload((LOUD, 30))
        self.assertEqual(first_frame_of(self.sink.faces, "sad"), 29 - LEAD)

    def test_a_sentence_takes_the_kth_pause_of_the_clip(self):
        self.timeline.add(FaceChange("sad", sentence=2))
        self.upload((LOUD, 10), (QUIET, 15), (LOUD, 10), (QUIET, 15), (LOUD, 10))
        self.assertEqual(first_frame_of(self.sink.faces, "sad"), 50 - LEAD)

    def test_a_pause_the_clip_ends_in_is_not_counted(self):
        self.timeline.add(FaceChange("sad", sentence=2))
        self.upload((LOUD, 10), (QUIET, 15), (LOUD, 10), (QUIET, 20))
        self.assertNotIn("sad", self.sink.faces)
        self.assertIn("sad (the clip has 1 breaks)", self.timeline.summary())

    def test_a_hold_does_not_send_an_upload_early(self):
        self.timeline.put(LOUD, {})
        self.timeline.hold(1)
        self.assertEqual(self.sink.frames, [])

    def test_timed_changes_apply_as_on_a_stream(self):
        self.timeline.add(FaceChange("sad", at_s=0.5, share=0.9))
        self.upload((LOUD, 40))
        self.assertEqual(first_frame_of(self.sink.faces, "sad"), 25 - LEAD)

    def test_a_change_at_the_start_shows_from_the_first_frame(self):
        self.timeline.add(FaceChange("sad", at_s=0.0))
        self.upload((LOUD, 5))
        self.assertEqual(self.sink.faces, ["sad"] * 5)


class TuningTests(unittest.TestCase):
    def test_break_s_sets_the_quiet_needed(self):
        sink = Collector()
        timeline = FaceTimeline(sink, "happy", resolve, tuning=FaceTuning(break_s=0.1))
        timeline.add(FaceChange("sad", sentence=1))
        for frame in [LOUD] * 5 + [QUIET] * 5 + [LOUD] * 5:
            timeline.put(frame, {})
        self.assertEqual(sink.faces.index("sad"), 5)  # the pause starts at 5, inside the lead

    def test_lead_s_sets_how_early_a_switch_starts(self):
        for lead_s, first in ((0, 25), (0.1, 20), (0.4, 5)):
            with self.subTest(lead_s=lead_s):
                sink = Collector()
                timeline = FaceTimeline(sink, "happy", resolve, tuning=FaceTuning(lead_s=lead_s))
                timeline.add(FaceChange("sad", at_s=0.5))
                for _ in range(40):
                    timeline.put(LOUD, {})
                self.assertEqual(sink.faces.index("sad"), first)

    def test_min_pause_s_sets_the_quiet_the_fade_waits_for(self):
        for min_pause_s, first in ((0.04, 20), (0.06, 13)):
            with self.subTest(min_pause_s=min_pause_s):
                sink = Collector()
                timeline = FaceTimeline(sink, "happy", resolve,
                                        tuning=FaceTuning(min_pause_s=min_pause_s))
                timeline.add(FaceChange("sad", at_s=0.5))
                for frame in [LOUD] * 20 + [QUIET] * 2 + [LOUD] * 18:
                    timeline.put(frame, {})
                self.assertEqual(sink.faces.index("sad"), first)

    def test_read_ahead_follows_lead_s(self):
        sink = Collector()
        timeline = FaceTimeline(sink, "happy", resolve, tuning=FaceTuning(lead_s=0.1),
                                read_ahead=True)
        for _ in range(30):
            timeline.put(LOUD, {})
        self.assertEqual(len(sink.frames), 25)


if __name__ == "__main__":
    unittest.main()
