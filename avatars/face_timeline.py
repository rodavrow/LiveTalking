###############################################################################
#  Face changes within one reply: the caller says which emotion the face shows
#  from when (seconds of reply audio, or the k-th break), and FaceTimeline tags
#  each 20 ms frame with the face in force.
###############################################################################

import dataclasses
import json
import math
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from utils.logger import logger

FRAME_SAMPLES = 320  # 20 ms at 16 kHz, as put_audio_frame takes them
FRAME_S = 0.02
MAX_FACE_CHANGES = 64
# A change placed by its share of the clip moves to a break this close to it.
SNAP_S = 1.0
QUIET_RMS = 0.01  # about -40 dBFS

Frame = NDArray[np.float32]
Sink = Callable[[Frame, dict], None]
# label -> the label when its set can show now, else None (the face stays as it is)
Resolve = Callable[[str], str | None]


@dataclass(frozen=True)
class FaceChange:
    """From where on the reply's face shows emotion.

    at_s is seconds of reply audio from its first sample. Without it, sentence k means the
    k-th break in the speech, and share the fraction of an uploaded clip's length.
    """

    emotion: str
    at_s: float | None = None
    sentence: int | None = None
    share: float | None = None


def _number(item: dict, key: str) -> float | None:
    value = item.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{key} must be a number, got {value!r}")
    return float(value)


def parse_face_change(item: object) -> FaceChange:
    """One face change from a decoded JSON object; keys it does not know are ignored."""
    if not isinstance(item, dict):
        # ValueError, not TypeError: callers treat every bad value alike
        raise ValueError(f"a face change must be an object, got {item!r}")  # noqa: TRY004
    emotion = item.get("emotion")
    if not isinstance(emotion, str) or not emotion.strip():
        raise ValueError(f"emotion must be a non-empty string, got {emotion!r}")
    at_s = _number(item, "at_s")
    if at_s is not None and at_s < 0:
        raise ValueError(f"at_s must not be negative, got {at_s!r}")
    sentence = item.get("sentence")
    if sentence is not None and (isinstance(sentence, bool) or not isinstance(sentence, int)
                                 or sentence < 1):
        raise ValueError(f"sentence must be a whole number from 1, got {sentence!r}")
    share = _number(item, "share")
    if share is not None and not 0 <= share <= 1:
        raise ValueError(f"share must be between 0 and 1, got {share!r}")
    if at_s is None and sentence is None and share is None:
        raise ValueError("a face change needs at_s, sentence or share")
    return FaceChange(emotion.strip().lower(), at_s, sentence, share)


def parse_face_changes(raw: object) -> tuple[FaceChange, ...]:
    """A list of face changes, given decoded or as a JSON string; ValueError says what is wrong."""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except ValueError as e:
            raise ValueError(f"faces is not valid JSON: {e}") from e
    if not isinstance(raw, list):
        raise ValueError("faces must be a list")  # noqa: TRY004 - callers catch ValueError
    if len(raw) > MAX_FACE_CHANGES:
        raise ValueError(f"faces holds {len(raw)} changes, at most {MAX_FACE_CHANGES}")
    changes = []
    for index, item in enumerate(raw):
        try:
            changes.append(parse_face_change(item))
        except ValueError as e:
            raise ValueError(f"faces[{index}]: {e}") from e
    return tuple(changes)


# name: (lowest, highest) seconds; every value is a whole number of 20 ms frames
_TUNING_RANGES = {"break_s": (0.1, 2.0), "lead_s": (0.0, 1.0), "min_pause_s": (0.02, 0.5)}


@dataclass(frozen=True)
class FaceTuning:
    """How face switches are timed; the admin page can change these while the server runs.

    break_s: quiet that counts as a pause between sentences (for changes by sentence).
    lead_s: how far a switch starts ahead of its change. The avatar cross-fades into a new
    face set over 6 video frames at 25 fps (CrossFade(6) in base_avatar.process_frames), so
    0.24 s has the new face in by the time the change is due. Streams read this far ahead.
    min_pause_s: quiet this long within the lead is a pause, where the fade starts instead,
    with the mouth closed.
    """

    break_s: float = 0.3
    lead_s: float = 0.24
    min_pause_s: float = 0.06

    def __post_init__(self) -> None:
        for name, (low, high) in _TUNING_RANGES.items():
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a number, got {value!r}")  # noqa: TRY004
            if not low <= value <= high or abs(value / FRAME_S - _frames(value)) > 1e-6:
                raise ValueError(f"{name} must be a multiple of 0.02 from {low} to {high} s, "
                                 f"got {value!r}")

    def as_dict(self) -> dict:
        return dataclasses.asdict(self)


class FaceSwitch:
    """Face changes on or off, and their timing: the admin page's settings.

    Each reply takes the values in force when it starts.
    """

    def __init__(self, enabled: bool, tuning: FaceTuning | None = None,
                 unavailable: str | None = None) -> None:
        self._enabled = enabled
        self._tuning = tuning if tuning is not None else FaceTuning()
        self._unavailable = unavailable  # why faces can never change on this server

    @property
    def enabled(self) -> bool:
        return self._enabled and self._unavailable is None

    @property
    def tuning(self) -> FaceTuning:
        return self._tuning

    def state(self) -> dict:
        return {"enabled": self.enabled, "unavailable": self._unavailable,
                **self._tuning.as_dict()}

    def update(self, values: dict) -> dict:
        """Change any of enabled and the tuning values; all or none. ValueError says why."""
        unknown = sorted(set(values) - {"enabled", *_TUNING_RANGES})
        if unknown:
            raise ValueError(f"unknown setting {unknown[0]!r}")
        if not values:
            raise ValueError("nothing to change")
        enabled = values.get("enabled", self._enabled)
        if not isinstance(enabled, bool):
            raise ValueError("enabled must be true or false")  # noqa: TRY004
        tuning = dataclasses.replace(self._tuning, **{k: v for k, v in values.items()
                                                      if k != "enabled"})
        changed = tuning != self._tuning
        self._enabled, self._tuning = enabled, tuning
        if "enabled" in values:
            logger.info("face changes %s%s", "on" if self.enabled else "off",
                        f": {self._unavailable}" if enabled and self._unavailable else "")
        if changed:
            logger.info("face change timing: %s", ", ".join(
                f"{k} {v:g} s" for k, v in tuning.as_dict().items()))
        return self.state()


def _frames(seconds: float) -> int:
    return round(seconds / FRAME_S)


def _quiet(frame: Frame, quiet_rms: float) -> bool:
    return float(np.sqrt(np.mean(np.square(frame)))) < quiet_rms


class _Pauses:
    """Finds a reply's pauses between sentences: break_frames of quiet, or a hold.

    Quiet before the reply's first sound is not a pause. A pause is placed on the frame after
    the one that makes it long enough, or on the first frame after a hold, so the frames
    before its place are the pause.
    """

    def __init__(self, break_frames: int) -> None:
        self._break_frames = break_frames
        self._heard = False
        self._quiet_run = 0
        self._counted = False  # the current quiet already made a pause
        self.at: list[int] = []
        self.holds: list[int] = []  # first frame after each hold
        self.last_sound = -1  # frame index of the latest sound

    def step(self, index: int, quiet: bool) -> None:
        if not quiet:
            self._heard = True
            self._quiet_run = 0
            self._counted = False
            self.last_sound = index
            return
        self._quiet_run += 1
        if self._quiet_run >= self._break_frames:
            self._add(index + 1)

    def hold(self, next_frame: int) -> None:
        self._add(next_frame)
        if not self.holds or self.holds[-1] != next_frame:
            self.holds.append(next_frame)

    def forming_since(self, total: int) -> int | None:
        """First frame of the quiet that may yet become the next pause, or None."""
        if self._heard and not self._counted and self._quiet_run > 0:
            return total - self._quiet_run
        return None

    def _add(self, place: int) -> None:
        if self._heard and not self._counted:
            self.at.append(place)
            self._counted = True


class FaceTimeline:
    """Sits between one reply's frames and the avatar and sets each frame's 'emotion'.

    The face starts as base and stays until a change replaces it. A change has a place, the
    frame from which its face should show. Its switch comes earlier, so the avatar's
    cross-fade is done by then: tuning.lead_s before the place, or later where a pause starts within
    that lead, so the fade runs while the mouth is closed. A switch never reaches back across
    a hold, before an earlier switch, or before frames already sent: a change that arrives
    late switches on the next frame. Of switches on the same frame the last given wins. A
    change whose set cannot show (unknown label, no set for this avatar, not loaded) is
    skipped and the face stays.

    A change by sentence k is placed at the k-th pause. On a stream (batch=False) frames pass
    straight through, except that the frames within the lead of a pending change wait until
    its place has arrived, as do the last lead_s of a quiet that may become the pause a
    change by sentence waits for (at most lead_s, 0.24 s by default, within the stream's
    0.3 s pre-buffer; then all go at once). read_ahead keeps the newest lead_s of a stream
    back as well, so a change
    that arrives with the audio it belongs to can still lead into the audio before it; holds
    and the end send it. A change by share alone is
    dropped, as a stream's length is unknown. An upload (batch=True) is held whole until
    flush() or its 'end' frame; a change by share goes to the pause nearest that point of
    the clip (within SNAP_S), else to the point, and a pause the clip ends in is not counted.
    Not thread-safe: one reply feeds it from one place at a time.
    """

    def __init__(self, sink: Sink, base: str, resolve: Resolve,
                 tuning: FaceTuning = FaceTuning(), quiet_rms: float = QUIET_RMS,
                 batch: bool = False, read_ahead: bool = False) -> None:
        self._sink = sink
        self._resolve = resolve
        self._batch = batch
        self._read_ahead = read_ahead
        self._quiet_rms = quiet_rms
        self._lead = _frames(tuning.lead_s)
        self._min_pause = _frames(tuning.min_pause_s)
        self._pauses = _Pauses(_frames(tuning.break_s))
        self._face = base
        self._seq = 0  # order changes were given in
        self._placed: list[tuple[int, int, FaceChange]] = []  # (place, seq, change), no switch yet
        self._by_sentence: list[tuple[int, int, FaceChange]] = []  # (k, seq, change)
        self._unplaced: list[FaceChange] = []  # batch: by sentence or share, placed at flush
        self._switches: list[tuple[int, int, FaceChange]] = []  # (frame, seq, change)
        self._last_switch = 0
        self._quiet: list[bool] = []  # per frame received
        self._held: deque[tuple[Frame, dict]] = deque()
        self._sent = 0
        self._shown: list[tuple[int, str]] = [(0, base)]
        self._skipped: list[str] = []
        self.changes = 0

    def add(self, change: FaceChange) -> None:
        self.changes += 1
        self._resolve(change.emotion)  # starts loading a set the reply will need
        self._seq += 1
        if change.at_s is not None:
            self._placed.append((_frames(change.at_s), self._seq, change))
        elif self._batch:
            self._unplaced.append(change)
        elif change.sentence is not None:
            self._by_sentence.append((change.sentence, self._seq, change))
        else:
            self._skip(change, "a stream has no length to take a share of")

    def hold(self, next_frame: int) -> None:
        """The stream paused before frame next_frame (counted from 0): a pause. Sends what waits."""
        self._pauses.hold(next_frame)
        if not self._batch:
            self._advance(cut=True)

    def put(self, frame: Frame, eventpoint: dict) -> None:
        quiet = _quiet(frame, self._quiet_rms)
        self._pauses.step(len(self._quiet), quiet)
        self._quiet.append(quiet)
        self._held.append((frame, eventpoint))
        if eventpoint.get("status") == "end":
            self.flush()
        elif not self._batch:
            self._advance()

    def flush(self) -> None:
        """Send every frame held: the end of an upload or of a stream. Safe to call again."""
        if self._batch and self._unplaced:
            self._place_in_clip()
        self._advance(cut=True, final=True)

    def summary(self) -> str:
        """What the face showed and which changes were not used, for the log."""
        for _, _, change in self._placed:
            self._skip(change, "past the end of the reply")
        for k, _, change in self._by_sentence:
            self._skip(change, f"the reply has {len(self._pauses.at)} breaks, not {k}")
        self._placed, self._by_sentence = [], []
        faces = [self._shown[0][1]]
        faces += [f"{label} at {index * FRAME_S:.2f} s" for index, label in self._shown[1:]]
        text = f"face {', '.join(faces)}"
        return text + (f"; skipped {'; '.join(self._skipped)}" if self._skipped else "")

    def _place_in_clip(self) -> None:
        total = len(self._quiet)
        pauses = [p for p in self._pauses.at if p <= self._pauses.last_sound]
        snap = _frames(SNAP_S)
        earliest = 0  # a snapped change never lands before the one given before it
        for change in self._unplaced:
            self._seq += 1
            if change.share is not None:
                point = min(round(change.share * total), total - 1)
                near = [p for p in pauses if p >= earliest and abs(p - point) <= snap]
                place = min(near, key=lambda p: abs(p - point)) if near else point
            elif change.sentence is not None and change.sentence <= len(pauses):
                place = pauses[change.sentence - 1]
            else:
                self._skip(change, f"the clip has {len(pauses)} breaks")
                continue
            self._placed.append((place, self._seq, change))
            earliest = place
        self._unplaced = []

    def _advance(self, cut: bool = False, final: bool = False) -> None:
        """Turn places into switches where the audio allows, then send what is decided.

        cut: no more frames for now (a hold, or the end); final: none at all.
        """
        heard = len(self._pauses.at)
        for k, seq, change in self._by_sentence:
            if k <= heard:
                self._placed.append((self._pauses.at[k - 1], seq, change))
        self._by_sentence = [e for e in self._by_sentence if e[0] > heard]
        self._decide(final)
        self._send_until(len(self._quiet) if cut else self._wait_from())

    def _decide(self, final: bool) -> None:
        total = len(self._quiet)
        self._placed.sort()
        while self._placed:
            place, seq, change = self._placed[0]
            if final and place >= total:
                break  # past the end, for the summary
            if place > total:
                break  # its lead is not all here yet
            start = self._earliest_switch(place)
            switch = self._pause_in(start, place)
            switch = start if switch is None else switch
            self._placed.pop(0)
            self._switches.append((switch, seq, change))
            self._last_switch = switch

    def _earliest_switch(self, place: int) -> int:
        """Where a switch for place may go: the lead, not across a hold, after earlier ones."""
        hold = max((h for h in self._pauses.holds if h <= place), default=0)
        return max(place - self._lead, self._sent, self._last_switch, hold)

    def _pause_in(self, start: int, end: int) -> int | None:
        """First frame in [start, end) that begins min_pause frames of quiet within it."""
        run = 0
        for index in range(start, end):
            run = run + 1 if self._quiet[index] else 0
            if run == self._min_pause:
                return index - run + 1
        return None

    def _wait_from(self) -> int:
        """First frame a stream must hold back: it may still get an earlier switch."""
        total = len(self._quiet)
        wait = total
        for place, _, _ in self._placed:
            wait = min(wait, self._earliest_switch(place))
        if self._read_ahead:
            wait = min(wait, total - self._lead)
        next_pause = len(self._pauses.at) + 1
        forming = self._pauses.forming_since(total)
        if forming is not None and any(k == next_pause for k, _, _ in self._by_sentence):
            wait = min(wait, max(forming, total - self._lead))
        return wait

    def _send_until(self, end: int) -> None:
        while self._sent < end and self._held:
            frame, eventpoint = self._held.popleft()
            self._switch_at(self._sent)
            tagged = dict(eventpoint)
            tagged["emotion"] = self._face
            self._sink(frame, tagged)
            self._sent += 1

    def _switch_at(self, index: int) -> None:
        due = sorted(e for e in self._switches if e[0] <= index)
        if not due:
            return
        self._switches = [e for e in self._switches if e[0] > index]
        for _, _, change in due:
            label = self._resolve(change.emotion)
            if label is None:
                self._skip(change, "no set to show")
                continue
            self._face = label
        if self._face != self._shown[-1][1]:
            self._shown.append((index, self._face))

    def _skip(self, change: FaceChange, reason: str) -> None:
        self._skipped.append(f"{change.emotion} ({reason})")
