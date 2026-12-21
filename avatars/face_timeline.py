###############################################################################
#  Face changes within one reply: the caller says which emotion the face shows
#  from when (seconds of reply audio, or the k-th break), and FaceTimeline tags
#  each 20 ms frame with the face in force.
###############################################################################

import json
import math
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
DEFAULT_BREAK_S = 0.3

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
        raise ValueError(f"a face change must be an object, got {item!r}")  # noqa: TRY004 - callers catch ValueError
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


class FaceSwitch:
    """Whether face changes are applied at all (the admin page's switch)."""

    def __init__(self, enabled: bool, unavailable: str | None = None) -> None:
        self._enabled = enabled
        self._unavailable = unavailable  # why faces can never change on this server

    @property
    def enabled(self) -> bool:
        return self._enabled and self._unavailable is None

    def state(self) -> dict:
        return {"enabled": self.enabled, "unavailable": self._unavailable}

    def set_enabled(self, enabled: bool) -> dict:
        self._enabled = enabled
        logger.info("face changes %s%s", "on" if self.enabled else "off",
                    f": {self._unavailable}" if enabled and self._unavailable else "")
        return self.state()


def _frames(seconds: float) -> int:
    return round(seconds / FRAME_S)


def _loud(frame: Frame, quiet_rms: float) -> bool:
    return float(np.sqrt(np.mean(np.square(frame)))) >= quiet_rms


class _Breaks:
    """Counts breaks: break_frames or more of quiet (or a hold), then sound again.

    Quiet before the reply's first sound is not a break. A break is counted on the first
    loud frame after it, where the next sentence starts.
    """

    def __init__(self, break_frames: int, quiet_rms: float) -> None:
        self._break_frames = break_frames
        self._quiet_rms = quiet_rms
        self._heard = False
        self._quiet_run = 0
        self.at: list[int] = []  # frame index of each break

    def step(self, index: int, frame: Frame, after_hold: bool) -> None:
        """Note one frame of the reply."""
        if after_hold:  # a hold is a break however short its quiet, and only one
            self._quiet_run = max(self._quiet_run, self._break_frames)
        if not _loud(frame, self._quiet_rms):
            self._quiet_run += 1
            return
        ended = self._heard and self._quiet_run >= self._break_frames
        self._heard = True
        self._quiet_run = 0
        if ended:
            self.at.append(index)


class FaceTimeline:
    """Sits between one reply's frames and the avatar and sets each frame's 'emotion'.

    The face starts as base and stays until a change replaces it. A change applies on the
    first frame at or after its place; one that arrives late applies on the next frame, and
    of changes on the same frame the last given wins. A change whose set cannot show (unknown
    label, no set for this avatar, not loaded) is skipped and the face stays.

    Streams (batch=False) pass frames straight through; a change by sentence k waits for the
    k-th break, and one by share alone is dropped (a stream's length is unknown). Uploads
    (batch=True) hold all frames until flush() or the 'end' frame, then place changes by
    share at the break nearest that point of the clip (within SNAP_S), else at the point.
    Not thread-safe: one reply feeds it from one place at a time.
    """

    def __init__(self, sink: Sink, base: str, resolve: Resolve,
                 break_s: float = DEFAULT_BREAK_S, quiet_rms: float = QUIET_RMS,
                 batch: bool = False) -> None:
        if not break_s > 0 or abs(break_s / FRAME_S - _frames(break_s)) > 1e-6:
            raise ValueError(f"break_s must be a positive whole number of 20 ms frames, "
                             f"got {break_s!r}")
        self._sink = sink
        self._resolve = resolve
        self._batch = batch
        self._break_frames = _frames(break_s)
        self._quiet_rms = quiet_rms
        self._breaks = _Breaks(self._break_frames, quiet_rms)
        self._face = base
        self._seq = 0  # order changes were given in
        self._timed: list[tuple[int, int, FaceChange]] = []  # (frame, seq, change)
        self._by_sentence: list[tuple[int, int, FaceChange]] = []  # (k, seq, change)
        self._unplaced: list[FaceChange] = []  # batch: by sentence or share, placed at flush
        self._held: list[tuple[Frame, dict]] = []
        self._holds: set[int] = set()  # frames that follow a hold
        self._sent = 0
        self._shown: list[tuple[int, str]] = [(0, base)]
        self._skipped: list[str] = []
        self.changes = 0

    def add(self, change: FaceChange) -> None:
        self.changes += 1
        self._resolve(change.emotion)  # starts loading a set the reply will need
        self._seq += 1
        if change.at_s is not None:
            self._timed.append((_frames(change.at_s), self._seq, change))
        elif self._batch:
            self._unplaced.append(change)
        elif change.sentence is not None:
            self._by_sentence.append((change.sentence, self._seq, change))
        else:
            self._skip(change, "a stream has no length to take a share of")

    def hold(self, next_frame: int) -> None:
        """The stream paused before frame next_frame (counted from 0): that is a break."""
        self._holds.add(next_frame)

    def put(self, frame: Frame, eventpoint: dict) -> None:
        if not self._batch:
            self._send(frame, eventpoint)
            return
        self._held.append((frame, eventpoint))
        if eventpoint.get("status") == "end":
            self.flush()

    def flush(self) -> None:
        """Batch: place the changes and send every frame held. Safe to call again."""
        if not self._held:
            return
        held, self._held = self._held, []
        self._place(held)
        for frame, eventpoint in held:
            self._send(frame, eventpoint)

    def summary(self) -> str:
        """What the face showed and which changes were not used, for the log."""
        for _, _, change in self._timed:
            self._skip(change, "past the end of the reply")
        for k, _, change in self._by_sentence:
            self._skip(change, f"the reply has {len(self._breaks.at)} breaks, not {k}")
        self._timed, self._by_sentence = [], []
        faces = [self._shown[0][1]]
        faces += [f"{label} at {index * FRAME_S:.2f} s" for index, label in self._shown[1:]]
        text = f"face {', '.join(faces)}"
        return text + (f"; skipped {'; '.join(self._skipped)}" if self._skipped else "")

    def _place(self, held: list[tuple[Frame, dict]]) -> None:
        total = len(held)
        breaks = _Breaks(self._break_frames, self._quiet_rms)
        for index, (frame, _) in enumerate(held):
            breaks.step(self._sent + index, frame, False)
        snap = _frames(SNAP_S)
        earliest = 0  # a snapped change never lands before the one given before it
        for change in self._unplaced:
            self._seq += 1
            if change.share is not None:
                point = self._sent + min(round(change.share * total), total - 1)
                near = [b for b in breaks.at if b >= earliest and abs(b - point) <= snap]
                place = min(near, key=lambda b: abs(b - point)) if near else point
            elif change.sentence is not None and change.sentence <= len(breaks.at):
                place = breaks.at[change.sentence - 1]
            else:
                self._skip(change, f"the clip has {len(breaks.at)} breaks")
                continue
            self._timed.append((place, self._seq, change))
            earliest = place
        self._unplaced = []

    def _send(self, frame: Frame, eventpoint: dict) -> None:
        index = self._sent
        self._breaks.step(index, frame, index in self._holds)
        self._holds.discard(index)
        self._apply_due(index)
        tagged = dict(eventpoint)
        tagged["emotion"] = self._face
        self._sink(frame, tagged)
        self._sent += 1

    def _apply_due(self, index: int) -> None:
        # a change by sentence is due once its break is heard, or now if it came after it
        heard = len(self._breaks.at)
        due_by_sentence = [(index, seq, c) for k, seq, c in self._by_sentence if k <= heard]
        if due_by_sentence:
            self._by_sentence = [e for e in self._by_sentence if e[0] > heard]
            self._timed.extend(due_by_sentence)
        due = sorted(e for e in self._timed if e[0] <= index)
        if not due:
            return
        self._timed = [e for e in self._timed if e[0] > index]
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
