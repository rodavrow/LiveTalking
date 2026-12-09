"""Session recorder: writes what a session outputs to an MP4, without ever slowing the output.

The render thread hands each output frame to Recording.push(), which only copies it into a
bounded queue; when the queue is full the frame is dropped and counted. A writer thread per
recording feeds the video to an ffmpeg encoder process and the audio to a WAV file. A
dropped frame is filled in by repeating the last frame written and silence, so the file keeps
the output's timeline: N frames pushed is always N / fps seconds of file.

finish() only asks the writer to stop; the writer then muxes video and audio into
<id>.mp4 and writes <id>.json beside it, off the caller's thread.

Cues: reply start/end events ride on the audio frames' userdata (status, reply_id), so each
reply's start and end are known in recording time, frame-exact.
"""

from __future__ import annotations

import json
import os
import queue
import re
import shutil
import subprocess
import threading
import time
import uuid
import wave
from collections.abc import Callable, Sequence
from typing import Literal, Protocol

import numpy as np

from utils.logger import logger

State = Literal["recording", "finishing", "ready", "failed"]
DeleteResult = Literal["deleted", "unknown", "busy"]
AudioChunk = tuple  # (pcm: np.ndarray[int16], userdata: dict, is_speech: bool)

SAMPLE_RATE = 16000
QUEUE_FRAMES = 25            # 1 s at 25 fps; beyond that, frames are dropped, never waited on
ENCODER_CLOSE_TIMEOUT_S = 120
MUX_TIMEOUT_S = 600
PROBE_TIMEOUT_S = 20
IDLE_FINISH_S = 30          # a session outputs frames even when idle; none for this long = gone

_ID_RE = re.compile(r"[0-9a-f]{32}")
_FILE_RE = re.compile(r"([0-9a-f]{32})\.(.+)")
CODEC_CHOICES = {"x264": "libx264", "nvenc": "h264_nvenc"}


def valid_recording_id(recording_id: object) -> bool:
    return isinstance(recording_id, str) and _ID_RE.fullmatch(recording_id) is not None


class EncoderError(Exception):
    """ffmpeg failed or could not be started."""


class VideoEncoder(Protocol):
    def write(self, data: bytes) -> None: ...
    def close(self) -> None: ...


class Codec(Protocol):
    def open_video(self, path: str, width: int, height: int, fps: int) -> VideoEncoder: ...
    def mux(self, video_path: str, wav_path: str, out_path: str) -> None: ...


# ─── ffmpeg ─────────────────────────────────────────────────────────────────────

def _nice_prefix() -> list[str]:
    # The encoder runs below the server's priority, so it gives way to inference.
    return ["nice", "-n", "10"] if shutil.which("nice") else []


def video_command(codec: str, path: str, width: int, height: int, fps: int) -> list[str]:
    if codec == "h264_nvenc":
        # constant quality: -cq only holds with VBR and no average-bitrate target
        codec_args = ["-c:v", "h264_nvenc", "-preset", "p4", "-rc", "vbr", "-cq", "23",
                      "-b:v", "0"]
    else:
        codec_args = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23"]
    return [*_nice_prefix(), "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}", "-r", str(fps),
            "-i", "pipe:0", "-an",
            # yuv420p needs even sizes
            "-vf", "crop=trunc(iw/2)*2:trunc(ih/2)*2",
            *codec_args, "-pix_fmt", "yuv420p", "-f", "mp4", "-y", path]


def mux_command(video_path: str, wav_path: str, out_path: str) -> list[str]:
    return [*_nice_prefix(), "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
            "-i", video_path, "-i", wav_path, "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "copy", "-c:a", "aac", "-b:a", "128k",
            "-movflags", "+faststart", "-f", "mp4", "-y", out_path]


def probe_encoder(codec: str) -> bool:
    """Whether ffmpeg can encode with this codec here (h264_nvenc needs the GPU's video engine)."""
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
           "-f", "lavfi", "-i", "color=c=black:s=256x256:r=25:d=0.2",
           "-c:v", codec, "-f", "null", "-"]
    try:
        result = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                stderr=subprocess.PIPE, timeout=PROBE_TIMEOUT_S, check=False)
    except (OSError, subprocess.TimeoutExpired) as e:
        logger.warning("recorder: probing %s failed: %s", codec, e)
        return False
    if result.returncode != 0:
        logger.info("recorder: %s not usable: %s", codec, _tail(result.stderr))
    return result.returncode == 0


def choose_codec(choice: str, probe: Callable[[str], bool] = probe_encoder) -> str:
    """'x264' / 'nvenc' as asked; 'auto' is NVENC when it works here, else libx264."""
    if choice in CODEC_CHOICES:
        return CODEC_CHOICES[choice]
    if choice == "auto":
        return "h264_nvenc" if probe("h264_nvenc") else "libx264"
    raise ValueError(f"unknown record encoder {choice!r}; use auto, nvenc or x264")


def _tail(stderr: bytes | None, limit: int = 400) -> str:
    return (stderr or b"").decode("utf-8", "replace").strip()[-limit:]


class FfmpegVideoEncoder:
    def __init__(self, cmd: list[str], log_path: str):
        self._log_path = log_path
        # stays open for the encoder's lifetime; closed in close()/abort()
        self._log = open(log_path, "wb")  # noqa: SIM115
        try:
            self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                                          stdout=subprocess.DEVNULL, stderr=self._log)
        except OSError as e:
            self._log.close()
            raise EncoderError(f"cannot start ffmpeg: {e}") from e

    def write(self, data: bytes) -> None:
        assert self._proc.stdin is not None
        self._proc.stdin.write(data)

    def close(self) -> None:
        try:
            if self._proc.stdin is not None:
                try:
                    self._proc.stdin.close()
                except BrokenPipeError:
                    pass  # ffmpeg already exited; its return code and log say why
            returncode = self._proc.wait(timeout=ENCODER_CLOSE_TIMEOUT_S)
        except subprocess.TimeoutExpired as e:
            self.abort()
            raise EncoderError("video encoder did not finish in time") from e
        finally:
            self._log.close()
        if returncode != 0:
            with open(self._log_path, "rb") as f:
                raise EncoderError(f"video encoder exited with {returncode}: {_tail(f.read())}")

    def abort(self) -> None:
        if self._proc.poll() is None:
            self._proc.kill()
            self._proc.wait()
        self._log.close()


class FfmpegCodec:
    """Encodes with ffmpeg processes; the codec is chosen once, on first use or warm_up()."""

    def __init__(self, choice: str = "auto"):
        if choice not in CODEC_CHOICES and choice != "auto":
            raise ValueError(f"unknown record encoder {choice!r}; use auto, nvenc or x264")
        self._choice = choice
        self._codec: str | None = None
        self._lock = threading.Lock()

    def warm_up(self) -> None:
        """Probe in the background, so the first recording does not wait for it."""
        threading.Thread(target=self.codec_name, name="recorder-probe", daemon=True).start()

    def codec_name(self) -> str:
        with self._lock:
            if self._codec is None:
                self._codec = choose_codec(self._choice)
                logger.info("recorder: encoding video with %s", self._codec)
            return self._codec

    def open_video(self, path: str, width: int, height: int, fps: int) -> VideoEncoder:
        cmd = video_command(self.codec_name(), path, width, height, fps)
        return FfmpegVideoEncoder(cmd, path + ".log")

    def mux(self, video_path: str, wav_path: str, out_path: str) -> None:
        try:
            result = subprocess.run(mux_command(video_path, wav_path, out_path),
                                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                                    stderr=subprocess.PIPE, timeout=MUX_TIMEOUT_S, check=False)
        except (OSError, subprocess.TimeoutExpired) as e:
            raise EncoderError(f"mux failed: {e}") from e
        if result.returncode != 0:
            raise EncoderError(f"mux exited with {result.returncode}: {_tail(result.stderr)}")


# ─── recordings ─────────────────────────────────────────────────────────────────

class _Cues:
    """Reply start/end in recording time, from the status/reply_id on the audio frames."""

    def __init__(self, fps: int):
        self._fps = fps
        self.closed: list[dict] = []
        self._open: dict | None = None

    def add(self, index: int, audio: Sequence[AudioChunk]) -> None:
        n = len(audio)
        for i, (_, userdata, is_speech) in enumerate(audio):
            userdata = userdata or {}
            status = userdata.get("status")
            start = (index + i / n) / self._fps
            end = (index + (i + 1) / n) / self._fps
            if status == "start":
                self._close()
                self._open = {"reply_id": userdata.get("reply_id"), "start": start, "end": end}
                continue
            if self._open is None:
                continue
            if is_speech:
                self._open["end"] = end
            if status == "end":
                self._close()

    def _close(self) -> None:
        if self._open is not None:
            self.closed.append(self._open)
            self._open = None

    def snapshot(self) -> list[dict]:
        cues = self.closed + ([self._open] if self._open is not None else [])
        return [{"reply_id": c["reply_id"], "start": round(c["start"], 3),
                 "end": round(c["end"], 3)} for c in cues]


class Recording:
    """One recording of one session. push() runs on the render thread and never blocks."""

    def __init__(self, recording_id: str, sessionid: str, directory: str, codec: Codec,
                 fps: int, queue_frames: int, max_frames: int, clock: Callable[[], float],
                 idle_finish_s: float = IDLE_FINISH_S):
        self.id = recording_id
        self.sessionid = sessionid
        self.created = clock()
        self.file_path = os.path.join(directory, f"{recording_id}.mp4")
        self._dir = directory
        self._codec = codec
        self._fps = fps
        self._max_frames = max_frames
        self._clock = clock
        self._idle_finish_s = idle_finish_s
        self._samples_per_frame = SAMPLE_RATE // fps

        self._lock = threading.Lock()
        self._state: State = "recording"
        self._error: str | None = None
        self._started: float | None = None
        self._size: tuple[int, int] | None = None   # (height, width)
        self._pushed = 0
        self._dropped = 0
        self._cues = _Cues(fps)

        self._queue: queue.Queue = queue.Queue(maxsize=queue_frames)
        self._finish_requested = threading.Event()
        self._done = threading.Event()
        # writer-thread state
        self._encoder: VideoEncoder | None = None
        self._wav: wave.Wave_write | None = None
        self._written = 0
        self._last_frame: bytes | None = None

        self._thread = threading.Thread(target=self._run, name=f"recorder-{recording_id[:8]}",
                                         daemon=True)
        self._thread.start()

    def _path(self, suffix: str) -> str:
        return os.path.join(self._dir, f"{self.id}.{suffix}")

    # ─── producer side (render thread) ──────────────────────────────

    def push(self, video: np.ndarray, audio: Sequence[AudioChunk]) -> None:
        """Hand over one output frame and its audio chunks. Drops rather than waits."""
        with self._lock:
            if self._state != "recording":
                return
            index = self._pushed
            self._pushed += 1
            if self._started is None:
                self._started = self._clock()
            self._cues.add(index, audio)
            if self._size is None:
                self._size = video.shape[:2]
            fits = video.shape[:2] == self._size and not self._queue.full()
            if not fits:
                self._dropped += 1
            reached_max = self._pushed >= self._max_frames
        if fits:
            pcm = b"".join(np.asarray(chunk[0], dtype=np.int16).tobytes() for chunk in audio)
            try:
                self._queue.put_nowait((index, video.tobytes(), video.shape[:2], pcm))
            except queue.Full:
                with self._lock:
                    self._dropped += 1
        if reached_max:
            logger.info("recording %s reached its maximum length; finishing", self.id)
            self.finish()

    def finish(self) -> None:
        """Stop recording; the file is finished on the writer thread. Returns at once."""
        with self._lock:
            if self._state == "recording":
                self._state = "finishing"
        self._finish_requested.set()

    def wait(self, timeout: float | None = None) -> bool:
        return self._done.wait(timeout)

    @property
    def state(self) -> State:
        with self._lock:
            return self._state

    def info(self) -> dict:
        with self._lock:
            height, width = self._size or (0, 0)
            info = {
                "id": self.id,
                "sessionid": self.sessionid,
                "state": self._state,
                "created": self.created,
                "started": self._started,
                "seconds": round(self._pushed / self._fps, 3),
                "width": width,
                "height": height,
                "dropped_frames": self._dropped,
                "cues": self._cues.snapshot(),
            }
            if self._error is not None:
                info["error"] = self._error
            return info

    # ─── writer thread ──────────────────────────────────────────────

    def _run(self) -> None:
        try:
            last_item = time.monotonic()
            while True:
                try:
                    item = self._queue.get(timeout=0.1)
                except queue.Empty:
                    if self._finish_requested.is_set():
                        break
                    if time.monotonic() - last_item > self._idle_finish_s:
                        logger.warning("recording %s got no frames for %.0f s; finishing it",
                                       self.id, self._idle_finish_s)
                        self.finish()
                    continue
                last_item = time.monotonic()
                self._write_item(*item)
            self._finalize()
        except Exception as e:  # noqa: BLE001 - any failure ends the recording, logged in _fail
            self._fail(e)
        finally:
            self._done.set()

    def _write_item(self, index: int, frame: bytes, size: tuple[int, int], pcm: bytes) -> None:
        if self._encoder is None:
            height, width = size
            self._encoder = self._codec.open_video(self._path("video.mp4"), width, height,
                                                   self._fps)
            # open until _finalize()/_fail()
            self._wav = wave.open(self._path("wav"), "wb")  # noqa: SIM115
            self._wav.setnchannels(1)
            self._wav.setsampwidth(2)
            self._wav.setframerate(SAMPLE_RATE)
        self._fill_to(index)
        self._encoder.write(frame)
        assert self._wav is not None
        self._wav.writeframesraw(pcm)
        self._last_frame = frame
        self._written = index + 1

    def _fill_to(self, index: int) -> None:
        """Repeat the last frame, with silence, for frames that were dropped."""
        assert self._encoder is not None and self._wav is not None
        silence = b"\0" * (self._samples_per_frame * 2)
        while self._written < index and self._last_frame is not None:
            self._encoder.write(self._last_frame)
            self._wav.writeframesraw(silence)
            self._written += 1

    def _finalize(self) -> None:
        if self._encoder is None:
            raise EncoderError("no frames were recorded")
        with self._lock:
            total = self._pushed
        self._fill_to(total)
        self._encoder.close()
        assert self._wav is not None
        self._wav.close()
        part = self._path("part.mp4")
        self._codec.mux(self._path("video.mp4"), self._path("wav"), part)
        # Sidecar first, file second, "ready" last: a crash in between never leaves an mp4
        # without its sidecar (a restart would delete it), and DELETE stays refused until done.
        _write_json(self._path("json"), dict(self.info(), state="ready"))
        os.replace(part, self.file_path)
        with self._lock:
            self._state = "ready"
        self._remove_files(keep=("mp4", "json"))
        logger.info("recording %s ready: %s", self.id, self.file_path)

    def _fail(self, error: BaseException) -> None:
        logger.error("recording %s of session %s failed: %s", self.id, self.sessionid, error,
                     exc_info=not isinstance(error, EncoderError))
        with self._lock:
            self._state = "failed"
            self._error = str(error)
        abort = getattr(self._encoder, "abort", None)
        if abort is not None:
            abort()
        if self._wav is not None:
            try:
                self._wav.close()
            except Exception:  # noqa: BLE001 - the file is removed next anyway
                logger.debug("recording %s: closing the wav failed", self.id, exc_info=True)
        self._remove_files(keep=())

    def _remove_files(self, keep: Sequence[str]) -> None:
        _remove_id_files(self._dir, self.id, keep)


class StoredRecording:
    """A ready recording read back from its sidecar after a restart."""

    def __init__(self, info: dict, file_path: str):
        self._info = info
        self.id: str = info["id"]
        self.sessionid: str = info.get("sessionid", "")
        self.created: float = float(info.get("created") or 0)
        self.file_path = file_path
        self.state: State = "ready"

    def info(self) -> dict:
        return dict(self._info)

    def finish(self) -> None:
        pass

    def wait(self, timeout: float | None = None) -> bool:
        return True


def _write_json(path: str, data: dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f)
    os.replace(tmp, path)


def _remove_id_files(directory: str, recording_id: str, keep: Sequence[str]) -> None:
    for name in os.listdir(directory):
        m = _FILE_RE.fullmatch(name)
        if m and m.group(1) == recording_id and m.group(2) not in keep:
            try:
                os.remove(os.path.join(directory, name))
            except FileNotFoundError:
                pass


class RecordingStore:
    """All recordings of this server, in one directory as <id>.mp4 + <id>.json."""

    def __init__(self, directory: str, codec: Codec, fps: int = 25,
                 queue_frames: int = QUEUE_FRAMES, max_seconds: float = 3600,
                 keep_days: float = 7, clock: Callable[[], float] = time.time,
                 idle_finish_s: float = IDLE_FINISH_S):
        self._dir = directory
        self._codec = codec
        self._fps = fps
        self._queue_frames = queue_frames
        self._max_frames = max(1, int(max_seconds * fps))
        self._keep_s = keep_days * 86400 if keep_days else None
        self._clock = clock
        self._idle_finish_s = idle_finish_s
        self._lock = threading.Lock()
        self._recordings: dict[str, Recording | StoredRecording] = {}
        os.makedirs(directory, exist_ok=True)
        self._load()

    def _load(self) -> None:
        """Take back ready recordings; remove what unfinished ones left behind."""
        names = os.listdir(self._dir)
        ids = {m.group(1) for m in map(_FILE_RE.fullmatch, names) if m}
        for recording_id in ids:
            stored = self._read_sidecar(recording_id)
            if stored is None:
                _remove_id_files(self._dir, recording_id, keep=())
            else:
                _remove_id_files(self._dir, recording_id, keep=("mp4", "json"))
                self._recordings[recording_id] = stored

    def _read_sidecar(self, recording_id: str) -> StoredRecording | None:
        path = os.path.join(self._dir, f"{recording_id}.json")
        file_path = os.path.join(self._dir, f"{recording_id}.mp4")
        if not (os.path.isfile(path) and os.path.isfile(file_path)):
            return None
        try:
            with open(path, encoding="utf-8") as f:
                info = json.load(f)
        except (OSError, ValueError) as e:
            logger.warning("recording %s: unreadable sidecar, removing it: %s", recording_id, e)
            return None
        if info.get("id") != recording_id or info.get("state") != "ready":
            return None
        return StoredRecording(info, file_path)

    def start(self, sessionid: str) -> Recording:
        self._prune()
        recording_id = uuid.uuid4().hex
        rec = Recording(recording_id, sessionid, self._dir, self._codec, self._fps,
                        self._queue_frames, self._max_frames, self._clock,
                        self._idle_finish_s)
        with self._lock:
            self._recordings[recording_id] = rec
        logger.info("recording %s started for session %s", recording_id, sessionid)
        return rec

    def get(self, recording_id: str) -> Recording | StoredRecording | None:
        with self._lock:
            return self._recordings.get(recording_id)

    def list(self) -> list[Recording | StoredRecording]:
        with self._lock:
            recordings = list(self._recordings.values())
        return sorted(recordings, key=lambda r: r.created, reverse=True)

    def latest_ready_for_session(self, sessionid: str) -> Recording | StoredRecording | None:
        for rec in self.list():
            if rec.sessionid == sessionid and rec.state == "ready":
                return rec
        return None

    def delete(self, recording_id: str) -> DeleteResult:
        with self._lock:
            rec = self._recordings.get(recording_id)
            if rec is None:
                return "unknown"
            if rec.state in ("recording", "finishing"):
                return "busy"
            del self._recordings[recording_id]
        _remove_id_files(self._dir, recording_id, keep=())
        logger.info("recording %s deleted", recording_id)
        return "deleted"

    def finish_all(self, timeout: float) -> None:
        """Finish every active recording and wait for the files, up to timeout in all."""
        active = [r for r in self.list() if r.state in ("recording", "finishing")]
        for rec in active:
            rec.finish()
        deadline = time.monotonic() + timeout
        for rec in active:
            rec.wait(max(0.0, deadline - time.monotonic()))

    def _prune(self) -> None:
        if self._keep_s is None:
            return
        cutoff = self._clock() - self._keep_s
        for rec in self.list():
            if rec.state in ("ready", "failed") and rec.created < cutoff:
                logger.info("recording %s is older than the keep time; removing it", rec.id)
                self.delete(rec.id)
