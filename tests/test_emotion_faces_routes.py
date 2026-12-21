"""Face changes on /humanaudio, /set_emotion and /stream_audio, and the admin switch.

Requests without faces, servers without the switch and sessions without emotions run as
before: the existing route tests (no face_switch in their app) cover that path in full.
"""

import asyncio
import io
import json
import warnings
from types import SimpleNamespace
from unittest import mock

import aiohttp
import numpy as np
import test_emotion_routes as emotion_routes
from aiohttp import web
from aiohttp.test_utils import AioHTTPTestCase
from test_emotion_routes import LABELS, NEUTRAL_SET, FakeSession
from test_emotion_store import FakeLoader
from test_stream_audio_routes import StreamSession

from avatars.emotion import EmotionConfig, EmotionController, EmotionSetStore
from avatars.face_timeline import FaceSwitch, FaceTuning

LOUD_FRAME = np.full(320, 3000, dtype="<i2").tobytes()
UNAVAILABLE = "needs model wav2lip with emotion_enabled"


def setUpModule():
    emotion_routes.setUpModule()


def tearDownModule():
    emotion_routes.tearDownModule()


def happy_and_sad():
    """A controller whose happy and sad sets are ready."""
    store = EmotionSetStore(FakeLoader(), start_thread=lambda fn: None)
    store.preload(["h", "s"], NEUTRAL_SET)
    return EmotionController(NEUTRAL_SET, EmotionConfig({"happy": "h", "sad": "s"}, True),
                             store, LABELS, 30.0)


class UploadSession(FakeSession):
    """put_audio_file cuts raw s16le bytes into 20 ms frames, like BaseAvatar's."""

    def __init__(self, with_emotion=True):
        super().__init__("x", with_emotion)
        if with_emotion:
            self.emotion = happy_and_sad()
        self.frames = []
        self.sinks = []

    def put_audio_frame(self, frame, eventpoint):
        self.frames.append((frame, dict(eventpoint)))

    def put_audio_file(self, filebytes, datainfo, sink=None):
        self.datainfos.append(dict(datainfo))
        self.sinks.append(sink)
        put = sink or self.put_audio_frame
        samples = np.frombuffer(filebytes, dtype="<i2").astype(np.float32) / 32768
        frames = samples.reshape(-1, 320)
        for i, frame in enumerate(frames):
            eventpoint = {}
            if i == 0:
                eventpoint = {"status": "start"}
            if i == len(frames) - 1:
                eventpoint = {"status": "end"}
            eventpoint.update(datainfo)
            put(frame, eventpoint)


def faces_of(session):
    return [eventpoint.get("emotion") for _, eventpoint in session.frames]


class FacesTestCase(AioHTTPTestCase):
    enabled = True
    unavailable = None

    async def get_application(self):
        routes = emotion_routes.routes
        app = web.Application()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", web.NotAppKeyWarning)
            app["opt"] = SimpleNamespace(emotion_labels_parsed=LABELS)
            app["face_switch"] = self.face_switch = FaceSwitch(self.enabled,
                                                               unavailable=self.unavailable)
        app.router.add_post("/humanaudio", routes.humanaudio)
        app.router.add_get("/stream_audio", routes.stream_audio)
        app.router.add_post("/set_emotion", routes.set_emotion)
        app.router.add_post("/interrupt_talk", routes.interrupt_talk)
        app.router.add_get("/api/admin/emotion_faces", routes.admin_emotion_faces)
        app.router.add_post("/api/admin/emotion_faces", routes.admin_emotion_faces)
        return app

    def use_session(self, session):
        patcher = mock.patch.object(emotion_routes.routes.session_manager, "sessions",
                                    {"s1": session})
        patcher.start()
        self.addCleanup(patcher.stop)
        return session

    async def set_emotion(self, **body):
        resp = await self.client.post("/set_emotion", data=json.dumps({"sessionid": "s1", **body}))
        return await resp.json()

    async def upload(self, faces=None, emotion: str | None = "happy", frames=50):
        form = aiohttp.FormData()
        form.add_field("sessionid", "s1")
        form.add_field("file", io.BytesIO(LOUD_FRAME * frames), filename="a.raw")
        if emotion is not None:
            form.add_field("emotion", emotion)
        if faces is not None:
            form.add_field("faces", faces if isinstance(faces, str) else json.dumps(faces))
        resp = await self.client.post("/humanaudio", data=form)
        return await resp.json()

    async def switch(self, body):
        resp = await self.client.post("/api/admin/emotion_faces", data=json.dumps(body))
        return await resp.json()


class HumanaudioFacesTests(FacesTestCase):
    async def test_faces_change_the_face_at_their_time(self):
        session = self.use_session(UploadSession())
        with self.assertLogs(level="INFO") as logs:
            body = await self.upload([{"emotion": "sad", "at_s": 0.5}])
        self.assertEqual(body["code"], 0)
        # the switch leads the change by the 0.24 s cross-fade
        self.assertEqual(faces_of(session), ["happy"] * 13 + ["sad"] * 37)
        self.assertEqual(session.frames[-1][1]["status"], "end")
        self.assertTrue(any("humanaudio face happy, sad at 0.26 s" in line
                            for line in logs.output))

    async def test_without_faces_the_upload_is_unchanged(self):
        session = self.use_session(UploadSession())
        await self.upload()
        self.assertEqual(session.sinks, [None])
        self.assertEqual(set(faces_of(session)), {"happy"})

    async def test_bad_faces_are_ignored_and_the_clip_still_plays(self):
        for faces in ("not json", '{"emotion": "sad"}', [{"emotion": "sad"}]):
            with self.subTest(faces=faces):
                session = self.use_session(UploadSession())
                with self.assertLogs(level="WARNING") as logs:
                    body = await self.upload(faces)
                self.assertEqual(body["code"], 0)
                self.assertEqual(session.sinks, [None])
                self.assertEqual(len(session.frames), 50)
                self.assertTrue(any("humanaudio: faces ignored" in line for line in logs.output))

    async def test_a_face_without_a_set_keeps_the_current_face(self):
        session = self.use_session(UploadSession())
        await self.upload([{"emotion": "angry", "at_s": 0.2}, {"emotion": "bogus", "at_s": 0.4}])
        self.assertEqual(set(faces_of(session)), {"happy"})

    async def test_pending_faces_apply_to_the_next_upload_only(self):
        session = self.use_session(UploadSession())
        await self.set_emotion(emotion="happy", faces=[{"emotion": "sad", "at_s": 0.5}])
        await self.upload(emotion=None)
        await self.upload(emotion=None)
        self.assertEqual(faces_of(session)[:50], ["happy"] * 13 + ["sad"] * 37)
        self.assertEqual(set(faces_of(session)[50:]), {"neutral"})

    async def test_the_uploads_own_faces_win_over_pending_ones(self):
        session = self.use_session(UploadSession())
        await self.set_emotion(emotion="happy", faces=[{"emotion": "sad", "at_s": 0.5}])
        await self.upload([], emotion=None)
        self.assertEqual(session.sinks, [None])
        self.assertEqual(set(faces_of(session)), {"happy"})

    async def test_a_bad_faces_field_also_drops_the_pending_faces(self):
        session = self.use_session(UploadSession())
        await self.set_emotion(emotion="happy", faces=[{"emotion": "sad", "at_s": 0.5}])
        with self.assertLogs(level="WARNING"):
            await self.upload("not json", emotion=None)
        self.assertEqual(set(faces_of(session)), {"happy"})

    async def test_a_session_without_emotions_ignores_faces(self):
        session = self.use_session(UploadSession(with_emotion=False))
        await self.upload([{"emotion": "sad", "at_s": 0.5}])
        self.assertEqual(session.sinks, [None])
        self.assertNotIn("emotion", session.frames[0][1])


class HumanaudioSwitchedOffTests(FacesTestCase):
    enabled = False

    async def test_faces_are_ignored_while_the_switch_is_off(self):
        session = self.use_session(UploadSession())
        with self.assertLogs(level="INFO") as logs:
            await self.upload([{"emotion": "sad", "at_s": 0.5}])
        self.assertEqual(session.sinks, [None])
        self.assertEqual(set(faces_of(session)), {"happy"})
        self.assertTrue(any("face changes off on this server, 1 ignored" in line
                            for line in logs.output))


class SetEmotionFacesTests(FacesTestCase):
    async def test_faces_wait_with_the_emotion_and_are_counted(self):
        session = self.use_session(UploadSession())
        body = await self.set_emotion(emotion="happy", faces=[{"emotion": "sad", "at_s": 1}])
        self.assertEqual(body["data"], {"emotion": "happy", "sessions": 1, "faces": 1})
        self.assertEqual(session.emotion._pending.take_all()[1][0].emotion, "sad")

    async def test_without_faces_the_answer_is_as_before(self):
        self.use_session(UploadSession())
        body = await self.set_emotion(emotion="happy")
        self.assertEqual(body["data"], {"emotion": "happy", "sessions": 1})

    async def test_bad_faces_still_set_the_emotion(self):
        session = self.use_session(UploadSession())
        for faces in ("x", [{"emotion": "sad", "at_s": -1}], {"emotion": "sad"}, 3):
            with self.subTest(faces=faces):
                with self.assertLogs(level="WARNING") as logs:
                    body = await self.set_emotion(emotion="happy", faces=faces)
                self.assertEqual((body["code"], body["data"]),
                                 (0, {"emotion": "happy", "sessions": 1, "faces": 0}))
                self.assertEqual(session.emotion.pending_name, "happy")
                self.assertTrue(any("set_emotion: faces ignored" in line
                                    for line in logs.output))


class StreamCase(FacesTestCase):
    async def open(self, emotion="happy"):
        params = {"sessionid": "s1", "reply_id": "r1", "emotion": emotion}
        ws = await self.client.ws_connect("/stream_audio", params=params)
        self.assertEqual((await ws.receive_json(timeout=2))["type"], "ready")
        return ws

    async def finish(self, ws):
        await ws.send_str(json.dumps({"type": "end"}))
        msg = await ws.receive(timeout=2)
        self.assertEqual(msg.type, aiohttp.WSMsgType.CLOSE)

    async def wait_for(self, condition):
        """Wait (at most 2 s) for the server to act on a message that gets no answer."""
        for _ in range(200):
            if condition():
                return
            await asyncio.sleep(0.01)
        self.fail("condition not met within 2 s")

    async def face(self, ws, **change):
        await ws.send_str(json.dumps({"type": "face", **change}))


class StreamFacesTests(StreamCase):
    async def test_a_face_message_changes_the_face_at_its_time(self):
        session = self.use_session(StreamSession())
        session.emotion = happy_and_sad()
        ws = await self.open()
        await self.face(ws, emotion="sad", at_s=0.4)
        with self.assertLogs(level="INFO") as logs:
            await ws.send_bytes(LOUD_FRAME * 40)
            await self.finish(ws)
        self.assertEqual(faces_of(session), ["happy"] * 8 + ["sad"] * 32)
        self.assertTrue(any("stream_audio reply r1 face happy, sad at 0.16 s" in line
                            for line in logs.output))

    async def test_a_change_by_sentence_waits_for_the_hold(self):
        session = self.use_session(StreamSession())
        session.emotion = happy_and_sad()
        ws = await self.open()
        await self.face(ws, emotion="sad", sentence=1)
        await ws.send_bytes(LOUD_FRAME * 20)
        await ws.send_str(json.dumps({"type": "hold"}))
        await ws.send_bytes(LOUD_FRAME * 20)
        await self.finish(ws)
        self.assertEqual(faces_of(session), ["happy"] * 20 + ["sad"] * 20)

    async def test_interrupt_drops_the_frames_held_for_a_switch(self):
        session = self.use_session(StreamSession())
        session.emotion = happy_and_sad()
        ws = await self.open()
        await self.face(ws, emotion="sad", at_s=1.0)  # frames 38-49 wait for frame 50
        await ws.send_bytes(LOUD_FRAME * 45)
        # the feeder keeps frame 44 back; read-ahead keeps the newest 12 of the 44 back
        await self.wait_for(lambda: len(session.frames) == 32)
        await self.client.post("/interrupt_talk", data=json.dumps({"sessionid": "s1"}))
        msg = await ws.receive(timeout=2)
        self.assertEqual(msg.type, aiohttp.WSMsgType.TEXT)  # {"type": "cancelled"}
        await ws.close()
        self.assertEqual(len(session.frames), 32)

    async def test_a_bad_face_message_is_ignored_and_the_stream_goes_on(self):
        session = self.use_session(StreamSession())
        session.emotion = happy_and_sad()
        ws = await self.open()
        with self.assertLogs(level="WARNING") as logs:
            await self.face(ws, emotion="sad")
            await ws.send_bytes(LOUD_FRAME * 20)
            await self.finish(ws)
        self.assertEqual(faces_of(session), ["happy"] * 20)
        self.assertTrue(any("face change ignored: a face change needs" in line
                            for line in logs.output))

    async def test_pending_faces_apply_to_the_next_stream(self):
        session = self.use_session(StreamSession())
        session.emotion = happy_and_sad()
        await self.set_emotion(emotion="happy", faces=[{"emotion": "sad", "at_s": 0.5}])
        ws = await self.open(emotion="")
        await ws.send_bytes(LOUD_FRAME * 40)
        await self.finish(ws)
        self.assertEqual(faces_of(session), ["happy"] * 13 + ["sad"] * 27)


class StreamSwitchedOffTests(StreamCase):
    enabled = False

    async def test_a_face_message_is_ignored(self):
        session = self.use_session(StreamSession())
        session.emotion = happy_and_sad()
        ws = await self.open()
        with self.assertLogs(level="INFO") as logs:
            await self.face(ws, emotion="sad", at_s=0.4)
            await ws.send_bytes(LOUD_FRAME * 40)
            await self.finish(ws)
        self.assertEqual(faces_of(session), ["happy"] * 40)
        self.assertTrue(any("face change ignored, face changes are off" in line
                            for line in logs.output))

    async def test_pending_faces_are_ignored(self):
        session = self.use_session(StreamSession())
        session.emotion = happy_and_sad()
        await self.set_emotion(emotion="happy", faces=[{"emotion": "sad", "at_s": 0.2}])
        ws = await self.open(emotion="")
        await ws.send_bytes(LOUD_FRAME * 20)
        await self.finish(ws)
        self.assertEqual(faces_of(session), ["happy"] * 20)


class AdminSwitchTests(FacesTestCase):
    async def test_get_shows_the_state(self):
        body = await (await self.client.get("/api/admin/emotion_faces")).json()
        self.assertEqual(body["data"], {"enabled": True, "unavailable": None,
                                        "break_s": 0.3, "lead_s": 0.24, "min_pause_s": 0.06})

    async def test_off_applies_to_the_next_upload_and_on_again(self):
        session = self.use_session(UploadSession())
        faces = [{"emotion": "sad", "at_s": 0.0}]
        body = await self.switch({"enabled": False})
        self.assertEqual((body["code"], body["data"]["enabled"]), (0, False))
        await self.upload(faces, frames=5)
        body = await self.switch({"enabled": True})
        self.assertTrue(body["data"]["enabled"])
        await self.upload(faces, frames=5)
        self.assertEqual(faces_of(session), ["happy"] * 5 + ["sad"] * 5)

    async def test_enabled_must_be_a_boolean(self):
        for body in ({"enabled": "true"}, {"enabled": 1}):
            with self.subTest(body=body):
                reply = await self.switch(body)
                self.assertEqual((reply["code"], reply["msg"]),
                                 (-1, "enabled must be true or false"))
        self.assertTrue(self.face_switch.enabled)

    async def test_timing_changes_apply_to_the_next_reply(self):
        session = self.use_session(UploadSession())
        body = await self.switch({"lead_s": 0.1})
        self.assertEqual((body["code"], body["data"]["lead_s"]), (0, 0.1))
        await self.upload([{"emotion": "sad", "at_s": 0.5}], frames=40)
        self.assertEqual(faces_of(session).index("sad"), 20)

    async def test_bad_settings_are_refused_with_the_reason_and_change_nothing(self):
        cases = [({"lead_s": 0.25}, "lead_s must be a multiple of 0.02 from 0.0 to 1.0 s"),
                 ({"break_s": "0.3"}, "break_s must be a number"),
                 ({"fade_s": 0.2}, "unknown setting 'fade_s'"),
                 ({}, "nothing to change"),
                 (["enabled"], "invalid json")]
        for body, msg in cases:
            with self.subTest(body=body):
                reply = await self.switch(body)
                self.assertEqual(reply["code"], -1)
                self.assertTrue(reply["msg"].startswith(msg), reply["msg"])
        self.assertEqual(self.face_switch.tuning, FaceTuning())

    async def test_bad_json_is_refused(self):
        resp = await self.client.post("/api/admin/emotion_faces", data="{")
        self.assertEqual((await resp.json())["msg"], "invalid json")


class AdminSwitchUnavailableTests(FacesTestCase):
    unavailable = UNAVAILABLE

    async def test_get_shows_why_it_is_off(self):
        body = await (await self.client.get("/api/admin/emotion_faces")).json()
        self.assertEqual((body["data"]["enabled"], body["data"]["unavailable"]),
                         (False, UNAVAILABLE))

    async def test_turning_on_is_an_error_that_says_why(self):
        reply = await self.switch({"enabled": True})
        self.assertEqual((reply["code"], reply["msg"]),
                         (-1, f"face changes stay off: {UNAVAILABLE}"))


class AdminSwitchMissingTests(AioHTTPTestCase):
    async def get_application(self):
        app = web.Application()
        app.router.add_get("/api/admin/emotion_faces", emotion_routes.routes.admin_emotion_faces)
        return app

    async def test_a_server_without_the_switch_says_so(self):
        body = await (await self.client.get("/api/admin/emotion_faces")).json()
        self.assertEqual((body["code"], body["msg"]),
                         (-1, "face changes are not set up on this server"))


class AdminConfigTests(AioHTTPTestCase):
    """GET /api/admin/config returns vars(opt) as JSON, so opt must hold only JSON values."""

    async def get_application(self):
        from config import parse_args

        with mock.patch("sys.argv", ["app.py"]):
            opt = parse_args()
        app = web.Application()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", web.NotAppKeyWarning)
            app["opt"] = opt
        app.router.add_get("/api/admin/config", emotion_routes.routes.admin_config)
        return app

    async def test_admin_config_shows_the_face_options(self):
        body = await (await self.client.get("/api/admin/config")).json()
        self.assertEqual(body["code"], 0, body.get("msg"))
        config = body["data"]["config"]
        self.assertEqual([config[f"emotion_faces_{name}"]
                          for name in ("enabled", "break_s", "lead_s", "min_pause_s")],
                         [True, 0.3, 0.24, 0.06])
