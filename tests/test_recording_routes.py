"""HTTP API of the session recorder: /record, /recordings, /record/{sessionid}, /humanaudio reply_id."""
import io
import json
import shutil
import tempfile
import unittest
import warnings
from types import SimpleNamespace
from unittest import mock

import aiohttp
import test_emotion_routes as emotion_routes
from aiohttp import web
from aiohttp.test_utils import AioHTTPTestCase
from test_emotion_routes import FakeSession
from test_recorder import FakeCodec, frame, silence

from utils import recorder


def setUpModule():
    emotion_routes.setUpModule()


def tearDownModule():
    emotion_routes.tearDownModule()


def file_bytes(rec):
    with open(rec.file_path, "rb") as f:
        return f.read()


class RecordingSession(FakeSession):
    """attach/detach/active_recording as BaseAvatar has them."""

    def __init__(self):
        super().__init__("sylvia", with_emotion=False)
        self._recording = None

    def attach_recording(self, rec):
        self._recording = rec

    def detach_recording(self):
        rec, self._recording = self._recording, None
        return rec

    def active_recording(self):
        rec = self._recording
        return rec if rec is not None and rec.state == "recording" else None


class RecordingRoutesTest(AioHTTPTestCase):
    async def get_application(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.store = recorder.RecordingStore(self.dir, FakeCodec())
        routes = emotion_routes.routes
        app = web.Application()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", web.NotAppKeyWarning)
            app["recordings"] = self.store
            app["opt"] = SimpleNamespace(emotion_labels_parsed=emotion_routes.LABELS)
        routes.setup_recording_routes(app)
        app.router.add_post("/humanaudio", routes.humanaudio)
        return app

    async def asyncSetUp(self):
        await super().asyncSetUp()
        self.session = RecordingSession()
        patcher = mock.patch.object(emotion_routes.routes.session_manager, "sessions",
                                    {"s1": self.session})
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(self.store.finish_all, 5)

    async def post_record(self, type_, sessionid="s1"):
        resp = await self.client.post("/record", json={"sessionid": sessionid, "type": type_})
        self.assertEqual(resp.status, 200)
        return await resp.json()

    async def start(self):
        body = await self.post_record("start_record")
        self.assertEqual(body["code"], 0, body)
        return body["data"]["recording_id"]

    async def ready_recording(self):
        recording_id = await self.start()
        self.store.get(recording_id).push(frame(), [silence(), silence()])
        await self.post_record("end_record")
        self.assertTrue(self.store.get(recording_id).wait(5))
        return recording_id

    # ─── /record ──────────────────────────────────────────────────

    async def test_start_returns_a_recording_id(self):
        recording_id = await self.start()

        self.assertTrue(recorder.valid_recording_id(recording_id))

    async def test_start_attaches_the_recording_to_the_session(self):
        recording_id = await self.start()

        self.assertIs(self.session.active_recording(), self.store.get(recording_id))

    async def test_start_while_recording_returns_the_same_recording(self):
        first = await self.start()

        self.assertEqual(await self.start(), first)

    async def test_start_after_a_recording_ended_by_itself_starts_a_new_one(self):
        first = await self.start()
        self.store.get(first).finish()

        self.assertNotEqual(await self.start(), first)

    async def test_start_on_unknown_session_is_refused(self):
        body = await self.post_record("start_record", sessionid="nope")

        self.assertEqual(body["code"], -1)

    async def test_end_returns_at_once_with_the_id(self):
        recording_id = await self.start()

        body = await self.post_record("end_record")

        self.assertEqual(body, {"code": 0, "msg": "ok", "data": {"recording_id": recording_id}})
        self.assertIn(self.store.get(recording_id).state, ("finishing", "failed"))

    async def test_end_detaches_the_recording(self):
        await self.start()

        await self.post_record("end_record")

        self.assertIsNone(self.session.active_recording())

    async def test_end_without_recording_is_refused(self):
        body = await self.post_record("end_record")

        self.assertEqual(body["code"], -1)

    async def test_unknown_type_is_refused(self):
        body = await self.post_record("pause_record")

        self.assertEqual(body["code"], -1)

    # ─── /recordings ──────────────────────────────────────────────

    async def test_list_answers_200(self):
        resp = await self.client.get("/recordings")

        self.assertEqual(resp.status, 200)

    async def test_list_holds_the_recordings(self):
        recording_id = await self.start()

        body = await (await self.client.get("/recordings")).json()

        self.assertEqual([r["id"] for r in body["data"]["recordings"]], [recording_id])

    async def test_get_gives_the_info(self):
        recording_id = await self.ready_recording()

        body = await (await self.client.get(f"/recordings/{recording_id}")).json()

        self.assertEqual(body["data"], self.store.get(recording_id).info())

    async def test_get_unknown_is_404(self):
        resp = await self.client.get("/recordings/" + "0" * 32)

        self.assertEqual(resp.status, 404)

    async def test_get_malformed_id_is_404(self):
        resp = await self.client.get("/recordings/..%2F..%2Fetc")

        self.assertEqual(resp.status, 404)

    async def test_file_of_ready_recording_is_the_mp4(self):
        recording_id = await self.ready_recording()

        resp = await self.client.get(f"/recordings/{recording_id}/file")

        self.assertEqual(resp.status, 200)
        self.assertEqual(resp.content_type, "video/mp4")
        self.assertEqual(await resp.read(), file_bytes(self.store.get(recording_id)))

    async def test_file_while_recording_is_409(self):
        recording_id = await self.start()

        resp = await self.client.get(f"/recordings/{recording_id}/file")

        self.assertEqual(resp.status, 409)

    async def test_file_unknown_is_404(self):
        resp = await self.client.get("/recordings/" + "0" * 32 + "/file")

        self.assertEqual(resp.status, 404)

    async def test_delete_removes_the_recording(self):
        recording_id = await self.ready_recording()

        resp = await self.client.delete(f"/recordings/{recording_id}")

        self.assertEqual(resp.status, 200)
        self.assertIsNone(self.store.get(recording_id))

    async def test_delete_while_recording_is_409(self):
        recording_id = await self.start()

        resp = await self.client.delete(f"/recordings/{recording_id}")

        self.assertEqual(resp.status, 409)

    async def test_delete_unknown_is_404(self):
        resp = await self.client.delete("/recordings/" + "0" * 32)

        self.assertEqual(resp.status, 404)

    # ─── /record/{sessionid} (the web pages' download link) ───────

    async def test_session_download_gives_its_latest_ready_recording(self):
        recording_id = await self.ready_recording()

        resp = await self.client.get("/record/s1")

        self.assertEqual(await resp.read(), file_bytes(self.store.get(recording_id)))

    async def test_session_download_without_recording_is_404(self):
        resp = await self.client.get("/record/s1")

        self.assertEqual(resp.status, 404)

    # ─── /humanaudio reply_id ─────────────────────────────────────

    async def post_audio(self, **fields):
        form = aiohttp.FormData()
        form.add_field("sessionid", "s1")
        form.add_field("file", io.BytesIO(b"RIFF"), filename="a.wav")
        for name, value in fields.items():
            form.add_field(name, value)
        resp = await self.client.post("/humanaudio", data=form)
        return json.loads(await resp.text())

    async def test_humanaudio_passes_reply_id_on(self):
        await self.post_audio(reply_id="1a2b3c4d-7")

        self.assertEqual(self.session.datainfos[-1].get("reply_id"), "1a2b3c4d-7")

    async def test_humanaudio_without_reply_id_adds_none(self):
        await self.post_audio()

        self.assertNotIn("reply_id", self.session.datainfos[-1])

    async def test_humanaudio_refuses_a_malformed_reply_id(self):
        body = await self.post_audio(reply_id="bad id!")

        self.assertEqual(body["code"], -1)
        self.assertEqual(self.session.datainfos, [])


class RecordingRoutesRegisteredTest(unittest.TestCase):
    def test_setup_routes_registers_the_recorder(self):
        app = web.Application()
        emotion_routes.routes.setup_routes(app)

        paths = {(r.method, r.resource.canonical) for r in app.router.routes()}

        for route in (("POST", "/record"), ("GET", "/recordings"),
                      ("GET", "/recordings/{recording_id}"),
                      ("GET", "/recordings/{recording_id}/file"),
                      ("DELETE", "/recordings/{recording_id}"),
                      ("GET", "/record/{sessionid}")):
            with self.subTest(route=route):
                self.assertIn(route, paths)


if __name__ == "__main__":
    unittest.main()
