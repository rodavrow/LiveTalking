import importlib
import json
import sys
import types
import unittest
import warnings
from types import SimpleNamespace

from aiohttp import web
from aiohttp.test_utils import AioHTTPTestCase

_STUBBED = ("avatars.base_avatar", "aiortc", "aiortc.rtcrtpsender",
            "server.avatar_routes", "server.admin_routes")
_FRESH = ("server.session_manager", "server.rtc_manager", "server.routes")
_saved_modules: dict = {}
sm = rtc = routes = None


def setUpModule():
    """Import the server modules fresh, with torch/aiortc-heavy imports stubbed."""
    global sm, rtc, routes
    for name in _STUBBED + _FRESH:
        _saved_modules[name] = sys.modules.pop(name, None)
    base = types.ModuleType("avatars.base_avatar")
    base.BaseAvatar = type("BaseAvatar", (), {})
    sys.modules["avatars.base_avatar"] = base
    aiortc = types.ModuleType("aiortc")
    for cls in ("RTCPeerConnection", "RTCSessionDescription", "RTCIceServer",
                "RTCConfiguration"):
        setattr(aiortc, cls, type(cls, (), {}))
    sys.modules["aiortc"] = aiortc
    sender = types.ModuleType("aiortc.rtcrtpsender")
    sender.RTCRtpSender = type("RTCRtpSender", (), {})
    sys.modules["aiortc.rtcrtpsender"] = sender
    for name, fn in (("server.avatar_routes", "setup_avatar_routes"),
                     ("server.admin_routes", "setup_admin_routes")):
        stub = types.ModuleType(name)
        setattr(stub, fn, lambda app: None)
        sys.modules[name] = stub
    sm = importlib.import_module("server.session_manager")
    rtc = importlib.import_module("server.rtc_manager")
    routes = importlib.import_module("server.routes")


def tearDownModule():
    for name, mod in _saved_modules.items():
        if mod is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = mod
    server_pkg = sys.modules.get("server")
    for attr in ("routes", "session_manager", "rtc_manager"):
        if server_pkg is not None and hasattr(server_pkg, attr):
            delattr(server_pkg, attr)


class FakePeerConnection:
    def __init__(self):
        self.close_calls = 0

    async def close(self):
        self.close_calls += 1


class FakeSession:
    def __init__(self):
        self.flushed = 0
        self.quit_event = SimpleNamespace(is_set=False)
        self.quit_event.set = lambda: setattr(self.quit_event, "is_set", True)

    def flush_talk(self):
        self.flushed += 1


class RTCManagerCloseSessionTest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        sm.session_manager.sessions.clear()
        self.manager = rtc.RTCManager(SimpleNamespace(stun=""))

    def tearDown(self):
        sm.session_manager.sessions.clear()

    def add_webrtc_session(self, sessionid):
        session = FakeSession()
        pc = FakePeerConnection()
        sm.session_manager.add_session(sessionid, session)
        self.manager.register(sessionid, pc)
        return session, pc

    async def test_close_session_closes_its_peer_connection(self):
        _, pc = self.add_webrtc_session("s1")

        await self.manager.close_session("s1")

        self.assertEqual(pc.close_calls, 1)

    async def test_close_session_removes_the_session(self):
        session, _ = self.add_webrtc_session("s1")

        result = await self.manager.close_session("s1")

        self.assertEqual(result, "closed")
        self.assertIsNone(sm.session_manager.get_session("s1"))
        self.assertTrue(session.quit_event.is_set)

    async def test_close_session_leaves_other_sessions_running(self):
        self.add_webrtc_session("s1")
        other, other_pc = self.add_webrtc_session("s2")

        await self.manager.close_session("s1")

        self.assertIs(sm.session_manager.get_session("s2"), other)
        self.assertEqual(other_pc.close_calls, 0)

    async def test_close_session_twice_reports_unknown_the_second_time(self):
        self.add_webrtc_session("s1")
        await self.manager.close_session("s1")

        result = await self.manager.close_session("s1")

        self.assertEqual(result, "unknown")

    async def test_close_unknown_session_is_harmless(self):
        result = await self.manager.close_session("nope")

        self.assertEqual(result, "unknown")

    async def test_session_without_peer_connection_is_not_closed(self):
        # e.g. session '0' of the rtmp/virtualcam transports: closing it would stop the output
        session = FakeSession()
        sm.session_manager.add_session("0", session)

        result = await self.manager.close_session("0")

        self.assertEqual(result, "not_webrtc")
        self.assertIs(sm.session_manager.get_session("0"), session)

    async def test_peer_connection_ended_by_the_viewer_is_forgotten(self):
        _, pc = self.add_webrtc_session("s1")

        await self.manager.peer_connection_ended("s1", pc)

        self.assertEqual(await self.manager.close_session("s1"), "unknown")


class FakeRTCManager:
    def __init__(self, result):
        self.result = result
        self.closed = []

    async def close_session(self, sessionid):
        self.closed.append(sessionid)
        return self.result


def make_app(rtc_manager):
    app = web.Application()
    with warnings.catch_warnings():
        # production stores rtc_manager under a plain string key, and the route reads it that way
        warnings.simplefilter("ignore", web.NotAppKeyWarning)
        app["rtc_manager"] = rtc_manager
    app.router.add_post("/close_session", routes.close_session)
    return app


class CloseSessionRouteTest(AioHTTPTestCase):
    result = "closed"

    async def get_application(self):
        self.rtc_manager = FakeRTCManager(self.result)
        return make_app(self.rtc_manager)

    async def post(self, body):
        resp = await self.client.post("/close_session", data=json.dumps(body))
        self.assertEqual(resp.status, 200)
        return json.loads(await resp.text())


class CloseClosableSessionRouteTest(CloseSessionRouteTest):
    async def test_closes_the_named_session(self):
        await self.post({"sessionid": "s1"})

        self.assertEqual(self.rtc_manager.closed, ["s1"])

    async def test_reports_that_it_closed_the_session(self):
        body = await self.post({"sessionid": "s1"})

        self.assertEqual(body, {"code": 0, "msg": "ok", "data": {"closed": True}})

    async def test_missing_sessionid_is_refused(self):
        body = await self.post({})

        self.assertEqual(body["code"], -1)
        self.assertEqual(self.rtc_manager.closed, [])


class CloseUnknownSessionRouteTest(CloseSessionRouteTest):
    result = "unknown"

    async def test_unknown_session_is_ok_and_reports_not_closed(self):
        body = await self.post({"sessionid": "x"})

        self.assertEqual(body, {"code": 0, "msg": "ok", "data": {"closed": False}})


class CloseNonWebRTCSessionRouteTest(CloseSessionRouteTest):
    result = "not_webrtc"

    async def test_session_without_peer_connection_is_refused(self):
        body = await self.post({"sessionid": "0"})

        self.assertEqual(body["code"], -1)


class CloseSessionRouteRegisteredTest(unittest.TestCase):
    def test_route_is_registered(self):
        app = web.Application()
        routes.setup_routes(app)

        paths = {(r.method, r.resource.canonical) for r in app.router.routes()}

        self.assertIn(("POST", "/close_session"), paths)


if __name__ == "__main__":
    unittest.main()
