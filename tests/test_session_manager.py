import asyncio
import importlib
import sys
import threading
import types
import unittest

_STUBBED = ("avatars.base_avatar",)
_saved_modules: dict = {}
sm = None


def setUpModule():
    """Import server.session_manager fresh (its own singleton) with BaseAvatar stubbed."""
    global sm
    for name in _STUBBED + ("server.session_manager",):
        _saved_modules[name] = sys.modules.pop(name, None)
    base = types.ModuleType("avatars.base_avatar")
    base.BaseAvatar = type("BaseAvatar", (), {})
    sys.modules["avatars.base_avatar"] = base
    sm = importlib.import_module("server.session_manager")


def tearDownModule():
    for name, mod in _saved_modules.items():
        if mod is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = mod
    server_pkg = sys.modules.get("server")
    if server_pkg is not None and hasattr(server_pkg, "session_manager"):
        delattr(server_pkg, "session_manager")


def fresh_manager(max_session, build_fn):
    sm.SessionManager._instance = None
    manager = sm.SessionManager()
    manager.set_max_session(max_session)
    manager.init_builder(build_fn)
    return manager


class CreateSessionLimitTest(unittest.IsolatedAsyncioTestCase):
    async def test_second_offer_refused_while_first_session_is_still_building(self):
        release = threading.Event()

        def slow_build(sessionid, params):
            release.wait(timeout=5)
            return object()

        manager = fresh_manager(1, slow_build)
        first = asyncio.ensure_future(manager.create_session({}))
        await asyncio.sleep(0)  # first offer has taken its slot and is building

        with self.assertRaises(sm.MaxSessionError):
            await manager.create_session({})
        release.set()
        await first

    async def test_limit_message_counts_sessions_still_building(self):
        release = threading.Event()

        def slow_build(sessionid, params):
            release.wait(timeout=5)
            return object()

        manager = fresh_manager(1, slow_build)
        first = asyncio.ensure_future(manager.create_session({}))
        await asyncio.sleep(0)

        with self.assertRaisesRegex(sm.MaxSessionError, r"\(1/1\)"):
            await manager.create_session({})
        release.set()
        await first

    async def test_failed_build_releases_its_slot(self):
        def failing_build(sessionid, params):
            raise RuntimeError("avatar missing")

        manager = fresh_manager(1, failing_build)
        with self.assertRaises(RuntimeError):
            await manager.create_session({}, sessionid="s1")

        self.assertNotIn("s1", manager.sessions)

    async def test_session_can_be_created_after_a_failed_build(self):
        builds = []

        def build(sessionid, params):
            builds.append(sessionid)
            if len(builds) == 1:
                raise RuntimeError("avatar missing")
            return object()

        manager = fresh_manager(1, build)
        with self.assertRaises(RuntimeError):
            await manager.create_session({}, sessionid="s1")

        sessionid = await manager.create_session({}, sessionid="s2")
        self.assertIsNotNone(manager.get_session(sessionid))


if __name__ == "__main__":
    unittest.main()
