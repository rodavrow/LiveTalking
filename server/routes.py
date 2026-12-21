###############################################################################
#  服务器路由 — 统一异常处理的 API 路由
###############################################################################

import json
import asyncio
import threading
from aiohttp import web

from avatars.emotion import resolve_label
from avatars.face_timeline import FaceTimeline, parse_face_change, parse_face_changes
from server import reply_stream
from server.reply_stream import ReplyFeeder, reply_state_for, valid_reply_id
from utils.logger import logger
from utils.recorder import valid_recording_id


# ─── 路由工具函数 ──────────────────────────────────────────────────────────

def json_ok(data=None):
    """返回成功 JSON 响应"""
    body = {"code": 0, "msg": "ok"}
    if data is not None:
        body["data"] = data
    return web.Response(
        content_type="application/json",
        text=json.dumps(body),
    )


def json_error(msg: str, code: int = -1):
    """返回错误 JSON 响应"""
    return web.Response(
        content_type="application/json",
        text=json.dumps({"code": code, "msg": str(msg)}),
    )


from server.session_manager import session_manager
from server.avatar_routes import setup_avatar_routes
from server.admin_routes import setup_admin_routes

def get_session(request, sessionid: str):
    """从 app 中获取 session 实例"""
    return session_manager.get_session(sessionid)


# 音频上传解码/重采样是 CPU 密集操作，放到默认线程池执行，避免阻塞事件循环
# （WebRTC 信令与所有会话共用该 loop）；同一会话串行、跨会话并行
_humanaudio_lock_guard = threading.Lock()


def _get_humanaudio_lock(avatar_session):
    """同一会话的上传需要串行（分块入队不能交错），不同会话之间可以并行"""
    lock = getattr(avatar_session, '_humanaudio_lock', None)
    if lock is None:
        with _humanaudio_lock_guard:
            lock = getattr(avatar_session, '_humanaudio_lock', None)
            if lock is None:
                lock = threading.Lock()
                avatar_session._humanaudio_lock = lock
    return lock


def _put_audio_file_serialized(avatar_session, filebytes, datainfo, timeline=None):
    with _get_humanaudio_lock(avatar_session):
        if timeline is None:
            avatar_session.put_audio_file(filebytes, datainfo)
            return
        avatar_session.put_audio_file(filebytes, datainfo, sink=timeline.put)
        timeline.flush()  # a clip shorter than one frame never sends 'end'


def _faces_or_none(raw, where: str):
    """Parsed face changes, or None with a warning: bad faces must never cost a reply."""
    try:
        return parse_face_changes(raw)
    except ValueError as e:
        logger.warning('%s: faces ignored: %s', where, e)
        return None


def _face_timeline(app, avatar_session, base, changes, sink, batch, read_ahead=False):
    """A FaceTimeline for a reply, or None when face changes are off for it."""
    switch = app.get('face_switch')
    if switch is None or not switch.enabled or avatar_session.emotion is None:
        if changes:
            logger.info('face changes off on this %s, %d ignored',
                        'session' if switch is not None and switch.enabled else 'server',
                        len(changes))
        return None
    timeline = FaceTimeline(sink, base, avatar_session.emotion.face_label,
                            tuning=switch.tuning, batch=batch, read_ahead=read_ahead)
    for change in changes:
        timeline.add(change)
    return timeline


def _interrupt(avatar_session):
    """Stop talking: cancel any streamed reply first, so none of its frames follow the flush."""
    cancelled = reply_state_for(avatar_session).cancel()
    if cancelled is not None:
        logger.info('stream_audio reply %s cancelled by interrupt', cancelled)
    avatar_session.flush_talk()


def _stream_refusal(status: int, msg: str):
    return web.json_response({"code": -1, "msg": msg}, status=status)


class _CancelCloser:
    """Sends "cancelled" and closes with 4410 exactly once, from whichever side gets there first."""

    def __init__(self, ws):
        self.ws = ws
        self.requested = False
        self._task = None

    def start(self):
        # Before the upgrade has finished there is nothing to close yet; wait() sends it then.
        if self._task is None and self.ws.prepared:
            self._task = asyncio.ensure_future(self._close())

    async def wait(self):
        if self._task is None:
            self._task = asyncio.ensure_future(self._close())
        await self._task

    async def _close(self):
        if not self.ws.prepared or self.ws.closed:
            return
        try:
            await self.ws.send_json({"type": "cancelled"})
            await self.ws.close(code=4410, message=b"cancelled")
        except (ConnectionResetError, RuntimeError):
            pass  # client already gone; nothing left to tell it


async def stream_audio(request):
    """WebSocket: one streamed reply of 16 kHz mono s16le PCM, ended by {"type":"end"}."""
    sessionid = request.query.get('sessionid', '')
    reply_id = request.query.get('reply_id')
    avatar_session = get_session(request, sessionid)
    if avatar_session is None:
        return _stream_refusal(404, "session not found")
    if not valid_reply_id(reply_id):
        return _stream_refusal(400, "reply_id must be 1-64 chars of A-Z a-z 0-9 _ . : -")

    ws = web.WebSocketResponse()
    if not ws.can_prepare(request).ok:
        return _stream_refusal(400, "WebSocket upgrade required")

    state = reply_state_for(avatar_session)
    loop = asyncio.get_running_loop()
    closer = _CancelCloser(ws)

    def on_cancel():
        # Closing the socket is what wakes the receive loop below. cancel() is plain sync
        # code that may run off the event loop, hence call_soon_threadsafe.
        closer.requested = True
        loop.call_soon_threadsafe(closer.start)

    opened = state.try_open(reply_id, on_cancel=on_cancel)
    if opened == "cancelled":
        return _stream_refusal(410, "reply cancelled")
    if opened == "busy":
        return _stream_refusal(409, "another reply is open on this session")

    feeder = None
    timeline = None
    ended = False
    try:
        await ws.prepare(request)
        datainfo = {'reply_id': reply_id}

        def feed_if_current(frame, eventpoint):
            # a timeline holds frames back briefly; they must not play once the reply is cancelled
            if state.is_feeding(reply_id):
                avatar_session.put_audio_frame(frame, eventpoint)

        if avatar_session.emotion is not None:
            # after prepare, so a failed upgrade does not use up the pending emotion
            datainfo['emotion'], faces = avatar_session.emotion.upload_tags(
                request.query.get('emotion'))
            # made even with no pending faces: the reply's own may still come as messages,
            # with the audio they belong to, so the newest 0.24 s waits for them (read_ahead)
            timeline = _face_timeline(request.app, avatar_session, datainfo['emotion'], faces,
                                      feed_if_current, batch=False, read_ahead=True)
        sink = timeline.put if timeline is not None else avatar_session.put_audio_frame
        feeder = ReplyFeeder(sink, datainfo, allowed=lambda: state.is_feeding(reply_id))
        if not closer.requested:  # an interrupt during the upgrade gets "cancelled" instead
            await ws.send_json({"type": "ready", "reply_id": reply_id})
            logger.info('stream_audio reply %s open on session %s', reply_id, sessionid)

        last_audio_at = loop.time()
        while state.is_feeding(reply_id):
            try:
                msg = await ws.receive(timeout=reply_stream.STALL_TIMEOUT_S)
            except asyncio.TimeoutError:
                logger.warning('stream_audio reply %s stalled, ending it', reply_id)
                break
            if msg.type == web.WSMsgType.BINARY:
                last_audio_at = loop.time()
                feeder.feed(msg.data)
            elif msg.type == web.WSMsgType.TEXT:
                kind = _message_type(msg.data)
                if kind == 'end':
                    ended = True
                    break
                if kind == 'hold':
                    if loop.time() - last_audio_at >= reply_stream.HOLD_CAP_S:
                        logger.warning('stream_audio reply %s held %.0f s without audio, '
                                       'ending it', reply_id, reply_stream.HOLD_CAP_S)
                        break
                    if not state.holding():
                        logger.info('stream_audio reply %s holding', reply_id)
                    feeder.hold()
                    if timeline is not None:
                        timeline.hold(feeder.received_frames)
                    state.set_holding(reply_id)
                    continue
                if kind == 'face':
                    _add_stream_face(timeline, reply_id, msg.data)
                    continue
                logger.warning('stream_audio reply %s: ignored text message', reply_id)
            else:
                break  # closed or errored without an end marker
    except Exception:
        logger.exception('stream_audio reply %s failed', reply_id)
    finally:
        try:
            # Stall, close or error without an end marker: play what was received.
            if feeder is not None and state.is_feeding(reply_id):
                feeder.end()
        except Exception:
            logger.exception('stream_audio reply %s: feeding the rest failed', reply_id)
        finally:
            # Always release the reply, or the session would refuse new ones with 409.
            state.finish_feeding(reply_id, feeder.fed_frames if feeder is not None else 0)
        if feeder is not None:
            logger.info(
                'stream_audio reply %s received %.2f s of audio in %d messages '
                '(first chunk %s, playback started %s after open), fed %.2f s%s',
                reply_id, feeder.received_bytes / reply_stream.FRAME_BYTES * reply_stream.FRAME_S,
                feeder.messages, _fmt_s(feeder.first_chunk_s), _fmt_s(feeder.released_s),
                feeder.fed_frames * reply_stream.FRAME_S,
                ', stream starts with a WAV header' if feeder.wav_header else '')
        if timeline is not None and timeline.changes:
            logger.info('stream_audio reply %s %s', reply_id, timeline.summary())
        if closer.requested:
            await closer.wait()
        else:
            if not ended:
                logger.info('stream_audio reply %s ended without end marker', reply_id)
            if ws.prepared and not ws.closed:
                await ws.close(code=1000)
    if not ws.prepared:
        return _stream_refusal(500, "stream setup failed")
    return ws


def _add_stream_face(timeline, reply_id, text):
    """A {"type":"face"} message: one more change for the reply; a bad one is only logged."""
    if timeline is None:
        logger.info('stream_audio reply %s: face change ignored, face changes are off', reply_id)
        return
    try:
        timeline.add(parse_face_change(json.loads(text)))
    except ValueError as e:
        logger.warning('stream_audio reply %s: face change ignored: %s', reply_id, e)


def _fmt_s(seconds):
    return 'never' if seconds is None else f'+{seconds:.3f} s'


def _message_type(text: str):
    """The "type" of a JSON text message, or None."""
    try:
        message = json.loads(text)
    except ValueError:
        return None
    return message.get('type') if isinstance(message, dict) else None


# ─── 路由处理函数 ──────────────────────────────────────────────────────────

async def human(request):
    """文本输入（echo/chat 模式），支持 voice/emotion 参数"""
    try:
        params: dict = await request.json()

        sessionid: str = params.get('sessionid', '')
        avatar_session = get_session(request, sessionid)
        if avatar_session is None:
            return json_error("session not found")

        if params.get('interrupt'):
            _interrupt(avatar_session)

        datainfo = {}
        if params.get('tts'):  # tts 参数透传（voice, emotion 等）
            datainfo['tts'] = params.get('tts')

        if params['type'] in ('echo', 'chat') and avatar_session.emotion is not None:
            # after the type check, so a malformed request does not consume the pending emotion
            emotion = params.get('emotion')
            datainfo['emotion'] = avatar_session.emotion.emotion_for_upload(
                str(emotion) if emotion is not None else None)

        if params['type'] == 'echo':
            avatar_session.put_msg_txt(params['text'], datainfo)
        elif params['type'] == 'chat':
            llm_response = request.app.get("llm_response")
            if llm_response:
                asyncio.get_event_loop().run_in_executor(
                    None, llm_response, params['text'], avatar_session, datainfo
                )

        return json_ok()
    except Exception as e:
        logger.exception('human route exception:')
        return json_error(str(e))


async def interrupt_talk(request):
    """打断当前说话"""
    try:
        params = await request.json()
        sessionid = params.get('sessionid', '')
        avatar_session = get_session(request, sessionid)
        if avatar_session is None:
            return json_error("session not found")
        _interrupt(avatar_session)
        return json_ok()
    except Exception as e:
        logger.exception('interrupt_talk exception:')
        return json_error(str(e))


async def close_session(request):
    """End a viewer session now, instead of waiting until its peer connection times out."""
    try:
        params = await request.json()
        sessionid = str(params.get('sessionid', ''))
        if not sessionid:
            return json_error("sessionid is required")
        result = await request.app["rtc_manager"].close_session(sessionid)
        if result == "not_webrtc":
            return json_error("session has no WebRTC viewer; it cannot be closed")
        return json_ok(data={"closed": result == "closed"})
    except Exception as e:
        logger.exception('close_session exception:')
        return json_error(str(e))


async def humanaudio(request):
    """上传音频文件"""
    try:
        form = await request.post()
        sessionid = str(form.get('sessionid', ''))
        fileobj = form["file"]
        filebytes = fileobj.file.read()

        datainfo = {}

        avatar_session = get_session(request, sessionid)
        if avatar_session is None:
            return json_error("session not found")
        reply_id = form.get('reply_id')
        if reply_id is not None:
            # comes back in recording cues and the start/end events of this reply
            if not valid_reply_id(str(reply_id)):
                return json_error("reply_id must be 1-64 chars of A-Z a-z 0-9 _ . : -")
            datainfo['reply_id'] = str(reply_id)
        timeline = None
        if avatar_session.emotion is not None:
            emotion = form.get('emotion')
            datainfo['emotion'], faces = avatar_session.emotion.upload_tags(
                str(emotion) if emotion is not None else None)
            field = form.get('faces')
            if field is not None:  # the request's own faces win, a bad list means none
                faces = _faces_or_none(str(field), 'humanaudio') or ()
            if faces:
                timeline = _face_timeline(request.app, avatar_session, datainfo['emotion'], faces,
                                          lambda frame, eventpoint: avatar_session.put_audio_frame(
                                              frame, eventpoint),
                                          batch=True)
        # 解码/重采样耗时与音频时长相关，放到默认线程池执行，避免阻塞事件循环；
        # 同一会话串行、跨会话并行
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(None, _put_audio_file_serialized, avatar_session, filebytes,
                                   datainfo, timeline)
        if timeline is not None:
            logger.info('humanaudio %s%s', timeline.summary(),
                        f" (reply {datainfo['reply_id']})" if 'reply_id' in datainfo else '')
        return json_ok()
    except Exception as e:
        logger.exception('humanaudio exception:')
        return json_error(str(e))


async def set_emotion(request):
    """Set the pending emotion for one session or every session of an avatar"""
    try:
        try:
            params = await request.json()
        except ValueError:
            return json_error("invalid json")
        if not isinstance(params, dict):
            return json_error("invalid json")
        sessionid = params.get('sessionid')
        avatar_id = params.get('avatar_id')
        if not sessionid and not avatar_id:
            return json_error("sessionid or avatar_id required")
        if sessionid:
            session = get_session(request, str(sessionid))
            if session is None:
                return json_error("session not found")
            targets = [session]
        else:
            targets = [s for s in list(session_manager.sessions.values())
                       if s is not None
                       and getattr(getattr(s, 'opt', None), 'avatar_id', None) == avatar_id]
        emotion = params.get('emotion')
        resolved = resolve_label(str(emotion) if emotion is not None else None,
                                 request.app['opt'].emotion_labels_parsed)
        faces = ()
        if 'faces' in params:  # a bad list is ignored: the emotion is still set
            faces = _faces_or_none(params['faces'], 'set_emotion') or ()
        count = 0
        for session in targets:
            if session.emotion is not None:
                # the face changes wait with the emotion for the next upload or stream
                session.emotion.set_pending(resolved, faces)
                count += 1
        data = {"emotion": resolved, "sessions": count}
        if 'faces' in params:  # callers that send no faces get the same answer as before
            data["faces"] = len(faces)
        return json_ok(data)
    except Exception as e:
        logger.exception('set_emotion exception:')
        return json_error(str(e))


async def set_audiotype(request):
    """设置自定义状态（动作编排）"""
    try:
        params = await request.json()
        sessionid = params.get('sessionid', '')
        avatar_session = get_session(request, sessionid)
        if avatar_session is None:
            return json_error("session not found")
        avatar_session.set_custom_state(params['audiotype'])
        return json_ok()
    except Exception as e:
        logger.exception('set_audiotype exception:')
        return json_error(str(e))


async def record(request):
    """Start or end recording a session; the file is finished in the background."""
    try:
        params = await request.json()
        sessionid = str(params.get('sessionid', ''))
        avatar_session = get_session(request, sessionid)
        if avatar_session is None:
            return json_error("session not found")
        kind = params.get('type')
        if kind == 'start_record':
            rec = avatar_session.active_recording()
            if rec is None:
                rec = request.app["recordings"].start(sessionid)
                avatar_session.attach_recording(rec)
            return json_ok({"recording_id": rec.id})
        if kind == 'end_record':
            rec = avatar_session.detach_recording()
            if rec is None:
                return json_error("session is not recording")
            rec.finish()
            return json_ok({"recording_id": rec.id})
        return json_error("type must be start_record or end_record")
    except Exception as e:
        logger.exception('record exception:')
        return json_error(str(e))


def _recording_not_found():
    return web.json_response({"code": -1, "msg": "recording not found"}, status=404)


def _find_recording(request):
    recording_id = request.match_info.get('recording_id')
    if not valid_recording_id(recording_id):
        return None
    return request.app["recordings"].get(recording_id)


async def list_recordings(request):
    """Every recording this server holds, newest first."""
    store = request.app["recordings"]
    return json_ok({"recordings": [rec.info() for rec in store.list()]})


async def get_recording(request):
    rec = _find_recording(request)
    if rec is None:
        return _recording_not_found()
    return json_ok(rec.info())


def _mp4_response(rec):
    return web.FileResponse(rec.file_path, headers={
        "Content-Type": "video/mp4",
        "Content-Disposition": f'attachment; filename="{rec.id}.mp4"',
    })


async def get_recording_file(request):
    rec = _find_recording(request)
    if rec is None:
        return _recording_not_found()
    if rec.state != "ready":
        return web.json_response(
            {"code": -1, "msg": f"recording is {rec.state}, not ready"}, status=409)
    return _mp4_response(rec)


async def delete_recording(request):
    recording_id = request.match_info.get('recording_id')
    if not valid_recording_id(recording_id):
        return _recording_not_found()
    result = request.app["recordings"].delete(recording_id)
    if result == "unknown":
        return _recording_not_found()
    if result == "busy":
        return web.json_response(
            {"code": -1, "msg": "recording is still being written; end it first"}, status=409)
    return json_ok({"deleted": True})


async def download_session_record(request):
    """The web pages' download link: the session's latest finished recording."""
    sessionid = request.match_info.get('sessionid', '')
    rec = request.app["recordings"].latest_ready_for_session(sessionid)
    if rec is None:
        return web.Response(status=404, text="Record not found")
    return _mp4_response(rec)


def setup_recording_routes(app):
    app.router.add_post("/record", record)
    app.router.add_get("/record/{sessionid}", download_session_record)
    app.router.add_get("/recordings", list_recordings)
    app.router.add_get("/recordings/{recording_id}", get_recording)
    app.router.add_get("/recordings/{recording_id}/file", get_recording_file)
    app.router.add_delete("/recordings/{recording_id}", delete_recording)


async def is_speaking(request):
    """查询是否正在说话"""
    params = await request.json()
    sessionid = params.get('sessionid', '')
    avatar_session = get_session(request, sessionid)
    if avatar_session is None:
        return json_error("session not found")
    # reply_id sits beside data so clients reading data as a bool keep working
    state = reply_state_for(avatar_session)
    return web.json_response({"code": 0, "msg": "ok",
                              "data": avatar_session.is_speaking(),
                              "reply_id": state.current(),
                              "holding": state.holding()})

async def sse_handler(request):
    """SSE 事件流，推送服务器状态更新到客户端"""
    sessionid = request.query.get('sessionid', '')
    avatar_session = session_manager.get_session(sessionid)
    if avatar_session is None:
        return json_error("session not found")

    response = web.StreamResponse(
        status=200,
        reason='OK',
        headers={
            'Content-Type': 'text/event-stream',
            'Cache-Control': 'no-cache',
            'Connection': 'keep-alive',
            'Access-Control-Allow-Origin': '*',
        }
    )
    await response.prepare(request)

    import queue
    msgqueue = queue.Queue()
    avatar_session.add_msgqueue(msgqueue)

    try:
        while True:
            try:
                msg = msgqueue.get_nowait()
                await response.write(f"data: {msg}\n\n".encode('utf-8'))
            except queue.Empty:
                await asyncio.sleep(0.01)
    except (asyncio.CancelledError, ConnectionResetError):
        logger.info('SSE connection closed for session: %s', sessionid)
    finally:
        if msgqueue in avatar_session.msgqueues:
            avatar_session.msgqueues.remove(msgqueue)

    return response


async def admin_config(request):
    """Admin: 获取全局配置参数"""
    try:
        opt = request.app.get("opt")
        if opt:
            return json_ok(data={"config": vars(opt)})
        return json_error("Config not found")
    except Exception as e:
        logger.exception('admin_config exception:')
        return json_error(str(e))


async def admin_emotion_faces(request):
    """Admin: GET face change settings; POST any of enabled, break_s, lead_s, min_pause_s.

    Changes apply to replies that start afterwards and last until the server restarts.
    """
    switch = request.app.get('face_switch')
    if switch is None:
        return json_error("face changes are not set up on this server")
    if request.method == 'GET':
        return json_ok(data=switch.state())
    try:
        params = await request.json()
    except ValueError:
        return json_error("invalid json")
    if not isinstance(params, dict):
        return json_error("invalid json")
    try:
        state = switch.update(params)
    except ValueError as e:
        return json_error(str(e))
    if params.get('enabled') is True and not state['enabled']:
        return json_error(f"face changes stay off: {state['unavailable']}")
    return json_ok(data=state)


async def admin_sessions(request):
    """Admin: 获取活跃的会话及其配置"""
    try:
        sessions_info = []
        for sid, avatar_session in session_manager.sessions.items():
            if avatar_session:
                s_opt = getattr(avatar_session, 'opt', None)
                s_data = {
                    "sessionid": sid,
                    "speaking": avatar_session.is_speaking() if hasattr(avatar_session, 'is_speaking') else False,
                    "recording": getattr(avatar_session, 'recording', False),
                }
                controller = getattr(avatar_session, 'emotion', None)
                s_data["emotion_active"] = controller.active_name if controller else None
                s_data["emotion_pending"] = controller.pending_name if controller else None
                if s_opt:
                    s_data.update({
                        "model": getattr(s_opt, "model", ""),
                        "avatar_id": getattr(s_opt, "avatar_id", ""),
                        "REF_FILE": getattr(s_opt, "REF_FILE", ""),
                        "transport": getattr(s_opt, "transport", ""),
                        "batch_size": getattr(s_opt, "batch_size", 0),
                        "customopt": getattr(s_opt, "customopt", []),
                    })
                sessions_info.append(s_data)
        return json_ok(data={"sessions": sessions_info})
    except Exception as e:
        logger.exception('admin_sessions exception:')
        return json_error(str(e))


# ─── 路由注册 ──────────────────────────────────────────────────────────────

async def index(request):
    """默认首页重定向"""
    opt = request.app.get("opt")
    pagename = 'index.html'
    if opt and opt.transport == 'rtmp':
        pagename = 'rtmpapi.html'
    elif opt and opt.transport == 'rtcpush':
        pagename = 'rtcpushapi.html'
    raise web.HTTPFound(f'/{pagename}')


def setup_routes(app):
    """注册所有路由到 aiohttp app"""
    app.router.add_get("/", index)
    app.router.add_post("/human", human)
    app.router.add_post("/humanaudio", humanaudio)
    app.router.add_get("/stream_audio", stream_audio)
    app.router.add_post("/set_emotion", set_emotion)
    app.router.add_post("/set_audiotype", set_audiotype)
    setup_recording_routes(app)
    app.router.add_post("/interrupt_talk", interrupt_talk)
    app.router.add_post("/close_session", close_session)
    app.router.add_post("/is_speaking", is_speaking)
    app.router.add_get("/api/admin/config", admin_config)
    app.router.add_get("/api/admin/sessions", admin_sessions)
    app.router.add_get("/api/admin/emotion_faces", admin_emotion_faces)
    app.router.add_post("/api/admin/emotion_faces", admin_emotion_faces)
    app.router.add_get('/sse', sse_handler)

    # ── Local ASR endpoint (SenseVoice/FunASR) ── Issue #604 ──
    try:
        from server.asr_server import asr_websocket_handler, is_funasr_available
        if is_funasr_available():
            app.router.add_get("/api/asr", asr_websocket_handler)
            logger.info("[ASR] Local SenseVoice ASR endpoint enabled at /api/asr")
        else:
            logger.info("[ASR] funasr not installed — local ASR endpoint disabled "
                        "(pip install funasr modelscope)")
    except Exception as e:
        logger.warning(f"[ASR] Failed to register ASR endpoint: {e}")

    # 注册 avatar 生成相关的路由
    setup_avatar_routes(app)

    # 注册形象管理（/api/admin/avatars）路由
    setup_admin_routes(app)

    app.router.add_static('/', path='web')
