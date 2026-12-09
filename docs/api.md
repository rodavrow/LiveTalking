# LiveTalking API 接口文档

基础路径：`http://<host>:<listenport>`

除 WebRTC 信令（`/offer`、`/whep`）和文件下载（`/record/{sessionid}`、`/recordings/{recording_id}/file`）外，接口统一返回格式：

```json
{ "code": 0, "msg": "ok", "data": {} }
```

`code` 为 0 表示成功，非 0 表示错误。

---

## 1. WebRTC Offer (JSON)

交换 SDP 以建立 WebRTC 连接，扩展参数在 JSON body 中。

```
POST /offer
```

**Content-Type**: `application/json`

| 参数 | 必填 | 类型 | 默认值 | 说明 |
|------|------|------|--------|------|
| `sdp` | 是 | string | — | WebRTC Offer SDP |
| `type` | 是 | string | — | 必须为 `offer` |
| `avatar` | 否 | string | 启动参数值 | 指定数字人 ID（`data/avatars` 下的目录名） |
| `refaudio` | 否 | string | — | 参考音频 |
| `reftext` | 否 | string | — | 参考文本 |
| `custom_config` | 否 | string | — | 动作编排配置 JSON 字符串 |

> 模型（`--model`）在服务启动时固定，不能按会话切换。

**响应** (200):

```json
{
  "sdp": "v=0\r\n...",
  "type": "answer",
  "sessionid": "session-uuid"
}
```

> 客户端如需接收字幕等服务器推送，可在创建 offer 前自建 DataChannel，详见 [11. DataChannel 事件推送（字幕）](#11-datachannel-事件推送字幕)。

---

## 2. WebRTC Offer (WHEP)

符合 [WHEP 协议](https://datatracker.ietf.org/doc/draft-ietf-wish-whep/)（WebRTC HTTP Egress Protocol）。
SDP offer 以 `application/sdp` 裸文本发送，扩展参数通过 query string 传递。

```
POST /whep
```

**Content-Type**: `application/sdp`

**Query 参数**:

| 参数 | 必填 | 类型 | 默认值 | 说明 |
|------|------|------|--------|------|
| `avatar` | 否 | string | 启动参数值 | 指定数字人 ID（`data/avatars` 下的目录名） |
| `refaudio` | 否 | string | — | 参考音频 |
| `reftext` | 否 | string | — | 参考文本 |
| `custom_config` | 否 | string | — | 动作编排配置 JSON 字符串 |

**Body**: SDP offer 裸文本，例如：

```
v=0\r\no=- 0 0 IN IP4 127.0.0.1\r\n...
```

**响应** (201):

- `Content-Type`: `application/sdp`
- `X-Session-ID`: 生成的会话 ID（UUID）

Body 为 SDP answer 裸文本：

```
v=0\r\no=- ...\r\n...
```

**客户端示例**:

```javascript
const params = new URLSearchParams({
  avatar: 'wav2lip256_avatar1',
  refaudio: 'zh-CN-YunxiaNeural',
});

const res = await fetch('/whep?' + params.toString(), {
  method: 'POST',
  headers: { 'Content-Type': 'application/sdp' },
  body: pc.localDescription.sdp,
});

const answerSdp = await res.text();
const sessionid = res.headers.get('X-Session-ID');
await pc.setRemoteDescription({ type: 'answer', sdp: answerSdp });
```

---

## 3. 文本驱动 (Human)

发送文本驱动数字人说话，支持直接复读或 LLM 对话。

```
POST /human
```

**Content-Type**: `application/json`

| 参数 | 必填 | 类型 | 默认值 | 说明 |
|------|------|------|--------|------|
| `sessionid` | 是 | string | — | 会话 ID |
| `text` | 是 | string | — | 输入文本 |
| `type` | 是 | string | — | `echo`: 直接复读; `chat`: 触发 LLM 回答 |
| `interrupt` | 否 | bool | false | 是否打断当前播报 |
| `tts` | 否 | object | — | 透传给 TTS 的配置（如 `voice`, `emotion`） |
| `emotion` | 否 | string | — | 本次播报的表情，见 [第 12 节](#12-设置表情-set_emotion)；缺省时使用待生效的 `/set_emotion` |

**响应**:

```json
{ "code": 0, "msg": "ok" }
```

---

## 4. 音频驱动 (Human Audio)

上传音频文件驱动数字人。

```
POST /humanaudio
```

**Content-Type**: `multipart/form-data`

| 参数 | 必填 | 类型 | 说明 |
|------|------|------|------|
| `sessionid` | 是 | string | 会话 ID |
| `file` | 是 | file | 音频文件 |
| `emotion` | 否 | string | 本次播报的表情，见 [第 12 节](#12-设置表情-set_emotion)；缺省时使用待生效的 `/set_emotion` |
| `reply_id` | 否 | string | 1–64 chars of `A-Z a-z 0-9 _ . : -`. Carried on this reply's start/end events and in recording cues (§7) |

**响应**:

```json
{ "code": 0, "msg": "ok" }
```

---

## 5. 打断播报

立即清空当前会话的音频队列。

```
POST /interrupt_talk
```

| 参数 | 必填 | 类型 | 说明 |
|------|------|------|------|
| `sessionid` | 是 | string | 会话 ID |

**响应**:

```json
{ "code": 0, "msg": "ok" }
```

---

## 6. 查询说话状态

```
POST /is_speaking
```

| 参数 | 必填 | 类型 | 说明 |
|------|------|------|------|
| `sessionid` | 是 | string | 会话 ID |

**响应**:

```json
{
  "code": 0,
  "msg": "ok",
  "data": true
}
```

---

## 7. 录制控制

Record what a session outputs (picture and sound, idle and listening frames included) to an MP4: H.264 video plus AAC audio, at the avatar's frame size (cropped to even width and height). The encoder runs as a separate, lower-priority ffmpeg process. When it falls behind, the recorder drops frames rather than slow the live stream. A dropped frame is filled in by repeating the previous frame with silence, so the file keeps the output's timeline: N frames output make N / fps seconds of file.

```
POST /record
```

| 参数 | 必填 | 类型 | 说明 |
|------|------|------|------|
| `sessionid` | 是 | string | 会话 ID |
| `type` | 是 | string | `start_record` or `end_record` |

**响应**:

```json
{ "code": 0, "msg": "ok", "data": { "recording_id": "3f2a…(32 hex)" } }
```

- `start_record` on a session that is already recording returns that recording's id.
- `end_record` returns at once. The file is then finished in the background (state `finishing`, then `ready`).
- A session that closes while recording finishes its recording the same way.
- A recording finishes itself after `--record_max_minutes` (default 60).
- Errors (`code` -1): `session not found`; `session is not recording` (for `end_record`).

---

## 8. 录像查询、下载与删除

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/recordings` | `data.recordings`: info of every recording, newest first |
| GET | `/recordings/{recording_id}` | `data`: info of one recording |
| GET | `/recordings/{recording_id}/file` | the MP4 (`video/mp4`); 409 until the state is `ready` |
| DELETE | `/recordings/{recording_id}` | removes it; 409 while it is still `recording` or `finishing` |
| GET | `/record/{sessionid}` | the session's latest `ready` MP4 (used by the web pages) |

An unknown or malformed `recording_id` gives HTTP 404 with `{"code": -1, "msg": "recording not found"}`.

**Info**:

```json
{
  "id": "3f2a…", "sessionid": "…", "state": "ready",
  "created": 1796900000.1, "started": 1796900000.3,
  "seconds": 312.48, "width": 540, "height": 960, "dropped_frames": 0,
  "cues": [ { "reply_id": "1a2b3c4d-7", "start": 4.2, "end": 9.96 } ]
}
```

| 字段 | 说明 |
|------|------|
| `state` | `recording`, `finishing`, `ready` or `failed` (then `error` says why) |
| `started` | wall-clock epoch seconds when the first frame was recorded (the server's clock). Frames are rendered a little ahead of playback, so this can be early by up to about 0.2 s |
| `seconds` | length of the file: frames output / fps |
| `dropped_frames` | frames the recorder could not keep up with (filled in, see §7) |
| `cues` | one per reply, in seconds of recording time. `reply_id` comes from `/stream_audio` or the `/humanaudio` `reply_id` field (`null` otherwise). `start` is the reply's first frame. `end` is its last frame of speech, also when the reply was interrupted |

Files live in `data/record` as `<id>.mp4` and `<id>.json`, and survive a restart. Ready recordings older than `--record_keep_days` (default 7) are removed when a new recording starts.

**Encoder**: `--record_encoder auto` (the default) uses NVENC (`h264_nvenc`) when ffmpeg can open it at startup, and libx264 `veryfast` otherwise. `nvenc` and `x264` force one of them. NVENC needs the container started with `NVIDIA_DRIVER_CAPABILITIES` including `video`. The image sets this; a compose file that overrides it must keep `video`.

---

## 9. 设置动作编排 (Audiotype)

```
POST /set_audiotype
```

| 参数 | 必填 | 类型 | 说明 |
|------|------|------|------|
| `sessionid` | 是 | string | 会话 ID |
| `audiotype` | 是 | int | 预定义的动作/状态索引 |

**响应**:

```json
{ "code": 0, "msg": "ok" }
```

---

## 10. SSE 事件流

```
GET /sse?sessionid=<sessionid>
```

**协议**: Server-Sent Events (SSE)

用于接收**服务器→客户端**的异步状态推送（播报事件、状态变化等）

**请求参数 (Query)**:

| 参数 | 必填 | 类型 | 说明 |
|------|------|------|------|
| `sessionid` | 是 | string | 会话 ID |

**响应格式**: `Content-Type: text/event-stream`

每条事件一行 JSON，格式为：

```
data: {"status": "start"}

```

**客户端示例**:

```javascript
const es = new EventSource(`/sse?sessionid=${sessionid}`);
es.onmessage = (event) => {
    const data = JSON.parse(event.data);
    // data 为服务器推送的播报状态/事件
};
es.onerror = () => {
    // 连接出错或服务端主动断开，EventSource 会自动重连
};

// 断开时
es.close();
```

> SSE 与 DataChannel 推送的是同一份消息队列，二选一即可。

---

## 11. DataChannel 事件推送（字幕）

在 WebRTC 连接中通过 DataChannel 接收**服务器→客户端**的实时事件（字幕、播报状态），作为 SSE 的替代方案。

**建立方式**: 客户端在创建 offer 之前自建 data channel，label 固定为 `chat`：

```javascript
pc = new RTCPeerConnection(config);

dc = pc.createDataChannel('chat');
dc.addEventListener('message', (evt) => {
    const data = JSON.parse(evt.data);   // 字幕/状态事件
});
dc.addEventListener('open',  () => console.log('datachannel open'));
dc.addEventListener('close', () => console.log('datachannel close'));

negotiate();   // 之后照常 POST /offer
```

服务端在收到 `datachannel` 后，会为该通道创建一个消息队列，把 `avatar_session` 的所有事件以 JSON 字符串推送过来。

**服务器→客户端消息**:

```json
{ "status": "start", "text": "你好，欢迎使用LiveTalking" }
{ "status": "end",   "text": "你好，欢迎使用LiveTalking" }
```

| 字段 | 类型 | 说明 |
|------|------|------|
| `status` | string | `start`: 该句开始播报；`end`: 该句播报结束 |
| `text` | string | 播报文本（可据此显示字幕） |

> 每个句子会推送 `start` / `end` 两条消息，展示字幕时只取 `start` 可以避免重复。
> 消息中也可能携带 TTS 透传的 `tts` 字段；若后续接入语音识别，用户侧文本会带 `from: "user"`。
> 上传（`/human`、`/humanaudio`）产生的 `start` / `end` 事件还会携带 `emotion` 字段（见 `/set_emotion`）。

**客户端→服务器消息**:

| 消息 | 说明 |
|------|------|
| `ping` | 心跳，服务端回复 `pong`（原样带回 `ping` 后的内容） |

**生命周期**: data channel 关闭时，服务端会取消推送协程并从消息队列列表中移除，不会泄漏。多个通道互不影响。

`web/index.html` 与 `web/index-en.html` 已内置该逻辑，连接成功后即可在页面「字幕 (DataChannel)」区域滚动显示字幕。

---

## 12. 设置表情 (/set_emotion)

Choose the talking loop used for the next utterance (wav2lip avatars with `emotions` in their `custom_config.json`; see README-EN.md "Emotion talking loops").

```
POST /set_emotion
```

**Content-Type**: `application/json`

| 参数 | 必填 | 类型 | 说明 |
|------|------|------|------|
| `sessionid` | 二选一 | string | Target one session. Wins when both are given |
| `avatar_id` | 二选一 | string | Target every session running this avatar |
| `emotion` | 否 | string | Name from `emotion_labels` (case-insensitive). Unknown or missing names resolve to `neutral` |

**响应**:

```json
{ "code": 0, "msg": "ok", "data": { "emotion": "happy", "sessions": 2 } }
```

`data.emotion` is the resolved label; `data.sessions` counts the sessions that have emotion support and were updated (it can be 0 for an `avatar_id` with no live session).

Errors (`code` -1): `invalid json`, `sessionid or avatar_id required`, `session not found`.

Behaviour:
- The emotion is pending until the next `/human` or `/humanaudio` upload consumes it, or `emotion_ttl_s` (default 30 s) passes.
- An `emotion` field on `/human` or `/humanaudio` overrides the pending one for that utterance.
- `/interrupt_talk` does not clear a pending emotion.
- If the set is missing or not yet loaded, the utterance plays `neutral`.
- `GET /api/admin/sessions` reports `emotion_active` and `emotion_pending` per session (`null` without emotion support).

---

## 13. 流式音频 (/stream_audio)

Stream one reply's audio while it is still being generated, instead of uploading a finished clip to `/humanaudio`. Speech starts after a 300 ms pre-buffer, not after the whole clip has arrived.

```
GET /stream_audio?sessionid=<id>&reply_id=<id>&emotion=<label>   (WebSocket)
```

| 参数 | 必填 | 类型 | 说明 |
|------|------|------|------|
| `sessionid` | 是 | string | 会话 ID |
| `reply_id` | 是 | string | Chosen by the client, 1-64 chars of `A-Z a-z 0-9 _ . : -` |
| `emotion` | 否 | string | Same as the `emotion` field on `/humanaudio`. Missing: the pending `/set_emotion` is used |

**Refused before the upgrade** (HTTP status, JSON body `{"code": -1, "msg": ...}`):

| Status | When |
|--------|------|
| 400 | `reply_id` missing or invalid |
| 404 | session not found |
| 409 | another streamed reply is open, or still playing, on this session |
| 410 | this `reply_id` was cancelled by an interrupt |

**Messages**

| Direction | Message | Meaning |
|-----------|---------|---------|
| server → client | `{"type": "ready", "reply_id": "..."}` | Sent at once after the upgrade; start sending audio |
| client → server | binary | Raw PCM, 16 kHz mono signed 16-bit little-endian. Any length; a sample may be split across messages |
| client → server | `{"type": "end"}` | Reply complete. The server feeds the rest and closes with code 1000 |
| client → server | `{"type": "hold"}` | The reply has paused (e.g. a tool call) but is not over. Send it about 0.5 s after the last audio, then every 2 s |
| server → client | `{"type": "cancelled"}` | The reply was interrupted. The server closes with code 4410 and drops anything sent after it |

Behaviour:
- The first 300 ms of audio are held before the avatar starts speaking, so a short delay between chunks does not cut speech. After that, audio is fed as it arrives; if the client falls behind real time, the avatar falls silent until more arrives.
- If no message arrives for 5 s, or the socket closes without `{"type": "end"}`, the reply ends: what was received is played, and the session stays usable.
- While `hold` messages keep coming, the reply stays open and the avatar shows its idle loop. Audio after the pause waits for the 300 ms pre-buffer again. After 90 s of holds with no audio the reply ends as on a stall.
- `/interrupt_talk` (and `/human` with `interrupt`) cancels the open reply as well as flushing audio. Its `reply_id` is then refused with 410 (the last 32 cancelled ids per session are remembered).
- Every audio frame carries `reply_id` (and `emotion` when the avatar supports emotions), so the `start`/`end` events on SSE and the DataChannel name the reply.
- Do not mix a streamed reply and a `/humanaudio` upload on the same session at the same time: their audio would interleave.
- `POST /is_speaking` also returns `"reply_id"` next to `data`: the open or still-playing streamed reply, or `null`. It turns `null` when the reply's last frame has played, or on interrupt. If the last frame never plays (no viewer connected), it expires 10 s after the reply's audio would have finished, so a lost reply cannot block the session. `"holding"` is `true` from a `hold` until the first frame after the pause has been sent, and is cleared by `end` and by interrupts.

```json
{ "code": 0, "msg": "ok", "data": true, "reply_id": "r-42", "holding": false }
```

---

## 14. 关闭会话 (/close_session)

End a viewer session at once. Without this call a session is only removed when the server notices its WebRTC peer connection has failed or closed, which can take 15–30 s; until then it keeps rendering and counts against `--max_session`.

```
POST /close_session
```

**Content-Type**: `application/json`

| 参数 | 必填 | 类型 | 说明 |
|------|------|------|------|
| `sessionid` | 是 | string | Session to close, as returned by `/offer` or `/whep` |

**响应**:

```json
{ "code": 0, "msg": "ok", "data": { "closed": true } }
```

`data.closed` is `true` when the session was open and is now closed, and `false` when there was no such session (already closed, or never existed). Both are a success, so a client can call it again safely.

Errors (`code` -1): `sessionid is required`; `session has no WebRTC viewer; it cannot be closed` (session `0` of the rtmp/virtualcam transports and rtcpush sessions, whose output would stop).

The session's peer connection is closed, so the viewer sees its stream end.
