###############################################################################
#  配置解析 — CLI 参数 + YAML 配置
###############################################################################

import argparse
import json
import os

from avatars.emotion import parse_custom_config, parse_labels
from avatars.face_timeline import FaceTuning
from utils.logger import logger

try:
    import yaml
    _has_yaml = True
except ImportError:
    _has_yaml = False


def str_or_int(value):
    """尝试转换为 int，失败则返回 str"""
    try:
        return int(value)
    except ValueError:
        return value


def _yaml_to_args(yaml_cfg):
    """将 YAML 字典中的 key 转换为 argparse 兼容的 `--key` 形式。

    argparse 的 dest 默认规则：`--model` → `model`，`--push-url` → `push_url`。
    此函数同时支持两种 key 写法：
      - model / batch_size          → 直接透传
      - model-name / batch-size    → 转换为 model_name / batch_size
    """
    result = {}
    for k, v in yaml_cfg.items():
        dest = k.replace('-', '_')
        result[dest] = v
    return result


def parse_bool(value) -> bool:
    """argparse type for on/off flags; anything unrecognised is an error, not False."""
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off"):
        return False
    raise argparse.ArgumentTypeError(f"expected a boolean (true/false), got {value!r}")


def validate_emotion_opts(opt) -> str | None:
    """Return an error message for invalid emotion settings, else None."""
    if not isinstance(opt.emotion_labels, str):
        return f"emotion_labels must be a comma-separated string, got {opt.emotion_labels!r}"
    if not opt.emotion_ttl_s > 0:
        return f"emotion_ttl_s must be greater than 0, got {opt.emotion_ttl_s!r}"
    try:
        face_tuning_from_opts(opt)
    except ValueError as e:
        return f"emotion_faces_{e}"
    return None


def face_tuning_from_opts(opt) -> FaceTuning:
    """The start values of the face change timing, which the admin page can change later."""
    return FaceTuning(break_s=opt.emotion_faces_break_s, lead_s=opt.emotion_faces_lead_s,
                      min_pause_s=opt.emotion_faces_min_pause_s)


def parse_args():
    """解析命令行参数，支持 YAML 配置文件覆盖默认值。

    优先级：CLI 参数 > YAML 配置文件 > add_argument(default=...)
    """
    parser = argparse.ArgumentParser(description="LiveTalking Digital Human Server")

    # ─── 配置文件 ──────────────────────────────────────────────────────
    parser.add_argument('--config', '-c', type=str, default='config.yaml',
                        help='YAML 配置文件路径（设为空字符串可跳过）')

    # ─── 音频 ──────────────────────────────────────────────────────────
    parser.add_argument('--fps', type=int, default=25, help="video fps, must be 25")
    parser.add_argument('-l', type=int, default=10)
    parser.add_argument('-m', type=int, default=8)
    parser.add_argument('-r', type=int, default=10)

    # ─── 画面 ──────────────────────────────────────────────────────────
    # parser.add_argument('--W', type=int, default=450, help="GUI width")
    # parser.add_argument('--H', type=int, default=450, help="GUI height")

    # ─── 数字人模型 ────────────────────────────────────────────────────
    parser.add_argument('--model', type=str, default='wav2lip',
                        help="avatar model: musetalk/wav2lip/ultralight")
    parser.add_argument('--avatar_id', type=str, default='wav2lip256_avatar1',
                        help="avatar id in data/avatars")
    parser.add_argument('--batch_size', type=int, default=16, help="infer batch")
    parser.add_argument('--modelres', type=int, default=192)
    parser.add_argument('--modelfile', type=str, default='')

    # ─── 自定义动作和多形象 ────────────────────────────────────────────
    parser.add_argument('--customvideo_config', type=str, default='',
                        help="custom action json")

    # ─── 表情说话循环 ──────────────────────────────────────────────────
    parser.add_argument('--emotion_enabled', type=parse_bool, default=True, help="per-emotion talking frame sets (wav2lip only)")
    parser.add_argument('--emotion_labels', type=str, default='neutral,happy,sad,angry,sarcastic',
                        help="comma-separated emotion labels; neutral is always added")
    parser.add_argument('--emotion_ttl_s', type=float, default=30,
                        help="seconds a /set_emotion stays pending before it expires")
    parser.add_argument('--emotion_faces_enabled', type=parse_bool, default=True,
                        help="at start, apply the face changes a reply asks for "
                             "(the admin page switches it later)")
    parser.add_argument('--emotion_faces_break_s', type=float, default=0.3,
                        help="seconds of quiet that count as a break between sentences, "
                             "for face changes placed by sentence (admin page: live)")
    parser.add_argument('--emotion_faces_lead_s', type=float, default=0.24,
                        help="seconds a face switch starts ahead of its change; 0.24 matches "
                             "the avatar's cross-fade (admin page: live)")
    parser.add_argument('--emotion_faces_min_pause_s', type=float, default=0.06,
                        help="seconds of quiet within the lead where the fade starts instead "
                             "(admin page: live)")

    # ─── TTS ───────────────────────────────────────────────────────────
    parser.add_argument('--tts', type=str, default='edgetts',
                        help="tts plugin: edgetts/gpt-sovits/cosyvoice/fishtts/tencent/doubao/indextts2/azuretts/qwentts")
    parser.add_argument('--REF_FILE', type=str, default="zh-CN-YunxiaNeural",
                        help="参考文件名或语音模型ID")
    parser.add_argument('--REF_TEXT', type=str, default=None)
    parser.add_argument('--TTS_SERVER', type=str, default='http://127.0.0.1:9880')

    # ─── LLM ──────────────────────────────────────────────────────────
    parser.add_argument('--llm_provider', type=str, default='dashscope',
                        help="llm provider: dashscope/orcarouter")
    parser.add_argument('--llm_model', type=str, default='',
                        help="llm model override, empty = provider default (qwen-plus / orcarouter/auto)")

    # ─── 传输 ─────────────────────────────────────────────────────────
    parser.add_argument('--transport', type=str, default='webrtc',
                        help="output: rtcpush/webrtc/rtmp/virtualcam")
    parser.add_argument('--stun', type=str, default='stun:stun.freeswitch.org:3478',
                        help="stun server url")
    parser.add_argument('--push_url', type=str,
                        default='http://localhost:1985/rtc/v1/whip/?app=live&stream=livestream')
    parser.add_argument('--max_session', type=int, default=5)
    parser.add_argument('--record_encoder', type=str, default='auto',
                        choices=['auto', 'nvenc', 'x264'],
                        help="recording video encoder: auto = NVENC when it works, else libx264")
    parser.add_argument('--record_max_minutes', type=float, default=60,
                        help="a recording finishes itself after this long")
    parser.add_argument('--record_keep_days', type=float, default=7,
                        help="finished recordings older than this are removed (0 = keep)")
    parser.add_argument('--listenport', type=int, default=8010,
                        help="web listen port")

    # ─── 虚拟摄像头 ───────────────────────────────────────────────────
    parser.add_argument('--audio_output_device', type=int, default=None,
                        help="音频输出设备索引（None=系统默认，仅用于 --transport=virtualcam）。使用 python list_audio_devices.py 查看所有设备")

    # ─── 加载 YAML 配置文件 ────────────────────────────────────────────
    if _has_yaml:
        # 先用 parser 的已知参数做一次临时解析，只拿 --config 的值
        tmp_opt, _ = parser.parse_known_args()
        config_path = tmp_opt.config
        if config_path and os.path.exists(config_path):
            with open(config_path, 'r', encoding='utf-8') as f:
                yaml_cfg = yaml.safe_load(f)
            if yaml_cfg and isinstance(yaml_cfg, dict):
                yaml_defaults = _yaml_to_args(yaml_cfg)
                parser.set_defaults(**yaml_defaults)
    else:
        print("[config] PyYAML 未安装，跳过 YAML 配置文件加载。"
              "安装: pip install pyyaml")

    # ─── 正式解析 CLI 参数 ─────────────────────────────────────────────
    opt = parser.parse_args()

    # ─── 后处理 ────────────────────────────────────────────────────────
    emotion_error = validate_emotion_opts(opt)
    if emotion_error:
        parser.error(emotion_error)
    opt.emotion_labels_parsed = parse_labels(opt.emotion_labels)
    opt.customopt = []
    if opt.customvideo_config:
        with open(opt.customvideo_config, 'r') as f:
            opt.customopt, cfg = parse_custom_config(json.load(f), opt.emotion_labels_parsed)
        if cfg.emotions:
            logger.warning("emotions in --customvideo_config are ignored; "
                           "put them in data/avatars/<id>/custom_config.json")

    return opt
