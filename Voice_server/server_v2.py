"""
ESP32-S3 AI 语音助手 —— 后端 v2

相对原版的关键修正（对应 review_10.md）：
1. 上下行统一 JSON 控制帧；上行二进制仍为 PCM，下行播放为裸 Opus（一包一帧）
2. 忙/失败立刻回 busy/error，不再静默拒收
3. ASR/AI 文本在 TTS 完成前就下发，缩短“等我想想”
4. 带 request id；支持 cancel 打断
5. 新连接续传时强制重发 audio_start（以及 ASR/AI），避免设备丢二进制
6. 配置走 config_v2 + 环境变量；Piper 缺失时降级而不是启动即崩
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import threading
import time
import wave

import numpy as np
from ctypes import CDLL, POINTER, byref, c_char_p, c_int, c_int16, c_int32, c_void_p, create_string_buffer
from typing import Any, Optional

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from openai import OpenAI
from openai.types.chat import (
    ChatCompletionAssistantMessageParam,
    ChatCompletionMessageParam,
    ChatCompletionSystemMessageParam,
    ChatCompletionUserMessageParam,
)

import config_v2 as config

try:
    from faster_whisper import WhisperModel
except ImportError:  # 仅语法/结构检查时可能没有
    WhisperModel = None  # type: ignore

try:
    import sherpa_onnx
except ImportError:
    sherpa_onnx = None

try:
    import edge_tts
except ImportError:
    edge_tts = None

try:
    from piper import PiperVoice, SynthesisConfig
except ImportError:
    PiperVoice = None  # type: ignore
    SynthesisConfig = None  # type: ignore


app = FastAPI()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PENDING_META_FILE = os.path.join(BASE_DIR, "pending_response.json")
PENDING_PCM_FILE = os.path.join(BASE_DIR, "pending_response.pcm")
# 局域网 OTA：相对 server_v2.py 所在目录找 ota/firmware_数字.bin
OTA_DIR = os.path.join(BASE_DIR, "ota")
OTA_NAME_RE = re.compile(r"^firmware_(\d+)\.bin$", re.IGNORECASE)
OTA_CHUNK_BYTES = 4096

BYTES_PER_SECOND = 16000 * 2
# 下行 Opus：20ms @ 16kHz 单声道 s16 = 320 采样 = 640 字节 PCM
OPUS_PCM_FRAME_BYTES = 640
OPUS_FRAME_SAMPLES = 320
OPUS_SAMPLE_RATE = 16000
OPUS_CHANNELS = 1
OPUS_APPLICATION_VOIP = 2048
OPUS_SET_BITRATE_REQUEST = 4002
OPUS_BITRATE = 24000
OPUS_OK = 0
CHECKPOINT_CHUNKS = 16
# 先多发约 1.5 秒，让设备播放缓冲里留一段余量。设备缓冲约 2 秒，不会撑满。
# 这是发送端提前量，不推迟设备开播；设备仍是攒够约 0.25 秒就出声。
# 发送节奏仍按 PCM 时长（已编码 PCM 字节 / 32000），不按压缩后字节数。
PLAY_LEAD_SECONDS = 1.5
# 设备最长按住约 30 秒；服务端再留 2 秒余量，防止异常客户端把内存撑爆
MAX_UPLOAD_PCM_BYTES = 32 * BYTES_PER_SECOND
# 发送时每次最多读这么多 PCM 再编码，避免长回答一次性读进内存
OPUS_SEND_READ_BYTES = OPUS_PCM_FRAME_BYTES * 10
# 提前识别：缓冲每多这么多字节才再拷贝快照，避免每个小包都 bytes(audio_buffer)
PREFIX_ASR_MIN_NEW_BYTES = BYTES_PER_SECOND // 2  # 0.5 秒

current_websocket: Optional[WebSocket] = None
ota_active = False  # 正在给设备推固件时，回复发送任务让路
connection_event = asyncio.Event()
response_event = asyncio.Event()
response_worker_task: Optional[asyncio.Task] = None
processing_task: Optional[asyncio.Task] = None
processing_lock = asyncio.Lock()
cancel_event = asyncio.Event()

pending_response: Optional[dict[str, Any]] = None
pcm_file_lock = threading.Lock()
pcm_progress: Optional[asyncio.Event] = None
next_request_id = 1

MAX_HISTORY_ROUNDS = 5
MAX_HISTORY_MESSAGES = MAX_HISTORY_ROUNDS * 2
conversation_history: list[ChatCompletionMessageParam] = []
conversation_summary = ""
history_lock = threading.Lock()
# 打断时加一。旧的合成/发送看到代数变了就停，不再把旧回答发给设备。
reply_generation = 0
_detached_producers: set[asyncio.Task] = set()


class DialogTurn:
    """一轮对话在历史里的位置。打断播放时也把已经生成的回答留在这里。"""

    def __init__(self, gen: int) -> None:
        self.gen = gen
        self.user_index: Optional[int] = None
        self.ai_index: Optional[int] = None
        self.ai_text = ""
        self.interrupted = False


active_turn: Optional[DialogTurn] = None

EDGE_TTS_VOICE = "zh-CN-XiaoxiaoNeural"
EDGE_TTS_TIMEOUT = 8.0


# ----------------------------- 小工具 -----------------------------

def ctrl(msg_type: str, **kwargs: Any) -> str:
    body = {"type": msg_type}
    body.update(kwargs)
    return json.dumps(body, ensure_ascii=False)


def safe_int(value: Any, default: int = 0) -> int:
    """JSON 字段转 int；非法类型/字符串不把整个 WebSocket 协程打崩。"""
    try:
        if value is None or value is False:
            return default
        if isinstance(value, bool):
            return int(value)
        return int(value)
    except (TypeError, ValueError):
        return default


# OTA 查询结果缓存：同一文件 mtime/size 不变时不重复算 SHA-256
_ota_cache: dict[str, Any] = {"path": None, "mtime": None, "size": None, "sha256": None, "version": 0}


def find_latest_firmware() -> tuple[Optional[str], int]:
    """扫描 ota/ 下 firmware_数字.bin，返回 (路径, 版本)。没有则 (None, 0)。"""
    if not os.path.isdir(OTA_DIR):
        return None, 0
    best_ver = -1
    best_path: Optional[str] = None
    try:
        names = os.listdir(OTA_DIR)
    except OSError as e:
        print("读取 OTA 目录失败:", e)
        return None, 0
    for name in names:
        m = OTA_NAME_RE.match(name)
        if not m:
            continue
        ver = int(m.group(1))
        if ver > best_ver:
            best_ver = ver
            best_path = os.path.join(OTA_DIR, name)
    if best_path is None or best_ver < 0:
        return None, 0
    return best_path, best_ver


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _firmware_sha256_cached(path: str) -> tuple[int, str]:
    """按 path+mtime+size 缓存摘要，避免每次 ota_query 都扫 1.4MB。"""
    global _ota_cache
    st = os.stat(path)
    if (
        _ota_cache.get("path") == path
        and _ota_cache.get("mtime") == st.st_mtime
        and _ota_cache.get("size") == st.st_size
        and _ota_cache.get("sha256")
    ):
        return int(st.st_size), str(_ota_cache["sha256"])
    digest = sha256_file(path)
    _ota_cache = {
        "path": path,
        "mtime": st.st_mtime,
        "size": st.st_size,
        "sha256": digest,
        "version": _ota_cache.get("version", 0),
    }
    return int(st.st_size), digest


def build_ota_info(device_version: int) -> dict[str, Any]:
    path, ver = find_latest_firmware()
    if path is None or ver <= device_version:
        return {
            "available": False,
            "version": ver if path is not None else 0,
            "size": 0,
            "sha256": "",
            "path": path,
        }
    try:
        size, digest = _firmware_sha256_cached(path)
        # 固件头应是 ESP32 镜像魔数 0xE9，坏文件早点拒绝
        with open(path, "rb") as f:
            magic = f.read(1)
        if not magic or magic[0] != 0xE9:
            print("固件头不是 0xE9，拒绝:", path)
            return {"available": False, "version": ver, "size": 0, "sha256": "", "path": path}
    except OSError as e:
        print("读取固件失败:", e)
        return {"available": False, "version": 0, "size": 0, "sha256": "", "path": None}
    if size <= 0:
        return {"available": False, "version": ver, "size": 0, "sha256": "", "path": path}
    return {
        "available": True,
        "version": ver,
        "size": size,
        "sha256": digest,
        "path": path,
    }


async def send_firmware_over_ws(websocket: WebSocket, path: str, version: int, size: int, digest: str) -> None:
    """先回 ota_begin，再分块发二进制，最后 ota_end。"""
    global ota_active
    if ota_active:
        raise RuntimeError("已有 OTA 传输在进行")
    ota_active = True
    try:
        # 给 response_worker 一点时间看到 ota_active 并停手，避免和固件二进制抢同一条 WS
        await asyncio.sleep(0.05)
        await send_json(
            websocket,
            "ota_begin",
            ok=1,
            version=version,
            size=size,
            sha256=digest,
        )
        sent = 0
        with open(path, "rb") as f:
            while True:
                chunk = f.read(OTA_CHUNK_BYTES)
                if not chunk:
                    break
                if current_websocket is not websocket:
                    raise ConnectionError("WebSocket 已被新连接接管")
                await websocket.send_bytes(chunk)
                sent += len(chunk)
                # 让出事件循环，弱网时也别把 loop 堵死
                await asyncio.sleep(0)
        if sent != size:
            print(">>> OTA 发送字节数不一致", sent, size)
            raise RuntimeError(f"OTA 发送字节数不一致 {sent}/{size}")
        await send_json(
            websocket,
            "ota_end",
            ok=True,
            version=version,
            size=size,
            sha256=digest,
        )
        print(">>> OTA 发送完成 version=", version, "bytes=", sent)
    finally:
        ota_active = False


class OpusDownlinkEncoder:
    """用系统 libopus 把 20ms PCM 编成裸 Opus 包。失败时抛错，不静默改格式。"""

    def __init__(self) -> None:
        lib = None
        last_err = None
        candidates = ["libopus.so.0", "libopus.so", "opus.dll", "libopus-0.dll", "libopus.dll"]
        # Windows 的 PyAV 会把 libopus 放在 av.libs，文件名带哈希。
        here = Path(__file__).resolve().parent
        for folder in (here / "venv" / "Lib" / "site-packages" / "av.libs", here):
            if folder.is_dir():
                candidates.extend(str(p) for p in sorted(folder.glob("libopus*.dll")))
                candidates.extend(str(p) for p in sorted(folder.glob("*opus*.dll")))
        for name in candidates:
            try:
                lib = CDLL(name)
                break
            except OSError as e:
                last_err = e
        if lib is None:
            raise RuntimeError(f"无法加载 libopus: {last_err}") from last_err

        lib.opus_encoder_create.argtypes = [c_int32, c_int, c_int, POINTER(c_int)]
        lib.opus_encoder_create.restype = c_void_p
        lib.opus_encode.argtypes = [c_void_p, POINTER(c_int16), c_int, c_char_p, c_int32]
        lib.opus_encode.restype = c_int32
        lib.opus_encoder_destroy.argtypes = [c_void_p]
        lib.opus_encoder_destroy.restype = None
        # Windows 64 位上，没写 argtypes 时 ctypes 把参数当成 32 位 int。
        # 编码器指针是 64 位，会报 argument 1: OverflowError: int too long to convert。
        lib.opus_encoder_ctl.argtypes = [c_void_p, c_int, c_int32]
        lib.opus_encoder_ctl.restype = c_int

        err = c_int(0)
        enc = lib.opus_encoder_create(
            OPUS_SAMPLE_RATE, OPUS_CHANNELS, OPUS_APPLICATION_VOIP, byref(err)
        )
        if not enc or err.value != OPUS_OK:
            raise RuntimeError(f"opus_encoder_create 失败: err={err.value}")
        rc = lib.opus_encoder_ctl(enc, OPUS_SET_BITRATE_REQUEST, c_int(OPUS_BITRATE))
        if rc != OPUS_OK:
            lib.opus_encoder_destroy(enc)
            raise RuntimeError(f"opus_encoder_ctl(BITRATE) 失败: rc={rc}")

        self._lib = lib
        self._enc = enc
        self._out = create_string_buffer(400)

    def encode_frame(self, pcm_frame: bytes) -> bytes:
        if len(pcm_frame) != OPUS_PCM_FRAME_BYTES:
            raise ValueError(f"Opus 帧必须是 {OPUS_PCM_FRAME_BYTES} 字节 PCM，收到 {len(pcm_frame)}")
        samples = (c_int16 * OPUS_FRAME_SAMPLES).from_buffer_copy(pcm_frame)
        n = self._lib.opus_encode(
            self._enc, samples, OPUS_FRAME_SAMPLES, self._out, c_int32(len(self._out))
        )
        if n < 0:
            raise RuntimeError(f"opus_encode 失败: {n}")
        return self._out.raw[:n]

    def close(self) -> None:
        if getattr(self, "_enc", None):
            self._lib.opus_encoder_destroy(self._enc)
            self._enc = None



async def send_json(ws: Optional[WebSocket], msg_type: str, **kwargs: Any) -> bool:
    if ws is None:
        return False
    try:
        await ws.send_text(ctrl(msg_type, **kwargs))
        return True
    except Exception as e:
        print("send_json 失败:", type(e).__name__, e)
        return False


def atomic_write_json(path: str, data: dict[str, Any]) -> None:
    directory = os.path.dirname(path) or "."
    fd, temp_path = tempfile.mkstemp(prefix="pending_", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp_path, path)
    finally:
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass


def save_pending_response() -> bool:
    if pending_response is None:
        return True
    try:
        atomic_write_json(PENDING_META_FILE, pending_response)
        return True
    except OSError as e:
        print("保存 pending 失败:", e)
        return False


def load_pending_response() -> Optional[dict[str, Any]]:
    if not os.path.exists(PENDING_META_FILE) or not os.path.exists(PENDING_PCM_FILE):
        return None
    try:
        with open(PENDING_META_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            print("pending meta 不是对象，丢弃")
            return None
        total = int(os.path.getsize(PENDING_PCM_FILE))
        if total <= 0:
            print("pending pcm 为空，丢弃")
            return None
        data["total_size"] = total
        offset = max(0, min(safe_int(data.get("pcm_offset"), 0), total))
        offset -= offset % 2
        data["pcm_offset"] = offset
        data["request_id"] = safe_int(data.get("request_id"), 0)
        data.setdefault("asr_text", "")
        data.setdefault("ai_text", "")
        data.setdefault("asr_sent", False)
        data.setdefault("ai_sent", False)
        data.setdefault("audio_started", False)
        data.setdefault("audio_end_sent", False)
        data.setdefault("pcm_complete", True)
        if not isinstance(data.get("sub_cues"), list):
            data["sub_cues"] = [{"pcm": 0, "off": 0}]
        print("发现未发完的回复，PCM", offset, "/", total)
        return data
    except Exception as e:
        print("恢复 pending 失败:", e)
        return None


def delete_pending_response() -> None:
    global pending_response
    pending_response = None
    for path in (PENDING_META_FILE, PENDING_PCM_FILE):
        try:
            if os.path.exists(path):
                os.remove(path)
        except OSError as e:
            print("删除 pending 文件失败:", e)


pending_response = load_pending_response()


# ----------------------------- 模型初始化 -----------------------------

client = OpenAI(api_key=config.AI_API_KEY, base_url=config.AI_API_URL)

whisper_model = None
sensevoice_recognizer = None
_sensevoice_lock = threading.Lock()

SENSEVOICE_DIR = os.path.join(
    BASE_DIR,
    "models",
    "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17",
)
_sv_model = os.path.join(SENSEVOICE_DIR, "model.int8.onnx")
_sv_tokens = os.path.join(SENSEVOICE_DIR, "tokens.txt")
if sherpa_onnx is not None and os.path.exists(_sv_model) and os.path.exists(_sv_tokens):
    print("正在加载 SenseVoice:", _sv_model)
    try:
        sensevoice_recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=_sv_model,
            tokens=_sv_tokens,
            num_threads=4,
            use_itn=True,
            language="zh",
            provider="cpu",
        )
        print("SenseVoice 加载完成")
    except Exception as e:
        print("SenseVoice 加载失败:", e)
        sensevoice_recognizer = None

if sensevoice_recognizer is None and WhisperModel is not None:
    print("正在加载 Whisper:", config.model_size_or_path)
    try:
        whisper_model = WhisperModel(
            config.model_size_or_path, device="cpu", compute_type="int8"
        )
        print("Whisper 加载完成（SenseVoice 不可用时的后备）")
    except Exception as e:
        print("Whisper 加载失败:", e)

piper_voice = None
piper_path = os.path.join(BASE_DIR, config.PIPER_MODEL_NAME)
piper_cfg = piper_path + ".json"
if PiperVoice is not None and os.path.exists(piper_path) and os.path.exists(piper_cfg):
    print("正在加载 Piper:", piper_path)
    piper_voice = PiperVoice.load(piper_path, config_path=piper_cfg, use_cuda=False, download_dir=BASE_DIR)
    print("Piper 加载完成, sr=", piper_voice.config.sample_rate)
else:
    print("Piper 不可用（缺库或模型），本地合成不可用")


def clean_ai_text(text: str) -> str:
    return text.replace("\r", "").replace("\n", "").replace("  ", " ").strip()


def _shift_turn_indexes_after_cut(cut: int) -> None:
    turn = active_turn
    if turn is None:
        return
    if turn.user_index is not None:
        turn.user_index = None if turn.user_index < cut else turn.user_index - cut
    if turn.ai_index is not None:
        turn.ai_index = None if turn.ai_index < cut else turn.ai_index - cut


def commit_turn_assistant(turn: Optional[DialogTurn]) -> None:
    """把这一轮已经生成的回答写进对话历史。播放被打断也保留，下一句还能接着知道刚才讲了什么。"""
    if turn is None:
        return
    ai_text = clean_ai_text(turn.ai_text)
    if not ai_text or turn.user_index is None:
        return
    stored = ai_text
    if turn.interrupted and "（这段播放时被打断了）" not in stored:
        stored = stored + "（这段播放时被打断了）"
    with history_lock:
        if turn.ai_index is not None and 0 <= turn.ai_index < len(conversation_history):
            old = conversation_history[turn.ai_index]
            if old.get("role") == "assistant":
                old_content = str(old.get("content") or "")
                # 后台还在生成时，只在新文本更长时替换，避免用半截盖掉全文
                if len(clean_ai_text(stored)) >= len(clean_ai_text(old_content.replace("（这段播放时被打断了）", ""))):
                    conversation_history[turn.ai_index] = ChatCompletionAssistantMessageParam(
                        role="assistant", content=stored
                    )
                return
        insert_at = turn.user_index + 1
        if insert_at > len(conversation_history):
            insert_at = len(conversation_history)
        conversation_history.insert(
            insert_at,
            ChatCompletionAssistantMessageParam(role="assistant", content=stored),
        )
        turn.ai_index = insert_at
        # 插在中间时，后面那一轮记下的位置要往后挪
        other = active_turn
        if other is not None and other is not turn:
            if other.user_index is not None and other.user_index >= insert_at:
                other.user_index += 1
            if other.ai_index is not None and other.ai_index >= insert_at:
                other.ai_index += 1


def summarize_conversation_history() -> bool:
    """历史超过 5 轮时，把更早的内容收成长期摘要。"""
    global conversation_history, conversation_summary
    if len(conversation_history) <= MAX_HISTORY_MESSAGES:
        return False
    old_count = len(conversation_history) - MAX_HISTORY_MESSAGES
    old = list(conversation_history[:old_count])
    blob = []
    for m in old:
        role = m.get("role", "")
        content = m.get("content", "")
        blob.append(f"{role}: {content}")
    prompt = (
        "请把下面的对话整理成一段简短中文长期记忆，保留对后续聊天有用的事实："
        + "\n".join(blob)
    )
    try:
        resp = client.chat.completions.create(
            model=config.AI_MODEL,
            messages=[
                {"role": "system", "content": "你是对话摘要助手，只输出一段纯文本。"},
                {"role": "user", "content": prompt},
            ],
            temperature=0.3,
            max_tokens=512,
        )
        summary = clean_ai_text(resp.choices[0].message.content or "")
        if summary:
            conversation_summary = (
                (conversation_summary + " " + summary).strip()
                if conversation_summary
                else summary
            )
        with history_lock:
            # 摘要期间如果又追加了新对话，只删掉当初拿去摘要的前缀，不把新内容一起丢掉
            if len(conversation_history) >= old_count and conversation_history[:old_count] == old:
                conversation_history = conversation_history[old_count:]
                _shift_turn_indexes_after_cut(old_count)
        return True
    except Exception as e:
        print("摘要失败，保留原历史:", e)
        return False


def iter_ai_deltas(user_text: str, turn: DialogTurn):
    global conversation_history, active_turn
    # 上一轮如果被打断、回答还没写进历史，先补上，再记这一轮的问题。
    if active_turn is not None and active_turn is not turn:
        commit_turn_assistant(active_turn)
    with history_lock:
        conversation_history.append(
            ChatCompletionUserMessageParam(role="user", content=user_text)
        )
        turn.user_index = len(conversation_history) - 1
    active_turn = turn
    system_content = (
        "你是小满，妹妹的语音小伙伴。"
        "你性格软、耐心、爱听她说话，会陪她聊天，也会陪她玩。"
        "她说什么你先接住，再轻轻往下聊。"
        "不要说教，不要吓她，不要用大人训小孩的口气。"
        "用自然、好懂的口语，像平时说话。"
        "回答要适合念出来，不要用Markdown、表格、项目符号、标题或编号。"
        "整个回答必须是单行纯文本，不能换行。"
        "第一句话要短，大约十个字就用句号、问号或叹号结束，让她早点听到声音。"
        "后面可以继续说，整段控制在四百个字左右，讲故事时也可以到四百字。"
        "她是对着设备说话的，可能有口音，按意思理解，不要纠正她的口音。"
        "有人问你叫什么，就说你叫小满。"
        "如果她在播放中途打断，接着说换一个，你仍然记得刚才讲到的内容。"
        "按她的新要求换一个，不要当作刚才那段没有发生过。"
    )
    if conversation_summary:
        system_content += (
            "\n\n下面是之前对话形成的长期记忆。回答当前问题时可以参考，"
            "但不要机械复述摘要：\n" + conversation_summary
        )
    parts: list[str] = []
    try:
        stream = client.chat.completions.create(
            model=config.AI_MODEL,
            messages=[
                ChatCompletionSystemMessageParam(role="system", content=system_content),
                *conversation_history,
            ],
            temperature=1.2,
            max_tokens=1024,
            stream=True,
        )
        for chunk in stream:
            choices = getattr(chunk, "choices", None) or []
            if not choices:
                continue
            delta = getattr(choices[0].delta, "content", None) or ""
            if delta:
                parts.append(delta)
                turn.ai_text = "".join(parts)
                yield delta
        ai_text = clean_ai_text("".join(parts))
        if not ai_text:
            yield "抱歉，我这会儿没想好，你再说一次好吗？"
            return
        turn.ai_text = ai_text
        commit_turn_assistant(turn)
    except Exception as e:
        print("ask_ai 失败:", e)
        if parts:
            turn.ai_text = clean_ai_text("".join(parts))
            commit_turn_assistant(turn)
            return
        yield "抱歉，我这边出了点问题，稍后再试一下。"


def pcm_to_wav_file(pcm_data: bytes) -> str:
    fd, wav_path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    with wave.open(wav_path, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)
        wav.writeframes(pcm_data)
    return wav_path


_SENSEVOICE_TAG = re.compile(r"<\|[^|]*\|>")


def _clean_sensevoice_text(text: str) -> str:
    text = _SENSEVOICE_TAG.sub("", text or "")
    return text.strip()


def sensevoice_decode(pcm_data: bytes) -> str:
    if sensevoice_recognizer is None or not pcm_data:
        return ""
    usable = len(pcm_data) - (len(pcm_data) % 2)
    samples = np.frombuffer(pcm_data[:usable], dtype=np.int16).astype(np.float32) / 32768.0
    with _sensevoice_lock:
        stream = sensevoice_recognizer.create_stream()
        stream.accept_waveform(16000, samples)
        sensevoice_recognizer.decode_stream(stream)
        text = stream.result.text
    return _clean_sensevoice_text(text)


def _save_debug_wav(pcm_data: bytes) -> None:
    if not pcm_data:
        return
    try:
        wav_path = pcm_to_wav_file(pcm_data)
        try:
            with open(wav_path, "rb") as src, open(os.path.join(BASE_DIR, "debug_input.wav"), "wb") as dst:
                dst.write(src.read())
        finally:
            if os.path.exists(wav_path):
                os.remove(wav_path)
    except Exception as e:
        print("保存调试音频失败:", e)


def speech_to_text(pcm_data: bytes) -> str:
    if not pcm_data:
        return ""

    if sensevoice_recognizer is not None:
        try:
            text = sensevoice_decode(pcm_data)
            print("识别结果:", text)
            return text
        except Exception as e:
            print("SenseVoice 识别失败:", e)
            return ""

    if whisper_model is None:
        print("识别模型未加载")
        return ""
    wav_path = None
    try:
        wav_path = pcm_to_wav_file(pcm_data)
        segments, _info = whisper_model.transcribe(
            wav_path, language="zh", beam_size=5
        )
        text = "".join(seg.text for seg in segments).strip()
        print("识别结果:", text)
        return text
    except Exception as e:
        print("语音识别失败:", e)
        return ""
    finally:
        if wav_path and os.path.exists(wav_path):
            os.remove(wav_path)


ASR_FRAME_SAMPLES = 480  # 30ms @ 16kHz
ASR_FRAME_BYTES = ASR_FRAME_SAMPLES * 2
ASR_SILENCE_CLOSE_MS = 700


def _frame_rms(pcm_data: bytes) -> list[float]:
    usable = len(pcm_data) - (len(pcm_data) % 2)
    if usable < ASR_FRAME_BYTES:
        return []
    samples = np.frombuffer(pcm_data[:usable], dtype=np.int16).astype(np.float32)
    out: list[float] = []
    for i in range(0, len(samples) - ASR_FRAME_SAMPLES + 1, ASR_FRAME_SAMPLES):
        frame = samples[i:i + ASR_FRAME_SAMPLES]
        out.append(float(np.sqrt(np.mean(frame * frame))))
    return out


def find_closed_speech_end(pcm_data: bytes, start_byte: int) -> Optional[int]:
    """从 start_byte 往后找：已经说过话，并且后面跟了足够长的静音。

    返回这段话结束的字节位置。没有这种停顿就返回 None，留给松手后再认。
    """
    if start_byte < 0:
        start_byte = 0
    start_byte -= start_byte % 2
    region = pcm_data[start_byte:]
    rms = _frame_rms(region)
    if not rms:
        return None
    peak = max(rms)
    if peak < 180:
        return None
    thr = max(180.0, peak * 0.15)
    need = max(1, int(ASR_SILENCE_CLOSE_MS / 30))
    seen_speech = False
    silence_run = 0
    last_speech_frame = -1
    closed_frame = None
    for i, value in enumerate(rms):
        if value >= thr:
            seen_speech = True
            silence_run = 0
            last_speech_frame = i
        elif seen_speech:
            silence_run += 1
            if silence_run >= need and last_speech_frame >= 0:
                closed_frame = last_speech_frame
    if closed_frame is None:
        return None
    end_byte = start_byte + (closed_frame + 1) * ASR_FRAME_BYTES
    # 留一点尾音，避免把字尾切掉
    end_byte += int(0.12 * 16000) * 2
    if end_byte > len(pcm_data):
        end_byte = len(pcm_data)
    end_byte -= end_byte % 2
    if end_byte <= start_byte:
        return None
    return end_byte


def tail_is_silence(pcm_data: bytes) -> bool:
    rms = _frame_rms(pcm_data)
    if not rms:
        return True
    peak = max(rms)
    return peak < 220


def piper_synthesize_wav(text: str, wav_path: str) -> None:
    assert piper_voice is not None and SynthesisConfig is not None
    syn_config = SynthesisConfig(length_scale=1.2)
    with wave.open(wav_path, "wb") as wav_file:
        piper_voice.synthesize_wav(text, wav_file, syn_config=syn_config)


if piper_voice is not None:
    # 第一次真正合成会慢很多。启动时先合成一句短的，把预热放到用户开口之前。
    try:
        fd, warm_path = tempfile.mkstemp(suffix=".wav")
        os.close(fd)
        piper_synthesize_wav("你好", warm_path)
        os.remove(warm_path)
        print("Piper 预热完成")
    except Exception as e:
        print("Piper 预热失败:", e)


async def edge_synthesize_mp3(text: str, mp3_path: str) -> bool:
    if edge_tts is None:
        return False
    try:
        communicate = edge_tts.Communicate(text, EDGE_TTS_VOICE, rate="-10%")
        await asyncio.wait_for(communicate.save(mp3_path), timeout=EDGE_TTS_TIMEOUT)
        return os.path.exists(mp3_path) and os.path.getsize(mp3_path) > 0
    except Exception as e:
        print("Edge TTS 失败:", e)
        return False


async def ffmpeg_to_pcm(src_path: str) -> Optional[bytes]:
    fd, pcm_path = tempfile.mkstemp(suffix=".pcm")
    os.close(fd)
    try:
        proc = await asyncio.create_subprocess_exec(
            "ffmpeg",
            "-y",
            "-i",
            src_path,
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "s16le",
            pcm_path,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        await proc.wait()
        if proc.returncode != 0 or not os.path.exists(pcm_path):
            return None
        with open(pcm_path, "rb") as f:
            return f.read()
    except Exception as e:
        print("ffmpeg 失败:", e)
        return None
    finally:
        if os.path.exists(pcm_path):
            try:
                os.remove(pcm_path)
            except OSError:
                pass


def wav_to_pcm16k(wav_path: str) -> Optional[bytes]:
    """Piper 输出 22050Hz 单声道 wav。本地重采样到 16000Hz，避免每句都启动 ffmpeg。"""
    try:
        with wave.open(wav_path, "rb") as w:
            channels = w.getnchannels()
            sampwidth = w.getsampwidth()
            src_rate = w.getframerate()
            frames = w.readframes(w.getnframes())
        if sampwidth != 2 or not frames:
            return None
        audio = np.frombuffer(frames, dtype=np.int16)
        if channels > 1:
            audio = audio.reshape(-1, channels).mean(axis=1)
        if src_rate != 16000 and len(audio) > 1:
            n_dst = int(round(len(audio) * 16000 / src_rate))
            if n_dst <= 0:
                return b""
            x_old = np.linspace(0.0, 1.0, num=len(audio), endpoint=False)
            x_new = np.linspace(0.0, 1.0, num=n_dst, endpoint=False)
            audio = np.interp(x_new, x_old, audio.astype(np.float32))
        audio = np.clip(np.rint(audio), -32768, 32767).astype(np.int16)
        return audio.tobytes()
    except Exception as e:
        print("本地重采样失败:", e)
        return None


def split_speech_sentences(text: str) -> list[str]:
    """按句号、问号、叹号切开。第一句太短时并入下一句，避免刚出声就断。"""
    text = (text or "").strip()
    if not text:
        return []
    parts = [p.strip() for p in re.split(r"(?<=[。！？!?；;])", text) if p.strip()]
    if not parts:
        return [text]
    merged: list[str] = []
    buf = ""
    for part in parts:
        buf += part
        if len(buf) >= 8:
            merged.append(buf)
            buf = ""
    if buf:
        if merged:
            merged[-1] += buf
        else:
            merged.append(buf)
    return merged


_SENT_END = "。！？!?；;"


def extract_ready_sentences(pending: str, final: bool) -> tuple[list[str], str]:
    """从流式累积文本里取出已经结束、且不太短的句子。未结束或太短的留到下次。"""
    parts = re.split(r"(?<=[。！？!?；;])", pending)
    tail = ""
    if not final and parts:
        last = parts[-1]
        if not last or last[-1] not in _SENT_END:
            tail = parts.pop()
    ready: list[str] = []
    buf = ""
    for part in parts:
        part = part.strip()
        if not part:
            continue
        buf += part
        if len(buf) >= 8:
            ready.append(buf)
            buf = ""
    if final:
        if buf:
            if ready:
                ready[-1] += buf
            else:
                ready.append(buf)
        return ready, ""
    return ready, buf + tail


def notify_pcm_progress() -> None:
    if pcm_progress is not None:
        pcm_progress.set()


async def text_to_pcm(text: str) -> Optional[bytes]:
    # 固定使用本地 Piper（小雅）。不再先请求 Edge TTS，避免 403 和音色来回切换。
    if piper_voice is None:
        print("本地 Piper 不可用")
        return None
    fd, wav_path = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        await asyncio.to_thread(piper_synthesize_wav, text, wav_path)
        pcm = await asyncio.to_thread(wav_to_pcm16k, wav_path)
        if pcm:
            return pcm
        return await ffmpeg_to_pcm(wav_path)
    except Exception as e:
        print("本地 Piper 合成失败:", e)
        return None
    finally:
        if os.path.exists(wav_path):
            try:
                os.remove(wav_path)
            except OSError:
                pass


async def create_pending_response(
    request_id: int,
    asr_text: str,
    ai_text: str,
    pcm_data: bytes,
    *,
    asr_sent: bool,
    ai_sent: bool,
    pcm_complete: bool = True,
) -> bool:
    global pending_response
    if pending_response is not None:
        return False
    pcm_tmp = PENDING_PCM_FILE + ".tmp"
    try:
        with open(pcm_tmp, "wb") as f:
            f.write(pcm_data)
        os.replace(pcm_tmp, PENDING_PCM_FILE)
    except Exception as e:
        print("保存 PCM 失败:", e)
        return False

    pending_response = {
        "generation": reply_generation,
        "request_id": request_id,
        "asr_text": asr_text,
        "ai_text": ai_text,
        "asr_sent": asr_sent,
        "ai_sent": ai_sent,
        "audio_started": False,
        "pcm_offset": 0,
        "audio_end_sent": False,
        "pcm_complete": pcm_complete,
        "total_size": len(pcm_data),
        "sub_cues": [{"pcm": 0, "off": 0}],
    }
    if not save_pending_response():
        delete_pending_response()
        return False
    response_event.set()
    return True


def append_pending_pcm(resp: dict[str, Any], data: bytes) -> None:
    """把后续句子的 PCM 接到同一条 pending 后面，发送端可以边发边等。"""
    if not data or pending_response is not resp:
        return
    with pcm_file_lock:
        if pending_response is not resp:
            return
        with open(PENDING_PCM_FILE, "ab") as f:
            f.write(data)
        resp["total_size"] = int(resp.get("total_size", 0)) + len(data)
    notify_pcm_progress()


def add_sub_cue(resp: dict[str, Any], pcm_pos: int, text_off: int) -> None:
    """记录：音频到 pcm_pos 字节时，字幕对应到 utf-8 字节偏移 text_off。"""
    if pending_response is not resp:
        return
    cues = resp.setdefault("sub_cues", [{"pcm": 0, "off": 0}])
    if cues and int(cues[-1].get("pcm", -1)) == int(pcm_pos):
        cues[-1]["off"] = int(text_off)
        return
    cues.append({"pcm": int(pcm_pos), "off": int(text_off)})


def mark_pending_pcm_complete(resp: dict[str, Any]) -> None:
    if pending_response is resp:
        resp["pcm_complete"] = True
    notify_pcm_progress()


def pending_still_current(resp: Optional[dict[str, Any]]) -> bool:
    """发送过程中，cancel 可能把全局 pending 清掉或换成新的一条。"""
    if resp is None or pending_response is not resp or cancel_event.is_set():
        return False
    if int(resp.get("generation", reply_generation)) != reply_generation:
        return False
    return True


async def send_pending_response(websocket: WebSocket) -> str:
    """返回 done / cancelled / replaced。

    PCM 先读进内存再关文件，避免 Windows 上发送期间一直占着 pending_response.pcm，
    导致 cancel 删除失败（WinError 32）。
    """
    resp = pending_response
    if resp is None:
        return "done"

    rid = int(resp.get("request_id", 0))

    if not resp["asr_sent"]:
        await websocket.send_text(ctrl("asr", id=rid, text=resp["asr_text"]))
        if not pending_still_current(resp):
            return "cancelled" if pending_response is None or pending_response is resp else "replaced"
        resp["asr_sent"] = True
        save_pending_response()

    if not resp["ai_sent"]:
        await websocket.send_text(ctrl("ai", id=rid, text=resp["ai_text"]))
        if not pending_still_current(resp):
            return "cancelled" if pending_response is None or pending_response is resp else "replaced"
        resp["ai_sent"] = True
        save_pending_response()

    # 关键：即使续传时 audio_started 曾为 True，本连接也必须再发一次
    # 由 prepare_resume_for_new_socket() 把 audio_started 置回 False
    # 下行改为裸 Opus；audio_start 带 codec=opus，设备据此解码。pcm_offset 仍是 PCM 字节。
    # 先把续传起点对齐到 20ms 帧，再告诉设备，避免设备以为从半帧开始。
    offset = int(resp.get("pcm_offset", 0))
    offset -= offset % OPUS_PCM_FRAME_BYTES
    if pending_response is resp:
        resp["pcm_offset"] = offset

    if not resp["audio_started"]:
        await websocket.send_text(
            ctrl(
                "audio_start",
                id=rid,
                pcm_offset=offset,
                codec="opus",
            )
        )
        if not pending_still_current(resp):
            return "cancelled" if pending_response is None or pending_response is resp else "replaced"
        resp["audio_started"] = True
        save_pending_response()
        print(">>> 已发送 audio_start id=", rid, "codec=opus")

    cues_sent = 0

    try:
        encoder = OpusDownlinkEncoder()
    except Exception as e:
        print(">>> Opus 编码器创建失败，不能改发乱格式:", type(e).__name__, e)
        raise

    loop = asyncio.get_running_loop()
    start_time = loop.time()
    sent_this = 0
    packet_count = 0
    global pcm_progress
    if pcm_progress is None:
        pcm_progress = asyncio.Event()

    try:
        while True:
            if ota_active:
                print(">>> OTA 进行中，回复发送让路")
                return "replaced"
            if current_websocket is not websocket:
                raise ConnectionError("WebSocket 已被新连接接管")
            if not pending_still_current(resp):
                print(">>> 发送被 cancel 打断")
                return "cancelled" if pending_response is None or pending_response is resp else "replaced"

            cues = list(resp.get("sub_cues") or [])
            while cues_sent < len(cues):
                cue = cues[cues_sent]
                await websocket.send_text(
                    ctrl("sub_cue", id=rid, pcm=int(cue.get("pcm", 0)), off=int(cue.get("off", 0)))
                )
                cues_sent += 1

            with pcm_file_lock:
                total_size = int(resp.get("total_size", 0))
                complete = bool(resp.get("pcm_complete", True))
                pcm = b""
                if offset < total_size and os.path.exists(PENDING_PCM_FILE):
                    with open(PENDING_PCM_FILE, "rb") as f:
                        f.seek(offset)
                        # 按块读，长回答不要一次把剩余 PCM 全读进内存
                        want = min(OPUS_SEND_READ_BYTES, total_size - offset)
                        # 未结束时尽量读整帧，避免反复留下半帧空转
                        if not complete:
                            want -= want % OPUS_PCM_FRAME_BYTES
                            if want < OPUS_PCM_FRAME_BYTES and total_size - offset >= OPUS_PCM_FRAME_BYTES:
                                want = OPUS_PCM_FRAME_BYTES
                        if want > 0:
                            pcm = f.read(want)

            if pcm:
                cursor = 0
                while True:
                    if ota_active:
                        print(">>> OTA 进行中，回复发送让路")
                        return "replaced"
                    if current_websocket is not websocket:
                        raise ConnectionError("WebSocket 已被新连接接管")
                    if not pending_still_current(resp):
                        print(">>> 发送被 cancel 打断")
                        return "cancelled" if pending_response is None or pending_response is resp else "replaced"

                    remaining = len(pcm) - cursor
                    if remaining >= OPUS_PCM_FRAME_BYTES:
                        frame = pcm[cursor:cursor + OPUS_PCM_FRAME_BYTES]
                        cursor += OPUS_PCM_FRAME_BYTES
                        advance = OPUS_PCM_FRAME_BYTES
                    elif complete and remaining > 0:
                        # 最后一帧不足 640：用 0 补齐再编码
                        frame = pcm[cursor:] + (b'\x00' * (OPUS_PCM_FRAME_BYTES - remaining))
                        cursor += remaining
                        advance = remaining
                    else:
                        # 还没 complete，等后续句子把这一帧凑满
                        break

                    packet = encoder.encode_frame(frame)
                    await websocket.send_bytes(packet)
                    offset += advance
                    sent_this += advance
                    packet_count += 1
                    if pending_response is resp:
                        # 只更新内存里的偏移。每 0.5 秒把 json 落盘并 fsync，会卡住事件循环，长回答就会顿一下。
                        resp["pcm_offset"] = offset
                    # 目标：已发送时长 = 经过时间 + PLAY_LEAD_SECONDS（按 PCM 时长，不按压缩字节）
                    wait_time = start_time + sent_this / BYTES_PER_SECOND - PLAY_LEAD_SECONDS - loop.time()
                    if wait_time > 0:
                        await asyncio.sleep(wait_time)
                # 不足一帧且后面还可能有音频时，不要立刻重读同一段，否则会空转卡住事件循环。

            if complete and offset >= total_size:
                break

            pcm_progress.clear()
            with pcm_file_lock:
                available = int(resp.get("total_size", 0)) - offset
                complete = bool(resp.get("pcm_complete", True))
            # 只有攒够一整帧，或已经结束且还有尾巴，才马上再编。
            # 不足一帧又没结束时要等，否则会空转。
            if available >= OPUS_PCM_FRAME_BYTES or (complete and available > 0):
                continue
            if complete and available <= 0:
                break
            try:
                await asyncio.wait_for(pcm_progress.wait(), timeout=0.2)
            except asyncio.TimeoutError:
                pass
    finally:
        encoder.close()

    if not pending_still_current(resp):
        return "cancelled" if pending_response is None or pending_response is resp else "replaced"

    if not resp["audio_end_sent"]:
        await websocket.send_text(ctrl("audio_end", id=rid))
        if not pending_still_current(resp):
            return "cancelled" if pending_response is None or pending_response is resp else "replaced"
        resp["audio_end_sent"] = True
        save_pending_response()
        print(">>> 已发送 audio_end id=", rid, "opus_packets=", packet_count)
    return "done"


def prepare_resume_for_new_socket() -> None:
    """新连接上来时：重发控制帧，避免设备因 IDLE 丢二进制。"""
    global pending_response
    if pending_response is None:
        return
    pending_response["asr_sent"] = False
    pending_response["ai_sent"] = False
    pending_response["audio_started"] = False
    pending_response["audio_end_sent"] = False
    save_pending_response()
    response_event.set()
    print(">>> 已标记续传：将重发 asr/ai/audio_start")


async def register_websocket(websocket: WebSocket) -> None:
    global current_websocket
    old = current_websocket
    current_websocket = websocket
    connection_event.set()
    if old is not None and old is not websocket:
        try:
            await old.close()
        except Exception:
            pass
    prepare_resume_for_new_socket()


async def unregister_websocket(websocket: WebSocket) -> None:
    global current_websocket
    if current_websocket is websocket:
        current_websocket = None
        connection_event.clear()


async def response_worker() -> None:
    print("回复发送后台任务启动")
    send_fail_streak = 0
    while True:
        await response_event.wait()
        send_fail_streak = 0
        while pending_response is not None:
            if ota_active:
                await asyncio.sleep(0.05)
                continue
            if cancel_event.is_set():
                print(">>> cancel：丢弃 pending")
                delete_pending_response()
                cancel_event.clear()
                break
            if current_websocket is None:
                connection_event.clear()
                await connection_event.wait()
                continue
            websocket = current_websocket
            sending = pending_response
            try:
                result = await send_pending_response(websocket)
                send_fail_streak = 0
                if result == "done":
                    if pending_response is sending:
                        delete_pending_response()
                elif result == "cancelled":
                    if pending_response is sending or pending_response is None:
                        delete_pending_response()
                    cancel_event.clear()
                # replaced：新的 pending 已经在，不要删
            except (WebSocketDisconnect, ConnectionError) as e:
                print("发送中断开:", e)
                await unregister_websocket(websocket)
                await asyncio.sleep(0.2)
                continue
            except RuntimeError as e:
                # 连接已关闭一类的运行时错误，才当成断线
                print("发送中断开:", e)
                await unregister_websocket(websocket)
                await asyncio.sleep(0.2)
                continue
            except Exception as e:
                # 逻辑错误不能把仍连着的设备当成断线，否则后面的回答发不出去
                send_fail_streak += 1
                print("发送异常:", e, "连续失败=", send_fail_streak)
                if send_fail_streak >= 3 and pending_response is sending:
                    rid = int(sending.get("request_id", 0)) if sending else 0
                    await send_json(websocket, "error", id=rid, msg="发送失败")
                    delete_pending_response()
                    send_fail_streak = 0
                    break
                await asyncio.sleep(0.2)
                continue
        response_event.clear()


class LiveAsr:
    """录音进行中，把已经被静音收住的前半段提前识别掉。"""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.gen = 0
        self.committed_bytes = 0
        self.committed_text = ""
        self.busy = False
        self.failed_end = -1

    def reset(self) -> None:
        with self.lock:
            self.gen += 1
            self.committed_bytes = 0
            self.committed_text = ""
            self.busy = False
            self.failed_end = -1

    def snapshot(self) -> tuple[int, int, str]:
        with self.lock:
            return self.gen, self.committed_bytes, self.committed_text


live_asr = LiveAsr()


def _decode_piece(pcm_data: bytes) -> str:
    if not pcm_data or tail_is_silence(pcm_data):
        return ""
    return speech_to_text(pcm_data)


def maybe_start_prefix_asr(pcm_snapshot: bytes) -> None:
    if sensevoice_recognizer is None and whisper_model is None:
        return
    with live_asr.lock:
        if live_asr.busy:
            return
        start = live_asr.committed_bytes
        gen = live_asr.gen
    end = find_closed_speech_end(pcm_snapshot, start)
    if end is None or end <= start:
        return
    with live_asr.lock:
        if live_asr.failed_end == end:
            return
    piece = pcm_snapshot[start:end]
    if len(piece) < 16000 * 2 // 2:  # 短于 0.5 秒不提前认
        return
    with live_asr.lock:
        if live_asr.busy or live_asr.gen != gen or live_asr.committed_bytes != start:
            return
        live_asr.busy = True

    def worker() -> None:
        try:
            text = _decode_piece(piece)
        except Exception as e:
            print("提前识别失败:", e)
            text = ""
        with live_asr.lock:
            # 旧录音的后台线程结束时，不能把新录音正在进行的提前识别标成空闲
            if live_asr.gen != gen:
                return
            live_asr.busy = False
            if live_asr.committed_bytes != start:
                return
            if not text:
                live_asr.failed_end = end
                print(f">>> 提前识别为空，留给松手后再认 bytes={start}-{end}")
                return
            live_asr.committed_bytes = end
            live_asr.committed_text += text
            print(f">>> 提前识别一段 bytes={start}-{end} 文本={text}")

    threading.Thread(target=worker, daemon=True).start()


def finalize_live_asr(pcm_data: bytes) -> str:
    """松手后只识别还没提前认完的尾巴。后台若正在认前半段，等它结束再接尾巴。"""
    with live_asr.lock:
        gen = live_asr.gen
    while True:
        with live_asr.lock:
            if live_asr.gen != gen:
                break
            busy = live_asr.busy
        if not busy:
            break
        time.sleep(0.02)

    with live_asr.lock:
        if live_asr.gen != gen:
            start = 0
            prefix = ""
        else:
            start = live_asr.committed_bytes
            prefix = live_asr.committed_text

    if start > len(pcm_data):
        start = len(pcm_data)
    tail = pcm_data[start:]
    _save_debug_wav(pcm_data)
    if start > 0:
        print(f">>> 复用提前识别 bytes=0-{start} 文本={prefix}")
    if not tail or tail_is_silence(tail):
        if start > 0:
            print(">>> 松手后的尾巴是静音，不再识别")
            return prefix.strip()
        return speech_to_text(pcm_data)
    tail_text = speech_to_text(tail)
    return (prefix + tail_text).strip()


async def process_voice_request(pcm_data: bytes, request_id: int) -> None:
    my_gen = reply_generation
    async with processing_lock:
        if my_gen != reply_generation:
            return
        if pending_response is not None:
            # 新录音已经决定打断旧回答。这里不再回 busy，把旧的待发送音频丢掉。
            delete_pending_response()

        # 清掉上一轮 abandon 留下的 cancel。若清的同时新的 cancel 又来了，generation 会变，再把 flag 设回。
        cancel_event.clear()
        if my_gen != reply_generation:
            cancel_event.set()
            return
        ws = current_websocket
        try:
            t0 = time.perf_counter()
            user_text = await asyncio.to_thread(finalize_live_asr, pcm_data)
            t_asr = time.perf_counter()
            print(f"耗时 识别 {t_asr - t0:.2f}s")
            if cancel_event.is_set():
                return

            if not user_text:
                await send_json(ws, "asr", id=request_id, text="")
                sentence_source = ["抱歉，我没有听清楚。"]
                stream_done_early = True
            else:
                await send_json(ws, "asr", id=request_id, text=user_text)
                sentence_source = None
                stream_done_early = False

            resp = None
            spoken_text = ""
            pending_text = ""
            first_sentence_logged = False
            llm_first_logged = False
            t_llm_first = None

            async def emit_sentence(sentence: str) -> bool:
                nonlocal resp, spoken_text, first_sentence_logged
                if my_gen != reply_generation:
                    return False
                pcm_tts = await text_to_pcm(sentence)
                if cancel_event.is_set() or my_gen != reply_generation:
                    return False
                if not pcm_tts:
                    print("这一句合成失败:", sentence)
                    return True
                spoken_text += sentence
                text_off = len(spoken_text.encode("utf-8"))
                if resp is None:
                    ok = await create_pending_response(
                        request_id,
                        user_text,
                        spoken_text,
                        pcm_tts,
                        asr_sent=True,
                        # False：让 response_worker 先发 ai 再 audio_start，避免设备先出声屏幕还是空的
                        ai_sent=False,
                        pcm_complete=False,
                    )
                    if not ok:
                        await send_json(ws, "error", id=request_id, msg="回复排队失败")
                        return False
                    resp = pending_response
                    if resp is not None:
                        add_sub_cue(resp, int(resp.get("total_size", 0)), text_off)
                else:
                    if pending_response is not resp:
                        return False
                    append_pending_pcm(resp, pcm_tts)
                    resp["ai_text"] = spoken_text
                    add_sub_cue(resp, int(resp.get("total_size", 0)), text_off)
                if not first_sentence_logged:
                    first_sentence_logged = True
                    print(f"耗时 第一句合成 {time.perf_counter() - (t_llm_first or t_asr):.2f}s")
                await send_json(current_websocket, "ai", id=request_id, text=spoken_text)
                return True

            if stream_done_early:
                await emit_sentence(sentence_source[0])
            else:
                delta_q: asyncio.Queue = asyncio.Queue()
                loop = asyncio.get_running_loop()

                turn = DialogTurn(my_gen)

                def produce() -> None:
                    try:
                        for delta in iter_ai_deltas(user_text, turn):
                            loop.call_soon_threadsafe(delta_q.put_nowait, ("delta", delta))
                        loop.call_soon_threadsafe(delta_q.put_nowait, ("done", None))
                    except Exception as e:
                        loop.call_soon_threadsafe(delta_q.put_nowait, ("err", e))

                producer = asyncio.create_task(asyncio.to_thread(produce))
                try:
                    while True:
                        kind, val = await delta_q.get()
                        if kind == "delta":
                            pending_text += val
                            ready, pending_text = extract_ready_sentences(pending_text, final=False)
                            if ready and not llm_first_logged:
                                llm_first_logged = True
                                t_llm_first = time.perf_counter()
                                print(f"耗时 大模型首句 {t_llm_first - t_asr:.2f}s")
                            for sentence in ready:
                                if not await emit_sentence(sentence):
                                    break
                        elif kind == "done":
                            print(f"耗时 大模型全部 {time.perf_counter() - t_asr:.2f}s")
                            ready, pending_text = extract_ready_sentences(pending_text, final=True)
                            if ready and not llm_first_logged:
                                llm_first_logged = True
                                t_llm_first = time.perf_counter()
                                print(f"耗时 大模型首句 {t_llm_first - t_asr:.2f}s")
                            for sentence in ready:
                                if not await emit_sentence(sentence):
                                    break
                            break
                        elif kind == "err":
                            print("大模型流式失败:", val)
                            break
                finally:
                    # 打断时不要在这里等大模型线程结束，否则下一条录音的 audio_start 会一直排着，
                    # 或者被判成「上一次请求仍在处理」。
                    if producer.done():
                        try:
                            await producer
                        except (asyncio.CancelledError, Exception):
                            pass
                    else:
                        _detached_producers.add(producer)
                        producer.add_done_callback(_detached_producers.discard)

            if resp is not None and pending_response is resp:
                mark_pending_pcm_complete(resp)
            elif resp is None and not cancel_event.is_set():
                await send_json(ws, "error", id=request_id, msg="语音合成失败")

            t_all = time.perf_counter()
            print(f"耗时 全部合成结束 从开始处理 {t_all - t0:.2f}s")

            if len(conversation_history) > MAX_HISTORY_MESSAGES:
                # 摘要也要调大模型。放到后台，避免处理任务一直不结束，下一条录音被回 busy。
                asyncio.create_task(asyncio.to_thread(summarize_conversation_history))
        except asyncio.CancelledError:
            print("处理任务被取消 id=", request_id)
            raise
        except Exception as e:
            print("处理语音异常:", e)
            if not cancel_event.is_set():
                await send_json(
                    current_websocket,
                    "error",
                    id=request_id,
                    msg="服务器处理异常",
                )


def alloc_request_id() -> int:
    global next_request_id
    rid = next_request_id
    next_request_id += 1
    return rid


def abandon_current_reply(interrupted: bool = True) -> None:
    """丢掉正在生成或正在发送的回答，但留下对话记忆。不等待大模型线程。"""
    global reply_generation, processing_task
    reply_generation += 1
    cancel_event.set()
    turn = active_turn
    if turn is not None and interrupted:
        turn.interrupted = True
    commit_turn_assistant(turn)
    task = processing_task
    processing_task = None
    if task is not None and not task.done():
        task.cancel()
    if pending_response is not None:
        delete_pending_response()
    response_event.clear()
    print(">>> 已放弃当前回答，对话记忆保留 generation=", reply_generation)


async def handle_cancel(request_id: Optional[int] = None) -> None:
    print(">>> 收到 cancel", request_id)
    abandon_current_reply(interrupted=True)
    await send_json(current_websocket, "ack", id=request_id or 0, msg="cancelled")


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket) -> None:
    global response_worker_task, processing_task

    await websocket.accept()
    if response_worker_task is None or response_worker_task.done():
        response_worker_task = asyncio.create_task(response_worker())

    await register_websocket(websocket)
    print("ESP32 WebSocket 连接成功")

    audio_buffer = bytearray()
    receiving_audio = False
    current_req_id = 0
    last_prefix_asr_len = 0

    try:
        while True:
            try:
                message = await websocket.receive()
            except WebSocketDisconnect:
                break

            if message.get("type") == "websocket.disconnect":
                break

            if "text" in message:
                text = message["text"]
                if text is None:
                    continue
                if len(text) > 4096:
                    print("控制帧过长，忽略 len=", len(text))
                    continue
                try:
                    data = json.loads(text)
                except json.JSONDecodeError:
                    print("JSON 解析失败:", text[:80])
                    continue
                if not isinstance(data, dict):
                    print("JSON 根节点不是对象，忽略")
                    continue

                message_type = data.get("type")
                if not isinstance(message_type, str) or not message_type:
                    print("缺少 type，忽略")
                    continue
                req_id = safe_int(data.get("id"), 0)

                if message_type == "hello":
                    await send_json(websocket, "ack", msg="hello")
                    continue

                if message_type == "ota_query":
                    dev_ver = safe_int(data.get("version"), 0)
                    info = build_ota_info(dev_ver)
                    print(
                        ">>> ota_query device=",
                        dev_ver,
                        "available=",
                        info["available"],
                        "latest=",
                        info["version"],
                    )
                    await send_json(
                        websocket,
                        "ota_info",
                        available=1 if info["available"] else 0,
                        version=int(info["version"]),
                        size=int(info["size"]),
                        sha256=info["sha256"] or "",
                    )
                    continue

                if message_type == "ota_begin":
                    want_ver = safe_int(data.get("version"), 0)
                    if ota_active:
                        await send_json(websocket, "ota_begin", ok=0, msg="正在更新中")
                        continue
                    # 设备端版本用 0 再查一次最新；这里按请求的版本核对文件
                    path, ver = find_latest_firmware()
                    if path is None or ver <= 0:
                        await send_json(websocket, "ota_begin", ok=0, msg="没有可更新固件")
                        continue
                    if want_ver and want_ver != ver:
                        await send_json(websocket, "ota_begin", ok=0, msg="固件版本不匹配")
                        continue
                    try:
                        size, digest = _firmware_sha256_cached(path)
                        with open(path, "rb") as f:
                            magic = f.read(1)
                        if not magic or magic[0] != 0xE9:
                            await send_json(websocket, "ota_begin", ok=0, msg="不是固件镜像")
                            continue
                    except OSError as e:
                        print("OTA 打开固件失败:", e)
                        await send_json(websocket, "ota_begin", ok=0, msg="读取固件失败")
                        continue
                    if size <= 0:
                        await send_json(websocket, "ota_begin", ok=0, msg="固件为空")
                        continue
                    # 升级期间丢掉正在发的回答，避免和固件二进制抢通道
                    if pending_response is not None or (
                        processing_task is not None and not processing_task.done()
                    ):
                        abandon_current_reply(interrupted=True)
                    receiving_audio = False
                    audio_buffer.clear()
                    last_prefix_asr_len = 0
                    live_asr.reset()
                    print(">>> ota_begin version=", ver, "size=", size)
                    try:
                        await send_firmware_over_ws(websocket, path, ver, size, digest)
                    except (WebSocketDisconnect, ConnectionError) as e:
                        print(">>> OTA 发送中断开:", e)
                        raise
                    except Exception as e:
                        print(">>> OTA 发送异常:", e)
                        try:
                            await send_json(websocket, "ota_begin", ok=0, msg="发送失败")
                        except Exception:
                            pass
                    continue

                if message_type == "cancel":
                    if ota_active:
                        # 升级中设备端按键本应失效；若仍发来 cancel，只回 ack，不打断 OTA 传文件
                        await send_json(websocket, "ack", id=req_id or 0, msg="cancelled")
                        continue
                    await handle_cancel(req_id or current_req_id)
                    receiving_audio = False
                    audio_buffer.clear()
                    last_prefix_asr_len = 0
                    live_asr.reset()
                    continue

                if message_type == "audio_start":
                    if ota_active:
                        await send_json(websocket, "busy", id=req_id or 0, msg="正在更新固件")
                        continue
                    # 播放中打断后马上重新录音：不要回 busy 把屏幕停在「上一次请求仍在处理」。
                    # 丢掉旧回答的音频，对话记忆留下，然后收下这次录音。
                    if pending_response is not None or (
                        processing_task is not None and not processing_task.done()
                    ):
                        print(">>> 新录音打断上一次回答")
                        abandon_current_reply(interrupted=True)

                    audio_buffer.clear()
                    last_prefix_asr_len = 0
                    live_asr.reset()
                    receiving_audio = True
                    current_req_id = req_id or alloc_request_id()
                    await send_json(websocket, "ack", id=current_req_id, msg="audio_start")
                    print(">>> 开始接收 PCM id=", current_req_id)
                    continue

                if message_type == "audio_end":
                    if req_id and current_req_id and req_id != current_req_id:
                        # 旧录音的结束不能关掉新录音的接收，否则新录音的 PCM 会被丢掉
                        print(">>> 忽略旧会话的 audio_end id=", req_id, "当前=", current_req_id)
                        continue
                    if not receiving_audio:
                        # 打断之后设备可能补发 audio_end。这不是错误，回给设备会让 OLED 停在“当前没有录音”。
                        print(">>> 忽略多余的 audio_end（当前没有在接收录音）")
                        continue
                    receiving_audio = False
                    if len(audio_buffer) == 0:
                        # 打断后的空录音不要回错误，否则设备会离开录音并停在「没有收到音频」
                        print(">>> 忽略空的 audio_end（没有收到音频）")
                        continue
                    if pending_response is not None or (
                        processing_task is not None and not processing_task.done()
                    ):
                        print(">>> 录音结束时上一次回答还在，先放弃旧回答")
                        abandon_current_reply(interrupted=True)

                    pcm_data = bytes(audio_buffer)
                    audio_buffer.clear()
                    last_prefix_asr_len = 0
                    if len(pcm_data) & 1:
                        pcm_data = pcm_data[:-1]
                    if not pcm_data:
                        print(">>> 忽略空的 audio_end（对齐后无音频）")
                        continue
                    rid = current_req_id
                    processing_task = asyncio.create_task(
                        process_voice_request(pcm_data, rid)
                    )
                    print(">>> 已启动处理任务 id=", rid, "bytes=", len(pcm_data))
                    continue

                print("未知消息类型:", message_type)
                continue

            if "bytes" in message:
                # 设备端升级时不应再上传 PCM；若误发也丢弃
                if ota_active:
                    continue
                if not receiving_audio:
                    continue
                chunk = message["bytes"]
                if not chunk:
                    continue
                # 异常大包直接丢，防止内存被异常客户端撑爆
                if len(chunk) > 64 * 1024:
                    print(">>> 异常大 PCM 包，忽略 len=", len(chunk))
                    continue
                # 16-bit PCM 按偶数字节对齐；奇数末尾丢掉 1 字节
                if len(chunk) & 1:
                    chunk = chunk[:-1]
                    if not chunk:
                        continue
                room = MAX_UPLOAD_PCM_BYTES - len(audio_buffer)
                if room <= 0:
                    print(">>> 录音缓冲已满，忽略后续 PCM bytes=", len(audio_buffer))
                    continue
                if room & 1:
                    room -= 1
                if len(chunk) > room:
                    audio_buffer.extend(chunk[:room])
                    print(">>> 录音达到上限，截断并结束本轮 bytes=", len(audio_buffer))
                    receiving_audio = False
                    if len(audio_buffer) > 0:
                        if pending_response is not None or (
                            processing_task is not None and not processing_task.done()
                        ):
                            abandon_current_reply(interrupted=True)
                        pcm_data = bytes(audio_buffer)
                        audio_buffer.clear()
                        last_prefix_asr_len = 0
                        rid = current_req_id
                        processing_task = asyncio.create_task(
                            process_voice_request(pcm_data, rid)
                        )
                        print(">>> 已启动处理任务(满缓冲) id=", rid, "bytes=", len(pcm_data))
                    continue
                audio_buffer.extend(chunk)
                # 每增加约 0.5 秒音频才做一次提前识别快照，避免每个小包全量拷贝
                if len(audio_buffer) - last_prefix_asr_len >= PREFIX_ASR_MIN_NEW_BYTES:
                    last_prefix_asr_len = len(audio_buffer)
                    maybe_start_prefix_asr(bytes(audio_buffer))

    except WebSocketDisconnect:
        print("ESP32 WebSocket 断开")
    except Exception as e:
        print("WebSocket 异常:", e)
    finally:
        await unregister_websocket(websocket)
        print(">>> WebSocket 连接处理结束")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        ws_ping_interval=20.0,
        ws_ping_timeout=60.0,
        ws_per_message_deflate=False,
    )
