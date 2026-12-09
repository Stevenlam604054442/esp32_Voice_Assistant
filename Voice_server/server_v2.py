"""
ESP32-S3 AI 语音助手 —— 后端 v2

相对原版的关键修正（对应 review_10.md）：
1. 上下行统一 JSON 控制帧；二进制仍为 PCM
2. 忙/失败立刻回 busy/error，不再静默拒收
3. ASR/AI 文本在 TTS 完成前就下发，缩短“等我想想”
4. 带 request id；支持 cancel 打断
5. 新连接续传时强制重发 audio_start（以及 ASR/AI），避免设备丢二进制
6. 配置走 config_v2 + 环境变量；Piper 缺失时降级而不是启动即崩
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import tempfile
import threading
import time
import wave

import numpy as np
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

BYTES_PER_SECOND = 16000 * 2
CHUNK_SIZE = 1024
CHECKPOINT_CHUNKS = 16
# 先多发约 0.8 秒，让设备播放缓冲里留一段余量。设备缓冲约 2 秒，不会撑满。
PLAY_LEAD_SECONDS = 0.8

current_websocket: Optional[WebSocket] = None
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

EDGE_TTS_VOICE = "zh-CN-XiaoxiaoNeural"
EDGE_TTS_TIMEOUT = 8.0


# ----------------------------- 小工具 -----------------------------

def ctrl(msg_type: str, **kwargs: Any) -> str:
    body = {"type": msg_type}
    body.update(kwargs)
    return json.dumps(body, ensure_ascii=False)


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
        total = int(os.path.getsize(PENDING_PCM_FILE))
        data["total_size"] = total
        offset = max(0, min(int(data.get("pcm_offset", 0)), total))
        offset -= offset % 2
        data["pcm_offset"] = offset
        data.setdefault("request_id", 0)
        data.setdefault("asr_text", "")
        data.setdefault("ai_text", "")
        data.setdefault("asr_sent", False)
        data.setdefault("ai_sent", False)
        data.setdefault("audio_started", False)
        data.setdefault("audio_end_sent", False)
        data.setdefault("pcm_complete", True)
        data.setdefault("sub_cues", [{"pcm": 0, "off": 0}])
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


def summarize_conversation_history() -> bool:
    """历史超过 5 轮时，把更早的内容收成长期摘要。"""
    global conversation_history, conversation_summary
    if len(conversation_history) <= MAX_HISTORY_MESSAGES:
        return False
    old = conversation_history[:-MAX_HISTORY_MESSAGES]
    keep = conversation_history[-MAX_HISTORY_MESSAGES:]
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
        conversation_history = keep
        return True
    except Exception as e:
        print("摘要失败，保留原历史:", e)
        return False


def iter_ai_deltas(user_text: str):
    global conversation_history
    conversation_history.append(
        ChatCompletionUserMessageParam(role="user", content=user_text)
    )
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
                yield delta
        ai_text = clean_ai_text("".join(parts))
        if not ai_text:
            if conversation_history and conversation_history[-1].get("role") == "user":
                conversation_history.pop()
            yield "抱歉，我这会儿没想好，你再说一次好吗？"
            return
        conversation_history.append(
            ChatCompletionAssistantMessageParam(role="assistant", content=ai_text)
        )
    except Exception as e:
        print("ask_ai 失败:", e)
        if parts:
            ai_text = clean_ai_text("".join(parts))
            if ai_text:
                conversation_history.append(
                    ChatCompletionAssistantMessageParam(role="assistant", content=ai_text)
                )
            return
        if conversation_history and conversation_history[-1].get("role") == "user":
            conversation_history.pop()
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
    return resp is not None and pending_response is resp and not cancel_event.is_set()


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
    if not resp["audio_started"]:
        await websocket.send_text(ctrl("audio_start", id=rid, pcm_offset=int(resp.get("pcm_offset", 0))))
        if not pending_still_current(resp):
            return "cancelled" if pending_response is None or pending_response is resp else "replaced"
        resp["audio_started"] = True
        save_pending_response()
        print(">>> 已发送 audio_start id=", rid)

    cues_sent = 0
    offset = int(resp["pcm_offset"])
    loop = asyncio.get_running_loop()
    start_time = loop.time()
    sent_this = 0
    chunk_count = 0
    global pcm_progress
    if pcm_progress is None:
        pcm_progress = asyncio.Event()

    while True:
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
                    pcm = f.read(total_size - offset)

        if pcm:
            cursor = 0
            while cursor < len(pcm):
                if current_websocket is not websocket:
                    raise ConnectionError("WebSocket 已被新连接接管")
                if not pending_still_current(resp):
                    print(">>> 发送被 cancel 打断")
                    return "cancelled" if pending_response is None or pending_response is resp else "replaced"
                chunk = pcm[cursor:cursor + CHUNK_SIZE]
                if not chunk:
                    break
                await websocket.send_bytes(chunk)
                cursor += len(chunk)
                offset += len(chunk)
                sent_this += len(chunk)
                chunk_count += 1
                if pending_response is resp:
                    resp["pcm_offset"] = offset
                    if chunk_count % CHECKPOINT_CHUNKS == 0:
                        save_pending_response()
                # 目标：已发送时长 = 经过时间 + PLAY_LEAD_SECONDS
                wait_time = start_time + sent_this / BYTES_PER_SECOND - PLAY_LEAD_SECONDS - loop.time()
                if wait_time > 0:
                    await asyncio.sleep(wait_time)
            continue

        if complete and offset >= total_size:
            break

        pcm_progress.clear()
        with pcm_file_lock:
            grew = int(resp.get("total_size", 0)) > offset
            complete = bool(resp.get("pcm_complete", True))
        if grew or complete:
            continue
        try:
            await asyncio.wait_for(pcm_progress.wait(), timeout=0.2)
        except asyncio.TimeoutError:
            pass

    if not pending_still_current(resp):
        return "cancelled" if pending_response is None or pending_response is resp else "replaced"

    if not resp["audio_end_sent"]:
        await websocket.send_text(ctrl("audio_end", id=rid))
        if not pending_still_current(resp):
            return "cancelled" if pending_response is None or pending_response is resp else "replaced"
        resp["audio_end_sent"] = True
        save_pending_response()
        print(">>> 已发送 audio_end id=", rid)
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
    while True:
        await response_event.wait()
        while pending_response is not None:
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
                print("发送异常:", e)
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
    async with processing_lock:
        if pending_response is not None:
            await send_json(
                current_websocket,
                "busy",
                id=request_id,
                msg="上一条回答还在发送",
            )
            return

        cancel_event.clear()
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
                pcm_tts = await text_to_pcm(sentence)
                if cancel_event.is_set():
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
                        ai_sent=True,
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

                def produce() -> None:
                    try:
                        for delta in iter_ai_deltas(user_text):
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
                    await producer

            if resp is not None and pending_response is resp:
                mark_pending_pcm_complete(resp)
            elif resp is None and not cancel_event.is_set():
                await send_json(ws, "error", id=request_id, msg="语音合成失败")

            t_all = time.perf_counter()
            print(f"耗时 全部合成结束 从开始处理 {t_all - t0:.2f}s")

            if len(conversation_history) > MAX_HISTORY_MESSAGES:
                await asyncio.to_thread(summarize_conversation_history)
        except Exception as e:
            print("处理语音异常:", e)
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


async def handle_cancel(request_id: Optional[int] = None) -> None:
    global processing_task
    print(">>> 收到 cancel", request_id)
    cancel_event.set()
    if processing_task is not None and not processing_task.done():
        processing_task.cancel()
        try:
            await processing_task
        except asyncio.CancelledError:
            pass
        except Exception:
            pass
    if pending_response is not None:
        delete_pending_response()
    cancel_event.clear()
    # 取消处理期间如果已经排上新的回复，不能把唤醒清掉，否则新回复发不出去
    if pending_response is not None:
        response_event.set()
    else:
        response_event.clear()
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
                try:
                    data = json.loads(text)
                except json.JSONDecodeError:
                    print("JSON 解析失败:", text[:80])
                    continue

                message_type = data.get("type")
                req_id = int(data.get("id") or 0)

                if message_type == "hello":
                    await send_json(websocket, "ack", msg="hello")
                    continue

                if message_type == "cancel":
                    await handle_cancel(req_id or current_req_id)
                    receiving_audio = False
                    audio_buffer.clear()
                    live_asr.reset()
                    continue

                if message_type == "audio_start":
                    # 忙：明确告诉设备，不要静默
                    if pending_response is not None:
                        await send_json(
                            websocket,
                            "busy",
                            id=req_id,
                            msg="上一条回答还在发送",
                        )
                        receiving_audio = False
                        audio_buffer.clear()
                        continue
                    if processing_task is not None and not processing_task.done():
                        await send_json(
                            websocket,
                            "busy",
                            id=req_id,
                            msg="上一次请求仍在处理",
                        )
                        receiving_audio = False
                        audio_buffer.clear()
                        continue

                    audio_buffer.clear()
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
                        await send_json(
                            websocket,
                            "busy",
                            id=current_req_id,
                            msg="服务器正忙",
                        )
                        audio_buffer.clear()
                        continue

                    pcm_data = bytes(audio_buffer)
                    audio_buffer.clear()
                    rid = current_req_id
                    processing_task = asyncio.create_task(
                        process_voice_request(pcm_data, rid)
                    )
                    print(">>> 已启动处理任务 id=", rid, "bytes=", len(pcm_data))
                    continue

                print("未知消息类型:", message_type)
                continue

            if "bytes" in message:
                if not receiving_audio:
                    continue
                audio_buffer.extend(message["bytes"])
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
