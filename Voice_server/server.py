from fastapi import FastAPI, WebSocket, WebSocketDisconnect
import asyncio
import json
import os
import tempfile
from typing import Any, TypedDict, cast

import config

from faster_whisper import WhisperModel

from openai import OpenAI
from openai.types.chat import (
    ChatCompletionMessageParam,
    ChatCompletionSystemMessageParam,
    ChatCompletionUserMessageParam,
    ChatCompletionAssistantMessageParam,
)

from piper import PiperVoice, SynthesisConfig


try:
    import edge_tts
except ImportError:
    edge_tts = None


# =========================================================
# FastAPI
# =========================================================

app = FastAPI()


# =========================================================
# WebSocket / 断线续传状态
# =========================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

PENDING_META_FILE = os.path.join(
    BASE_DIR,
    "pending_response.json"
)

PENDING_PCM_FILE = os.path.join(
    BASE_DIR,
    "pending_response.pcm"
)


# 16kHz / 16bit / mono
BYTES_PER_SECOND = 16000 * 2

# 1024 bytes = 32ms
CHUNK_SIZE = 1024

# 每发送约 512ms 保存一次断点
CHECKPOINT_CHUNKS = 16


current_websocket: WebSocket | None = None

connection_event = asyncio.Event()
response_event = asyncio.Event()

response_worker_task: asyncio.Task[None] | None = None
processing_task: asyncio.Task[None] | None = None

processing_lock = asyncio.Lock()


# =========================================================
# PendingResponse
# =========================================================

class PendingResponse(TypedDict):
    asr_text: str
    ai_text: str
    asr_sent: bool
    ai_sent: bool
    audio_started: bool
    pcm_offset: int
    audio_end_sent: bool
    total_size: int


pending_response: PendingResponse | None = None


# =========================================================
# JSON 原子写入
# =========================================================

def atomic_write_json(
    path: str,
    data: dict[str, Any]
) -> None:
    """
    原子写 JSON。

    Windows 下如果目标文件暂时被占用，
    os.replace() 可能出现 PermissionError，
    所以这里进行多次重试。
    """

    import time

    directory = os.path.dirname(path)

    temp_file = tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        dir=directory,
        prefix="pending_",
        suffix=".tmp",
        delete=False
    )

    temp_path = temp_file.name

    try:

        json.dump(
            data,
            temp_file,
            ensure_ascii=False,
            indent=2
        )

        temp_file.flush()
        os.fsync(temp_file.fileno())
        temp_file.close()

        for attempt in range(5):

            try:

                os.replace(
                    temp_path,
                    path
                )

                return

            except PermissionError:

                if attempt == 4:
                    raise

                time.sleep(
                    0.1 * (attempt + 1)
                )

    finally:

        try:

            if os.path.exists(temp_path):
                os.remove(temp_path)

        except OSError:
            pass


# =========================================================
# 保存 Pending
# =========================================================

def save_pending_response() -> bool:
    """保存当前回复的断点状态。"""

    if pending_response is None:
        return True

    try:

        atomic_write_json(
            PENDING_META_FILE,
            pending_response
        )

        return True

    except PermissionError as e:

        print()
        print("========================================")
        print("保存 pending_response.json 失败")
        print("========================================")
        print(type(e).__name__, ":", e)
        print("这不是 WebSocket 断开，继续运行")

        return False

    except OSError as e:

        print()
        print("保存 pending_response.json 时发生文件错误：")
        print(type(e).__name__, ":", e)

        return False


# =========================================================
# 加载 Pending
# =========================================================

def load_pending_response() -> PendingResponse | None:
    """服务器启动时恢复上一次没有发完的回复。"""

    if not os.path.exists(PENDING_META_FILE):
        return None

    if not os.path.exists(PENDING_PCM_FILE):

        print(
            "发现 pending_response.json，"
            "但 PCM 文件不存在，清理旧状态"
        )

        try:
            os.remove(PENDING_META_FILE)
        except OSError:
            pass

        return None

    try:

        with open(
            PENDING_META_FILE,
            "r",
            encoding="utf-8"
        ) as f:

            data: dict[str, Any] = json.load(f)

        total_size = os.path.getsize(
            PENDING_PCM_FILE
        )

        data["total_size"] = total_size

        offset = int(
            data.get("pcm_offset", 0)
        )

        # 保证 offset 合法
        offset = max(
            0,
            min(offset, total_size)
        )

        # 16bit PCM，必须保持偶数字节边界
        offset -= offset % 2

        data["pcm_offset"] = offset

        print()
        print("========================================")
        print("发现上次未发送完成的回复")
        print("========================================")

        print(
            "AI文本：",
            data.get("ai_text", "")
        )

        print(
            "PCM进度：",
            data["pcm_offset"],
            "/",
            total_size
        )

        return cast(
            PendingResponse,
            data
        )

    # noinspection PyBroadException
    except Exception as e:

        print("恢复 pending_response 失败：")
        print(type(e).__name__, e)

        return None


# =========================================================
# 删除 Pending
# =========================================================

def delete_pending_response() -> None:
    """整条回复发送完成后删除续传文件。"""

    global pending_response

    pending_response = None

    for path in (
        PENDING_META_FILE,
        PENDING_PCM_FILE
    ):

        try:

            if os.path.exists(path):
                os.remove(path)

        except OSError as e:

            print(
                "删除 pending 文件失败：",
                e
            )


pending_response = load_pending_response()


# =========================================================
# 初始化 AI
# =========================================================

client = OpenAI(
    api_key=config.AI_API_KEY,
    base_url=config.AI_API_URL
)


# =========================================================
# 初始化 Whisper
# =========================================================

print("正在加载 Whisper 模型...")

whisper_model = WhisperModel(
    config.model_size_or_path,
    device="cpu",
    compute_type="int8"
)

print("Whisper 模型加载完成")


# =========================================================
# 对话记录
# =========================================================

# 普通上下文最多保存 5 轮
MAX_HISTORY_ROUNDS = 5

MAX_HISTORY_MESSAGES = (
    MAX_HISTORY_ROUNDS * 2
)


conversation_history: list[
    ChatCompletionMessageParam
] = []


# =========================================================
# 长期对话摘要
# =========================================================

# 保存已经被 AI 整合过的历史内容。
#
# 例如：
#
# 用户正在制作一个 ESP32-S3 语音助手，
# 使用 INMP441 麦克风、Whisper、
# Edge TTS 和 Piper。
# 用户希望系统回答简单自然的中文。
#
# 这个摘要不会随着普通历史清空而消失。
conversation_summary = ""


# =========================================================
# 清理 AI 文本
# =========================================================

def clean_ai_text(text: str) -> str:

    text = text.replace(
        "\r",
        ""
    )

    text = text.replace(
        "\n",
        ""
    )

    text = text.replace(
        "  ",
        " "
    )

    return text.strip()


# =========================================================
# 整合过去 5 轮对话
# =========================================================

def summarize_conversation_history() -> bool:
    """
    把最近 5 轮对话交给 AI，
    整理成一段简洁的长期上下文摘要。

    成功：
        conversation_summary 更新
        conversation_history 清空

    失败：
        保留原始 conversation_history
    """

    global conversation_history
    global conversation_summary

    if not conversation_history:
        return True

    print()
    print("========================================")
    print("正在整合最近 5 轮对话")
    print("========================================")

    history_text = ""

    for message in conversation_history:

        role = message.get(
            "role",
            ""
        )

        content = message.get(
            "content",
            ""
        )

        if isinstance(content, str):

            if role == "user":

                history_text += (
                    "用户："
                    + content
                    + "\n"
                )

            elif role == "assistant":

                history_text += (
                    "助手："
                    + content
                    + "\n"
                )

    old_summary = conversation_summary

    if old_summary:

        summary_prompt = (
            "下面是之前已经整理好的长期对话摘要：\n"
            + old_summary
            + "\n\n"
            "下面是最近 5 轮新的对话：\n"
            + history_text
            + "\n\n"
            "请把“之前的长期摘要”和“最近 5 轮对话”"
            "重新整合成一个新的长期摘要。"
        )

    else:

        summary_prompt = (
            "下面是最近 5 轮对话：\n"
            + history_text
            + "\n\n"
            "请把这些对话整理成一个长期上下文摘要。"
        )

    try:

        system_message: ChatCompletionSystemMessageParam = {
            "role": "system",
            "content": (
                "你负责整理语音助手的长期对话记忆。"
                "请从对话中提取真正值得长期记住的信息，"
                "例如用户正在做什么、用户喜欢什么、"
                "之前讨论过什么、已经解决了什么问题、"
                "有哪些重要的上下文。"
                "不要记录无意义的寒暄。"
                "不要编造对话中没有出现的信息。"
                "输出一段简洁、清晰、自然的中文纯文本。"
                "不要使用Markdown。"
                "不要换行。"
                "最多1000字。"
            )
        }

        user_message: ChatCompletionUserMessageParam = {
            "role": "user",
            "content": summary_prompt
        }

        response = client.chat.completions.create(

            model=config.AI_MODEL,

            messages=cast(
                list[ChatCompletionMessageParam],
                [
                    system_message,
                    user_message
                ]
            ),

            temperature=0.3,

            max_tokens=1200,

            stream=False
        )

        new_summary = (
            response
            .choices[0]
            .message
            .content
            or ""
        )

        new_summary = clean_ai_text(
            new_summary
        )

        if not new_summary:

            print(
                "AI没有生成有效的对话摘要，"
                "本次不清空历史"
            )

            return False

        conversation_summary = new_summary

        conversation_history.clear()

        print()
        print("新的长期对话摘要：")
        print(conversation_summary)

        print()
        print(">>> 最近 5 轮原始消息已经整合完成")
        print(">>> 开始继续接收新的对话")

        return True

    # noinspection PyBroadException
    except Exception as e:

        print()
        print("========================================")
        print("整合对话历史失败")
        print("========================================")

        print(
            type(e).__name__,
            ":",
            e
        )

        print(
            ">>> 保留原来的 5 轮历史，"
            "不影响后续对话"
        )

        return False


# =========================================================
# AI 对话
# =========================================================

def ask_ai(user_text: str) -> str:

    global conversation_history

    user_message: ChatCompletionUserMessageParam = {
        "role": "user",
        "content": user_text
    }

    conversation_history.append(
        user_message
    )

    try:

        # =====================================================
        # 系统提示词
        # =====================================================

        system_content = (
            "你是一个陪伴孩子的智能语音助手。"
            "你有一个非常可爱的名字‘豆包’。"
            "请用自然、生动、亲切的中文回答。"
            "尽量少使用专业词汇，多使用容易理解的大白话。"
            "回答要适合语音朗读，语气自然。"
            "不要使用Markdown、表格、项目符号、标题、编号"
            "或其他特殊格式。"
            "回答最多350个字。"
            "最重要的一点：你的整个回答必须是单行纯文本，"
            "绝对不能出现换行符。"
            "不要分段，不要在句子之间换行。"
            "即使回答内容较长，也必须从头到尾保持在同一行。"
            "用户是语音说的所以可能会有口音注意辨别"
        )

        # =====================================================
        # 把长期摘要加入系统提示
        # =====================================================

        if conversation_summary:

            system_content += (
                "\n\n下面是之前对话形成的长期记忆。"
                "回答当前问题时，可以参考这些信息，"
                "但不要机械复述摘要：\n"
                + conversation_summary
            )

        system_message: ChatCompletionSystemMessageParam = {
            "role": "system",
            "content": system_content
        }

        # =====================================================
        # 请求 AI
        # =====================================================

        response = client.chat.completions.create(

            model=config.AI_MODEL,

            messages=cast(
                list[ChatCompletionMessageParam],
                [
                    system_message,
                    *conversation_history
                ]
            ),

            temperature=1.2,

            max_tokens=1024,

            stream=False
        )

        ai_text = (
            response
            .choices[0]
            .message
            .content
            or ""
        )

        ai_text = clean_ai_text(
            ai_text
        )

        # =====================================================
        # AI 没有回答
        # =====================================================

        if not ai_text:

            print(
                "AI没有返回有效文字"
            )

            if (
                conversation_history
                and conversation_history[-1].get(
                    "role"
                ) == "user"
            ):

                conversation_history.pop()

            return (
                "抱歉，我没有得到有效回答。"
            )

        # =====================================================
        # 输出 AI 回答
        # =====================================================

        print()
        print("========================================")
        print("AI回答")
        print("========================================")

        print(ai_text)

        # =====================================================
        # 保存 Assistant 消息
        # =====================================================

        assistant_message: ChatCompletionAssistantMessageParam = {
            "role": "assistant",
            "content": ai_text
        }

        conversation_history.append(
            assistant_message
        )

        # =====================================================
        # 第 5 轮完成后，整合历史
        # =====================================================

        current_rounds = (
            len(conversation_history) // 2
        )

        print()
        print(
            "当前保存对话轮数：",
            current_rounds
        )

        if current_rounds >= MAX_HISTORY_ROUNDS:

            print()
            print(
                ">>> 已完成第 5 轮对话"
            )

            summarize_conversation_history()

        return ai_text

    # noinspection PyBroadException
    except Exception as e:

        if (
            conversation_history
            and conversation_history[-1].get(
                "role"
            ) == "user"
        ):

            conversation_history.pop()

        print()
        print("AI API调用失败：")

        print(
            type(e).__name__,
            e
        )

        return (
            "抱歉，我暂时无法回答你的问题。"
        )


# =========================================================
# PCM → WAV
# =========================================================

def pcm_to_wav_file(
    pcm_data: bytes
) -> str:

    import wave

    temp = tempfile.NamedTemporaryFile(
        suffix=".wav",
        delete=False
    )

    wav_path = temp.name

    temp.close()

    with wave.open(
        wav_path,
        "wb"
    ) as wav:

        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)

        wav.writeframes(
            pcm_data
        )

    return wav_path


# =========================================================
# 语音识别
# =========================================================

def speech_to_text(
    pcm_data: bytes
) -> str:

    print()
    print("========================================")
    print("开始语音识别")
    print("========================================")

    wav_path = None

    try:

        wav_path = pcm_to_wav_file(
            pcm_data
        )

        segments, info = (
            whisper_model.transcribe(
                wav_path,
                language="zh",
                beam_size=5
            )
        )

        text = ""

        for segment in segments:

            print(
                f"[{segment.start:.2f}s -> "
                f"{segment.end:.2f}s] "
                f"{segment.text}"
            )

            text += segment.text

        text = text.strip()

        print()
        print("识别结果：")
        print(text)

        return text

    # noinspection PyBroadException
    except Exception as e:

        print("语音识别失败：")

        print(
            type(e).__name__,
            e
        )

        return ""

    finally:

        if (
            wav_path
            and os.path.exists(wav_path)
        ):

            os.remove(
                wav_path
            )


# =========================================================
# TTS
# =========================================================

EDGE_TTS_VOICE = (
    "zh-CN-XiaoxiaoNeural"
)

EDGE_TTS_TIMEOUT = 8.0


PIPER_MODEL_PATH = os.path.join(
    BASE_DIR,
    "zh_CN-huayan-medium.onnx"
)


print(
    "正在加载本地 Piper TTS 模型..."
)


if not os.path.exists(
    PIPER_MODEL_PATH
):

    raise FileNotFoundError(
        "找不到 Piper 模型："
        + PIPER_MODEL_PATH
    )


PIPER_CONFIG_PATH = (
    PIPER_MODEL_PATH
    + ".json"
)


if not os.path.exists(
    PIPER_CONFIG_PATH
):

    raise FileNotFoundError(
        "找不到 Piper 模型配置文件："
        + PIPER_CONFIG_PATH
    )


piper_voice = PiperVoice.load(

    PIPER_MODEL_PATH,

    config_path=PIPER_CONFIG_PATH,

    use_cuda=False
)


print(
    "Piper TTS 模型加载完成"
)

print(
    "Piper原始采样率：",
    piper_voice.config.sample_rate
)


# =========================================================
# Piper
# =========================================================

def piper_synthesize_wav(
    text: str,
    wav_path: str
) -> None:

    import wave

    syn_config = SynthesisConfig(
        length_scale=1.2
    )

    with wave.open(
        wav_path,
        "wb"
    ) as wav_file:

        piper_voice.synthesize_wav(
            text,
            wav_file,
            syn_config=syn_config
        )


# =========================================================
# Edge TTS
# =========================================================

async def edge_synthesize_mp3(
    text: str,
    mp3_path: str
) -> bool:

    try:

        if edge_tts is None:

            print(
                "未安装 edge-tts，"
                "直接使用本地 Piper"
            )

            return False

        print(
            "尝试使用 Edge TTS..."
        )

        communicate = edge_tts.Communicate(

            text,

            EDGE_TTS_VOICE,

            rate="-10%"
        )

        await asyncio.wait_for(

            communicate.save(
                mp3_path
            ),

            timeout=EDGE_TTS_TIMEOUT
        )

        if (
            not os.path.exists(mp3_path)
            or os.path.getsize(mp3_path) == 0
        ):

            print(
                "Edge TTS 没有生成有效音频"
            )

            return False

        print(
            "Edge TTS 生成成功"
        )

        print(
            "Edge TTS音频大小：",
            os.path.getsize(
                mp3_path
            ),
            "bytes"
        )

        return True

    except asyncio.TimeoutError:

        print(
            f"Edge TTS 超时 "
            f"(>{EDGE_TTS_TIMEOUT:.0f}秒)，"
            "切换本地 Piper"
        )

        return False

    except Exception as e:

        print(
            "Edge TTS 失败，"
            "切换本地 Piper："
        )

        print(
            type(e).__name__,
            e
        )

        return False


# =========================================================
# FFmpeg → PCM
# =========================================================

async def ffmpeg_to_pcm(
    audio_path: str
) -> bytes | None:

    try:

        process = (
            await asyncio.create_subprocess_exec(

                "ffmpeg",

                "-y",

                "-i",
                audio_path,

                "-f",
                "s16le",

                "-acodec",
                "pcm_s16le",

                "-ar",
                "16000",

                "-ac",
                "1",

                "pipe:1",

                stdin=asyncio.subprocess.DEVNULL,

                stdout=asyncio.subprocess.PIPE,

                stderr=asyncio.subprocess.PIPE
            )
        )

        pcm_data, error = (
            await process.communicate()
        )

        if error:

            ffmpeg_log = (
                error.decode(
                    errors="ignore"
                )
            )

            print(
                "FFmpeg输出："
            )

            print(
                ffmpeg_log
            )

        returncode = process.returncode

        print(
            "FFmpeg返回码：",
            returncode
        )

        if returncode is None:

            print(
                "FFmpeg进程尚未正常结束"
            )

            return None

        if returncode != 0:

            print(
                "FFmpeg转换失败"
            )

            return None

        if len(pcm_data) == 0:

            print(
                "PCM生成为空"
            )

            return None

        print(
            "PCM生成完成"
        )

        print(
            "PCM大小：",
            len(pcm_data),
            "bytes"
        )

        print(
            f"音频时长："
            f"{len(pcm_data) / BYTES_PER_SECOND:.2f} 秒"
        )

        return pcm_data

    except Exception as e:

        print(
            "FFmpeg转换异常："
        )

        print(
            type(e).__name__,
            e
        )

        return None


# =========================================================
# TTS 总入口
# =========================================================

async def text_to_pcm(
    text: str
) -> bytes | None:

    print()
    print("========================================")
    print("开始生成 TTS")
    print("========================================")

    mp3_tmp = (
        tempfile.NamedTemporaryFile(
            suffix=".mp3",
            delete=False
        )
    )

    mp3_path = mp3_tmp.name

    mp3_tmp.close()

    try:

        # =====================================================
        # 1. Edge TTS
        # =====================================================

        edge_ok = await edge_synthesize_mp3(
            text,
            mp3_path
        )

        if edge_ok:

            pcm_data = (
                await ffmpeg_to_pcm(
                    mp3_path
                )
            )

            if pcm_data is not None:

                print(
                    ">>> 使用 Edge TTS 音频"
                )

                return pcm_data

            print(
                "Edge TTS 音频转换失败，"
                "继续使用本地 Piper"
            )

        # =====================================================
        # 2. Piper
        # =====================================================

        print()
        print("========================================")
        print("切换本地 Piper TTS")
        print("========================================")

        wav_tmp = (
            tempfile.NamedTemporaryFile(
                suffix=".wav",
                delete=False
            )
        )

        wav_path = wav_tmp.name

        wav_tmp.close()

        try:

            await asyncio.to_thread(

                piper_synthesize_wav,

                text,

                wav_path
            )

            print(
                "Piper TTS生成完成"
            )

            pcm_data = (
                await ffmpeg_to_pcm(
                    wav_path
                )
            )

            if pcm_data is None:

                print(
                    "Piper音频转换失败"
                )

                return None

            print(
                ">>> 使用本地 Piper 音频"
            )

            return pcm_data

        except Exception as e:

            print(
                "本地 Piper TTS 失败："
            )

            print(
                type(e).__name__,
                e
            )

            return None

        finally:

            try:

                if os.path.exists(
                    wav_path
                ):

                    os.remove(
                        wav_path
                    )

            except OSError:
                pass

    except Exception as e:

        print(
            "TTS总流程发生异常："
        )

        print(
            type(e).__name__,
            e
        )

        return None

    finally:

        try:

            if os.path.exists(
                mp3_path
            ):

                os.remove(
                    mp3_path
                )

        except OSError:
            pass


# =========================================================
# 创建待发送回复
# =========================================================

async def create_pending_response(
    asr_text: str,
    ai_text: str,
    pcm_data: bytes
) -> bool:

    global pending_response

    if pending_response is not None:

        print(
            "上一条回复还没有发送完成，"
            "不能覆盖 pending_response"
        )

        return False

    pcm_tmp = (
        PENDING_PCM_FILE
        + ".tmp"
    )

    try:

        with open(
            pcm_tmp,
            "wb"
        ) as f:

            f.write(
                pcm_data
            )

        # 音频文件也做一下替换
        # 防止旧 PCM 被覆盖到一半
        os.replace(
            pcm_tmp,
            PENDING_PCM_FILE
        )

    except Exception as e:

        print(
            "保存 PCM 失败："
        )

        print(
            type(e).__name__,
            e
        )

        try:

            if os.path.exists(
                pcm_tmp
            ):

                os.remove(
                    pcm_tmp
                )

        except OSError:
            pass

        return False

    pending_response = {

        "asr_text": asr_text,

        "ai_text": ai_text,

        "asr_sent": False,

        "ai_sent": False,

        "audio_started": False,

        "pcm_offset": 0,

        "audio_end_sent": False,

        "total_size": len(pcm_data)
    }

    # 保存 JSON
    save_ok = save_pending_response()

    if not save_ok:

        print(
            "pending_response.json 保存失败"
        )

        pending_response = None

        try:

            if os.path.exists(
                PENDING_PCM_FILE
            ):

                os.remove(
                    PENDING_PCM_FILE
                )

        except OSError:
            pass

        return False

    print()
    print("========================================")
    print("AI回复已经准备完成")
    print("========================================")

    print(
        "ASR：",
        asr_text
    )

    print(
        "AI：",
        ai_text
    )

    print(
        "PCM：",
        len(pcm_data),
        "bytes"
    )

    response_event.set()

    return True


# =========================================================
# 发送待发送回复
# =========================================================

async def send_pending_response(
    websocket: WebSocket
) -> bool:

    global pending_response

    if pending_response is None:
        return True

    # =====================================================
    # 1. ASR
    # =====================================================

    if not pending_response["asr_sent"]:

        await websocket.send_text(
            "ASR:"
            + pending_response["asr_text"]
        )

        pending_response["asr_sent"] = True

        save_pending_response()

        print(
            ">>> 已发送 ASR"
        )

    # =====================================================
    # 2. AI
    # =====================================================

    if not pending_response["ai_sent"]:

        await websocket.send_text(
            "AI:"
            + pending_response["ai_text"]
        )

        pending_response["ai_sent"] = True

        save_pending_response()

        print(
            ">>> 已发送 AI 文本"
        )

        print(
            "AI文本：",
            pending_response["ai_text"]
        )

    # =====================================================
    # 3. audio_start
    # =====================================================

    if not pending_response["audio_started"]:

        await websocket.send_text(
            "audio_start"
        )

        pending_response["audio_started"] = True

        save_pending_response()

        print(
            ">>> 已发送 audio_start"
        )

    # =====================================================
    # 4. PCM
    # =====================================================

    total_size = (
        pending_response["total_size"]
    )

    offset = (
        pending_response["pcm_offset"]
    )

    if offset < total_size:

        print()
        print(
            "开始发送 PCM"
        )

        print(
            "断点：",
            offset,
            "/",
            total_size
        )

        loop = (
            asyncio.get_running_loop()
        )

        start_time = loop.time()

        sent_this_connection = 0
        chunk_count = 0

        with open(
            PENDING_PCM_FILE,
            "rb"
        ) as f:

            f.seek(offset)

            while offset < total_size:

                if (
                    current_websocket
                    is not websocket
                ):

                    raise ConnectionError(
                        "WebSocket连接已被新的连接接管"
                    )

                chunk = f.read(
                    CHUNK_SIZE
                )

                if not chunk:
                    break

                await websocket.send_bytes(
                    chunk
                )

                offset += len(chunk)

                sent_this_connection += (
                    len(chunk)
                )

                chunk_count += 1

                pending_response[
                    "pcm_offset"
                ] = offset

                print(
                    f"发送PCM："
                    f"{offset}/"
                    f"{total_size} bytes"
                )

                if (
                    chunk_count
                    % CHECKPOINT_CHUNKS
                    == 0
                    or offset >= total_size
                ):

                    save_pending_response()

                target_time = (
                    start_time
                    + sent_this_connection
                    / BYTES_PER_SECOND
                )

                wait_time = (
                    target_time
                    - loop.time()
                )

                if wait_time > 0:

                    await asyncio.sleep(
                        wait_time
                    )

    # =====================================================
    # 5. audio_end
    # =====================================================

    if not pending_response[
        "audio_end_sent"
    ]:

        await websocket.send_text(
            "audio_end"
        )

        pending_response[
            "audio_end_sent"
        ] = True

        save_pending_response()

        print(
            ">>> 已发送 audio_end"
        )

        print(
            ">>> 语音发送完成"
        )

    return True


# =========================================================
# WebSocket连接管理
# =========================================================

async def register_websocket(
    websocket: WebSocket
) -> None:

    global current_websocket

    old_websocket = (
        current_websocket
    )

    current_websocket = websocket

    connection_event.set()

    if (
        old_websocket is not None
        and old_websocket is not websocket
    ):

        try:

            await cast(
                WebSocket,
                old_websocket
            ).close()

        except Exception:
            pass


async def unregister_websocket(
    websocket: WebSocket
) -> None:

    global current_websocket

    if (
        current_websocket
        is websocket
    ):

        current_websocket = None

        connection_event.clear()


# =========================================================
# 后台回复发送任务
# =========================================================

async def response_worker():

    print(
        "回复发送后台任务启动"
    )

    while True:

        await response_event.wait()

        while pending_response is not None:

            if current_websocket is None:

                connection_event.clear()

                await connection_event.wait()

                continue

            websocket = current_websocket

            try:

                await send_pending_response(
                    websocket
                )

            except (
                WebSocketDisconnect,
                ConnectionError,
                RuntimeError
            ) as e:

                print()
                print("========================================")
                print("发送过程中 WebSocket 断开")
                print("========================================")

                print(
                    type(e).__name__,
                    ":",
                    e
                )

                # 保留 pending_response
                await unregister_websocket(
                    websocket
                )

                await asyncio.sleep(
                    0.2
                )

                continue

            except Exception as e:

                print()
                print("========================================")
                print("发送回复时发生异常")
                print("========================================")

                print(
                    type(e).__name__,
                    ":",
                    e
                )

                await unregister_websocket(
                    websocket
                )

                await asyncio.sleep(
                    0.2
                )

                continue

            # 整条回复发送完成
            delete_pending_response()

        response_event.clear()


# =========================================================
# 处理完整语音请求
# =========================================================

async def process_voice_request(
    pcm_data: bytes
) -> None:

    async with processing_lock:

        if pending_response is not None:

            print(
                "上一条 AI 回复还没发送完成，"
                "本次请求暂不处理"
            )

            return

        try:

            # =================================================
            # 1. Whisper
            # =================================================

            user_text = await asyncio.to_thread(

                speech_to_text,

                pcm_data
            )

            # =================================================
            # 2. AI
            # =================================================

            if not user_text:

                print(
                    "语音识别失败"
                )

                ai_text = (
                    "抱歉，我没有听清楚。"
                )

            else:

                ai_text = await asyncio.to_thread(

                    ask_ai,

                    user_text
                )

            # =================================================
            # 3. TTS
            # =================================================

            pcm_data_tts = (
                await text_to_pcm(
                    ai_text
                )
            )

            if pcm_data_tts is None:

                print(
                    "Edge TTS 和本地 Piper "
                    "都生成失败"
                )

                print(
                    "本次回复结束，"
                    "但 WebSocket 保持连接"
                )

                return

            if len(pcm_data_tts) == 0:

                print(
                    "TTS生成PCM为空"
                )

                return

            # =================================================
            # 4. 保存待发送回复
            # =================================================

            await create_pending_response(

                user_text,

                ai_text,

                pcm_data_tts
            )

        # noinspection PyBroadException
        except Exception as e:

            print()
            print("========================================")
            print("处理语音请求时发生异常")
            print("========================================")

            print(
                type(e).__name__,
                ":",
                e
            )


# =========================================================
# WebSocket
# =========================================================

@app.websocket("/ws")
async def websocket_endpoint(
    websocket: WebSocket
) -> None:

    global response_worker_task
    global processing_task

    await websocket.accept()

    # =====================================================
    # 创建后台回复任务
    # =====================================================

    if (
        response_worker_task is None
        or response_worker_task.done()
    ):

        response_worker_task = (
            asyncio.create_task(
                response_worker()
            )
        )

    # =====================================================
    # 注册当前连接
    # =====================================================

    await register_websocket(
        websocket
    )

    print()
    print("========================================")
    print("ESP32 WebSocket连接成功")
    print("========================================")

    # =====================================================
    # 恢复未完成回复
    # =====================================================

    if pending_response is not None:

        print(
            ">>> 检测到上次未完成回复，"
            "准备断点续传"
        )

        response_event.set()

    # =====================================================
    # 录音缓冲
    # =====================================================

    audio_buffer = bytearray()

    receiving_audio = False

    try:

        while True:

            try:

                message = (
                    await websocket.receive()
                )

            except WebSocketDisconnect:

                break

            # =================================================
            # WebSocket disconnect
            # =================================================

            if (
                message.get("type")
                == "websocket.disconnect"
            ):

                print(
                    ">>> 收到 WebSocket "
                    "disconnect 消息"
                )

                break

            # =================================================
            # 文本
            # =================================================

            if "text" in message:

                text = message[
                    "text"
                ]

                print()
                print(
                    "收到 ESP32 文本："
                )

                print(text)

                try:

                    data = json.loads(
                        text
                    )

                except json.JSONDecodeError:

                    print(
                        "JSON解析失败"
                    )

                    continue

                message_type = (
                    data.get("type")
                )

                # =================================================
                # audio_start
                # =================================================

                if message_type == "audio_start":

                    print()
                    print(
                        ">>> ESP32开始录音"
                    )

                    # 已经有旧回复
                    if pending_response is not None:

                        print(
                            ">>> 当前有未完成 AI 回复，"
                            "暂不接收新的录音"
                        )

                        receiving_audio = False

                        audio_buffer.clear()

                        continue

                    # 上一个请求仍然处理
                    if (
                        processing_task is not None
                        and not processing_task.done()
                    ):

                        print(
                            ">>> 上一次语音请求仍在处理中，"
                            "暂不接收新的录音"
                        )

                        receiving_audio = False

                        audio_buffer.clear()

                        continue

                    audio_buffer.clear()

                    receiving_audio = True

                    print(
                        ">>> 开始接收 PCM"
                    )

                # =================================================
                # audio_end
                # =================================================

                elif message_type == "audio_end":

                    print()
                    print("========================================")
                    print("收到 ESP32 audio_end")
                    print("========================================")

                    # audio_start 被拒绝
                    if not receiving_audio:

                        print(
                            ">>> 当前没有正在进行的录音"
                        )

                        print(
                            ">>> 忽略本次 audio_end"
                        )

                        continue

                    receiving_audio = False

                    print(
                        "PCM总大小:",
                        len(audio_buffer),
                        "bytes"
                    )

                    if len(audio_buffer) == 0:

                        print(
                            "没有收到音频数据"
                        )

                        audio_buffer.clear()

                        continue

                    # 复制音频
                    pcm_data = bytes(
                        audio_buffer
                    )

                    audio_buffer.clear()

                    # 检查 pending
                    if pending_response is not None:

                        print(
                            ">>> 上一条 AI 回复还没发完，"
                            "本次请求忽略"
                        )

                        continue

                    # 检查上一任务
                    if (
                        processing_task is not None
                        and not processing_task.done()
                    ):

                        print(
                            ">>> 上一次语音请求还在处理中，"
                            "本次请求忽略"
                        )

                        continue

                    processing_task = (
                        asyncio.create_task(
                            process_voice_request(
                                pcm_data
                            )
                        )
                    )

                    print(
                        ">>> 已启动后台语音处理任务"
                    )

                else:

                    print(
                        "未知消息类型:",
                        message_type
                    )

            # =================================================
            # PCM
            # =================================================

            elif "bytes" in message:

                # 没有正式进入录音状态
                if not receiving_audio:

                    continue

                audio_data = message[
                    "bytes"
                ]

                print(
                    "收到 ESP32 音频：",
                    len(audio_data),
                    "bytes"
                )

                audio_buffer.extend(
                    audio_data
                )

    except WebSocketDisconnect:

        print()
        print("========================================")
        print("ESP32 WebSocket断开")
        print("========================================")

    # noinspection PyBroadException
    except Exception as e:

        print()
        print("========================================")
        print("WebSocket发生异常")
        print("========================================")

        print(
            type(e).__name__,
            ":",
            e
        )

    finally:

        await unregister_websocket(
            websocket
        )

        print(
            ">>> WebSocket连接处理结束"
        )


# =========================================================
# 启动
# =========================================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(

        app,

        host="0.0.0.0",

        port=8000,

        ws_ping_interval=20.0,

        ws_ping_timeout=60.0,

        ws_per_message_deflate=False
    )