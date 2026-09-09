from fastapi import FastAPI, WebSocket, WebSocketDisconnect
import asyncio
import json
import os
import tempfile
import config
import edge_tts
from faster_whisper import WhisperModel
from openai import OpenAI


# =========================================================
# FastAPI
# =========================================================

app = FastAPI()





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

conversation_history = []


# =========================================================
# AI 对话
# =========================================================

def ask_ai(user_text):

    global conversation_history

    conversation_history.append({
        "role": "user",
        "content": user_text
    })

    try:

        response = client.chat.completions.create(
            model=config.AI_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "你是一个运行在ESP32智能语音助手上的AI助手。"
                        "请用自然、简洁的中文回答。"
                        "尽量不要输出过长内容。"
                        "不要使用Markdown、表格、项目符号或特殊格式。"
                        "回答适合直接转换成语音播放。"
                    )
                }
            ] + conversation_history,
            temperature=0.7,
            max_tokens=512
        )

        ai_text = response.choices[0].message.content

        print()
        print("========================================")
        print("AI回答")
        print("========================================")
        print(ai_text)

        conversation_history.append({
            "role": "assistant",
            "content": ai_text
        })

        # 防止聊天记录越来越大
        if len(conversation_history) > 10:
            conversation_history = conversation_history[-10:]

        return ai_text

    except Exception as e:

        print("AI API调用失败：")
        print(type(e).__name__, e)

        return "抱歉，我暂时无法回答你的问题。"


# =========================================================
# PCM → WAV
# =========================================================

def pcm_to_wav_file(pcm_data):

    import wave

    temp = tempfile.NamedTemporaryFile(
        suffix=".wav",
        delete=False
    )

    wav_path = temp.name

    temp.close()

    with wave.open(wav_path, "wb") as wav:

        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(16000)

        wav.writeframes(pcm_data)

    return wav_path


# =========================================================
# 语音识别
# =========================================================

def speech_to_text(pcm_data):

    print()
    print("========================================")
    print("开始语音识别")
    print("========================================")

    wav_path = None

    try:

        wav_path = pcm_to_wav_file(
            pcm_data
        )

        segments, info = whisper_model.transcribe(
            wav_path,
            language="zh",
            beam_size=5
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

    except Exception as e:

        print("语音识别失败：")
        print(type(e).__name__, e)

        return ""

    finally:

        if wav_path and os.path.exists(wav_path):

            os.remove(wav_path)


# =========================================================
# TTS：文字 → MP3 → PCM
# =========================================================

async def text_to_pcm(text):

    print()
    print("========================================")
    print("开始生成 TTS")
    print("========================================")

    # =====================================================
    # Edge TTS
    # =====================================================

    communicate = edge_tts.Communicate(
        text,
        "zh-CN-XiaoxiaoNeural"
    )

    mp3_data = b""

    async for chunk in communicate.stream():

        if chunk["type"] == "audio":

            mp3_data += chunk["data"]

    print("TTS生成完成")
    print("MP3大小:", len(mp3_data), "bytes")


    # =====================================================
    # MP3 → PCM
    # =====================================================

    print()
    print("开始使用 FFmpeg 转换 PCM...")


    process = await asyncio.create_subprocess_exec(

        "ffmpeg",

        "-i",
        "pipe:0",

        "-f",
        "s16le",

        "-acodec",
        "pcm_s16le",

        "-ar",
        "16000",

        "-ac",
        "1",

        "pipe:1",

        stdin=asyncio.subprocess.PIPE,

        stdout=asyncio.subprocess.PIPE,

        stderr=asyncio.subprocess.PIPE
    )


    pcm_data, error = await process.communicate(
        mp3_data
    )


    print(
        "FFmpeg返回码:",
        process.returncode
    )


    if error:

        print()
        print("FFmpeg输出：")

        print(
            error.decode(
                errors="ignore"
            )
        )


    if process.returncode != 0:

        print("FFmpeg转换失败")

        return None


    print()
    print("PCM生成完成")

    print(
        "PCM大小:",
        len(pcm_data),
        "bytes"
    )


    return pcm_data


# =========================================================
# 发送 PCM 给 ESP32
# =========================================================

async def send_audio_to_esp32(
    websocket,
    pcm_data
):

    print()
    print("========================================")
    print("开始向 ESP32 发送语音")
    print("========================================")

    # =====================================================
    # audio_start
    # =====================================================

    start_message = {
        "type": "audio_start"
    }

    await websocket.send_text(
        json.dumps(start_message)
    )

    print(">>> 已发送 audio_start")


    # =====================================================
    # PCM
    # =====================================================

    CHUNK_SIZE = 4096

    total_size = len(pcm_data)


    for i in range(
        0,
        total_size,
        CHUNK_SIZE
    ):

        chunk = pcm_data[
            i:i + CHUNK_SIZE
        ]

        await websocket.send_bytes(
            chunk
        )

        print(
            f"发送PCM："
            f"{i + len(chunk)}/"
            f"{total_size} bytes"
        )

        # 给 ESP32 一点处理时间
        await asyncio.sleep(0.005)


    # =====================================================
    # audio_end
    # =====================================================

    end_message = {
        "type": "audio_end"
    }

    await websocket.send_text(
        json.dumps(end_message)
    )

    print(">>> 已发送 audio_end")

    print("语音发送完成")


# =========================================================
# WebSocket
# =========================================================

@app.websocket("/ws")
async def websocket_endpoint(
    websocket: WebSocket
):

    await websocket.accept()

    print()
    print("========================================")
    print("ESP32 WebSocket连接成功")
    print("========================================")


    # =====================================================
    # 当前一次录音的数据
    # =====================================================

    audio_buffer = bytearray()


    try:

        while True:

            message = await websocket.receive()


            # =================================================
            # 文本
            # =================================================

            if "text" in message:

                text = message["text"]

                print()
                print("收到 ESP32 文本：")
                print(text)


                # =================================================
                # JSON
                # =================================================

                try:

                    data = json.loads(
                        text
                    )

                except json.JSONDecodeError:

                    print("JSON解析失败")

                    continue


                message_type = data.get(
                    "type"
                )


                # =================================================
                # 开始录音
                # =================================================

                if message_type == "audio_start":

                    print()
                    print(">>> ESP32开始录音")

                    # 清空上一段录音
                    audio_buffer.clear()


                # =================================================
                # 结束录音
                # =================================================

                elif message_type == "audio_end":

                    print()
                    print("========================================")
                    print("收到 ESP32 audio_end")
                    print("========================================")

                    print(
                        "PCM总大小:",
                        len(audio_buffer),
                        "bytes"
                    )


                    # =================================================
                    # 防止空数据
                    # =================================================

                    if len(audio_buffer) == 0:

                        print("没有收到音频数据")

                        continue


                    # =================================================
                    # 1. Whisper
                    # =================================================

                    user_text = speech_to_text(
                        bytes(audio_buffer)
                    )


                    # =================================================
                    # 识别失败
                    # =================================================

                    if not user_text:

                        print("语音识别失败")

                        ai_text = "抱歉，我没有听清楚。"

                    else:

                        # =================================================
                        # 2. AI
                        # =================================================

                        ai_text = ask_ai(
                            user_text
                        )


                    # =================================================
                    # 3. TTS
                    # =================================================

                    pcm_data = await text_to_pcm(
                        ai_text
                    )


                    # =================================================
                    # TTS失败
                    # =================================================

                    if pcm_data is None:

                        print("TTS生成失败")

                        continue


                    if len(pcm_data) == 0:

                        print("TTS生成PCM为空")

                        continue


                    # =================================================
                    # 4. PCM发送给ESP32
                    # =================================================

                    await send_audio_to_esp32(
                        websocket,
                        pcm_data
                    )


                else:

                    print(
                        "未知消息类型:",
                        message_type
                    )


            # =================================================
            # 收到 PCM
            # =================================================

            elif "bytes" in message:

                audio_data = message["bytes"]


                print(
                    "收到 ESP32 音频：",
                    len(audio_data),
                    "bytes"
                )


                # =================================================
                # 累积PCM
                # =================================================

                audio_buffer.extend(
                    audio_data
                )


    # =========================================================
    # ESP32断开
    # =========================================================

    except WebSocketDisconnect:

        print()
        print("========================================")
        print("ESP32 WebSocket断开")
        print("========================================")


    # =========================================================
    # 其他异常
    # =========================================================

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


# =========================================================
# 启动
# =========================================================

if __name__ == "__main__":

    import uvicorn

    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000
    )