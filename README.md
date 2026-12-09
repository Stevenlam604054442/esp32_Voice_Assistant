# ESP32-S3 AI 智能语音助手

基于 Arduino 的 ESP32-S3 语音助手：设备端负责按键说话、录音上传和播放，后端负责语音识别、大模型对话和语音合成。助手人格叫「小满」。

当前在用的是 v2。仓库里的 `Voice_Assistant/` 和 `Voice_server/server.py` 是更早的一版，保留作对照。

## 项目结构

```
esp32/
├── voice_assistant_v2/              # 当前设备端（Arduino）
│   ├── voice_assistant_v2.ino
│   └── secrets.h                    # WiFi 和服务器地址，不提交
├── Voice_server/                    # 当前后端
│   ├── server_v2.py                 # FastAPI + WebSocket
│   ├── config_v2.py                 # 密钥走环境变量，不提交
│   ├── config_v2.example.py
│   ├── requirements.txt
│   ├── zh_CN-xiao_ya-medium.onnx    # 本地 Piper 小雅，需自行放置
│   └── models/
│       └── sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/
├── Voice_Assistant/                 # 旧版设备端
├── Voice_server/server.py           # 旧版后端
├── .gitignore
└── README.md
```

## 硬件

- ESP32-S3
- 按键：GPIO46，`INPUT_PULLDOWN`，按下为高电平。按住说话，松手结束
- 麦克风 I2S：SCK=4，WS=5，SD=6
- OLED SH1106 128x32：SCL=17，SDA=18
- 播放 I2S：BCLK=12，LRC=13，DIN=11，功放使能 SD=10
- 音频格式：16kHz、16 位、单声道 PCM
- 播放音量：`PLAYER_VOLUME` 为 `0.1`

Arduino 库：U8g2、WebSockets（links2004/arduinoWebSockets）、ESP32 Arduino 核心自带的 `ESP_I2S`。

## 一次对话怎么走

1. 按住按键，设备开始录音，同时通过 WebSocket 把 PCM 上传到后端。
2. 松手后设备发送 `audio_end`。
3. 后端用 SenseVoice 识别。录音过程中，如果中间有大约 0.7 秒静音，已经说完的前半段会提前识别；松手后只识别剩下的尾巴。SenseVoice 不可用时，退回 faster-whisper。
4. 识别文字交给火山方舟大模型，流式生成。按句切开，第一句合成完就发给设备。
5. 合成用本地 Piper 小雅，22050Hz，再重采样到 16kHz。
6. 设备边播放边在 OLED 上滚动字幕。字幕按已播放的音频位置移动，正在播的位置对准屏幕中间。

播放过程中再按下按键，会打断当前回答并重新录音。

## 后端依赖

Python 3.10 或更新。

```bash
cd Voice_server
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` 包含：fastapi、uvicorn、websockets、openai、numpy、sherpa-onnx、piper-tts、faster-whisper。

### 模型

这些文件比较大，不放进 git。

- 识别：SenseVoice int8，目录 `Voice_server/models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/`，需要 `model.int8.onnx` 和 `tokens.txt`。
- 合成：`Voice_server/zh_CN-xiao_ya-medium.onnx` 和同名 `.json`。
- Piper 中文还会用到 `Voice_server/g2pW/`。
- faster-whisper 只在 SenseVoice 加载失败时作为后备。

### 配置

```bash
copy config_v2.example.py config_v2.py
```

把火山方舟的 API Key 放到环境变量 `ARK_API_KEY`，不要写进仓库。模型接入点用 `ARK_MODEL`。

启动：

```bash
cd Voice_server
python server_v2.py
```

默认监听 `0.0.0.0:8000`。

## 烧录设备

1. 用 Arduino IDE 打开 `voice_assistant_v2/voice_assistant_v2.ino`。
2. 复制 `secrets.example.h` 为同目录下的 `secrets.h`，填入 WiFi 名称、密码和后端电脑的局域网地址。
3. 开发板选 ESP32-S3，上传。
4. 设备和运行后端的电脑要在同一局域网。

## 协议要点

设备和后端用一条 WebSocket。控制消息是 JSON，录音和播放的音频是二进制 PCM。

- 设备 → 后端：`hello`、`audio_start`、二进制录音、`audio_end`、`cancel`
- 后端 → 设备：`ack`、`busy`、`asr`、`ai`、`audio_start`、二进制播放、`sub_cue`、`audio_end`

`sub_cue` 告诉设备：这段播放音频对应字幕的哪个位置。
