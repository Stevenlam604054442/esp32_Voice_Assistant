# ESP32-S3 AI 智能语音助手

基于 Arduino 的 ESP32-S3 语音助手：设备端负责按键说话、录音上传和播放，后端负责语音识别、大模型对话和语音合成。助手人格叫「小满」。

当前在用的是 v2：设备端 `voice_assistant_v2/`，后端 `Voice_server/server_v2.py`。

## 项目结构

```
esp32/
├── voice_assistant_v2/              # 当前设备端（Arduino）
│   └── voice_assistant_v2.ino
├── Voice_server/                    # 当前后端
│   ├── server_v2.py                 # FastAPI + WebSocket
│   ├── config_v2.py                 # 密钥走环境变量，不提交
│   ├── config_v2.example.py
│   ├── requirements.txt
│   ├── zh_CN-xiao_ya-medium.onnx    # 本地 Piper 小雅，需自行放置
│   └── models/
│       └── sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17/
├── .gitignore
└── README.md
```

## 硬件

- ESP32-S3
- 录音键：GPIO46，`INPUT_PULLDOWN`，按下为高电平。按住说话，松手结束
- 配网键：GPIO15，`INPUT_PULLDOWN`，按下为高电平。短按进入配网；配网中再短按则放弃，回到原来的网络。长按满 2 秒再松手，进入局域网 OTA 确认页
- 麦克风 I2S：SCK=4，WS=5，SD=6
- OLED SH1106 128x32：SCL=17，SDA=18
- 播放 I2S：BCLK=12，LRC=13，DIN=11，功放使能 SD=10
- 音频格式：16kHz、16 位、单声道 PCM
- 播放音量：`PLAYER_VOLUME` 为 `0.1`

Arduino 库：U8g2、WebSockets（links2004/arduinoWebSockets）、ESP32 Arduino 核心自带的 `ESP_I2S`，以及提供 `opus.h` 的 **esp32_opus by sh123 1.0.3**。

开发板选 ESP32-S3。这块板是 N16R8，Arduino 的 **工具 → PSRAM** 选 **OPI PSRAM**。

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
2. 开发板选 ESP32-S3，上传。
3. 开机后用配网键或首次开机的热点填写 WiFi 和服务器地址，见下面「配网」。

## 配网

设备自己开热点，手机连这个热点后打开配网页。

- 热点名 `Xiaoman-Setup`，开放热点。
- NVS 命名空间 `netcfg`，保存 WiFi 名、密码、服务器地址。端口固定 8000。
- NVS 没有记录时，开机进入配网。配网成功后关掉热点，改回连接路由器。之后断线只重连，不重新配网。
- 手机连上热点后，系统可能自动弹出配网页。弹不出来就在浏览器打开 `http://192.168.4.1/`。
- 密码留空表示这个网络没有密码，会存成空密码。服务器地址留空则保留上次保存的地址；上次也没有则拒绝保存。

## 协议要点

设备和后端用一条 WebSocket。控制消息是 JSON。上行录音仍是二进制 PCM。下行播放是裸 Opus：一个 WebSocket 二进制消息是一个 20ms 的 Opus 包，不套 Ogg。

- 设备 → 后端：`hello`、`audio_start`、二进制录音、`audio_end`、`cancel`
- 后端 → 设备：`ack`、`busy`、`asr`、`ai`、`audio_start`、二进制播放、`sub_cue`、`audio_end`

后端发出的 `audio_start` 带 `"codec":"opus"`。没有这个字段时，设备仍按 PCM 播放。

`sub_cue` 告诉设备：这段播放音频对应字幕的哪个位置。

## 看门狗和复位原因

任务看门狗超时 10 秒，超时会复位。已登记的任务要定期喂狗。任务还没登记时不喂狗，避免串口出现 `task not found`。

每次启动会在串口打印本次复位原因，以及 NVS 里记下的上一次复位原因。

## 局域网 OTA

没有公网服务器，升级只走当前已经连上的 WebSocket，固件放在后端电脑的 `Voice_server/ota/`。代码按 `server_v2.py` 所在目录找这个文件夹。

- 文件名是 `firmware_数字.bin`。有多个时用数字最大的。只有这个数字大于设备当前的 `FIRMWARE_VERSION` 才算有可更新固件。文件名上的数字不会改程序内部的版本号，所以导出新固件前要把源码里的 `FIRMWARE_VERSION` 改大。
- 用 Arduino 导出的应用程序 `voice_assistant_v2.ino.bin`，不要用整片的 `merged.bin`。
- WiFi 没连上路由器时，长按不进入确认页，屏幕提示先连上 WiFi。
- 确认页第一行「是否更新固件」，第二行「否  是」。GPIO46 表示是，GPIO15 短按表示否并回到空闲。30 秒没有操作也回到空闲。
- 按是之后，如果 WebSocket 没连上，显示「未连接服务器」；如果没有更新的固件，显示「没有可更新固件」。然后回到空闲，不重启。
- 更新中第一行「正在更新固件」，第二行是进度条。这时 GPIO15 和 GPIO46 不起作用。
- 传输带 SHA-256 校验，并确认文件开头是 ESP 应用镜像 `0xE9`。校验通过才切换分区并重启。失败不切换，显示原因约 2 秒后重启，仍运行旧程序。
- 每次重启，串口打印当前固件版本。升级不会清掉配网保存的 WiFi 和服务器地址。