# ESP32 Voice Assistant

基于 ESP32 的智能语音助手系统，支持语音对话、语音合成和 AI 交互。

## 📁 项目结构

```
esp32/
├── Voice_Assistant/        # ESP32 固件 (Arduino)
│   └── Voice_Assistant.ino
├── Voice_server/           # Python 后端服务
│   ├── server.py           # FastAPI 主服务
│   ├── config.py           # 配置文件（含密钥，不提交）
│   └── test.py             # 测试脚本
├── .gitignore
└── README.md
```

## 🔧 硬件需求

- ESP32 开发板
- 麦克风模块（I2S）
- 扬声器/耳机

## 💻 软件依赖

### ESP32 端
- Arduino IDE
- ESP32 开发板支持包

### 服务端 (Python 3.10+)
```bash
pip install fastapi uvicorn edge-tts faster-whisper openai websockets
```

## 🚀 快速开始

### 1. 配置服务端

```bash
cd Voice_server

# 创建配置文件
cp config.example.py config.py
# 编辑 config.py，填入你的 API 密钥
```

### 2. 启动服务

```bash
cd Voice_server
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
uvicorn server:app --host 0.0.0.0 --port 8000
```

### 3. 烧录固件

1. 用 Arduino IDE 打开 `Voice_Assistant/Voice_Assistant.ino`
2. 配置 WiFi SSID 和密码
3. 选择开发板型号和端口
4. 上传固件

## 📡 工作流程

```
ESP32 (录音) → WebSocket → Server (Whisper 识别) → AI 对话 → Edge TTS (语音合成) → ESP32 (播放)
```

## ⚠️ 注意事项

- `config.py` 包含敏感信息，已加入 `.gitignore`，请勿提交
- 首次运行会自动下载 Whisper 模型（约 150MB）
- 确保 ESP32 和服务器在同一局域网

## 📄 License

MIT
