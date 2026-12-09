# 复制为 config_v2.py 后使用。API Key 用环境变量 ARK_API_KEY，不要写进仓库。
import os

AI_API_URL = os.environ.get(
    "ARK_API_URL",
    "https://ark.cn-beijing.volces.com/api/v3",
)

AI_API_KEY = os.environ.get("ARK_API_KEY", "YOUR_API_KEY")

AI_MODEL = os.environ.get("ARK_MODEL", "YOUR_ENDPOINT_ID")

model_size_or_path = os.environ.get(
    "WHISPER_MODEL",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "faster-whisper-small"),
)

PIPER_MODEL_NAME = os.environ.get(
    "PIPER_MODEL_NAME",
    "zh_CN-xiao_ya-medium.onnx",
)
