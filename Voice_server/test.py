import asyncio
import edge_tts


async def main():

    text = "你好，我是你的智能语音助手，很高兴认识你。"

    print("开始生成语音...")

    communicate = edge_tts.Communicate(
        text,
        "zh-CN-XiaoxiaoNeural"
    )

    await communicate.save("test.mp3")

    print("生成完成！")
    print("文件：test.mp3")


asyncio.run(main())