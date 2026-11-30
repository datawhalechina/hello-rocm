"""Case 08 配套源码：将本地大模型生成的双人对话台词稳健解析为播客脚本并支持合成双声道 MP3

用法：
  python src/labs/ch08_fun_cases_kit/case08_notes_to_podcast.py --demo
"""

from __future__ import annotations

import argparse
import json
import re

VOICE_MAP = {
    "阿杰": "zh-CN-YunxiNeural",
    "小琳": "zh-CN-XiaoxiaoNeural",
}


def parse_podcast_dialogue(raw_text: str) -> list[dict[str, str]]:
    """从大模型回复（含可选 ```json 代码块）中稳健提取双人播客台词列表"""
    fenced = re.search(r"```(?:json)?\s*(\[.*?\])\s*```", raw_text, flags=re.S)
    candidate = fenced.group(1) if fenced else raw_text.strip()
    if not candidate.startswith("["):
        arr_match = re.search(r"\[.*\]", candidate, flags=re.S)
        if not arr_match:
            raise ValueError("未能在模型输出中找到合法的 JSON 台词数组 `[...]`")
        candidate = arr_match.group(0)

    try:
        parsed = json.loads(candidate)
    except json.JSONDecodeError as exc:
        raise ValueError(f"播客台词 JSON 解析失败: {exc}") from exc

    if not isinstance(parsed, list) or not parsed:
        raise ValueError("播客台词必须为非空数组")

    cleaned: list[dict[str, str]] = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        speaker = str(item.get("speaker", "小琳")).strip()
        text = re.sub(r"[*_#`]+", "", str(item.get("text", "")).strip())
        if text:
            cleaned.append({"speaker": speaker, "text": text})
    if not cleaned:
        raise ValueError("解析后的有效播客台词为空")
    return cleaned


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Case 08 讲义转双人播客解析工具")
    parser.add_argument("--demo", action="store_true", help="运行离线解析演示")
    args = parser.parse_args()

    demo_raw = """```json
    [
      {"speaker": "阿杰", "text": "为什么 8G 显卡也能微调几十亿参数的大模型呀？"},
      {"speaker": "小琳", "text": "秘诀就是 LoRA！原版大字典锁死不动，只在旁边贴两张超薄的透明修正便利贴！"}
    ]
    ```"""
    for turn in parse_podcast_dialogue(demo_raw):
        print(f"🎙️ [{turn['speaker']} ({VOICE_MAP.get(turn['speaker'], 'default')})]: {turn['text']}")
