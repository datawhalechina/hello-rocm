"""Case 09 配套源码：离线语音转写片段格式化与防幻觉会议纪要提示词构建器

用法：
  python src/labs/ch08_fun_cases_kit/case09_offline_minutes.py --demo
"""

from __future__ import annotations

import argparse
from typing import Any


def format_whisper_segments(segments: list[dict[str, Any]]) -> str:
    """将 Whisper / Faster-Whisper 时间戳片段格式化为清晰带时标的转写文本"""
    if not segments:
        return ""
    lines: list[str] = []
    for seg in segments:
        txt = str(seg.get("text", "")).strip()
        if not txt:
            continue
        start = float(seg.get("start", 0.0))
        end = float(seg.get("end", start))
        lines.append(f"[{start:.1f}s - {end:.1f}s] {txt}")
    return "\n".join(lines)


def build_minutes_prompt(transcript: str, glossary: list[str] | None = None) -> str:
    """构建带专业术语纠错与『缺失填待确认』契约的离线会议纪要提示词"""
    terms_hint = f"\n专业术语拼写参考：{', '.join(glossary)}。\n" if glossary else "\n"
    return (
        "你是一位严谨的保密会议纪要秘书。请严格依据下方 <transcript> 录音转写稿输出 Markdown 纪要："
        f"{terms_hint}"
        "1. 【三句话核心决议】；\n"
        "2. 【Action Items 待办事项表】：列名为【事项 | 负责人 | 截止节点】，原文未提及的负责人或截止时间必须严格填 `待确认`；\n"
        "3. 严禁编造转写稿中未出现的结论。\n\n"
        f"<transcript>\n{transcript}\n</transcript>"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Case 09 离线会议纪要转写构建演示")
    parser.add_argument("--demo", action="store_true")
    args = parser.parse_args()

    demo_segs = [
        {"start": 0.0, "end": 4.2, "text": "大家好，本周五17点前请小张把罗拉微调评测表跑完。"},
        {"start": 4.5, "end": 8.8, "text": "另外下周组会教室借用申请记得办一下，具体谁去待会儿群里定。"},
    ]
    ts_text = format_whisper_segments(demo_segs)
    print(build_minutes_prompt(ts_text, glossary=["ROCm", "LoRA", "AMD Quark"]))
