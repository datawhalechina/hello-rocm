"""第 5.3 & 5.5 节配套源码：中文语料隐私正则脱敏清洗机 + WeClone 连发短消息时间窗聚合器

用法：
  python src/labs/ch05_chinese_finetune/prepare_office_sft.py --out-dir ./fine_tune_data
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

SYSTEM_INSTRUCTION = (
    "请从以下群通知提取 JSON（严格仅输出合法 JSON，包含字段：事项、截止时间、负责人；"
    "若原文未提及某字段则填“待确认”）："
)


def desensitize_cn_text(text: str) -> str:
    """清洗中文语料中的 11 位手机号、18 位身份证号、16~19 位银行卡号与邮箱地址"""
    # 先脱敏 18 位身份证（避免被长数字规则截断尾号 X）
    text = re.sub(r"(?<!\d)\d{17}[\dXx](?!\d)", "<证件号已脱敏>", text)
    # 脱敏 16~19 位卡号/长账号
    text = re.sub(r"(?<!\d)\d{16,19}(?!\d)", "<卡号已脱敏>", text)
    # 脱敏中国大陆 11 位手机号
    text = re.sub(r"(?<!\d)1[3-9]\d{9}(?!\d)", "<手机号已脱敏>", text)
    # 脱敏电子邮箱
    text = re.sub(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", "<邮箱已脱敏>", text)
    return text


def merge_chat_bursts(
    messages: list[dict[str, Any]],
    window_sec: int = 60,
    joiner: str = "，",
) -> list[dict[str, Any]]:
    """复现 WeClone 微信聊天记录预处理核心：将同一发送者在 window_sec 内连发的短消息合并为一轮自然回复"""
    if window_sec < 0:
        raise ValueError("window_sec 不能为负数")
    if not messages:
        return []

    merged: list[dict[str, Any]] = []
    for msg in messages:
        text = desensitize_cn_text(str(msg.get("text", "")).strip())
        if not text:
            continue
        sender = str(msg.get("sender", "unknown"))
        ts = float(msg.get("timestamp", 0))

        if merged and merged[-1]["sender"] == sender and (ts - float(merged[-1]["last_ts"])) <= window_sec:
            prev = merged[-1]["text"].rstrip("，。！？,.!? ")
            merged[-1]["text"] = f"{prev}{joiner}{text}"
            merged[-1]["last_ts"] = ts
        else:
            merged.append({"sender": sender, "timestamp": ts, "last_ts": ts, "text": text})

    for item in merged:
        item.pop("last_ts", None)
    return merged


SEED_TRAIN_PAIRS: list[tuple[str, dict[str, str]]] = [
    (
        "@全体成员 麻烦大家本周四下午17:00前把开源之夏结项报告PDF发给助教张伟（手机13812345678）汇总！",
        {"事项": "提交开源之夏结项报告PDF", "截止时间": "本周四下午17:00", "负责人": "张伟"},
    ),
    (
        "各位老师，实验室用电安全自查表请务必在周五下班前交到B302办公室，别忘了签字！",
        {"事项": "提交签字版实验室用电安全自查表", "截止时间": "周五下班前", "负责人": "待确认"},
    ),
    (
        "通知：关于征集年度优秀本地AI应用案例的事宜，有意向的同学请找团支书林晓报名，截止日期等学院后续通知。",
        {"事项": "报名年度优秀本地AI应用案例征集", "截止时间": "待确认", "负责人": "林晓"},
    ),
    (
        "【紧急提醒】明早9:30前各小组把数据库课设源码压缩包传给课代表周杰（zhou@cs.edu.cn），逾期平时分扣5分！",
        {"事项": "提交数据库课设源码压缩包", "截止时间": "明早9:30", "负责人": "周杰"},
    ),
    (
        "收到财务处消息，本季度科研差旅发票报销单周三16:00截止收单，统一交到科研秘书刘敏老师桌前。",
        {"事项": "提交本季度科研差旅发票报销单", "截止时间": "周三16:00", "负责人": "刘敏"},
    ),
]


def build_sft_train_file(out_dir: str | Path, repeat_factor: int = 40) -> Path:
    """生成可直接供 LLaMA-Factory 训练的 Alpaca 格式中文抽取数据集与 dataset_info.json"""
    folder = Path(out_dir).expanduser().resolve()
    folder.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "instruction": SYSTEM_INSTRUCTION,
            "input": desensitize_cn_text(notice),
            "output": json.dumps(gold, ensure_ascii=False),
        }
        for notice, gold in (SEED_TRAIN_PAIRS * max(1, repeat_factor))
    ]
    train_fp = folder / "office_json_train.json"
    train_fp.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    info_fp = folder / "dataset_info.json"
    info = json.loads(info_fp.read_text(encoding="utf-8")) if info_fp.exists() else {}
    info["office_json_train"] = {"file_name": "office_json_train.json"}
    info_fp.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    return train_fp


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="生成第 5 章脱敏中文通知微调数据集")
    parser.add_argument("--out-dir", default="./fine_tune_data")
    args = parser.parse_args()
    fp = build_sft_train_file(args.out_dir)
    print(f"✅ 已完成正则隐私脱敏并生成 LLaMA-Factory 训练集：{fp}")
