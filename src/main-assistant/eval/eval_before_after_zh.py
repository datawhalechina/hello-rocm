"""第 5 章实战源码：自建中文测试集微调前后效果客观评估脚本

用途：
1. 评估主线任务（中文群通知提取结构化 JSON）：分别统计原文对象合法率、清洗后可提取率与字段准确率
2. 评估选修任务（WeClone 微信分身 / 小红书种草体）：统计机械“AI 客服腔”破功词出现率
支持无缝请求本地三大标准引擎：llama-server (8080) / lemonade-server (13305) / vLLM (8000)
"""

from __future__ import annotations

import argparse
import json
import re
import urllib.request
from typing import Any

AI_CLICHE_KEYWORDS = (
    "作为一个人工智能",
    "作为AI语言模型",
    "作为一名AI",
    "我没有个人情感",
    "我无法体会",
    "希望以上建议对您有所帮助",
    "总而言之，综上所述",
)


def _reject_constant(value: str) -> None:
    # 标准库默认接受 NaN、Infinity 和 -Infinity，但它们不是 JSON 数值。
    raise ValueError(f"非法 JSON 常量: {value}")


def _object_candidate(text: str) -> str | None:
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.I | re.S)
    if fenced:
        return fenced.group(1)

    start, end = text.find("{"), text.rfind("}") + 1
    if start < 0 or end <= start:
        return None
    # 允许说明中的 [结果]、[1]，但不从带说明的数组中截取内部对象。
    prefix, suffix = text[:start], text[end:]
    if prefix.count("[") > prefix.count("]") or suffix.count("]") > suffix.count("["):
        return None
    return text[start:end]


def _parse_json_reply(raw_text: str | None) -> tuple[bool, dict[str, Any] | None]:
    """返回原文是否为 JSON 对象，以及可供字段评分的对象。"""
    if not isinstance(raw_text, str) or not raw_text:
        return False, None
    try:
        parsed = json.loads(raw_text, parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        pass
    else:
        # 完整的数组或字符串不是本任务要求的对象，不再从中截取子对象。
        return (True, parsed) if isinstance(parsed, dict) else (False, None)

    candidate = _object_candidate(raw_text)
    if candidate is None or candidate == raw_text:
        return False, None
    try:
        parsed = json.loads(candidate, parse_constant=_reject_constant)
    except (ValueError, RecursionError):
        return False, None
    return False, parsed if isinstance(parsed, dict) else None


def extract_json_object(raw_text: str | None) -> dict[str, Any] | None:
    """兼容纯 JSON、Markdown 代码块和带说明文字的对象。"""
    return _parse_json_reply(raw_text)[1]


def evaluate_json_sample(pred_text: str | None, gold: dict[str, Any]) -> dict[str, Any]:
    """raw_json_valid 只看原文，保留 json_valid 表示容错后能否提取对象。"""
    raw_valid, parsed = _parse_json_reply(pred_text)
    if parsed is None:
        return {"raw_json_valid": False, "json_valid": False, "field_accuracy": 0.0}
    matched = sum(1 for k, v in gold.items() if k in parsed and str(parsed[k]).strip() == str(v).strip())
    return {
        "raw_json_valid": raw_valid,
        "json_valid": True,
        "field_accuracy": matched / len(gold) if gold else 1.0,
    }


def has_ai_cliche(reply_text: str) -> bool:
    """检测回复中是否出现典型的机械 AI 客服腔破功词"""
    normalized = reply_text.replace(" ", "")
    return any(kw.replace(" ", "") in normalized for kw in AI_CLICHE_KEYWORDS)


def call_local_openai(base_url: str, model: str, prompt: str, api_key: str = "rocm-local") -> str:
    url = f"{base_url.rstrip('/')}/chat/completions"
    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.1,
            "max_tokens": 512,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


BUILTIN_DEMO_TESTSET = [
    {
        "prompt": "请从以下群通知提取 JSON（包含字段：事项、截止时间、负责人）：\n【课程群通知】请各组同学注意，期末AI作品集PPT务必要在本周五18:00前发给学委李明汇总！",
        "gold": {"事项": "提交期末AI作品集PPT", "截止时间": "本周五18:00", "负责人": "李明"},
    },
    {
        "prompt": "请从以下群通知提取 JSON（包含字段：事项、截止时间、负责人）：\n@全体成员 3月差旅报销单请于周三中午12:00前交到行政王芳处，逾期顺延下月。",
        "gold": {"事项": "提交3月差旅报销单", "截止时间": "周三中午12:00", "负责人": "王芳"},
    },
]


def main() -> None:
    parser = argparse.ArgumentParser(description="中文微调前后效果评估脚本")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1", help="本地服务 /v1 地址")
    parser.add_argument("--model", default="Qwen3.5-9B", help="模型名称 (如 gemma-4-E4B-it-Q4_K_M / Qwen3.5-9B / gemma-4-12B-it)")
    parser.add_argument("--testset", default="", help="可选：自定义 JSONL 测试集路径")
    args = parser.parse_args()

    samples = BUILTIN_DEMO_TESTSET
    if args.testset:
        with open(args.testset, encoding="utf-8") as f:
            samples = [json.loads(line) for line in f if line.strip()]

    total = len(samples)
    if not total:
        parser.error("测试集为空，请提供至少一条样本")

    raw_cnt, extracted_cnt, acc_sum = 0, 0, 0.0
    for item in samples:
        reply = call_local_openai(args.base_url, args.model, item["prompt"])
        res = evaluate_json_sample(reply, item["gold"])
        raw_cnt += int(res["raw_json_valid"])
        extracted_cnt += int(res["json_valid"])
        acc_sum += res["field_accuracy"]

    print(f"评测样本数: {total}")
    print(f"原文 JSON 对象合法率: {raw_cnt / total * 100:.1f}%")
    print(f"清洗后可提取率: {extracted_cnt / total * 100:.1f}%")
    print(f"关键字段准确率: {acc_sum / total * 100:.1f}%")


if __name__ == "__main__":
    main()
