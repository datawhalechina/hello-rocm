"""第 2.2.3 节 & Case 02 配套工具：Dry-Run 归档预览与「缺失填待确认」零幻觉报表提取器

用法：
  python src/labs/ch02_office_and_agents/auto_excel_extractor.py --demo
"""

from __future__ import annotations

import argparse
import csv
import re
import tempfile
from pathlib import Path
from typing import Any

PLACEHOLDER_TOKENS = {"", "none", "null", "n/a", "na", "未知", "未提及", "暂无", "待定", "无"}


def _clean_field(val: Any) -> str:
    if val is None:
        return "待确认"
    s = str(val).strip()
    if s.lower() in PLACEHOLDER_TOKENS:
        return "待确认"
    return s


def normalize_receipt_record(raw: dict[str, Any], source_file: str) -> dict[str, Any]:
    """执行防幻觉字段契约：任何空缺字段统一规范为『待确认』并自动生成审核状态备注"""
    date_str = _clean_field(raw.get("发生日期"))
    person = _clean_field(raw.get("申请人"))
    category = _clean_field(raw.get("费用类别"))
    invoice = _clean_field(raw.get("发票号码"))

    amt_raw = raw.get("金额")
    amount: float | str
    if amt_raw is None or str(amt_raw).strip() == "":
        amount = "待确认"
    else:
        try:
            amount = round(float(str(amt_raw).replace("¥", "").replace("元", "").strip()), 2)
        except ValueError:
            amount = "待确认"

    missing_cols = [
        col
        for col, v in (
            ("发生日期", date_str),
            ("申请人", person),
            ("费用类别", category),
            ("金额", amount),
            ("发票号码", invoice),
        )
        if v == "待确认"
    ]
    remark = "要素齐全" if not missing_cols else f"待确认缺项：{', '.join(missing_cols)}"

    return {
        "来源文件名": source_file,
        "发生日期": date_str,
        "申请人": person,
        "费用类别": category,
        "金额": amount,
        "发票号码": invoice,
        "审核状态备注": remark,
    }


def extract_receipt_heuristic(text: str, source_file: str) -> dict[str, Any]:
    """零依赖规则基准抽取器（用于离线核对或与本地大模型抽取结果交叉验算）"""
    date_m = re.search(r"(20\d{2}[-年]\d{1,2}[-月]\d{1,2}日?)", text)
    date_val = date_m.group(1).replace("年", "-").replace("月", "-").rstrip("日") if date_m else None

    inv_m = re.search(r"(\d{12,20})", text)
    inv_val = inv_m.group(1) if inv_m else None

    amt_m = re.search(r"(?:¥|花了|金额|共|充值费)\s*(\d+(?:\.\d{1,2})?)", text)
    amt_val = float(amt_m.group(1)) if amt_m else None

    person_m = re.search(
        r"(?:我是(?:[\u4e00-\u9fff]{2,4}组)?([\u4e00-\u9fff]{2,3})|经办人[：:]\s*([\u4e00-\u9fff]{2,3})|申请人\s*([\u4e00-\u9fff]{2,3})|^([\u4e00-\u9fff]{2,3})申请)",
        text,
        flags=re.M,
    )
    person_val = next((g for g in person_m.groups() if g), None) if person_m else None

    cat_val = "差旅费" if "差旅" in text or "高铁" in text else (
        "耗材采购" if "硬盘" in text or "采购" in text else (
            "团建活动费" if "茶歇" in text or "团建" in text else (
                "云算力测试费" if "算力" in text else "日常办公"
            )
        )
    )
    return normalize_receipt_record(
        {
            "发生日期": date_val,
            "申请人": person_val,
            "费用类别": cat_val,
            "金额": amt_val,
            "发票号码": inv_val,
        },
        source_file=source_file,
    )


def plan_messy_archive(inbox_dir: str | Path) -> list[dict[str, str]]:
    """纯只读 Dry-Run 文件夹分类预览：绝不移动或修改原文件"""
    folder = Path(inbox_dir).expanduser().resolve()
    if not folder.is_dir():
        raise ValueError(f"目录不存在: {inbox_dir}")

    preview: list[dict[str, str]] = []
    for p in sorted(folder.iterdir()):
        if not p.is_file():
            continue
        if p.suffix.lower() in {".py", ".sh", ".json", ".toml"}:
            cat = "03-代码脚本"
        else:
            txt = p.read_text(encoding="utf-8", errors="ignore")
            if any(k in txt for k in ("报销", "发票", "金额", "采购", "元")):
                cat = "01-财务单据"
            else:
                cat = "02-学习笔记"
        preview.append(
            {
                "original_name": p.name,
                "target_category": cat,
                "proposed_path": f"archive/{cat}/{p.name}",
            }
        )
    return preview


def export_receipts_csv(records: list[dict[str, Any]], output_csv: str | Path) -> float:
    """将标准化单据列表导出为 Excel 直接可打开的 UTF-8-BOM CSV 报表并追加合计行"""
    out_path = Path(output_csv).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    headers = ["序号", "来源文件名", "发生日期", "申请人", "费用类别", "金额", "发票号码", "审核状态备注"]
    total = 0.0

    with out_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        for idx, r in enumerate(records, start=1):
            amt = r["金额"]
            if isinstance(amt, (int, float)):
                total += float(amt)
                amt_disp = f"{float(amt):.2f}"
            else:
                amt_disp = str(amt)
            writer.writerow(
                [idx, r["来源文件名"], r["发生日期"], r["申请人"], r["费用类别"], amt_disp, r["发票号码"], r["审核状态备注"]]
            )
        missing_n = sum(1 for r in records if "待确认" in r["审核状态备注"])
        writer.writerow(["合计", "—", "—", "—", "—", f"{total:.2f}", "—", f"共 {len(records)} 笔（{missing_n} 笔含待确认项）"])

    return round(total, 2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="零幻觉自动填表与 Dry-Run 归档核验器")
    parser.add_argument("--demo", action="store_true", help="运行内置模拟沙箱演示")
    args = parser.parse_args()

    from src.labs.ch02_office_and_agents.init_office_sandbox import init_office_sandbox

    with tempfile.TemporaryDirectory() as tmp:
        init_office_sandbox(tmp)
        inbox = Path(tmp) / "inbox_docs"
        print("🔍 [Step 1] Dry-Run 归档预览（原文件零改动）：")
        for item in plan_messy_archive(inbox):
            print(f"  {item['original_name']}  ==>  {item['proposed_path']}")
        recs = [extract_receipt_heuristic(p.read_text(encoding="utf-8"), p.name) for p in sorted(inbox.iterdir())]
        out_file = Path(tmp) / "output/报销自动汇总表.csv"
        tot = export_receipts_csv(recs, out_file)
        print(f"\n📊 [Step 2] 零幻觉填表结果（合计 {tot:.2f} 元）：\n")
        print(out_file.read_text(encoding="utf-8-sig"))
