"""第 2.2～2.4 节配套工具：一键初始化安全办公沙箱（大师 PPT 提纲 + 杂乱缺项报销单 + 待修 Bug 脚本）

用法：
  python src/labs/ch02_office_and_agents/init_office_sandbox.py --dir ~/ai_workspace/sandbox
"""

from __future__ import annotations

import argparse
from pathlib import Path

PPT_BRIEF_MD = """# 汇报主题：基于 AMD 本地算力的全隐私团队办公助手落地总结

## 一、过去面临的 3 个办公痛点
1. 敏感财务单据与内部研发文档严禁上传外部公有云大模型；
2. 每周五人工汇总 30+ 份零散报销说明与项目周报平均耗时 3.5 小时，极易漏填出错；
3. 临时制作项目汇报 PPT 排版耗时太长，经常加班调格式。

## 二、本地化技术方案选型（零 API 成本）
- 硬件底座：16G 显存 AMD Radeon 显卡（兼容锐龙 AI 笔记本 NPU）；
- 推理引擎：部署开源 llama-server 与 lemonade-server 标准 /v1 服务，启用 32K 上下文；
- 主力模型：Qwen3.5-9B 处理中文单据抽取，Gemma 4 E4B 负责日常快速问答；
- 桌面入口：全员零代码接入 WorkBuddy + dashi-ppt-skill（大师 PPT）+ Obsidian 知识库。

## 三、首月试运行核心成效数据
- 敏感数据外发风险：降至 0%（100% 本地闭环）；
- 每月节省云端 API 订阅开销：约 1,800 元/月；
- 周报与报销汇总耗时：从 3.5 小时缩短至 12 分钟（提效 94%）；
- 汇报 PPT 初稿成型时间：从 2 小时缩短至 5 分钟！
"""

INBOX_SAMPLES: dict[str, str] = {
    "01_张三差旅说明.txt": "财务老师好，我是算法组张三。上周（2026-10-12）去上海参加开源大会，高铁往返一共花了 1106.00 元，电子发票号是 2631200000018892，麻烦帮忙走一下差旅费报销！",
    "02_李四耗材采购.md": "# 实验室采购备忘\n- 经办人：李四\n- 购买日期：2026-10-15\n- 明细：购买 2TB NVMe 固态硬盘存放大模型权重，实付金额 899.50 元。\n- 备注：电子发票下周一开具，发票号暂时还没有。",
    "03_王五活动茶歇.txt": "2026-10-18 下午举办《AMD 本地 AI 读书会》购买咖啡和点心共 328.00 元，申请人王五，发票号码：2631200000056710（团建活动费）。",
    "04_赵六算力充值.txt": "赵六申请报销实验室云算力测试充值费 500.00 元，发票号 2631200000091234。（忘了写具体哪天充值的了）",
}

BUGGY_GRADE_PY = """def average_passing_score(scores):
    passing = [s for s in scores if s >= 60]
    return sum(passing) / len(passing)

if __name__ == "__main__":
    print("平均及格分:", average_passing_score([45, 52, 58]))
"""


def init_office_sandbox(sandbox_root: str | Path) -> dict[str, list[str]]:
    """补齐第 2 章练习文件，保留已有文件，只返回本次新建的路径。"""
    root = Path(sandbox_root).expanduser().resolve()
    inbox = root / "inbox_docs"
    output = root / "output"
    inbox.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)

    def create_missing(directory: Path, samples: dict[str, str]) -> list[str]:
        created = []
        for name, body in samples.items():
            fp = directory / name
            try:
                with fp.open("x", encoding="utf-8") as f:
                    f.write(body)
            except FileExistsError:
                if not fp.is_file():
                    raise
                continue
            created.append(str(fp))
        return created

    templates = {"ppt_brief.md": PPT_BRIEF_MD, "buggy_grade.py": BUGGY_GRADE_PY}
    return {"root_files": create_missing(root, templates), "inbox_files": create_missing(inbox, INBOX_SAMPLES)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="初始化第 2 章 WorkBuddy & Codex 练习沙箱")
    parser.add_argument("--dir", default="./sandbox_ch02", help="目标沙箱文件夹路径")
    args = parser.parse_args()
    res = init_office_sandbox(args.dir)
    print(f"✅ 第 2 章练习沙箱已就绪（保留已有文件）：{Path(args.dir).expanduser().resolve()}")
    print(f"  - 本次新建提纲与练习脚本：{len(res['root_files'])} 个")
    print(f"  - 本次新建收件箱单据：{len(res['inbox_files'])} 份")
