"""hello-rocm 2.0 分章节配套实战实验箱 (src/labs/) 测试先行单元测试套件

严格遵循 6A 测试优先策略，全面覆盖：
1. ch01_env_and_engines: 显存三本账计算器、ROCm 环境安全诊断、流式测速指标计算
2. ch02_office_and_agents: 办公沙箱生成、零幻觉自动填表(缺失填“待确认”)、Dry-Run 归档预览、mini_toy_cli 沙箱防越界
3. ch03_prompt_and_rag: 黑暗料理菜谱硬切 vs 标题语义切分对比、Obsidian 双链种子库与 10 题防幻觉题库
4. ch04_mcp_and_skills: 跨平台知识管理 MCP 配置自动生成器 (stdio / SSE 双模式)
5. ch05_chinese_finetune: 中文敏感信息正则脱敏、WeClone 连发消息时间窗聚合、20 题独立测试集与 YAML 配方
6. ch06 ~ ch08: Prefix Caching 收益计算、五件套作品集脚手架生成、播客对话解析与离线纪要转写格式化
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class TestLabsCh01EnvAndEngines(unittest.TestCase):
    """测试第 1 章实验箱：显存三本账计算、环境体检与流式测速"""

    def test_vram_calculator_normal_and_boundaries(self) -> None:
        from src.labs.ch01_env_and_engines.vram_calculator import estimate_vram_budget

        # 入门档 Gemma 4 E4B Q4_K_M 在 32K 上下文应可放入 8G 卡
        e4b = estimate_vram_budget("gemma-4-e4b", "Q4_K_M", ctx_tokens=32768)
        self.assertLess(e4b["total_vram_gb"], 6.5)
        self.assertIn("8G", e4b["recommended_tier"])

        # 甜点档 Qwen3.5-9B Q4_K_M 与 Gemma 4 12B Q4_K_M
        q9b = estimate_vram_budget("qwen3.5-9b", "Q4_K_M", ctx_tokens=32768)
        self.assertGreater(q9b["total_vram_gb"], 6.5)
        self.assertLess(q9b["total_vram_gb"], 14.0)
        self.assertIn("16G", q9b["recommended_tier"])

        # 旗舰档 Qwen4-35B-A3B Q4_K_M 应匹配 64G+ 统一内存 AI PC 档
        q35b = estimate_vram_budget("qwen4-35b-a3b", "Q4_K_M", ctx_tokens=32768)
        self.assertGreater(q35b["total_vram_gb"], 24.0)
        self.assertIn("64G", q35b["recommended_tier"])

        # 异常情况：未知模型、未知量化精度、非正上下文或负系统开销必须抛出 ValueError
        with self.assertRaises(ValueError):
            estimate_vram_budget("unknown-model", "Q4_K_M")
        with self.assertRaises(ValueError):
            estimate_vram_budget("gemma-4-e4b", "Q1_BAD")
        with self.assertRaises(ValueError):
            estimate_vram_budget("gemma-4-e4b", "Q4_K_M", ctx_tokens=0)
        with self.assertRaises(ValueError):
            estimate_vram_budget("gemma-4-e4b", "Q4_K_M", os_overhead_gb=-0.5)

    def test_vram_all_table_respects_kv_q8(self) -> None:
        from src.labs.ch01_env_and_engines import vram_calculator as vram

        # 从命令行检查总表，确保两种 KV 设置都与单模型估算一致。
        for kv_q8 in (False, True):
            with self.subTest(kv_q8=kv_q8):
                cmd = [sys.executable, "-X", "utf8", vram.__file__, "--all-table", "--ctx", "32768"]
                if kv_q8:
                    cmd.append("--kv-q8")
                table = subprocess.check_output(cmd, encoding="utf-8")
                expected = vram.estimate_vram_budget("qwen3.5-9b", "Q4_K_M", ctx_tokens=32768, kv_q8=kv_q8)
                rows = [line for line in table.splitlines() if "Qwen3.5-9B" in line and "Q4_K_M" in line]
                self.assertEqual(len(rows), 1)
                self.assertIn(f"{expected['kv_cache_gb']:.2f} GB", rows[0])
                self.assertIn(f"{expected['total_vram_gb']:.2f} GB", rows[0])

    def test_verify_rocm_and_stream_metrics(self) -> None:
        from src.labs.ch01_env_and_engines.benchmark_openai_stream import (
            compute_stream_metrics,
            extract_stream_delta_text,
            format_speed_card,
        )
        from src.labs.ch01_env_and_engines.verify_rocm_env import check_environment

        diag = check_environment(run_matmul=False)
        self.assertIn("python_version", diag)
        self.assertIn("torch_installed", diag)
        self.assertIn("gpu_available", diag)

        self.assertEqual(extract_stream_delta_text({"content": "你好"}), ("你好", False))
        self.assertEqual(extract_stream_delta_text({"reasoning_content": "先想一下"}), ("先想一下", True))
        self.assertEqual(extract_stream_delta_text({}), ("", False))

        metrics = compute_stream_metrics(ttft_sec=0.24, total_sec=2.24, output_tokens=120)
        self.assertAlmostEqual(metrics["ttft_ms"], 240.0)
        self.assertGreater(metrics["tps"], 50.0)
        card = format_speed_card("gemma-4-e4b", "llama-server (:8080)", metrics)
        self.assertIn("tok/s", card)

        with self.assertRaises(ValueError):
            compute_stream_metrics(ttft_sec=-0.1, total_sec=1.0, output_tokens=10)
        with self.assertRaises(ValueError):
            compute_stream_metrics(ttft_sec=0.2, total_sec=0.0, output_tokens=10)


class TestLabsCh02OfficeAndAgents(unittest.TestCase):
    """测试第 2 章实验箱：办公沙箱、零幻觉自动填表、Dry-Run 归档与 mini_toy_cli 安全边界"""

    def test_office_sandbox_archive_and_auto_excel_contract(self) -> None:
        from src.labs.ch02_office_and_agents.auto_excel_extractor import (
            export_receipts_csv,
            extract_receipt_heuristic,
            normalize_receipt_record,
            plan_messy_archive,
        )
        from src.labs.ch02_office_and_agents.init_office_sandbox import init_office_sandbox

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            created = init_office_sandbox(root)
            self.assertTrue((root / "ppt_brief.md").exists())
            self.assertTrue((root / "buggy_grade.py").exists())
            self.assertGreaterEqual(len(created["inbox_files"]), 4)

            # Dry-Run 归档预览不得改动原文件
            inbox_dir = root / "inbox_docs"
            before_files = sorted(p.name for p in inbox_dir.iterdir())
            plan = plan_messy_archive(inbox_dir)
            after_files = sorted(p.name for p in inbox_dir.iterdir())
            self.assertEqual(before_files, after_files)
            self.assertEqual(len(plan), len(before_files))

            # 缺失字段必须严格填充为“待确认”，绝不可留空或编造
            rec_missing = normalize_receipt_record(
                {"申请人": "李四", "金额": 899.5, "发票号码": "", "发生日期": None},
                source_file="02_李四耗材采购.md",
            )
            self.assertEqual(rec_missing["发票号码"], "待确认")
            self.assertEqual(rec_missing["发生日期"], "待确认")
            self.assertIn("待确认", rec_missing["审核状态备注"])

            # 启发式本地离线单据抽取与 CSV 报表导出（含合计行）
            records = [
                extract_receipt_heuristic(p.read_text(encoding="utf-8"), p.name)
                for p in sorted(inbox_dir.glob("*"))
            ]
            out_csv = root / "output" / "summary.csv"
            total_amt = export_receipts_csv(records, out_csv)
            self.assertTrue(out_csv.exists())
            self.assertGreater(total_amt, 2000.0)
            csv_text = out_csv.read_text(encoding="utf-8-sig")
            self.assertIn("待确认", csv_text)
            self.assertIn("合计", csv_text)

    def test_mini_toy_cli_sandbox_security(self) -> None:
        from src.labs.ch02_office_and_agents.mini_toy_cli import execute_sandbox_tool

        with tempfile.TemporaryDirectory() as tmp:
            box = Path(tmp)
            (box / "hello_amd.md").write_text("AMD 本地智能体已就绪", encoding="utf-8")

            listing = json.loads(execute_sandbox_tool(box, "list_sandbox_files", {}))
            self.assertIn("hello_amd.md", listing)

            content = execute_sandbox_tool(box, "read_sandbox_file", {"filename": "hello_amd.md"})
            self.assertIn("AMD 本地智能体", content)

            # 恶意路径穿越必须抛出 ValueError 安全拦截
            with self.assertRaises(ValueError):
                execute_sandbox_tool(box, "read_sandbox_file", {"filename": "../../etc/passwd"})


class TestLabsCh03AndCh04RagMcp(unittest.TestCase):
    """测试第 3 章菜谱切分/Obsidian 种子库与第 4 章 MCP 配置自动生成"""

    def test_recipe_chunking_contrast_and_obsidian_starter(self) -> None:
        from src.labs.ch03_prompt_and_rag.init_obsidian_vault import init_obsidian_vault
        from src.labs.ch03_prompt_and_rag.recipe_chunking_lab import (
            SAMPLE_RECIPES_MD,
            fixed_length_chunk,
            markdown_heading_chunk,
        )

        bad_chunks = fixed_length_chunk(SAMPLE_RECIPES_MD, chunk_size=115)
        good_chunks = markdown_heading_chunk(SAMPLE_RECIPES_MD)

        # 验证硬切导致“红烧排骨/八角/冰糖”串入西红柿炒鸡蛋卡片，而按标题语义切分完全纯净！
        self.assertIn("西红柿炒鸡蛋", bad_chunks[0])
        self.assertTrue("红烧排骨" in bad_chunks[0] or "老冰糖" in bad_chunks[0])
        self.assertIn("西红柿炒鸡蛋", good_chunks[0])
        self.assertNotIn("红烧排骨", good_chunks[0])
        self.assertNotIn("八角", good_chunks[0])

        with self.assertRaises(ValueError):
            fixed_length_chunk(SAMPLE_RECIPES_MD, chunk_size=0)

        with tempfile.TemporaryDirectory() as tmp:
            vault = Path(tmp) / "my-obsidian-vault"
            info = init_obsidian_vault(vault)
            self.assertGreaterEqual(len(info["notes"]), 4)
            quiz_path = Path(info["quiz_path"])
            self.assertTrue(quiz_path.exists())
            quiz = [json.loads(line) for line in quiz_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(quiz), 10)
            categories = [q["type"] for q in quiz]
            self.assertEqual(categories.count("single_note"), 6)
            self.assertEqual(categories.count("cross_note"), 2)
            self.assertEqual(categories.count("trap"), 2)

    def test_generate_mcp_config_stdio_and_sse(self) -> None:
        from src.labs.ch04_mcp_and_skills.generate_mcp_config import build_client_mcp_json

        with tempfile.TemporaryDirectory() as tmp:
            stdio_cfg = build_client_mcp_json(tmp, mode="stdio")
            entry = stdio_cfg["mcpServers"]["my-knowledge-vault"]
            self.assertIn("command", entry)
            self.assertNotIn("\\", entry["env"]["OBSIDIAN_VAULT_PATH"])

            sse_cfg = build_client_mcp_json(tmp, mode="sse", host="192.168.1.88", port=8765)
            self.assertEqual(
                sse_cfg["mcpServers"]["team-shared-knowledge"]["url"],
                "http://192.168.1.88:8765/sse",
            )

            with self.assertRaises(ValueError):
                build_client_mcp_json(tmp, mode="invalid_mode")


class TestLabsCh05ToCh08(unittest.TestCase):
    """测试第 5～8 章：隐私脱敏、WeClone 聚合、测试集与 YAML 配方、加速测算、作品集脚手架与案例工具"""

    def test_ch05_desensitize_weclone_and_datasets(self) -> None:
        from src.labs.ch05_chinese_finetune.prepare_office_sft import (
            desensitize_cn_text,
            merge_chat_bursts,
        )
        from src.main_assistant_pkg import load_eval_zh

        raw = "请联系助教张伟 13812345678，身份证 11010119990101123X，邮箱 zhang@univ.edu.cn，周五17:00截止！"
        cleaned = desensitize_cn_text(raw)
        self.assertNotIn("13812345678", cleaned)
        self.assertNotIn("11010119990101123X", cleaned)
        self.assertNotIn("zhang@univ.edu.cn", cleaned)
        self.assertIn("周五17:00", cleaned)

        # WeClone 连发短消息 60 秒窗口聚合测试
        chat = [
            {"sender": "A", "timestamp": 100, "text": "周末干嘛去"},
            {"sender": "B", "timestamp": 110, "text": "不知道诶"},
            {"sender": "B", "timestamp": 125, "text": "最近累瘫了"},
            {"sender": "B", "timestamp": 140, "text": "要不去吃火锅？"},
            {"sender": "B", "timestamp": 300, "text": "刚看了眼那家店排队挺长"},
        ]
        merged = merge_chat_bursts(chat, window_sec=60)
        self.assertEqual(len(merged), 3)
        self.assertEqual(merged[1]["text"], "不知道诶，最近累瘫了，要不去吃火锅？")
        self.assertEqual(merge_chat_bursts([], window_sec=60), [])

        # 校验内置 20 题独立测试集与 YAML 配置文件真实存在且兼容第 5 章评测器
        ch05_dir = REPO_ROOT / "src/labs/ch05_chinese_finetune"
        testset_path = ch05_dir / "data/office_json_test.jsonl"
        self.assertTrue(testset_path.exists(), "缺少内置中文通知独立测试集 office_json_test.jsonl")
        rows = [json.loads(line) for line in testset_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        self.assertGreaterEqual(len(rows), 20)
        ev = load_eval_zh()
        sample_score = ev.evaluate_json_sample(json.dumps(rows[0]["gold"], ensure_ascii=False), rows[0]["gold"])
        self.assertTrue(sample_score["json_valid"])
        self.assertAlmostEqual(sample_score["field_accuracy"], 1.0)

        for yaml_name in (
            "gemma4_e4b_office_lora_sft.yaml",
            "qwen35_9b_office_lora_sft.yaml",
            "qwen35_9b_lora_merge.yaml",
        ):
            yp = ch05_dir / "configs" / yaml_name
            self.assertTrue(yp.exists(), f"缺少微调 YAML 配方: {yp}")
            self.assertIn("finetuning_type: lora", yp.read_text(encoding="utf-8"))

    def test_ch06_to_ch08_speed_portfolio_and_cases(self) -> None:
        from src.labs.ch06_quant_and_speed.prefix_cache_ttft_bench import (
            summarize_prefix_cache_gain,
        )
        from src.labs.ch07_portfolio_scaffold.scaffold_portfolio import (
            create_portfolio_scaffold,
        )
        from src.labs.ch08_fun_cases_kit.case08_notes_to_podcast import (
            parse_podcast_dialogue,
        )
        from src.labs.ch08_fun_cases_kit.case09_offline_minutes import (
            format_whisper_segments,
        )

        gain = summarize_prefix_cache_gain(cold_ttft_ms=6400.0, warm_ttft_ms=360.0)
        self.assertGreater(gain["speedup_x"], 15.0)
        self.assertGreater(gain["reduction_pct"], 90.0)
        with self.assertRaises(ValueError):
            summarize_prefix_cache_gain(cold_ttft_ms=0.0, warm_ttft_ms=200.0)

        # 第 7 章五件套脚手架测试
        with tempfile.TemporaryDirectory() as tmp:
            p_dir = Path(tmp) / "amd-local-ai-assistant"
            files = create_portfolio_scaffold(p_dir, author_gpu="AMD Radeon RX 7800 XT 16G")
            self.assertGreaterEqual(len(files), 6)
            self.assertTrue((p_dir / "README.md").exists())
            self.assertTrue((p_dir / "04_eval_and_benchmarks/BENCHMARK_REPORT.md").exists())
            self.assertTrue((p_dir / "CONTRIBUTING_NOTES.md").exists())
            gitignore = (p_dir / ".gitignore").read_text(encoding="utf-8")
            self.assertIn(".env", gitignore)
            self.assertIn("*.gguf", gitignore)

        # 第 8 章播客 JSON 解析与会议转写格式化测试
        raw_pod = '```json\n[{"speaker": "阿杰", "text": "什么是LoRA？"}, {"speaker": "小琳", "text": "就像透明便利贴！"}]\n```'
        parsed = parse_podcast_dialogue(raw_pod)
        self.assertEqual(len(parsed), 2)
        self.assertEqual(parsed[0]["speaker"], "阿杰")
        with self.assertRaises(ValueError):
            parse_podcast_dialogue("这不是合法的JSON数组")

        transcript = format_whisper_segments(
            [{"start": 0.0, "end": 3.5, "text": " 大家好，今天讨论实验进度 "}]
        )
        self.assertIn("[0.0s - 3.5s] 大家好，今天讨论实验进度", transcript)
        self.assertEqual(format_whisper_segments([]), "")


if __name__ == "__main__":
    unittest.main()
