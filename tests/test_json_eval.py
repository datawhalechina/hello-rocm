"""第 5.4 节评测应分别衡量直接解析、容错提取和字段匹配。"""

import io
import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.main_assistant_pkg import load_eval_zh


class TestJsonEval(unittest.TestCase):
    def setUp(self):
        self.ev = load_eval_zh()
        self.gold = {"事项": "提交报告", "负责人": "待确认"}
        self.answer = json.dumps(self.gold, ensure_ascii=False)

    def test_raw_object_takes_priority_over_fences_in_a_value(self):
        gold = {"事项": "示例 ```json {} ```"}
        reply = "\t" + json.dumps(gold, ensure_ascii=False) + "\r\n"
        score = self.ev.evaluate_json_sample(reply, gold)
        self.assertTrue(score["raw_json_valid"])
        self.assertTrue(score["json_valid"])
        self.assertEqual(score["field_accuracy"], 1.0)

    def test_wrapped_answers_are_only_extractable(self):
        for reply in (
            f"提取结果如下\n```json\n{self.answer}\n```",
            f"答：{self.answer}。",
            f"[结果] {self.answer}",
            f"提取结果：{self.answer}（参见[1]）",
        ):
            with self.subTest(reply=reply):
                score = self.ev.evaluate_json_sample(reply, self.gold)
                self.assertFalse(score["raw_json_valid"])
                self.assertTrue(score["json_valid"])
                self.assertEqual(score["field_accuracy"], 1.0)
                self.assertEqual(self.ev.extract_json_object(reply), self.gold)

    def test_non_objects_and_invalid_answers_get_no_credit(self):
        for reply in (
            f"[{self.answer}]",
            f"```json\n[{self.answer}]\n```",
            f"答：[0, {self.answer}]",
            '"{}"',
            self.answer[:-1],
            '{"a":NaN}',
            '```json\n{"a":Infinity}\n```',
            "",
            None,
            [{"type": "text"}],
        ):
            with self.subTest(reply=reply):
                self.assertIsNone(self.ev.extract_json_object(reply))
                score = self.ev.evaluate_json_sample(reply, self.gold)
                self.assertFalse(score["raw_json_valid"])
                self.assertFalse(score["json_valid"])
                self.assertEqual(score["field_accuracy"], 0.0)

    def test_missing_fields_count_as_incorrect(self):
        score = self.ev.evaluate_json_sample('{"事项":"提交报告"}', self.gold)
        self.assertEqual(score["field_accuracy"], 0.5)
        self.assertEqual(self.ev.evaluate_json_sample("{}", {"负责人": ""})["field_accuracy"], 0.0)

    def test_cli_uses_all_samples_as_denominator(self):
        replies = [self.answer, f"```json\n{self.answer}\n```", '{"事项":"提交报告"}', "无法回答"]
        samples = [{"prompt": str(i), "gold": self.gold} for i in range(len(replies))]
        output = io.StringIO()
        with (
            patch.object(sys, "argv", ["eval_before_after_zh.py"]),
            patch.object(self.ev, "BUILTIN_DEMO_TESTSET", samples),
            patch.object(self.ev, "call_local_openai", side_effect=replies),
            redirect_stdout(output),
        ):
            self.ev.main()
        self.assertEqual(output.getvalue().splitlines(), [
            "评测样本数: 4",
            "原文 JSON 对象合法率: 50.0%",
            "清洗后可提取率: 75.0%",
            "关键字段准确率: 62.5%",
        ])

    def test_empty_testset_does_not_report_a_score(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "empty.jsonl"
            path.write_text("\n  \n", encoding="utf-8")
            with (
                patch.object(sys, "argv", ["eval_before_after_zh.py", "--testset", str(path)]),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as err,
            ):
                self.ev.main()
            self.assertEqual(err.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
