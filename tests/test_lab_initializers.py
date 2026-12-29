"""重跑第 2、3、7 章的初始化脚本时，保留练习成果并补齐缺失的模板。"""

import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.labs.ch02_office_and_agents.init_office_sandbox import init_office_sandbox
from src.labs.ch03_prompt_and_rag.init_obsidian_vault import init_obsidian_vault
from src.labs.ch07_portfolio_scaffold.scaffold_portfolio import create_portfolio_scaffold


class TestLabInitializers(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()

    def test_office_preserves_fixed_script_and_receipts(self):
        first = init_office_sandbox(self.root)
        script = self.root / "buggy_grade.py"
        receipt, missing = map(Path, first["inbox_files"][:2])
        script.write_bytes(b"# fixed\n")
        receipt.write_bytes(b"")
        original = missing.read_bytes()
        missing.unlink()

        created = init_office_sandbox(self.root)
        self.assertEqual(script.read_bytes(), b"# fixed\n")
        self.assertEqual(receipt.read_bytes(), b"")
        self.assertEqual(missing.read_bytes(), original)
        self.assertEqual(created, {"root_files": [], "inbox_files": [str(missing)]})

    def test_vault_preserves_notes_and_quiz(self):
        first = init_obsidian_vault(self.root)
        note, missing = map(Path, first["notes"][:2])
        quiz = Path(first["quiz_path"])
        note.write_bytes(b"my notes\n")
        quiz.write_bytes(b'{"id":"extra"}\n')
        missing.unlink()

        created = init_obsidian_vault(self.root)
        self.assertEqual(note.read_bytes(), b"my notes\n")
        self.assertEqual(quiz.read_bytes(), b'{"id":"extra"}\n')
        self.assertEqual(created["quiz_path"], str(quiz))
        self.assertEqual(created["notes"], [str(missing)])
        self.assertTrue(missing.is_file())

    def test_portfolio_preserves_report_and_ignore_rules(self):
        create_portfolio_scaffold(self.root)
        report = self.root / "04_eval_and_benchmarks/BENCHMARK_REPORT.md"
        ignore = self.root / ".gitignore"
        report.write_bytes(b"measured results\n")
        ignore.write_bytes(b"private/\n")
        missing = self.root / "README.md"
        missing.unlink()

        created = create_portfolio_scaffold(self.root, author_gpu="GPU B")
        self.assertEqual(report.read_bytes(), b"measured results\n")
        self.assertEqual(ignore.read_bytes(), b"private/\n")
        self.assertEqual(created, [str(missing)])
        self.assertIn("GPU B", missing.read_text(encoding="utf-8"))
        self.assertEqual(create_portfolio_scaffold(self.root), [])

    def test_directory_in_place_of_file_is_an_error(self):
        (self.root / "buggy_grade.py").mkdir()
        with self.assertRaises(OSError):
            init_office_sandbox(self.root)


if __name__ == "__main__":
    unittest.main()
