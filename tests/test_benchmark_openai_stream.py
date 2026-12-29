"""离线回放 OpenAI 兼容流，测速结果不应随文本分块而改变。"""

import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.labs.ch01_env_and_engines import benchmark_openai_stream as bench


def chunk(**delta):
    return {"choices": [{"delta": delta}], "usage": None}


class TestStreamBenchmark(unittest.TestCase):
    def replay(self, events, *, done=True, **kwargs):
        lines = [f"data: {json.dumps(event)}\n\n" for event in events]
        if done:
            lines.append("data: [DONE]\n\n")
        with (
            patch.object(bench.urllib.request, "urlopen", return_value=io.BytesIO("".join(lines).encode())) as post,
            patch.object(bench.time, "perf_counter", side_effect=[0, 1, 3]),
            redirect_stdout(io.StringIO()) as output,
        ):
            metrics = bench.run_live_stream_benchmark("http://localhost/v1", "test", "hello", **kwargs)
        post.assert_called_once()
        self.request = json.loads(post.call_args.args[0].data)
        self.output = output.getvalue()
        return metrics

    def test_same_usage_same_rate_regardless_of_chunking(self):
        usage = {"choices": [], "usage": {"completion_tokens": 6, "total_tokens": 22}}
        for pieces in [["A B C"], ["A", " B", " C"]]:
            with self.subTest(pieces=pieces):
                metrics = self.replay([chunk(content=p) for p in pieces] + [usage])
                self.assertTrue(self.request["stream_options"]["include_usage"])
                self.assertEqual(self.output.strip(), "A B C")
                self.assertEqual(metrics, {"ttft_ms": 1000, "total_sec": 3, "output_tokens": 6, "tps": 2})
                self.assertIn("2.00 tok/s", bench.format_speed_card("test", "local", metrics))

    def test_use_last_cumulative_count_also_with_nonempty_choices(self):
        first = dict(chunk(content="A"), usage={"completion_tokens": 1})
        last = dict(chunk(content="B"), usage={"completion_tokens": 3})
        metrics = self.replay([first, last])
        self.assertEqual(metrics["output_tokens"], 3)
        self.assertEqual(metrics["tps"], 1)
        self.assertIsNone(self.replay([first, chunk(content="B")])["tps"])

    def test_no_token_estimate_from_text_or_missing_usage(self):
        for usage in [None, {"total_tokens": 10}, {"completion_tokens": -1}, {"completion_tokens": True}]:
            with self.subTest(usage=usage):
                metrics = self.replay([dict(chunk(content="你好"), usage=usage)])
                self.assertEqual(metrics["ttft_ms"], 1000)
                self.assertEqual(metrics["total_sec"], 3)
                self.assertIsNone(metrics["output_tokens"])
                self.assertIsNone(metrics["tps"])
                self.assertNotIn("tok/s", bench.format_speed_card("test", "local", metrics))

    def test_legacy_server_can_omit_stream_options(self):
        metrics = self.replay([chunk(content="A")], request_usage=False)
        self.assertNotIn("stream_options", self.request)
        self.assertIsNone(metrics["tps"])

    def test_reasoning_counts_for_ttft_without_printing_it(self):
        for key in ("reasoning_content", "reasoning"):
            with self.subTest(key=key):
                metrics = self.replay([chunk(role="assistant"), chunk(**{key: "推理过程"})])
                self.assertEqual(metrics["ttft_ms"], 1000)
                self.assertIn("思考中", self.output)
                self.assertNotIn("推理过程", self.output)

    def test_empty_or_failed_stream_cannot_produce_a_speed_card(self):
        partial = chunk(content="A")
        for events in [
            [],
            [chunk(role="assistant")],
            [partial, {"error": {"message": "failed"}}],
            [partial, {"choices": [{"delta": {}, "finish_reason": "error"}]}],
        ]:
            with self.subTest(events=events), self.assertRaises(ValueError):
                self.replay(events)

    def test_require_done_or_a_finish_reason_before_reporting_usage(self):
        partial = dict(chunk(content="A"), usage={"completion_tokens": 4})
        with self.assertRaises(ValueError):
            self.replay([partial], done=False)
        stop = {"choices": [{"finish_reason": "stop", "delta": None}]}
        self.assertEqual(self.replay([partial, stop], done=False)["output_tokens"], 4)


if __name__ == "__main__":
    unittest.main()
