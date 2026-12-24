"""scripts/summarize_harness_runs.py の数え方と、集計が前提にする再開時の記録の残り方を確かめる。"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from localbench.codebench.runner import server_log_path, set_aside_cancelled_trials

_SPEC = importlib.util.spec_from_file_location(
    "summarize_harness_runs", Path(__file__).resolve().parents[1] / "scripts" / "summarize_harness_runs.py"
)
summary = importlib.util.module_from_spec(_SPEC)
# dataclass が型の注釈を解決するときに、自分の module を sys.modules から探す
sys.modules[_SPEC.name] = summary
_SPEC.loader.exec_module(summary)

# 実際のログの書式。task 40 は入力 1,000 のうち 300 だけを新しく処理して 100 を生成し、task 50 は途中で切れた
_LOG = """\
0.30.6 I slot print_timing: id  0 | task 40 | prompt processing, n_tokens =    900, progress = 0.92, t =   0.10 s
0.32.1 I slot print_timing: id  0 | task 40 | prompt eval time =     200.00 ms /   300 tokens (    0.82 ms per token)
0.32.1 I slot print_timing: id  0 | task 40 |        eval time =     500.00 ms /   100 tokens (    6.25 ms per token)
0.32.1 I slot print_timing: id  0 | task 40 |       total time =     700.00 ms /   400 tokens
0.32.1 I slot print_timing: id  0 | task 40 | draft acceptance = 0.50000 (   40 accepted /    80 generated), mean = 9
0.32.1 I slot      release: id  0 | task 40 | stop processing: n_tokens = 1099, truncated = 0
0.40.0 I slot      release: id  0 | task 50 | stop processing: n_tokens = 2000, truncated = 0
"""


def _step(content: str, extra: dict | None = None) -> dict:
    """ツールを1回呼んで content を受け取った、軌跡の1ステップを作る。"""
    call = {"tool_call_id": "c", "function_name": "f", "arguments": {}}
    return {"source": "agent", "tool_calls": [call], "observation": {"results": [{"content": content, "extra": extra}]}}


def test_read_server_log_counts_cache_and_speed_without_aborted_requests():
    totals = summary.ServerTotals()
    summary.read_server_log(_LOG.splitlines(), totals)
    assert (totals.requests, totals.aborted, totals.max_context) == (1, 1, 2000)
    assert (totals.prompt_tokens, totals.new_prompt_tokens, totals.output_tokens) == (1000, 300, 100)
    assert (totals.prompt_ms, totals.output_ms) == (200.0, 500.0)
    assert (totals.draft_accepted, totals.draft_generated) == (40, 80)


@pytest.mark.parametrize(
    ("harness", "ok", "failed"),
    [
        (
            "codex",
            # コマンドの出力に終了コードらしい文字列があっても、失敗とは数えない
            ["Chunk ID: a\nWall time: 0.1 seconds\nProcess exited with code 0\nOutput:\nProcess exited with code 1\n"],
            [
                "Chunk ID: a\nWall time: 0.1 seconds\nProcess exited with code 1\nOutput:\n",
                "Wall time: 0.0 seconds\nOutput:\nExit code: 1\nWall time: 0 seconds\nOutput:\n",
                "unsupported call: view_image",
            ],
        ),
        (
            "mini-swe-agent",
            ['{\n  "returncode": 0,\n  "output": "\\"returncode\\": 1"\n}', "Your previous response reached"],
            ['{\n  "returncode": 127,\n  "output": ""\n}'],
        ),
    ],
)
def test_count_failed_calls_reads_exit_codes(harness: str, ok: list[str], failed: list[str]):
    trajectory = {"steps": [_step(text) for text in ok + failed]}
    assert summary.count_failed_calls(trajectory, harness) == len(failed)


def test_count_failed_calls_uses_claude_code_error_flag():
    steps = [_step("x", {"tool_result_is_error": True}), _step("x", {"tool_result_is_error": False}), _step("x")]
    assert summary.count_failed_calls({"steps": steps}, "claude-code") == 1


def test_resume_sets_aside_only_cancelled_trials(tmp_path: Path):
    job = tmp_path / "job"
    # 時間切れは正式な不合格なので残し、中断で打ち切られた課題だけを測り直す
    for name, exception in (("a", None), ("b", "CancelledError"), ("c", "AgentTimeoutError")):
        (job / name).mkdir(parents=True)
        info = {"exception_type": exception} if exception else None
        (job / name / "result.json").write_text(json.dumps({"exception_info": info}), encoding="utf-8")
    assert set_aside_cancelled_trials(job) == [tmp_path / "_interrupted" / "job" / "b"]
    assert sorted(p.name for p in job.iterdir()) == ["a", "c"]


def test_load_run_adds_logs_of_resumed_run(tmp_path: Path):
    job = tmp_path / "r1__w__s__codex__b"
    trial = job / "t1"
    (trial / "agent").mkdir(parents=True)
    result = {
        "task_name": "org/t1",
        "trial_name": "t1",
        "agent_result": {"n_input_tokens": 10, "n_output_tokens": 2},
        "verifier_result": {"rewards": {"reward": 1.0}},
    }
    (trial / "result.json").write_text(json.dumps(result), encoding="utf-8")
    (trial / "agent" / "trajectory.json").write_text(json.dumps({"steps": [_step("unsupported call: x")]}))
    logs = tmp_path / "_logs"
    logs.mkdir()
    # 再開した実行は、中断前のログを上書きせず番号付きの名前になる
    for name in ("r1-llama-server.log", "r1-llama-server-2.log"):
        assert server_log_path(logs, "r1").name == name
        (logs / name).write_text(_LOG, encoding="utf-8")

    run = summary.load_run(job)
    assert (run.harness, run.bench, run.failed_calls) == ("codex", "b", 1)
    assert run.server.requests == 2
    assert "| t1 | 合格 不明 0k/0k |" in summary.task_table([run])

    # 同じ run_id に別のハーネスがあると、ログを分けられないので使わない
    (tmp_path / "r1__w__s__claude-code__b").mkdir()
    assert summary.load_run(job).server is None
