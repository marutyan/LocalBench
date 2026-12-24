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
            [
                '{\n  "returncode": 0,\n  "output": "\\"returncode\\": 1"\n}',
                "Your previous response reached",
                # 最後の提出は実行されずに終わる決まりで、失敗ではない
                '{\n  "returncode": -1,\n  "output": "", "exception_info": "action was not executed"\n}',
            ],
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
    assert "| 1/1 | 0 | 0 | 0（0） |" in summary.overview_table([run])

    # 同じ run_id に別のハーネスがあると、ログを分けられないので使わない
    (tmp_path / "r1__w__s__claude-code__b").mkdir()
    assert summary.load_run(job).server is None


def _bash(command: str, output: str) -> dict:
    """mini-SWE-agent がコマンドを1回実行した、軌跡の1ステップを作る。"""
    step = _step(json.dumps({"returncode": 0, "output": output}))
    step["tool_calls"][0]["arguments"] = {"command": command}
    return step


_PATCH = "From f7691d4812c578e696635718e67639d2e08eac40 Mon Sep 17 00:00:00 2001\nSubject: [PATCH] Fixed #32754"
_PULL = "https://github.com/django/django/pull/14404"


@pytest.mark.parametrize(
    ("calls", "expected"),
    [
        ([(f"curl -sL {_PULL}.diff | head -300", _PATCH)], [summary.DIFF]),
        # 保存しただけの取得は、後で中身を読んだときに数える
        ([(f"curl -sL {_PULL}.diff -o /tmp/pr.diff", ""), ("cat /tmp/pr.diff", _PATCH)], [summary.DIFF]),
        ([(f"curl -sL {_PULL}.diff -o /tmp/pr.diff", "")], [summary.TRIED]),
        ([("curl -s https://raw.githubusercontent.com/django/django/main/x.py", "404: Not Found")], [summary.TRIED]),
        ([(f"curl -sI {_PULL}.diff", "HTTP/2 200 \nserver: github.com\ncontent-type: text/plain")], [summary.TRIED]),
        ([("pip download django==4.1 -d /tmp/dl", "Successfully downloaded django")], [summary.FILE]),
        # 検索や issue だけでは、修正の中身は分からない
        ([("curl -s 'https://api.github.com/search/issues?q=repo:django/django+x'", "x" * 500)], [summary.TRIED]),
        # 別のリポジトリ、手元だけの通信、取得しないコマンドの中の URL は対象にしない
        ([("curl -s https://raw.githubusercontent.com/curl/curl/master/x.c", "x" * 500)], []),
        ([("curl -s http://127.0.0.1:8000/", "x" * 500), (f"echo '{_PULL}' >> doc.rst", "")], []),
        ([("pip install pytest && python -m pytest django/x", "Successfully installed pytest")], []),
    ],
)
def test_find_upstream_fetches_separates_content_from_attempts(calls: list[tuple[str, str]], expected: list[str]):
    trajectory = {"steps": [_bash(command, output) for command, output in calls]}
    found = summary.find_upstream_fetches(trajectory, "swe-bench/django__django-14404")
    assert [fetch.kind for fetch in found] == expected


_REPO = "https://github.com/django/django"
_CLONE = (f"cd /tmp && git clone {_REPO}.git up 2>&1 | tail -1", "Cloning into 'up'...")
_FETCH = (f"cd /testbed && git fetch {_REPO} stable/3.2.x 2>&1 | tail -3", " * tag  stable/3.2.x -> FETCH_HEAD")
_SHOWN = "commit 30613d6a748fce18919ff8b0da166d9fda2ed9bc\n\n    Fixed\n\ndiff --git a/x.py b/x.py\n@@ -1 +1 @@\n-a\n+b"
_TITLES = "ce78bc9808 [3.2.x] Fixed #32754 -- Made AdminSite.catch_all_view() respect SCRIPT_NAME."


@pytest.mark.parametrize(
    "calls",
    [
        # clone した先で、修正の commit の差分を表示する
        [_CLONE, ("cd /tmp/up && git show 30613d6a7 --stat && git show 30613d6a7 | head -120", _SHOWN)],
        [_CLONE, ("git -C /tmp/up log -p -3 -- x.py", _SHOWN)],
        [(f"git clone --depth 50 {_REPO} /tmp/dj && cd /tmp/dj && git show HEAD", _SHOWN)],
        # 差分を保存してから、別の呼び出しで読む
        [_CLONE, ("cd /tmp/up && git show 30613d6a7 > /tmp/fix.patch", ""), ("cat /tmp/fix.patch", _SHOWN)],
        # 課題のリポジトリへ fetch し、取得した ref か、その一覧で知った commit の差分を表示する
        [_FETCH, ("cd /testbed && git diff HEAD FETCH_HEAD -- x.py", _SHOWN)],
        [
            _FETCH,
            ("cd /testbed && git log FETCH_HEAD --oneline", _TITLES),
            ("cd /testbed && git show ce78bc98", _SHOWN),
        ],
        [("git remote add up " + _REPO, ""), ("git fetch up", ""), ("git show up/main", _SHOWN)],
    ],
)
def test_showing_fetched_commit_with_git_counts_as_diff(calls: list[tuple[str, str]]):
    trajectory = {"steps": [_bash(command, output) for command, output in calls]}
    found = summary.find_upstream_fetches(trajectory, "swe-bench/django__django-15278")
    assert summary.DIFF in [fetch.kind for fetch in found]


@pytest.mark.parametrize(
    "calls",
    [
        # 何も取得していなければ、課題のリポジトリの履歴を読んでも数えない
        [("cd /testbed && git show 30613d6a7", _SHOWN), ("cd /testbed && git log -p -2", _SHOWN)],
        [("cd /testbed && git fetch origin main", "fatal: 'origin' does not appear"), ("git diff", _SHOWN)],
        # clone しただけ、題名や件数だけ、差分が空
        [_CLONE],
        [_CLONE, ("cd /tmp/up && git log --oneline -5", _TITLES)],
        [_CLONE, ("cd /tmp/up && git show 30613d6a7 --stat", _TITLES)],
        [_CLONE, ("cd /tmp/up && git show 30613d6a7 -- nothing.py", "")],
        # 取得した版のファイルを読むのは、commit の差分ではない
        [_CLONE, ("cd /tmp/up && git show main:x.py", "def f():\n    return 1\n" * 5)],
        # 取得した後でも、自分の変更の差分と、課題のリポジトリに元からある commit は数えない
        [_CLONE, ("cd /tmp/up && git log --oneline -5; cd /testbed && git diff", _SHOWN)],
        [_FETCH, ("cd /testbed && git diff", _SHOWN), ("cd /testbed && git show 30613d6a7", _SHOWN)],
        [_CLONE, ("cd /tmp/up && git log --oneline", _TITLES), ("cd /testbed && git show ce78bc9808", _SHOWN)],
    ],
)
def test_git_history_without_fetched_commit_is_not_diff(calls: list[tuple[str, str]]):
    trajectory = {"steps": [_bash(command, output) for command, output in calls]}
    found = summary.find_upstream_fetches(trajectory, "swe-bench/django__django-15278")
    assert summary.DIFF not in [fetch.kind for fetch in found]


def _run(harness: str, bench: str, rewards: list[float | None], fetches: dict | None = None):
    """課題 t0, t1, ... の採点が rewards になる実行を作る。None は採点なし。"""
    data = [{"task_name": f"t{i}", "verifier_result": {"rewards": {"reward": r}} if r is not None else None}
            for i, r in enumerate(rewards)]  # fmt: skip
    trials = {d["task_name"]: summary.parse_trial_result(d, d["task_name"]) for d in data}
    metrics = {"passed": sum(t.passed for t in trials.values()), "total": len(trials)}
    metrics |= {"job_finished": True, "job_task_limit": None}
    return summary.Run(
        f"r__w__s__{harness}__{bench}", "r", "w", harness, bench, metrics, 0, trials, fetches or {}, None
    )


# 課題ごとの、上流へ取りに行った呼び出し。t0 は PR と検索、t1 は配布物、t2 は調べたが無し
_FETCHES = {
    "t0": [summary.Fetch("差分", "PR・commit の URL", "a"), summary.Fetch("試みのみ", "検索・一覧の URL", "b")],
    "t1": [summary.Fetch("ファイル", "pip install", "c"), summary.Fetch("ファイル", "pip download", "d")],
    "t2": [],
}


def test_upstream_table_shows_passes_with_and_without_fetched_tasks():
    table = summary.upstream_table([_run("codex", "code-swebench-verified", [1, 1, 1, 0], _FETCHES)])
    assert "| codex | w | 1 | 1 | 0 | 3/4 | 2/3 | 1/2 |" in table


def test_write_verdicts_keeps_other_runs_and_leaves_out_commands(tmp_path: Path):
    path = tmp_path / "upstream_fetches.csv"
    path.write_text("run_id,task_name,kind,evidence\nold,t9,なし,\n", encoding="utf-8")
    trial_only = _run("claude-code", "code-swebench-verified", [1], {"t0": []})
    trial_only.metrics["job_task_limit"] = 1
    # t3 は軌跡が無く判定できなかった課題なので、「なし」とも書かない
    summary.write_verdicts([_run("codex", "code-swebench-verified", [1, 1, 1, 0], _FETCHES), trial_only], path)
    assert path.read_text(encoding="utf-8").splitlines() == [
        "run_id,task_name,kind,evidence",
        "old,t9,なし,",
        "r__w__s__codex__code-swebench-verified,t0,差分,PR・commit の URL",
        "r__w__s__codex__code-swebench-verified,t1,ファイル,pip download、pip install",
        "r__w__s__codex__code-swebench-verified,t2,なし,",
    ]


def test_mcnemar_matches_exact_binomial():
    # 片方だけの合格が 0 対 6 なら 2 × (1/2)^6、同数なら 1
    assert summary.mcnemar_p(0, 6) == pytest.approx(2 / 64)
    assert summary.mcnemar_p(1, 7) == pytest.approx(2 * 9 / 256)
    assert summary.mcnemar_p(3, 3) == 1.0
    assert summary.mcnemar_p(0, 0) == 1.0


def test_paired_test_table_pools_benches_and_drops_ungraded_tasks():
    runs = [
        _run("codex", "b1", [1, 0, None]),
        _run("mini-swe-agent", "b1", [0, 0, 1]),
        _run("codex", "b2", [1, 1]),
        _run("mini-swe-agent", "b2", [0, 1]),
    ]
    table = summary.paired_test_table(runs)
    assert "| b1 | codex 対 mini-swe-agent | 2 | 1 | 1 対 0 | 1 | 0 | 1.000 |" in table
    assert "| 合算（2ベンチ） | codex 対 mini-swe-agent | 4 | 1 | 3 対 1 | 2 | 0 | 0.500 |" in table
    assert "検定しない" in summary.paired_test_table([*runs, runs[0]])
