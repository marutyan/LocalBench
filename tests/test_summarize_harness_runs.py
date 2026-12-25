"""scripts/summarize_harness_runs.py の数え方と、集計が前提にする再開時の記録の残り方を確かめる。"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from localbench.codebench.harness_log import HarnessLog, read_harness_log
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


def _pi_reply(stop: str, *texts: str) -> dict:
    """Pi の標準出力の、応答1つの終わりの行を作る。"""
    content = [{"type": "thinking", "thinking": "t"}, *({"type": "text", "text": text} for text in texts)]
    return {"type": "message_end", "message": {"role": "assistant", "stopReason": stop, "content": content}}


def _pi_result(text: str, is_error: bool, tool: str = "bash") -> dict:
    """Pi の標準出力の、ツールの結果1つの行を作る。"""
    content = [{"type": "text", "text": text}]
    return {
        "type": "message_end",
        "message": {"role": "toolResult", "toolName": tool, "content": content, "isError": is_error},
    }


def _oc_step(reason: str | None, *parts: dict) -> list[dict]:
    """OpenCode の標準出力の、応答1つ分の行を作る。reason が None なら、終わりの行が無いまま切れた応答。"""
    events = [{"type": "step_start", "part": {}}]
    events += [{"type": "tool_use" if "tool" in part else "text", "part": part} for part in parts]
    return events + ([{"type": "step_finish", "part": {"reason": reason}}] if reason else [])


_SETTLED = {"type": "agent_settled", "aborted": False}


# 模擬の推論サーバにつないだ Pi 1.10.0 と OpenCode 1.19.6 が実際に書いた行と同じ形
@pytest.mark.parametrize(
    ("harness", "events", "end"),
    [
        ("pi", [_pi_reply("toolUse"), _pi_reply("stop", "done"), _SETTLED], "通常"),
        ("pi", [_pi_reply("toolUse", "note"), _pi_reply("stop"), _SETTLED], "空の応答"),
        ("pi", [_pi_reply("length", "part"), _SETTLED], "出力上限"),
        ("pi", [_pi_reply("error"), _SETTLED], "その他のエラー"),
        ("pi", [_pi_reply("stop", "done")], "打ち切り"),
        ("opencode", [*_oc_step("tool-calls"), *_oc_step("stop", {"text": "done"})], "通常"),
        ("opencode", [*_oc_step("tool-calls", {"text": "note"}), *_oc_step("stop")], "空の応答"),
        ("opencode", _oc_step("length"), "出力上限"),
        ("opencode", [*_oc_step("tool-calls"), {"type": "error", "error": {}}], "その他のエラー"),
        ("opencode", [*_oc_step("stop", {"text": "x"}), *_oc_step(None)], "打ち切り"),
    ],
)
def test_read_harness_log_tells_how_the_task_ended(tmp_path: Path, harness: str, events: list[dict], end: str):
    lines = ["plain text", *(json.dumps(event) for event in events), '{"type": "cut']
    (tmp_path / f"{harness}.txt").write_text("\n".join(lines), encoding="utf-8")
    assert read_harness_log(tmp_path, harness).end == end


def test_read_harness_log_separates_malformed_calls_from_failed_commands(tmp_path: Path):
    pi = [
        _pi_result('Invalid arguments for tool "bash": Unterminated string in JSON at position 21', True),
        _pi_result('Validation failed for tool "bash":\n  - command: missing', True),
        _pi_result('Tool call "bash" was not executed: the response hit the output token limit', True),
        _pi_result("Tool nosuch not found", True, "nosuch"),
        _pi_result("(no output)\n\nCommand exited with code 3", True),
        _pi_result("Tool call x\n", False),
    ]
    error = "The bash tool was called with invalid arguments: SchemaError(Missing key"
    opencode = _oc_step(
        "tool-calls",
        {"tool": "invalid", "state": {"status": "completed", "input": {"tool": "bash"}}},
        {"tool": "bash", "state": {"status": "error", "error": error}},
        {"tool": "read", "state": {"status": "error", "error": "File not found: /x"}},
        {"tool": "bash", "state": {"status": "completed", "metadata": {"exit": 3}}},
        {"tool": "bash", "state": {"status": "completed", "metadata": {"exit": None}}},
        {"tool": "bash", "state": {"status": "completed", "metadata": {"exit": 0}}},
        {"tool": "edit", "state": {"status": "completed", "metadata": {}}},
    )
    for name, events in (("pi", pi), ("opencode", opencode)):
        (tmp_path / f"{name}.txt").write_text("\n".join(map(json.dumps, events)), encoding="utf-8")
    logs = [read_harness_log(tmp_path, name) for name in ("pi", "opencode")]
    assert [(log.malformed, log.failed) for log in logs] == [(4, 1), (2, 3)]
    # 記録が無い課題と、終わり方を読めないハーネス
    assert read_harness_log(tmp_path / "none", "pi") is None
    assert read_harness_log(tmp_path, "codex") is None


def test_ends_table_counts_endings_and_marks_missing_logs():
    run = _run("pi", "b", [1, 0, 0, 0])
    run.harness_logs = {
        "t0": HarnessLog("通常", 2, 1),
        "t1": HarnessLog("空の応答"),
        "t2": HarnessLog("打ち切り", 0, 3, cut_replies=2, subagents=1),
    }
    assert "| pi | 1 | 1 | 0 | 0 | 0 | 0 | 1 | 1 | 2 | 4 | 2 | 1 |" in summary.ends_table([run])


def test_load_run_judges_fetches_and_endings_of_the_ten_task_bench(tmp_path: Path):
    trial = tmp_path / "r1__w__s__opencode__code-swebench-verified-h10" / "t1"
    (trial / "agent").mkdir(parents=True)
    result = {"task_name": "swe-bench/django__django-1", "trial_name": "t1", "verifier_result": None}
    (trial / "result.json").write_text(json.dumps(result), encoding="utf-8")
    url = "https://github.com/django/django/pull/1.diff"
    step = _step("diff --git a/x b/x\n+    fixed line of the upstream patch, long enough\n")
    step["tool_calls"][0]["arguments"] = {"command": f"curl -sL {url}", "description": "d"}
    (trial / "agent" / "trajectory.json").write_text(json.dumps({"steps": [step]}), encoding="utf-8")
    failed = {"tool": "bash", "state": {"status": "completed", "metadata": {"exit": 1}}}
    events = _oc_step("length", failed)
    (trial / "agent" / "opencode.txt").write_text("\n".join(map(json.dumps, events)), encoding="utf-8")
    run = summary.load_run(trial.parent)
    assert run.fetched("swe-bench/django__django-1") == "差分"
    assert (run.failed_calls, run.harness_logs["swe-bench/django__django-1"].end) == (1, "出力上限")


def test_paired_test_table_adds_row_without_tasks_fetched_by_either_harness():
    fetch = summary.Fetch("差分", "PR・commit の URL", "a")
    runs = [
        _run("opencode", "b1", [1, 1, 0], {"t0": [fetch], "t2": [summary.Fetch("試みのみ", "x", "b")]}),
        _run("pi", "b1", [0, 0, 1]),
    ]
    table = summary.paired_test_table(runs)
    assert "| b1 | opencode 対 pi | 3 | 0 | 2 対 1 | 2 | 1 | 1.000 |" in table
    assert "| 上流から取得した課題を両方から除く | opencode 対 pi | 2 | 0 | 1 対 1 | 1 | 1 | 1.000 |" in table


_OVERFLOW = "request (87122 tokens) exceeds the available context size (81920 tokens), try increasing it"
_MISMATCH = "The model produced output that does not match the expected peg-native format"


def _error_events(harness: str, message: str, status: int | str | None = None) -> list[dict]:
    """同じエラーで課題が終わったときに、それぞれのハーネスが書く行を作る。

    形は、Pi 1.10.0 と OpenCode 1.19.6 を模擬サーバーにつないで記録したもの。status が無いのは接続の失敗。
    status が "途中" は、応答の途中で届いた 500 で、Pi では状態コードが消え、OpenCode では JSON のまま文に入る。
    """
    if status == "途中":
        status = None
        if harness == "opencode":
            message = json.dumps({"message": message, "type": "server_error", "code": 500})
    if harness == "opencode":
        data = {"message": message} | ({"statusCode": status} if status else {})
        return [*_oc_step("tool-calls"), {"type": "error", "error": {"name": "APIError", "data": data}}]
    reply = _pi_reply("error")
    body = json.dumps({"code": status, "message": message, "type": "server_error"})
    reply["message"]["errorMessage"] = f"{status}: {body}" if status else message
    return [_pi_reply("toolUse"), reply, _SETTLED]


def _trial_run(root: Path, harness: str, events: list[dict], reward: float | None, exception: str | None):
    """1課題だけの実行を Harbor の書き方で置き、集計に読ませる。exception は OpenCode の終了コード1で付く例外の名前。"""
    trial = root / f"r{harness}__w__s__{harness}__b" / "t1"
    (trial / "agent").mkdir(parents=True)
    result = {"task_name": "org/t1", "trial_name": "t1"}
    result["verifier_result"] = None if reward is None else {"rewards": {"reward": reward}}
    if exception:
        valid = exception in ("NonZeroAgentExitCodeError", "AgentTimeoutError")
        result["exception_info"] = {"exception_type": exception, "policy": {"has_valid_reward": valid}}
    (trial / "result.json").write_text(json.dumps(result), encoding="utf-8")
    (trial / "agent" / f"{harness}.txt").write_text("\n".join(map(json.dumps, events)), encoding="utf-8")
    return summary.load_run(trial.parent)


# 接続の失敗、途中で切れた通信、応答なしのときに記録された文（OpenCode、Pi）
_BROKEN_CONNECTIONS = [
    (
        "Cannot connect to API: ECONNREFUSED: Unable to connect. Is the computer able to access the url?",
        "Connection error.: connect ECONNREFUSED 127.0.0.1:18711",
    ),
    ("Connection reset by server", "terminated: other side closed (UND_ERR_SOCKET)"),
    ("Provider response headers timed out after 300000ms", "Request timed out.: This operation was aborted (20)"),
    ("SSE read timed out", "terminated: Body Timeout Error (UND_ERR_BODY_TIMEOUT)"),
]


# OpenCode はエラーを1回でも出すと終了コード1になり、Harbor が出力の文字から例外の種類を決める。Pi は常に0で例外が無い
@pytest.mark.parametrize("exception", ["NonZeroAgentExitCodeError", "NetworkConnectionError"])
@pytest.mark.parametrize("reward", [1.0, 0.0])
def test_same_server_error_and_reward_are_judged_alike_for_both_harnesses(
    tmp_path: Path, reward: float, exception: str
):
    def judge(name: str, events: dict[str, list[dict]]) -> list[bool | None]:
        runs = [
            _trial_run(tmp_path / name, h, events[h], reward, exception if h == "opencode" else None) for h in events
        ]
        return [run.outcome("org/t1") for run in runs]

    names = ("opencode", "pi")
    # 推論サーバの故障: 採点が何でも、どちらも比べない
    for i, (message, status) in enumerate([("boom", 500), ("Loading model", 503), ("Compute error.", "途中")]):
        assert judge(f"down{i}", {h: _error_events(h, message, status) for h in names}) == [None, None], message
    # 接続の失敗、途中で切れた通信、応答なしは、ハーネスごとに文が違う
    for i, (opencode, pi) in enumerate(_BROKEN_CONNECTIONS):
        events = {"opencode": _error_events("opencode", opencode), "pi": _error_events("pi", pi)}
        assert judge(f"broken{i}", events) == [None, None], pi
    # 壊れた要求、文脈長の超過、モデルの出力が原因のエラー、原因を読み取れないエラー: どちらも採点で決める
    graded = [("tool_call_id missing", 400), (_OVERFLOW, 400), (_OVERFLOW, None), (_MISMATCH, 500), (_MISMATCH, "途中")]
    for i, (message, status) in enumerate([*graded, ("something odd", "途中"), ("odd 500", None)]):
        events = {h: _error_events(h, message, status) for h in names}
        assert judge(f"graded{i}", events) == [reward == 1] * 2, message
    # 途中のエラーから立て直して普通に終わった: どちらも採点で決める
    recovered = {
        "opencode": [*_error_events("opencode", _OVERFLOW), *_oc_step("stop", {"text": "done"})],
        "pi": [*_error_events("pi", _OVERFLOW)[:-1], _pi_reply("stop", "done"), _SETTLED],
    }
    assert judge("recovered", recovered) == [reward == 1] * 2


def test_outcome_keeps_timeouts_failed_and_ungraded_tasks_out(tmp_path: Path):
    for harness, events in (("pi", [_pi_reply("toolUse")]), ("opencode", _oc_step(None))):
        assert _trial_run(tmp_path / "late", harness, events, 1.0, "AgentTimeoutError").outcome("org/t1") is False
        run = _trial_run(tmp_path / "none", harness, events, None, "NonZeroAgentExitCodeError")
        assert run.outcome("org/t1") is None


def test_server_failure_is_dropped_from_the_pair_and_named_with_its_message(tmp_path: Path):
    runs = [
        _trial_run(tmp_path, "opencode", _error_events("opencode", "boom\n| x", 500), 1.0, "NonZeroAgentExitCodeError"),
        _trial_run(tmp_path, "pi", [_pi_reply("stop", "done"), _SETTLED], 0.0, None),
    ]
    table = summary.paired_test_table(runs)
    assert "| b | opencode 対 pi | 0 | 1 | 0 対 0 | 0 | 0 | 1.000 |" in table
    # 外さずに採点どおり数えた値も並べる
    assert "| 故障で外した課題も採点どおりに数える | opencode 対 pi | 1 | 0 | 1 対 0 | 1 | 0 | 1.000 |" in table
    assert "推論サーバの故障で組から外した課題: 1件（opencode: t1）" in table
    assert "- opencode t1 [推論サーバの故障] 500: boom | x" in summary.ends_table(runs)
    assert "| 0/1 | 0 | 1 |" in summary.overview_table(runs[:1])


def test_error_other_than_server_failure_stays_in_the_pair_with_its_message(tmp_path: Path):
    runs = [
        _trial_run(tmp_path, "opencode", _error_events("opencode", "odd"), 1.0, "NonZeroAgentExitCodeError"),
        _trial_run(tmp_path, "pi", _error_events("pi", "bad request", 400), 0.0, None),
    ]
    table = summary.paired_test_table(runs)
    assert "| b | opencode 対 pi | 1 | 0 | 1 対 0 | 1 | 0 | 1.000 |" in table
    assert "故障" not in table
    ends = summary.ends_table(runs)
    assert "- opencode t1 [その他のエラー] odd" in ends and "- pi t1 [その他のエラー] 400: " in ends


def test_read_harness_log_counts_every_reply_cut_by_the_output_limit(tmp_path: Path):
    """途中で切れた応答と、上限で切れた要約も数える。終わり方だけでは、立て直した分を数え落とす。"""
    capped = "Auto-compaction failed: Turn prefix summarization failed: generation hit the token cap and the summary"
    pi = [_pi_reply("length"), {"type": "compaction_end", "errorMessage": capped}, _pi_reply("stop", "done"), _SETTLED]
    opencode = [*_oc_step("length"), *_oc_step("length"), *_oc_step("stop", {"text": "done"})]
    for name, events in (("pi", pi), ("opencode", opencode)):
        (tmp_path / f"{name}.txt").write_text("\n".join(map(json.dumps, events)), encoding="utf-8")
        log = read_harness_log(tmp_path, name)
        assert (log.end, log.cut_replies) == ("通常", 2)


def test_fetches_cannot_be_judged_without_trajectory_or_inside_subagents(tmp_path: Path):
    bench = "code-swebench-verified-h10"
    run = _run("opencode", bench, [1, 1, 1], {"t1": [], "t2": []})
    run.harness_logs = {"t1": HarnessLog("通常"), "t2": HarnessLog("通常", subagents=1)}
    assert [run.fetched(t) for t in ("t0", "t1", "t2")] == ["判定できない", "なし", "判定できない"]
    assert "| opencode | w | 0 | 0 | 0 | 3/3 | 3/3 | 3/3 | 2 |" in summary.upstream_table([run])
    # 取得を調べないベンチでは、何も付けない
    assert _run("pi", "code-terminal-bench-h10", [1]).fetched("t0") == "なし"
