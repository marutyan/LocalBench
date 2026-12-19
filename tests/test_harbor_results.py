"""Harbor のジョブディレクトリ集計、RunRecord 変換、CLI、coding_table 連携を確かめる。"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from omegaconf import OmegaConf

from localbench.codebench import cli as codebench_cli
from localbench.codebench.harbor_results import import_harbor_job, judge_job_status, summarize_harbor_job
from localbench.records import load_records
from localbench.report import tables
from localbench.report.catalog import load_harnesses, load_servers, load_weights

# テストから参照するリポジトリ内の conf ディレクトリ
CONF_DIR = Path(__file__).resolve().parents[1] / "conf"
# 試行時刻の基準となる UTC 時刻
BASE_TIME = datetime(2026, 12, 20, 0, 0, 0, tzinfo=UTC)
# 偽の20問ジョブの課題名（予定した課題の集合として照合に使う）
TWENTY_TASKS = [f"task-{i:02d}" for i in range(1, 21)]
# conf/bench/code_swebench_verified.yaml に固定した20問
SWE_TASK_IDS = OmegaConf.to_container(OmegaConf.load(CONF_DIR / "bench" / "code_swebench_verified.yaml"))["task_ids"]


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """テスト用の偽 JSON ファイルを親ディレクトリごと書き出す。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _trial_payload(
    task_name: str,
    *,
    reward: float | int | None,
    reward_valid: bool,
    duration_s: int | None,
    exception_type: str | None = None,
    has_valid_reward_policy: bool = True,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    cache_tokens: int | None = None,
    include_agent_result: bool = True,
) -> dict[str, Any]:
    """Harbor v0.30.0 の TrialResult モデルに合わせた最小の試行 JSON を組み立てる。"""
    # Harbor の試行名と同じく、組織名（swe-bench/ など）を除いた課題名から作る
    trial_name = f"{task_name.split('/')[-1]}__trial"
    agent_execution = None
    if duration_s is not None:
        agent_execution = {
            "started_at": BASE_TIME.isoformat(),
            "finished_at": (BASE_TIME + timedelta(seconds=duration_s)).isoformat(),
        }
    agent_result = None
    if include_agent_result:
        agent_result = {
            "n_input_tokens": input_tokens,
            "n_cache_tokens": cache_tokens,
            "n_output_tokens": output_tokens,
            "cost_usd": None,
        }
    verifier_result = {"rewards": {"reward": reward}} if reward is not None else None
    exception_info = None
    if exception_type is not None:
        exception_info = {
            "exception_type": exception_type,
            "exception_message": f"{exception_type} occurred",
            "exception_traceback": "Traceback ...",
            "occurred_at": BASE_TIME.isoformat(),
            "policy": {
                "should_retry": False,
                "should_grade": True,
                "has_valid_reward": has_valid_reward_policy,
            },
        }
    return {
        "schema_version": 1,
        "id": "00000000-0000-0000-0000-000000000001",
        "task_name": task_name,
        "trial_name": trial_name,
        "trial_uri": f"file:///tmp/{trial_name}",
        "task_id": {"path": f"/tasks/{task_name}"},
        "source": "swebench-verified",
        "task_checksum": "deadbeef",
        "config": {"task": {"path": f"/tasks/{task_name}"}, "trial_name": trial_name},
        "agent_info": {
            "name": "claude-code",
            "version": "2.1.353",
            "model_info": {"name": "local", "provider": "openai"},
        },
        "agent_result": agent_result,
        "verifier_result": verifier_result,
        "exception_info": exception_info,
        "reward_valid": reward_valid,
        "started_at": BASE_TIME.isoformat(),
        "finished_at": (BASE_TIME + timedelta(seconds=duration_s or 0)).isoformat(),
        "agent_execution": agent_execution,
    }


def _write_finished_job_result(job_dir: Path, n_total: int) -> None:
    """Harbor が最後まで終えたジョブと同じく、finished_at のあるジョブ直下の result.json を書く。"""
    _write_json(
        job_dir / "result.json",
        {
            "schema_version": 1,
            "id": "00000000-0000-0000-0000-000000000098",
            "started_at": "2026-12-20T00:00:00",
            "finished_at": "2026-12-20T01:00:00",
            "n_total_trials": n_total,
            "stats": {},
        },
    )


def _create_twenty_task_job(job_dir: Path, task_names: list[str] | None = None) -> Path:
    """合格 12・不合格 3・無効 1・例外 2・時間切れ 2 の計 20 試行を持つ偽ジョブを作る。

    task_names を渡すと、20 試行の課題名をその順に置き換える（既定は task-01〜task-20）。
    """
    names = task_names or TWENTY_TASKS
    _write_json(
        job_dir / "config.json",
        {
            "schema_version": 2,
            "job_name": "swebench-gemma4-claude",
            "jobs_dir": "jobs",
            "n_samples": 1,
            "n_concurrent_trials": 1,
            "agents": [{"name": "claude-code", "model_name": "openai/local"}],
            "datasets": [{"name": "swebench-verified", "n_tasks": None}],
            "tasks": [],
        },
    )
    _write_json(
        job_dir / "result.json",
        {
            "schema_version": 1,
            "id": "00000000-0000-0000-0000-000000000099",
            "started_at": "2026-12-20T00:00:00",
            "updated_at": "2026-12-20T01:00:00",
            "finished_at": "2026-12-20T01:00:00",
            "n_total_trials": 20,
            "stats": {
                "n_completed_trials": 20,
                "n_errored_trials": 4,
                "n_running_trials": 0,
                "n_pending_trials": 0,
                "n_cancelled_trials": 0,
                "n_retries": 0,
                "evals": {},
            },
        },
    )
    _write_json(
        job_dir / "lock.json",
        {
            "schema_version": 3,
            "created_at": "2026-12-20T00:00:00Z",
            "harbor": {"version": "0.30.0", "git_commit_hash": None, "is_editable": False},
            "n_concurrent_trials": 1,
            "retry": {"max_retries": 0},
            "trials": [],
        },
    )

    trials: list[dict[str, Any]] = []
    # 12 件: 合格（各 120秒、入力 1000、出力 200、キャッシュ 400）
    for i in range(1, 13):
        trials.append(
            _trial_payload(
                names[i - 1],
                reward=1.0,
                reward_valid=True,
                duration_s=120,
                input_tokens=1000,
                output_tokens=200,
                cache_tokens=400,
            )
        )
    # 3 件: 通常の不合格（各 180秒、入力 2000、出力 400、キャッシュ 600）
    for i in range(13, 16):
        trials.append(
            _trial_payload(
                names[i - 1],
                reward=0.0,
                reward_valid=True,
                duration_s=180,
                input_tokens=2000,
                output_tokens=400,
                cache_tokens=600,
            )
        )
    # 1 件: 例外なしの無効試行（verifier_result なし、時間・トークンなし）
    trials.append(
        _trial_payload(
            names[15],
            reward=None,
            reward_valid=False,
            duration_s=None,
            include_agent_result=False,
        )
    )
    # 1 件: 例外かつ reward_valid=False（verifier が 1.0 を返していても不合格。キャッシュは欠損）
    trials.append(
        _trial_payload(
            names[16],
            reward=1.0,
            reward_valid=False,
            duration_s=120,
            exception_type="ApiRateLimitError",
            has_valid_reward_policy=False,
            input_tokens=1000,
            output_tokens=100,
            cache_tokens=None,
        )
    )
    # 1 件: 例外かつ reward_valid=True（Harbor の規約で reward_valid=True でも例外ありなので不合格）
    trials.append(
        _trial_payload(
            names[17],
            reward=1.0,
            reward_valid=True,
            duration_s=None,
            exception_type="NonZeroAgentExitCodeError",
            has_valid_reward_policy=True,
            include_agent_result=False,
        )
    )
    # 1 件: 時間切れ（AgentTimeoutError。Harbor では reward_valid=True かつ reward=1 になり得るが不合格）
    trials.append(
        _trial_payload(
            names[18],
            reward=1.0,
            reward_valid=True,
            duration_s=300,
            exception_type="AgentTimeoutError",
            has_valid_reward_policy=True,
            input_tokens=3000,
            output_tokens=500,
            cache_tokens=1000,
        )
    )
    # 1 件: 検証の時間切れ（VerifierTimeoutError。reward_valid=False）
    trials.append(
        _trial_payload(
            names[19],
            reward=None,
            reward_valid=False,
            duration_s=300,
            exception_type="VerifierTimeoutError",
            has_valid_reward_policy=False,
            input_tokens=5000,
            output_tokens=300,
            cache_tokens=900,
        )
    )

    for trial in trials:
        trial_dir = job_dir / trial["trial_name"]
        _write_json(trial_dir / "result.json", trial)
        _write_json(trial_dir / "config.json", trial["config"])

    return job_dir


def test_summarize_harbor_job_follows_aggregation_rules(tmp_path: Path) -> None:
    job_dir = _create_twenty_task_job(tmp_path / "jobs" / "swebench-gemma4-claude")
    metrics = summarize_harbor_job(job_dir, harness_id="claude-code")

    assert metrics["pass_rate"] == pytest.approx(0.6)
    assert metrics["passed"] == 12
    assert metrics["total"] == 20
    assert metrics["invalid"] == 3
    assert metrics["errors"] == 2
    assert metrics["timeouts"] == 2
    assert metrics["time_per_task_min"] == pytest.approx(2.5)
    assert metrics["time_missing"] == 2
    assert metrics["tool_calls"] == 0
    assert metrics["tool_errors"] == 0
    assert metrics["tool_results_missing"] == 0
    assert metrics["tool_error_rate"] is None
    assert metrics["tool_error_rule"] == "claude-code"
    assert metrics["tool_trajectory_missing"] == 20
    assert metrics["input_tokens"] == {"total": 27000, "per_task": pytest.approx(1500.0), "missing": 2}
    assert metrics["output_tokens"] == {"total": 4500, "per_task": pytest.approx(250.0), "missing": 2}
    assert metrics["cache_tokens"] == {"total": 8500, "per_task": pytest.approx(500.0), "missing": 3}
    assert metrics["job_name"] == "swebench-gemma4-claude"
    assert metrics["harbor_version"] == "0.30.0"

    per_task = {item["task_name"]: item for item in metrics["per_task"]}
    assert len(per_task) == 20
    assert per_task["task-01"] == {
        "task_name": "task-01",
        "trial_name": "task-01__trial",
        "reward": 1.0,
        "reward_valid": True,
        "passed": True,
        "duration_s": 120.0,
        "exception_type": None,
        "tool_calls": None,
        "tool_errors": None,
    }
    assert per_task["task-16"] == {
        "task_name": "task-16",
        "trial_name": "task-16__trial",
        "reward": None,
        "reward_valid": False,
        "passed": False,
        "duration_s": None,
        "exception_type": None,
        "tool_calls": None,
        "tool_errors": None,
    }
    assert per_task["task-17"]["reward"] == 1.0
    assert per_task["task-17"]["reward_valid"] is False
    assert per_task["task-17"]["passed"] is False
    assert per_task["task-17"]["exception_type"] == "ApiRateLimitError"
    assert per_task["task-19"]["reward"] == 1.0
    assert per_task["task-19"]["reward_valid"] is True
    assert per_task["task-19"]["passed"] is False
    assert per_task["task-19"]["exception_type"] == "AgentTimeoutError"


def test_imported_record_renders_in_coding_table(tmp_path: Path) -> None:
    job_dir = _create_twenty_task_job(tmp_path / "jobs" / "swebench-gemma4-claude")
    results_dir = tmp_path / "results"
    record, saved_path = import_harbor_job(
        job_dir,
        results_dir,
        weights_id="gemma4-26b-a4b-it-mxfp4",
        base_model_id="gemma4-26b-a4b-it",
        engine_id="llamacpp-20261207",
        server_id="gemma4-llamacpp-mxfp4-code-np1",
        bench_id="code-swebench-verified",
        harness_id="claude-code",
        expected_task_ids=TWENTY_TASKS,
        expected_n_tasks=20,
        host_id="emma",
        production_paused=True,
        created_at="2026-12-20T01:00:00+09:00",
    )

    assert saved_path == (
        results_dir
        / "code-swebench-verified"
        / "20261220T010000__gemma4-26b-a4b-it-mxfp4__gemma4-llamacpp-mxfp4-code-np1__claude-code.json"
    )
    assert record.bench_id == "code-swebench-verified"
    assert record.harness_id == "claude-code"
    assert record.status == "ok"
    assert record.error is None

    loaded = load_records(results_dir)
    rows = tables.group_by_config(loaded)
    report_cfg = OmegaConf.to_container(OmegaConf.load(CONF_DIR / "report.yaml"), resolve=True)
    weights = {w.id: w for w in load_weights(CONF_DIR)}
    servers = {s.id: s for s in load_servers(CONF_DIR)}
    harnesses = {h.id: h for h in load_harnesses(CONF_DIR)}

    table = tables.coding_table(rows, weights, servers, harnesses, report_cfg)
    data_line = table.splitlines()[2]
    assert "[Claude Code](conf/harness/claude_code.yaml)" in data_line
    assert "| 60% (12/20) | — | — | 2.5 | — | — |" in data_line


def test_incomplete_job_keeps_scheduled_total_in_denominator(tmp_path: Path) -> None:
    job_dir = tmp_path / "jobs" / "aborted-job"
    _write_json(
        job_dir / "result.json",
        {
            "schema_version": 1,
            "id": "00000000-0000-0000-0000-000000000002",
            "started_at": "2026-12-20T00:00:00",
            "finished_at": None,
            "n_total_trials": 20,
            "stats": {},
        },
    )
    # 20 問予定のうち 3 問だけ完了（合格 2、不合格 1）、1 問は config.json のみ、16 問は未着手
    for i, reward in ((1, 1), (2, 1), (3, 0)):
        trial = _trial_payload(
            f"task-{i:02d}",
            reward=reward,
            reward_valid=True,
            duration_s=60,
            input_tokens=100,
            output_tokens=50,
            cache_tokens=None,
        )
        _write_json(job_dir / trial["trial_name"] / "result.json", trial)
    _write_json(
        job_dir / "task-04__trial" / "config.json",
        {"task": {"name": "task-04"}, "trial_name": "task-04__trial"},
    )

    metrics = summarize_harbor_job(job_dir, harness_id="claude-code")
    assert metrics["total"] == 20
    assert metrics["passed"] == 2
    assert metrics["pass_rate"] == pytest.approx(0.1)
    assert metrics["invalid"] == 17
    assert metrics["errors"] == 0
    assert metrics["timeouts"] == 0
    assert metrics["time_per_task_min"] == pytest.approx(1.0)
    assert metrics["time_missing"] == 17
    assert metrics["tool_calls"] == 0
    assert metrics["tool_errors"] == 0
    assert metrics["tool_results_missing"] == 0
    assert metrics["tool_error_rate"] is None
    assert metrics["tool_error_rule"] == "claude-code"
    assert metrics["tool_trajectory_missing"] == 20
    assert metrics["input_tokens"] == {"total": 300, "per_task": pytest.approx(100.0), "missing": 17}
    assert metrics["output_tokens"] == {"total": 150, "per_task": pytest.approx(50.0), "missing": 17}
    assert metrics["cache_tokens"] == {"total": None, "per_task": None, "missing": 20}
    assert metrics["job_name"] == "aborted-job"
    assert metrics["harbor_version"] is None
    assert len(metrics["per_task"]) == 4
    assert metrics["per_task"][3]["task_name"] == "task-04"
    assert metrics["per_task"][3]["reward_valid"] is False


def test_all_missing_timing_and_tokens_return_none(tmp_path: Path) -> None:
    job_dir = tmp_path / "jobs" / "no-metrics"
    trial = _trial_payload(
        "task-01",
        reward=0.0,
        reward_valid=True,
        duration_s=None,
        include_agent_result=False,
    )
    _write_json(job_dir / trial["trial_name"] / "result.json", trial)

    metrics = summarize_harbor_job(job_dir, harness_id="claude-code")
    assert metrics["total"] == 1
    assert metrics["passed"] == 0
    assert metrics["pass_rate"] == pytest.approx(0.0)
    assert metrics["time_per_task_min"] is None
    assert metrics["time_missing"] == 1
    assert metrics["input_tokens"] == {"total": None, "per_task": None, "missing": 1}
    assert metrics["output_tokens"] == {"total": None, "per_task": None, "missing": 1}
    assert metrics["cache_tokens"] == {"total": None, "per_task": None, "missing": 1}


def test_fallback_when_reward_valid_omitted_and_non_trial_dirs_ignored(tmp_path: Path) -> None:
    job_dir = tmp_path / "jobs" / "legacy-like"
    # result.json も config.json も持たない無関係なディレクトリは無視する
    (job_dir / "misc").mkdir(parents=True)

    passed_trial = _trial_payload("task-01", reward=1, reward_valid=True, duration_s=60)
    passed_trial.pop("reward_valid")
    _write_json(job_dir / passed_trial["trial_name"] / "result.json", passed_trial)

    invalid_trial = _trial_payload(
        "task-02",
        reward=1,
        reward_valid=False,
        duration_s=60,
        exception_type="ApiRateLimitError",
        has_valid_reward_policy=False,
    )
    invalid_trial.pop("reward_valid")
    _write_json(job_dir / invalid_trial["trial_name"] / "result.json", invalid_trial)

    metrics = summarize_harbor_job(job_dir, harness_id="claude-code")
    assert metrics["total"] == 2
    assert metrics["passed"] == 1
    assert metrics["pass_rate"] == pytest.approx(0.5)
    assert metrics["invalid"] == 1
    assert metrics["errors"] == 1
    assert metrics["timeouts"] == 0


def test_rejects_multi_agent_and_multi_sample_jobs(tmp_path: Path) -> None:
    multi_agent = tmp_path / "multi-agent"
    _write_json(
        multi_agent / "config.json",
        {"agents": [{"name": "claude-code"}, {"name": "codex"}], "n_samples": 1},
    )
    with pytest.raises(ValueError, match="複数の agent"):
        summarize_harbor_job(multi_agent, harness_id="claude-code")

    multi_sample = tmp_path / "multi-sample"
    _write_json(
        multi_sample / "config.json",
        {"agents": [{"name": "claude-code"}], "n_samples": 3},
    )
    with pytest.raises(ValueError, match="n_samples=3"):
        summarize_harbor_job(multi_sample, harness_id="claude-code")


def test_cli_imports_job_resolves_conf_and_prints_summary(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    job_dir = _create_twenty_task_job(tmp_path / "jobs" / "swebench-gemma4-claude", SWE_TASK_IDS)
    results_dir = tmp_path / "results"

    codebench_cli.main(
        [
            str(job_dir),
            "--weights",
            "gemma4-26b-a4b-it-mxfp4",
            "--server",
            "gemma4-llamacpp-mxfp4-code-np1",
            "--bench",
            "code-swebench-verified",
            "--harness",
            "claude-code",
            "--results-dir",
            str(results_dir),
            "--conf-dir",
            str(CONF_DIR),
            "--created-at",
            "2026-12-20T02:00:00+09:00",
        ]
    )

    out = capsys.readouterr().out
    assert "状態: ok" in out
    assert "12/20 (60.0%)" in out
    assert "無効 3" in out
    assert "例外 2" in out
    assert "時間切れ 2" in out
    assert "2.5分 (欠損 2)" in out
    assert "ツール失敗 — (軌跡欠損 20)" in out

    records = load_records(results_dir)
    assert len(records) == 1
    assert records[0].base_model_id == "gemma4-26b-a4b-it"
    assert records[0].engine_id == "llamacpp-20261207"
    assert records[0].production_paused is True
    assert records[0].status == "ok"


def test_cli_rejects_unknown_bench_id(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    job_dir = _create_twenty_task_job(tmp_path / "jobs" / "swebench-gemma4-claude")
    with pytest.raises(SystemExit) as exc:
        codebench_cli.main(
            [
                str(job_dir),
                "--weights",
                "gemma4-26b-a4b-it-mxfp4",
                "--server",
                "gemma4-llamacpp-mxfp4-code-np1",
                "--bench",
                "speed",
                "--harness",
                "claude-code",
                "--results-dir",
                str(tmp_path / "results"),
                "--conf-dir",
                str(CONF_DIR),
            ]
        )
    assert exc.value.code == 1
    assert "コードベンチ ID が conf/ に無い: speed" in capsys.readouterr().err


def _claude_trajectory(calls: list[tuple[str, bool | None]]) -> dict[str, Any]:
    """(call_id, is_error または結果欠けなら None) の列から Claude Code 形式の軌跡を作る。"""
    tool_calls = [{"tool_call_id": cid, "function_name": "Bash", "arguments": {"command": cid}} for cid, _ in calls]
    results = [
        {
            "source_call_id": cid,
            "content": "err" if is_err else "ok",
            "extra": {"tool_result_is_error": is_err},
        }
        for cid, is_err in calls
        if is_err is not None
    ]
    return {
        "schema_version": "ATIF-v1.7",
        "session_id": "sess-1",
        "agent": {"name": "claude-code", "version": "2.1.353"},
        "steps": [
            {"step_id": 1, "source": "user", "message": "Solve"},
            {
                "step_id": 2,
                "source": "agent",
                "message": "Run",
                "tool_calls": tool_calls,
                "observation": {"results": results} if results else None,
            },
        ],
    }


def test_summarize_and_import_aggregates_tool_errors_and_renders_percentage(tmp_path: Path) -> None:
    job_dir = tmp_path / "jobs" / "swebench-claude-tools"
    for i, reward in ((1, 1.0), (2, 0.0), (3, 1.0)):
        trial = _trial_payload(f"task-{i:02d}", reward=reward, reward_valid=True, duration_s=120)
        _write_json(job_dir / trial["trial_name"] / "result.json", trial)

    # task-01: 4 呼び出し・1 失敗・0 結果欠け
    _write_json(
        job_dir / "task-01__trial" / "agent" / "trajectory.json",
        _claude_trajectory([("c1", False), ("c2", True), ("c3", False), ("c4", False)]),
    )
    # task-02: 4 呼び出し・1 失敗・1 結果欠け（分子に入れない）
    _write_json(
        job_dir / "task-02__trial" / "agent" / "trajectory.json",
        _claude_trajectory([("c1", False), ("c2", True), ("c3", False), ("c4", None)]),
    )
    # task-03: trajectory.json なし
    _write_finished_job_result(job_dir, 3)

    results_dir = tmp_path / "results"
    record, _ = import_harbor_job(
        job_dir,
        results_dir,
        weights_id="gemma4-26b-a4b-it-mxfp4",
        base_model_id="gemma4-26b-a4b-it",
        engine_id="llamacpp-20261207",
        server_id="gemma4-llamacpp-mxfp4-code-np1",
        bench_id="code-swebench-verified",
        harness_id="claude-code",
        expected_task_ids=["task-01", "task-02", "task-03"],
        expected_n_tasks=3,
        created_at="2026-12-20T03:00:00+09:00",
    )

    m = record.metrics
    assert m["tool_calls"] == 8
    assert m["tool_errors"] == 2
    assert m["tool_results_missing"] == 1
    assert m["tool_error_rate"] == pytest.approx(0.25)
    assert m["tool_error_rule"] == "claude-code"
    assert m["tool_trajectory_missing"] == 1

    per_task = {item["task_name"]: item for item in m["per_task"]}
    assert per_task["task-01"]["tool_calls"] == 4
    assert per_task["task-01"]["tool_errors"] == 1
    assert per_task["task-02"]["tool_calls"] == 4
    assert per_task["task-02"]["tool_errors"] == 1
    assert per_task["task-03"]["tool_calls"] is None
    assert per_task["task-03"]["tool_errors"] is None

    rows = tables.group_by_config(load_records(results_dir))
    report_cfg = OmegaConf.to_container(OmegaConf.load(CONF_DIR / "report.yaml"), resolve=True)
    weights = {w.id: w for w in load_weights(CONF_DIR)}
    servers = {s.id: s for s in load_servers(CONF_DIR)}
    harnesses = {h.id: h for h in load_harnesses(CONF_DIR)}

    table = tables.coding_table(rows, weights, servers, harnesses, report_cfg)
    data_line = table.splitlines()[2]
    assert "| 67% (2/3) | — | — | 2.0 | 25.0% | — |" in data_line


def test_zero_tool_calls_returns_none_rate_and_dash_in_table(tmp_path: Path) -> None:
    job_dir = tmp_path / "jobs" / "swebench-claude-zero-calls"
    trial = _trial_payload("task-01", reward=1.0, reward_valid=True, duration_s=60)
    _write_json(job_dir / trial["trial_name"] / "result.json", trial)
    _write_json(
        job_dir / trial["trial_name"] / "agent" / "trajectory.json",
        {
            "schema_version": "ATIF-v1.7",
            "session_id": "sess-0",
            "agent": {"name": "claude-code", "version": "2.1.353"},
            "steps": [
                {"step_id": 1, "source": "user", "message": "Hi"},
                {"step_id": 2, "source": "agent", "message": "Done without tools"},
            ],
        },
    )
    _write_finished_job_result(job_dir, 1)

    results_dir = tmp_path / "results"
    record, _ = import_harbor_job(
        job_dir,
        results_dir,
        weights_id="gemma4-26b-a4b-it-mxfp4",
        base_model_id="gemma4-26b-a4b-it",
        engine_id="llamacpp-20261207",
        server_id="gemma4-llamacpp-mxfp4-code-np1",
        bench_id="code-swebench-verified",
        harness_id="claude-code",
        expected_task_ids=["task-01"],
        expected_n_tasks=1,
        created_at="2026-12-20T03:10:00+09:00",
    )

    m = record.metrics
    assert m["tool_calls"] == 0
    assert m["tool_errors"] == 0
    assert m["tool_results_missing"] == 0
    assert m["tool_error_rate"] is None
    assert m["tool_error_rule"] == "claude-code"
    assert m["tool_trajectory_missing"] == 0

    rows = tables.group_by_config(load_records(results_dir))
    report_cfg = OmegaConf.to_container(OmegaConf.load(CONF_DIR / "report.yaml"), resolve=True)
    table = tables.coding_table(
        rows,
        {w.id: w for w in load_weights(CONF_DIR)},
        {s.id: s for s in load_servers(CONF_DIR)},
        {h.id: h for h in load_harnesses(CONF_DIR)},
        report_cfg,
    )
    assert "| 100% (1/1) | — | — | 1.0 | — | — |" in table.splitlines()[2]


def test_unsupported_harness_returns_none_rate_and_renders_unsupported_in_table(tmp_path: Path) -> None:
    job_dir = tmp_path / "jobs" / "swebench-mini-swe"
    for i in (1, 2):
        trial = _trial_payload(f"task-{i:02d}", reward=1.0, reward_valid=True, duration_s=60)
        _write_json(job_dir / trial["trial_name"] / "result.json", trial)

    _write_json(
        job_dir / "task-01__trial" / "agent" / "trajectory.json",
        {
            "schema_version": "ATIF-v1.7",
            "session_id": "sess-mini",
            "agent": {"name": "mini-swe-agent", "version": "3.1.0"},
            "steps": [
                {"step_id": 1, "source": "user", "message": "Solve"},
                {
                    "step_id": 2,
                    "source": "agent",
                    "message": "",
                    "tool_calls": [
                        {"tool_call_id": "c1", "function_name": "bash", "arguments": {"command": "pytest"}},
                        {"tool_call_id": "c2", "function_name": "bash", "arguments": {"command": "git diff"}},
                    ],
                    "observation": {"results": [{"content": "Error: failed"}, {"content": "diff"}]},
                },
            ],
        },
    )
    # task-02 は軌跡ファイルなし
    _write_finished_job_result(job_dir, 2)

    results_dir = tmp_path / "results"
    record, _ = import_harbor_job(
        job_dir,
        results_dir,
        weights_id="gemma4-26b-a4b-it-mxfp4",
        base_model_id="gemma4-26b-a4b-it",
        engine_id="llamacpp-20261207",
        server_id="gemma4-llamacpp-mxfp4-code-np1",
        bench_id="code-swebench-verified",
        harness_id="mini-swe-agent",
        expected_task_ids=["task-01", "task-02"],
        expected_n_tasks=2,
        created_at="2026-12-20T03:20:00+09:00",
    )

    m = record.metrics
    assert m["tool_calls"] == 2
    assert m["tool_errors"] is None
    assert m["tool_results_missing"] == 0
    assert m["tool_error_rate"] is None
    assert m["tool_error_rule"] == "unsupported"
    assert m["tool_trajectory_missing"] == 1

    per_task = {item["task_name"]: item for item in m["per_task"]}
    assert per_task["task-01"]["tool_calls"] == 2
    assert per_task["task-01"]["tool_errors"] is None
    assert per_task["task-02"]["tool_calls"] is None
    assert per_task["task-02"]["tool_errors"] is None

    rows = tables.group_by_config(load_records(results_dir))
    report_cfg = OmegaConf.to_container(OmegaConf.load(CONF_DIR / "report.yaml"), resolve=True)
    table = tables.coding_table(
        rows,
        {w.id: w for w in load_weights(CONF_DIR)},
        {s.id: s for s in load_servers(CONF_DIR)},
        {h.id: h for h in load_harnesses(CONF_DIR)},
        report_cfg,
    )
    data_line = table.splitlines()[2]
    assert "[mini-SWE-agent](conf/harness/mini_swe_agent.yaml)" in data_line
    assert "| 100% (2/2) | — | — | 1.0 | 判定不可 | — |" in data_line


def test_cli_summary_formats_tool_error_rate_and_unsupported(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    job_dir = tmp_path / "jobs" / "swebench-cli-tools"
    trial = _trial_payload("task-01", reward=1.0, reward_valid=True, duration_s=60)
    _write_json(job_dir / trial["trial_name"] / "result.json", trial)
    _write_json(
        job_dir / trial["trial_name"] / "agent" / "trajectory.json",
        _claude_trajectory([("c1", False), ("c2", True), ("c3", False), ("c4", False)]),
    )

    codebench_cli.main(
        [
            str(job_dir),
            "--weights",
            "gemma4-26b-a4b-it-mxfp4",
            "--server",
            "gemma4-llamacpp-mxfp4-code-np1",
            "--bench",
            "code-swebench-verified",
            "--harness",
            "claude-code",
            "--results-dir",
            str(tmp_path / "results-supported"),
            "--conf-dir",
            str(CONF_DIR),
            "--created-at",
            "2026-12-20T04:00:00+09:00",
        ]
    )
    out = capsys.readouterr().out
    assert "ツール失敗 25.0% (1/4)" in out
    # 1問だけのジョブは本計測の20問と一致しないので、表に出さない記録として残す
    assert "状態: incomplete" in out

    codebench_cli.main(
        [
            str(job_dir),
            "--weights",
            "gemma4-26b-a4b-it-mxfp4",
            "--server",
            "gemma4-llamacpp-mxfp4-code-np1",
            "--bench",
            "code-swebench-verified",
            "--harness",
            "hermes-agent",
            "--results-dir",
            str(tmp_path / "results-unsupported"),
            "--conf-dir",
            str(CONF_DIR),
            "--created-at",
            "2026-12-20T04:05:00+09:00",
        ]
    )
    assert "ツール失敗 判定不可" in capsys.readouterr().out


def test_judge_job_status_separates_trial_and_incomplete_jobs(tmp_path: Path) -> None:
    job_dir = _create_twenty_task_job(tmp_path / "jobs" / "full")
    metrics = summarize_harbor_job(job_dir, harness_id="claude-code")
    assert metrics["job_finished"] is True
    assert metrics["job_task_limit"] is None

    # 予定の20問がそろい、Harbor も正常終了したジョブだけが ok。例外・時間切れの試行は不合格として残る
    assert judge_job_status(metrics, expected_task_ids=TWENTY_TASKS, expected_n_tasks=20, harbor_returncode=0) == (
        "ok",
        None,
    )
    assert judge_job_status(metrics, expected_task_ids=TWENTY_TASKS, expected_n_tasks=20, limit=20) == (
        "trial",
        "--limit 20 の試走",
    )
    assert judge_job_status(metrics, expected_task_ids=TWENTY_TASKS, expected_n_tasks=20, harbor_returncode=1) == (
        "incomplete",
        "harbor run が終了コード 1 で終わった",
    )
    assert judge_job_status(metrics, expected_task_ids=None, expected_n_tasks=20) == (
        "incomplete",
        "ベンチ設定に task_ids が無く、予定した課題の集合を確かめられない",
    )
    other = [*TWENTY_TASKS[:19], "task-99"]
    assert judge_job_status(metrics, expected_task_ids=other, expected_n_tasks=20) == (
        "incomplete",
        "予定した課題の試行が無い（1 件）: task-99; 予定に無い課題の試行がある: task-20",
    )


def test_judge_job_status_detects_limit_unfinished_and_duplicates(tmp_path: Path) -> None:
    # 手動取り込みでは --limit を知らないので、config.json の datasets[].n_tasks（-l）から試走と判定する
    limited = tmp_path / "jobs" / "limited"
    trial = _trial_payload("task-01", reward=1.0, reward_valid=True, duration_s=60)
    _write_json(limited / trial["trial_name"] / "result.json", trial)
    _write_json(limited / "config.json", {"agents": [{"name": "claude-code"}], "datasets": [{"n_tasks": 1}]})
    _write_finished_job_result(limited, 1)
    metrics = summarize_harbor_job(limited, harness_id="claude-code")
    status, error = judge_job_status(metrics, expected_task_ids=TWENTY_TASKS, expected_n_tasks=20)
    assert status == "trial"
    assert error is not None and error.startswith("--limit 1 の試走; ")

    # finished_at の無い result.json は中断したジョブなので incomplete
    unfinished = tmp_path / "jobs" / "unfinished"
    _write_json(unfinished / trial["trial_name"] / "result.json", trial)
    _write_json(
        unfinished / "result.json",
        {"started_at": "2026-12-20T00:00:00", "finished_at": None, "n_total_trials": 1, "stats": {}},
    )
    metrics = summarize_harbor_job(unfinished, harness_id="claude-code")
    assert judge_job_status(metrics, expected_task_ids=["task-01"], expected_n_tasks=1) == (
        "incomplete",
        "Harbor のジョブが完了していない（result.json に finished_at が無い）",
    )

    # 同じ課題の試行が2つあるジョブ（2試行で予定は2問）は incomplete
    duplicated = tmp_path / "jobs" / "duplicated"
    for suffix in ("a", "b"):
        payload = _trial_payload("task-01", reward=1.0, reward_valid=True, duration_s=60)
        payload["trial_name"] = f"task-01__{suffix}"
        _write_json(duplicated / payload["trial_name"] / "result.json", payload)
    _write_finished_job_result(duplicated, 2)
    metrics = summarize_harbor_job(duplicated, harness_id="claude-code")
    assert judge_job_status(metrics, expected_task_ids=["task-01", "task-02"], expected_n_tasks=2) == (
        "incomplete",
        "同じ課題の試行が重複している: task-01; 予定した課題の試行が無い（1 件）: task-02",
    )


def test_later_trial_run_does_not_replace_official_result_in_table(tmp_path: Path) -> None:
    results_dir = tmp_path / "results"
    common = {
        "weights_id": "gemma4-26b-a4b-it-mxfp4",
        "base_model_id": "gemma4-26b-a4b-it",
        "engine_id": "llamacpp-20261207",
        "server_id": "gemma4-llamacpp-mxfp4-code-np1",
        "bench_id": "code-swebench-verified",
        "harness_id": "claude-code",
        "expected_task_ids": TWENTY_TASKS,
        "expected_n_tasks": 20,
    }
    full = _create_twenty_task_job(tmp_path / "jobs" / "full")
    import_harbor_job(full, results_dir, created_at="2026-12-20T01:00:00+09:00", **common)

    # 後から1問だけ合格した試走を取り込んでも、表は正式な 12/20 のまま
    trial_job = tmp_path / "jobs" / "trial"
    trial = _trial_payload("task-01", reward=1.0, reward_valid=True, duration_s=60)
    _write_json(trial_job / trial["trial_name"] / "result.json", trial)
    _write_finished_job_result(trial_job, 1)
    record, _ = import_harbor_job(trial_job, results_dir, created_at="2026-12-20T02:00:00+09:00", limit=1, **common)
    assert record.status == "trial"

    rows = tables.group_by_config(load_records(results_dir))
    report_cfg = OmegaConf.to_container(OmegaConf.load(CONF_DIR / "report.yaml"), resolve=True)
    table = tables.coding_table(
        rows,
        {w.id: w for w in load_weights(CONF_DIR)},
        {s.id: s for s in load_servers(CONF_DIR)},
        {h.id: h for h in load_harnesses(CONF_DIR)},
        report_cfg,
    )
    assert "| 60% (12/20) | — | — |" in table.splitlines()[2]


def test_judge_job_status_matches_task_names_with_or_without_org_prefix() -> None:
    # emma の実物の Harbor では、試行の task_name は「組織/課題」（localbench/own-paperapp-01）になる
    metrics = {
        "job_finished": True,
        "total": 2,
        "per_task": [{"task_name": "localbench/own-a"}, {"task_name": "localbench/own-b"}],
    }
    assert judge_job_status(metrics, expected_task_ids=["own-a", "own-b"], expected_n_tasks=2) == ("ok", None)
    assert judge_job_status(
        metrics, expected_task_ids=["localbench/own-a", "localbench/own-b"], expected_n_tasks=2
    ) == ("ok", None)
    status, reason = judge_job_status(metrics, expected_task_ids=["own-a", "own-c"], expected_n_tasks=2)
    assert status == "incomplete" and "own-c" in reason
