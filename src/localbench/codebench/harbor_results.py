"""Harbor のジョブディレクトリを読み、LocalBench の評価規則で集計して RunRecord へ変換する。

Harbor 本体は依存に含めず、ジョブ直下と各試行の JSON を dict として直接読む。
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from localbench.codebench.tool_errors import (
    TrajectoryToolStats,
    count_trajectory_tool_errors,
    resolve_tool_error_rule,
)
from localbench.records import RunRecord, save_record

# Harbor の例外名のうち、時間切れとして集計する末尾・名称。
# Harbor 側の schema.py（is_timeout 判定）と同じ規則に、標準の Timeout 系名を加えている。
_TIMEOUT_SUFFIXES = ("TimeoutError", "TimeoutExpired", "TimeoutException")
_TIMEOUT_EXACT_NAMES = frozenset({"Timeout"})

# 取り込んだ記録の状態。表（report の group_by_config）は ok だけを使い、試走と未完了・不一致は記録だけ残す
STATUS_OK = "ok"
STATUS_TRIAL = "trial"
STATUS_INCOMPLETE = "incomplete"

# Harbor の AgentContext に記録されるトークン項目と、LocalBench の metrics キーの対応。
# Harbor の仕様上、n_input_tokens はキャッシュ分のトークンを含む総入力数である。
_TOKEN_FIELDS: tuple[tuple[str, str], ...] = (
    ("n_input_tokens", "input_tokens"),
    ("n_output_tokens", "output_tokens"),
    ("n_cache_tokens", "cache_tokens"),
)


# 1試行の JSON から取り出した集計用の値。入出力と集計計算を分けるために使う。
@dataclass(frozen=True)
class TrialSummary:
    task_name: str
    trial_name: str
    reward: float | int | None
    reward_valid: bool
    passed: bool
    duration_s: float | None
    exception_type: str | None
    is_timeout: bool
    has_error: bool
    input_tokens: int | None
    output_tokens: int | None
    cache_tokens: int | None
    has_trajectory: bool = False
    tool_calls: int | None = None
    tool_errors: int | None = None
    tool_results_missing: int | None = None


def _read_json_dict(path: Path) -> dict[str, Any]:
    """JSON ファイルを dict として読む。JSON オブジェクトでなければ理由を添えて失敗させる。"""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"JSON の解析に失敗した: {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"JSON の最上位がオブジェクトではない: {path}")
    return data


def _read_optional_json_dict(path: Path) -> dict[str, Any] | None:
    """ファイルが存在すれば JSON dict を返し、無ければ None を返す。"""
    return _read_json_dict(path) if path.is_file() else None


def _is_int(value: Any) -> bool:
    """bool を除外して整数かを判定する（Python では bool が int のサブクラスのため）。"""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    """bool と非有限浮動小数点数を除いた数値かを判定する。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(value)


def _is_timeout_exception(exception_type: str) -> bool:
    """Harbor の例外名が時間切れを表すかを判定する。"""
    return exception_type in _TIMEOUT_EXACT_NAMES or exception_type.endswith(_TIMEOUT_SUFFIXES)


def _extract_reward(verifier_result: Any, trial_name: str) -> float | int | None:
    """verifier_result.rewards から課題の単一スコアを取り出す。値が無ければ None を返す。"""
    if verifier_result is None:
        return None
    if not isinstance(verifier_result, Mapping):
        raise ValueError(f"verifier_result の形式が不正: {trial_name}")
    rewards = verifier_result.get("rewards")
    if not rewards:
        return None
    if not isinstance(rewards, Mapping):
        raise ValueError(f"verifier_result.rewards の形式が不正: {trial_name}")

    if "reward" in rewards:
        value = rewards["reward"]
    elif len(rewards) == 1:
        value = next(iter(rewards.values()))
    else:
        keys = ", ".join(sorted(str(k) for k in rewards))
        raise ValueError(f"rewards に reward キーが無く複数項目があるため合否を決められない ({trial_name}): {keys}")

    if not _is_number(value):
        raise ValueError(f"reward が有限な数値ではない ({trial_name}): {value!r}")
    return value


def _recorded_exceptions(trial_data: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """試行直下と各ステップに記録された exception_info を、Harbor の順序どおりに集める。"""
    exceptions: list[Mapping[str, Any]] = []
    top = trial_data.get("exception_info")
    if isinstance(top, Mapping):
        exceptions.append(top)
    steps = trial_data.get("step_results")
    if isinstance(steps, Sequence) and not isinstance(steps, (str, bytes)):
        for step in steps:
            if isinstance(step, Mapping) and isinstance(step.get("exception_info"), Mapping):
                exceptions.append(step["exception_info"])
    return exceptions


def _resolve_reward_valid(
    trial_data: Mapping[str, Any],
    reward: float | int | None,
    exceptions: Sequence[Mapping[str, Any]],
) -> bool:
    """試行の reward が有効かを決める。Harbor が書き出した reward_valid を優先して使う。"""
    explicit = trial_data.get("reward_valid")
    if isinstance(explicit, bool):
        return explicit
    # reward_valid が省略された古い出力では、Harbor の TrialResult.reward_valid と同じ条件で補う
    if reward is None:
        return False
    for exc in exceptions:
        policy = exc.get("policy")
        if isinstance(policy, Mapping) and policy.get("has_valid_reward") is False:
            return False
    return True


def _timing_duration_s(timing: Any, trial_name: str) -> float | None:
    """TimingInfo 相当の dict から終了 − 開始の秒数を返す。片方でも欠けていれば None。"""
    if not isinstance(timing, Mapping):
        return None
    started_raw = timing.get("started_at")
    finished_raw = timing.get("finished_at")
    if not isinstance(started_raw, str) or not isinstance(finished_raw, str):
        return None
    try:
        started = datetime.fromisoformat(started_raw)
        finished = datetime.fromisoformat(finished_raw)
        seconds = (finished - started).total_seconds()
    except (ValueError, TypeError) as exc:
        raise ValueError(f"agent_execution の時刻が不正 ({trial_name}): {exc}") from exc
    if seconds < 0:
        raise ValueError(f"agent_execution の終了時刻が開始時刻より前 ({trial_name}): {seconds}s")
    return seconds


def _extract_agent_duration_s(trial_data: Mapping[str, Any], trial_name: str) -> float | None:
    """1試行の agent_execution の所要秒数を返す。複数ステップ試行では全ステップの合計を使う。"""
    top = _timing_duration_s(trial_data.get("agent_execution"), trial_name)
    if top is not None:
        return top
    steps = trial_data.get("step_results")
    if not isinstance(steps, Sequence) or isinstance(steps, (str, bytes)) or not steps:
        return None
    step_durations: list[float] = []
    for step in steps:
        if not isinstance(step, Mapping):
            return None
        dur = _timing_duration_s(step.get("agent_execution"), trial_name)
        if dur is None:
            return None
        step_durations.append(dur)
    return sum(step_durations)


def _extract_trial_tokens(trial_data: Mapping[str, Any], trial_name: str) -> tuple[int | None, int | None, int | None]:
    """1試行の入力・出力・キャッシュトークン数を返す。複数ステップ試行は全ステップを合計する。"""
    contexts: list[Mapping[str, Any]] = []
    agent_result = trial_data.get("agent_result")
    if isinstance(agent_result, Mapping):
        contexts.append(agent_result)
    else:
        steps = trial_data.get("step_results")
        if isinstance(steps, Sequence) and not isinstance(steps, (str, bytes)):
            for step in steps:
                if isinstance(step, Mapping) and isinstance(step.get("agent_result"), Mapping):
                    contexts.append(step["agent_result"])

    totals: list[int | None] = []
    for harbor_key, _ in _TOKEN_FIELDS:
        acc: int | None = None
        for ctx in contexts:
            raw = ctx.get(harbor_key)
            if raw is None:
                continue
            if not _is_int(raw):
                raise ValueError(f"{harbor_key} が整数ではない ({trial_name}): {raw!r}")
            acc = (acc or 0) + raw
        totals.append(acc)
    return totals[0], totals[1], totals[2]


def parse_trial_result(
    trial_data: Mapping[str, Any],
    fallback_name: str,
    *,
    tool_stats: TrajectoryToolStats | None = None,
) -> TrialSummary:
    """TrialResult の dict を LocalBench の評価規則に沿って 1 試行分の要約へ変換する。"""
    trial_name = str(trial_data.get("trial_name") or fallback_name)
    task_name = str(trial_data.get("task_name") or trial_name)
    reward = _extract_reward(trial_data.get("verifier_result"), trial_name)
    exceptions = _recorded_exceptions(trial_data)
    exception_types = [str(exc["exception_type"]) for exc in exceptions if exc.get("exception_type")]
    exception_type = exception_types[0] if exception_types else None
    reward_valid = _resolve_reward_valid(trial_data, reward, exceptions)
    is_timeout = any(_is_timeout_exception(t) for t in exception_types)
    has_error = bool(exception_types) and not is_timeout
    # 無効・例外・時間切れは、verifier が 1 を返していても不合格として扱う
    passed = bool(reward_valid and not exception_types and reward is not None and reward >= 1)
    duration_s = _extract_agent_duration_s(trial_data, trial_name)
    input_tokens, output_tokens, cache_tokens = _extract_trial_tokens(trial_data, trial_name)
    return TrialSummary(
        task_name=task_name,
        trial_name=trial_name,
        reward=reward,
        reward_valid=reward_valid,
        passed=passed,
        duration_s=duration_s,
        exception_type=exception_type,
        is_timeout=is_timeout,
        has_error=has_error,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        cache_tokens=cache_tokens,
        has_trajectory=tool_stats is not None,
        tool_calls=tool_stats.tool_calls if tool_stats is not None else None,
        tool_errors=tool_stats.tool_errors if tool_stats is not None else None,
        tool_results_missing=tool_stats.tool_results_missing if tool_stats is not None else None,
    )


def _incomplete_trial_summary(
    trial_config: Mapping[str, Any],
    fallback_name: str,
    *,
    tool_stats: TrajectoryToolStats | None = None,
) -> TrialSummary:
    """result.json が無い未完了試行ディレクトリ（config.json のみ）を無効試行として要約する。"""
    trial_name = str(trial_config.get("trial_name") or fallback_name)
    task = trial_config.get("task")
    task_name = trial_name
    if isinstance(task, Mapping):
        if task.get("name"):
            task_name = str(task["name"])
        elif task.get("path"):
            task_name = Path(str(task["path"])).name
    return TrialSummary(
        task_name=task_name,
        trial_name=trial_name,
        reward=None,
        reward_valid=False,
        passed=False,
        duration_s=None,
        exception_type=None,
        is_timeout=False,
        has_error=False,
        input_tokens=None,
        output_tokens=None,
        cache_tokens=None,
        has_trajectory=tool_stats is not None,
        tool_calls=tool_stats.tool_calls if tool_stats is not None else None,
        tool_errors=tool_stats.tool_errors if tool_stats is not None else None,
        tool_results_missing=tool_stats.tool_results_missing if tool_stats is not None else None,
    )


def _load_trial_tool_stats(trial_dir: Path, harness_id: str) -> TrajectoryToolStats | None:
    """試行ディレクトリ内の agent/trajectory.json を読み、ツール呼び出しと失敗を数えて返す。"""
    trajectory_data = _read_optional_json_dict(trial_dir / "agent" / "trajectory.json")
    if trajectory_data is None:
        return None
    return count_trajectory_tool_errors(trajectory_data, harness_id)


def _validate_single_run_config(job_config: Mapping[str, Any] | None) -> None:
    """1つのハーネス × 1回試行のジョブであることを確かめ、混在による誤集計を防ぐ。"""
    if job_config is None:
        return
    agents = job_config.get("agents")
    if isinstance(agents, list) and len(agents) > 1:
        raise ValueError(f"複数の agent が含まれるジョブは変換できない（{len(agents)} 件）")
    samples = job_config.get("n_samples", job_config.get("n_attempts"))
    if _is_int(samples) and samples > 1:
        raise ValueError(f"n_samples={samples} の複数試行ジョブは未対応（n_samples=1 のみ対応）")


def _resolve_total_tasks(
    job_result: Mapping[str, Any] | None,
    job_lock: Mapping[str, Any] | None,
    job_config: Mapping[str, Any] | None,
    discovered_count: int,
) -> int:
    """合格率の分母となるジョブの課題数を決める。Harbor の n_total_trials を最優先にする。"""
    if job_result is not None and _is_int(job_result.get("n_total_trials")):
        total = int(job_result["n_total_trials"])
    elif job_lock is not None and isinstance(job_lock.get("trials"), list) and job_lock["trials"]:
        total = len(job_lock["trials"])
    elif job_config is not None:
        datasets = job_config.get("datasets") or []
        tasks = job_config.get("tasks") or []
        if isinstance(datasets, list) and isinstance(tasks, list):
            if not datasets and tasks:
                total = len(tasks)
            elif datasets and all(isinstance(d, Mapping) and _is_int(d.get("n_tasks")) for d in datasets):
                total = sum(int(d["n_tasks"]) for d in datasets) + len(tasks)
            else:
                total = discovered_count
        else:
            total = discovered_count
    else:
        total = discovered_count

    if total <= 0:
        raise ValueError("ジョブの課題数が 0 件のため集計できない")
    if discovered_count > total:
        raise ValueError(f"試行ディレクトリ数 ({discovered_count}) がジョブの課題数 ({total}) を超えている")
    return total


def _aggregate_token_metric(values: Sequence[int | None], total_tasks: int) -> dict[str, int | float | None]:
    """トークン数の合計・1課題あたりの平均・欠損件数をまとめる。"""
    present = [v for v in values if v is not None]
    missing = total_tasks - len(present)
    if not present:
        return {"total": None, "per_task": None, "missing": missing}
    total_tokens = sum(present)
    return {
        "total": total_tokens,
        "per_task": total_tokens / len(present),
        "missing": missing,
    }


def _extract_harbor_version(job_lock: Mapping[str, Any] | None) -> str | None:
    """lock.json の harbor.version から Harbor の版を取り出す。無ければ None を返す。"""
    if job_lock is None:
        return None
    harbor = job_lock.get("harbor")
    if isinstance(harbor, Mapping) and harbor.get("version"):
        return str(harbor["version"])
    return None


def _extract_job_finished(job_result: Mapping[str, Any] | None) -> bool:
    """ジョブ直下の result.json に finished_at があれば完了とみなす。

    Harbor は中断・例外で終わったジョブの result.json に finished_at を書かないため、未完了の判定に使う。
    """
    return job_result is not None and bool(job_result.get("finished_at"))


def _extract_job_task_limit(job_config: Mapping[str, Any] | None) -> int | None:
    """config.json の datasets[].n_tasks（harbor run の -l）を返す。指定が無ければ None。"""
    if job_config is None:
        return None
    datasets = job_config.get("datasets")
    if not isinstance(datasets, list):
        return None
    limits = [int(d["n_tasks"]) for d in datasets if isinstance(d, Mapping) and _is_int(d.get("n_tasks"))]
    return min(limits) if limits else None


def aggregate_trials(
    trials: Sequence[TrialSummary],
    *,
    total_tasks: int,
    job_name: str,
    harbor_version: str | None,
    harness_id: str,
    job_finished: bool = True,
    job_task_limit: int | None = None,
) -> dict[str, Any]:
    """試行ごとの要約から、LocalBench の RunRecord.metrics に格納する dict を計算する。"""
    if total_tasks <= 0:
        raise ValueError("ジョブの課題数が 0 件のため集計できない")
    if len(trials) > total_tasks:
        raise ValueError(f"試行件数 ({len(trials)}) がジョブの課題数 ({total_tasks}) を超えている")

    ordered = sorted(trials, key=lambda t: (t.task_name, t.trial_name))
    # ジョブで予定されていたが試行結果が書き出されていない課題も、分母・無効・時間欠損に含める
    missing_trials = total_tasks - len(ordered)

    passed = sum(1 for t in ordered if t.passed)
    invalid = sum(1 for t in ordered if not t.reward_valid) + missing_trials
    errors = sum(1 for t in ordered if t.has_error)
    timeouts = sum(1 for t in ordered if t.is_timeout)

    durations = [t.duration_s for t in ordered if t.duration_s is not None]
    time_missing = total_tasks - len(durations)
    time_per_task_min = (sum(durations) / len(durations)) / 60.0 if durations else None

    rule_name, predicate = resolve_tool_error_rule(harness_id)
    with_trajectory = [t for t in ordered if t.has_trajectory]
    tool_trajectory_missing = total_tasks - len(with_trajectory)
    tool_calls = sum(t.tool_calls for t in with_trajectory if t.tool_calls is not None)
    tool_results_missing = sum(t.tool_results_missing for t in with_trajectory if t.tool_results_missing is not None)
    if predicate is not None:
        tool_errors: int | None = sum(t.tool_errors for t in with_trajectory if t.tool_errors is not None)
        tool_error_rate: float | None = tool_errors / tool_calls if tool_calls > 0 else None
    else:
        tool_errors = None
        tool_error_rate = None

    per_task = [
        {
            "task_name": t.task_name,
            "trial_name": t.trial_name,
            "reward": t.reward,
            "reward_valid": t.reward_valid,
            "passed": t.passed,
            "duration_s": t.duration_s,
            "exception_type": t.exception_type,
            "tool_calls": t.tool_calls,
            "tool_errors": t.tool_errors,
        }
        for t in ordered
    ]

    return {
        "pass_rate": passed / total_tasks,
        "passed": passed,
        "total": total_tasks,
        "invalid": invalid,
        "errors": errors,
        "timeouts": timeouts,
        "time_per_task_min": time_per_task_min,
        "time_missing": time_missing,
        "tool_calls": tool_calls,
        "tool_errors": tool_errors,
        "tool_results_missing": tool_results_missing,
        "tool_error_rate": tool_error_rate,
        "tool_error_rule": rule_name,
        "tool_trajectory_missing": tool_trajectory_missing,
        "input_tokens": _aggregate_token_metric([t.input_tokens for t in ordered], total_tasks),
        "output_tokens": _aggregate_token_metric([t.output_tokens for t in ordered], total_tasks),
        "cache_tokens": _aggregate_token_metric([t.cache_tokens for t in ordered], total_tasks),
        "per_task": per_task,
        "job_name": job_name,
        "harbor_version": harbor_version,
        "job_finished": job_finished,
        "job_task_limit": job_task_limit,
    }


def summarize_harbor_job(job_dir: Path, harness_id: str) -> dict[str, Any]:
    """Harbor のジョブディレクトリを読み、LocalBench の metrics dict に集計して返す。"""
    if not harness_id.strip():
        raise ValueError("harness_id が空のため集計できない")
    if not job_dir.exists():
        raise FileNotFoundError(f"ジョブディレクトリが無い: {job_dir}")
    if not job_dir.is_dir():
        raise ValueError(f"ジョブのパスがディレクトリではない: {job_dir}")

    job_config = _read_optional_json_dict(job_dir / "config.json")
    job_result = _read_optional_json_dict(job_dir / "result.json")
    job_lock = _read_optional_json_dict(job_dir / "lock.json")
    _validate_single_run_config(job_config)

    trials: list[TrialSummary] = []
    for entry in sorted(job_dir.iterdir()):
        if not entry.is_dir():
            continue
        result_path = entry / "result.json"
        config_path = entry / "config.json"
        if result_path.is_file():
            tool_stats = _load_trial_tool_stats(entry, harness_id)
            trials.append(parse_trial_result(_read_json_dict(result_path), entry.name, tool_stats=tool_stats))
        elif config_path.is_file():
            tool_stats = _load_trial_tool_stats(entry, harness_id)
            trials.append(_incomplete_trial_summary(_read_json_dict(config_path), entry.name, tool_stats=tool_stats))

    if job_config is None and job_result is None and job_lock is None and not trials:
        raise ValueError(f"Harbor のジョブファイルが見つからない: {job_dir}")

    total_tasks = _resolve_total_tasks(job_result, job_lock, job_config, len(trials))
    job_name = str(job_config["job_name"]) if job_config and job_config.get("job_name") else job_dir.name
    harbor_version = _extract_harbor_version(job_lock)
    return aggregate_trials(
        trials,
        total_tasks=total_tasks,
        job_name=job_name,
        harbor_version=harbor_version,
        harness_id=harness_id,
        job_finished=_extract_job_finished(job_result),
        job_task_limit=_extract_job_task_limit(job_config),
    )


def _task_key(name: str) -> str:
    """課題名から組織の部分を除いた名前を返す（swe-bench/django__django-11451 → django__django-11451）。"""
    return name.rsplit("/", 1)[-1]


def judge_job_status(
    metrics: Mapping[str, Any],
    *,
    expected_task_ids: Sequence[str] | None,
    expected_n_tasks: int | None,
    limit: int | None = None,
    harbor_returncode: int | None = None,
    incomplete_reason: str | None = None,
) -> tuple[str, str | None]:
    """集計済みのジョブが正式な結果として使えるかを判定し、(status, 理由) を返す。

    試走（--limit 付き）は trial、Harbor の非ゼロ終了・未完了・予定した課題集合との不一致は incomplete とする。
    incomplete_reason は、ジョブの中身からは分からない理由（推論サーバが途中で落ちたなど）を呼び出し側が渡す。
    個々の試行の例外や時間切れは分母に残す不合格であり、ここでは不一致として扱わない。
    """
    reasons: list[str] = []
    job_limit = metrics.get("job_task_limit")
    is_trial = limit is not None or job_limit is not None
    if is_trial:
        shown = limit if limit is not None else job_limit
        reasons.append(f"--limit {shown} の試走")
    if harbor_returncode is not None and harbor_returncode != 0:
        reasons.append(f"harbor run が終了コード {harbor_returncode} で終わった")
    if incomplete_reason is not None:
        reasons.append(incomplete_reason)
    if not metrics.get("job_finished"):
        reasons.append("Harbor のジョブが完了していない（result.json に finished_at が無い）")

    # Harbor が試行に記録する課題名は「組織/課題」（例 localbench/own-paperapp-01）で、設定の task_ids は組織を
    # 付けない書き方もある。組織の有無で同じ課題を別物と数えないよう、最後の「/」より後ろの名前でそろえて比べる
    names = [_task_key(str(t["task_name"])) for t in metrics.get("per_task", [])]
    if not expected_task_ids:
        reasons.append("ベンチ設定に task_ids が無く、予定した課題の集合を確かめられない")
    else:
        expected = [_task_key(str(tid)) for tid in expected_task_ids]
        duplicated = sorted({n for n in names if names.count(n) > 1})
        missing = sorted(set(expected) - set(names))
        unexpected = sorted(set(names) - set(expected))
        if duplicated:
            reasons.append(f"同じ課題の試行が重複している: {', '.join(duplicated)}")
        if missing:
            reasons.append(f"予定した課題の試行が無い（{len(missing)} 件）: {', '.join(missing)}")
        if unexpected:
            reasons.append(f"予定に無い課題の試行がある: {', '.join(unexpected)}")
        if expected_n_tasks is not None and len(expected) != expected_n_tasks:
            reasons.append(f"ベンチ設定の task_ids が {len(expected)} 件で、n_tasks={expected_n_tasks} と合わない")
    if expected_n_tasks is not None and metrics.get("total") != expected_n_tasks:
        reasons.append(f"ジョブの課題数 {metrics.get('total')} が n_tasks={expected_n_tasks} と合わない")

    if is_trial:
        return STATUS_TRIAL, "; ".join(reasons)
    if reasons:
        return STATUS_INCOMPLETE, "; ".join(reasons)
    return STATUS_OK, None


def load_harbor_job_config(job_dir: Path) -> dict[str, Any] | None:
    """記録の控えに含めるため、ジョブ直下の config.json があれば dict として読む。"""
    if not job_dir.is_dir():
        return None
    return _read_optional_json_dict(job_dir / "config.json")


def build_run_record(
    metrics: dict[str, Any],
    *,
    weights_id: str,
    server_id: str,
    engine_id: str,
    bench_id: str,
    harness_id: str,
    base_model_id: str = "",
    host_id: str = "emma",
    production_paused: bool = True,
    environment: dict[str, Any] | None = None,
    engine_stats: dict[str, Any] | None = None,
    config: dict[str, Any] | None = None,
    status: str = "ok",
    error: str | None = None,
    run_id: str | None = None,
    created_at: str | None = None,
) -> RunRecord:
    """集計済みの metrics と呼び出し側が与える構成情報から RunRecord を組み立てる。"""
    if created_at is None:
        now = datetime.now().astimezone()
        resolved_created_at = now.isoformat(timespec="seconds")
        stamp = now.strftime("%Y%m%dT%H%M%S")
    else:
        resolved_created_at = created_at
        stamp = datetime.fromisoformat(created_at).strftime("%Y%m%dT%H%M%S")

    resolved_run_id = run_id or f"{stamp}__{weights_id}__{server_id}__{harness_id}"
    return RunRecord(
        run_id=resolved_run_id,
        created_at=resolved_created_at,
        status=status,
        weights_id=weights_id,
        base_model_id=base_model_id,
        engine_id=engine_id,
        server_id=server_id,
        bench_id=bench_id,
        host_id=host_id,
        production_paused=production_paused,
        environment=dict(environment) if environment is not None else {},
        engine_stats=dict(engine_stats) if engine_stats is not None else {},
        metrics=metrics,
        config=dict(config) if config is not None else {},
        error=error,
        harness_id=harness_id,
    )


def import_harbor_job(
    job_dir: Path,
    results_dir: Path,
    *,
    weights_id: str,
    server_id: str,
    engine_id: str,
    bench_id: str,
    harness_id: str,
    expected_task_ids: Sequence[str] | None,
    expected_n_tasks: int | None,
    limit: int | None = None,
    harbor_returncode: int | None = None,
    incomplete_reason: str | None = None,
    base_model_id: str = "",
    host_id: str = "emma",
    production_paused: bool = True,
    environment: dict[str, Any] | None = None,
    engine_stats: dict[str, Any] | None = None,
    config: dict[str, Any] | None = None,
    run_id: str | None = None,
    created_at: str | None = None,
) -> tuple[RunRecord, Path]:
    """Harbor のジョブディレクトリを集計し、正式な結果かを判定して RunRecord として results_dir へ保存する。

    試走や未完了・不一致のジョブも記録は残すが、status を trial / incomplete にして表から外す。
    """
    metrics = summarize_harbor_job(job_dir, harness_id=harness_id)
    status, error = judge_job_status(
        metrics,
        expected_task_ids=expected_task_ids,
        expected_n_tasks=expected_n_tasks,
        limit=limit,
        harbor_returncode=harbor_returncode,
        incomplete_reason=incomplete_reason,
    )
    record = build_run_record(
        metrics,
        weights_id=weights_id,
        server_id=server_id,
        engine_id=engine_id,
        bench_id=bench_id,
        harness_id=harness_id,
        base_model_id=base_model_id,
        host_id=host_id,
        production_paused=production_paused,
        environment=environment,
        engine_stats=engine_stats,
        config=config,
        status=status,
        error=error,
        run_id=run_id,
        created_at=created_at,
    )
    saved_path = save_record(record, results_dir)
    return record, saved_path
