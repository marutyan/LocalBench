"""Harbor の ATIF 軌跡（agent/trajectory.json）からツール呼び出し数と失敗数を数える。

ATIF にはツール失敗を表す共通の欄が無いため、ハーネスごとに Harbor（v0.30.0）の
軌跡変換処理が extra に書き出す明示的な印だけを使って判定し、文章の中身からの推測は行わない。
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

# 失敗の印が軌跡に無く、判定できないハーネスへ割り当てる規則名。
UNSUPPORTED_RULE = "unsupported"

# ハーネスが extra.status に書き出す値のうち、明示的にツール失敗を表す文字列（小文字化して照合する）。
_FAILURE_STATUSES = frozenset({"error", "failed"})

# 1件のツール呼び出し・対応する結果・親ステップから「失敗」かを判定する関数の型。
ToolErrorPredicate = Callable[[Mapping[str, Any], Mapping[str, Any], Mapping[str, Any]], bool]


# 1つの ATIF 軌跡から数えたツール呼び出し件数と失敗件数の集計結果。
# 判定不可のハーネスでは tool_errors を None とし、呼び出し数と結果の欠け数だけを残す。
@dataclass(frozen=True)
class TrajectoryToolStats:
    tool_calls: int
    tool_errors: int | None
    tool_results_missing: int
    rule_name: str


def _mapping(value: Any) -> Mapping[str, Any]:
    """辞書（Mapping）であればそのまま返し、それ以外は空辞書を返す。"""
    return value if isinstance(value, Mapping) else {}


def _is_int(value: Any) -> bool:
    """bool を除外して整数かを判定する（Python では bool が int のサブクラスのため）。"""
    return isinstance(value, int) and not isinstance(value, bool)


def _is_failure_status(value: Any) -> bool:
    """status 文字列が明示的な失敗状態（error / failed）か判定する。"""
    return isinstance(value, str) and value.strip().lower() in _FAILURE_STATUSES


def _has_error_value(value: Any) -> bool:
    """extra.error に空でないエラー値が入っているか判定する。"""
    return value is not None and value is not False and value != ""


def _has_nonzero_exit_code(metadata: Any) -> bool:
    """metadata 辞書に 0 以外の整数 exit_code が記録されているか判定する。"""
    if not isinstance(metadata, Mapping):
        return False
    exit_code = metadata.get("exit_code")
    return _is_int(exit_code) and exit_code != 0


def _is_single_call_step(step: Mapping[str, Any]) -> bool:
    """step.tool_calls がちょうど 1 件のステップか判定する（ステップ直下 extra の参照可否に使う）。"""
    tool_calls = step.get("tool_calls")
    return isinstance(tool_calls, Sequence) and not isinstance(tool_calls, (str, bytes)) and len(tool_calls) == 1


def _is_claude_code_tool_error(
    tool_call: Mapping[str, Any],
    result: Mapping[str, Any],
    step: Mapping[str, Any],
) -> bool:
    """Claude Code の軌跡からツール失敗を判定する。

    根拠: Harbor v0.30.0 `src/harbor/agents/installed/claude_code.py`
    - 通常ステップ（972-988, 1864-1878, 1944-1952行）:
      結果の extra に `tool_result_is_error`、呼び出しの extra に `tool_use_is_error` と `status` を書く。
    - 孤立 tool_result ステップ（1021, 1045-1072, 1991-2001行）:
      単一呼び出しステップの extra に `tool_result_is_error` と `status` を書く。
    """
    result_extra = _mapping(result.get("extra"))
    if result_extra.get("tool_result_is_error") is True:
        return True

    call_extra = _mapping(tool_call.get("extra"))
    if call_extra.get("tool_use_is_error") is True or _is_failure_status(call_extra.get("status")):
        return True

    if _is_single_call_step(step):
        step_extra = _mapping(step.get("extra"))
        if step_extra.get("tool_result_is_error") is True or _is_failure_status(step_extra.get("status")):
            return True

    return False


def _is_codex_tool_error(
    tool_call: Mapping[str, Any],
    result: Mapping[str, Any],
    step: Mapping[str, Any],
) -> bool:
    """Codex CLI の軌跡からツール失敗を判定する。

    根拠: Harbor v0.30.0 `src/harbor/agents/installed/codex.py`
    - 通常（bundled）ステップ（936-944, 1317-1334, 1785, 1825, 1835, 1857行）:
      `step.extra.tool_call_details[call_id]` に `status` と JSON 出力由来の `metadata`（`exit_code` 等）を書く。
    - 単一（tool_call）ステップ（1245-1256行）:
      `step.extra` 直下に `status` と `tool_metadata` を書く。
    """
    del result
    step_extra = _mapping(step.get("extra"))
    call_id = tool_call.get("tool_call_id")
    details_map = step_extra.get("tool_call_details")
    if isinstance(details_map, Mapping) and isinstance(call_id, str) and call_id in details_map:
        details = _mapping(details_map.get(call_id))
        return _is_failure_status(details.get("status")) or _has_nonzero_exit_code(details.get("metadata"))

    if _is_single_call_step(step):
        return _is_failure_status(step_extra.get("status")) or _has_nonzero_exit_code(step_extra.get("tool_metadata"))

    return False


def _is_opencode_tool_error(
    tool_call: Mapping[str, Any],
    result: Mapping[str, Any],
    step: Mapping[str, Any],
) -> bool:
    """opencode の軌跡からツール失敗を判定する。

    根拠: Harbor v0.30.0 `src/harbor/agents/installed/opencode.py`
    - 662, 676-688行: `state.get("error")` が None でないとき、結果の extra に `{"error": tool_error}` を書く。
    """
    del tool_call, step
    result_extra = _mapping(result.get("extra"))
    return _has_error_value(result_extra.get("error"))


def _is_deepseek_harness_tool_error(
    tool_call: Mapping[str, Any],
    result: Mapping[str, Any],
    step: Mapping[str, Any],
) -> bool:
    """DeepSeek Harness の軌跡からツール失敗を判定する。

    根拠: Harbor v0.30.0 `src/harbor/agents/installed/deepseek_harness.py`
    - 1157-1187行: `tool_result` イベントの `status` と `error` を結果の extra に書く。
    """
    del tool_call, step
    result_extra = _mapping(result.get("extra"))
    return _has_error_value(result_extra.get("error")) or _is_failure_status(result_extra.get("status"))


def _is_pi_tool_error(
    tool_call: Mapping[str, Any],
    result: Mapping[str, Any],
    step: Mapping[str, Any],
) -> bool:
    """pi の軌跡からツール失敗を判定する。

    根拠: Harbor v0.30.0 `src/harbor/agents/installed/pi.py`
    - 1072-1081行: `toolResult` メッセージの `isError` を結果の extra に `is_error`（bool）として書く。
    """
    del tool_call, step
    result_extra = _mapping(result.get("extra"))
    return result_extra.get("is_error") is True


# conf/harness/*.yaml の全ハーネス ID と、ツール失敗判定規則の対応表。
# None は Harbor または独自エージェントの軌跡変換が失敗の印を書かず判定不可であることを表す。
TOOL_ERROR_RULES: dict[str, ToolErrorPredicate | None] = {
    # Harbor v0.30.0 src/harbor/agents/installed/claude_code.py:972-988, 1021-1072, 1864-1878, 1944-1952, 1991-2001
    "claude-code": _is_claude_code_tool_error,
    # Harbor v0.30.0 src/harbor/agents/installed/codex.py:936-944, 1245-1256, 1317-1334, 1785, 1825, 1835, 1857
    "codex": _is_codex_tool_error,
    # Harbor v0.30.0 src/harbor/agents/installed/opencode.py:662, 676-688
    "opencode": _is_opencode_tool_error,
    # Harbor v0.30.0 src/harbor/agents/installed/deepseek_harness.py:1157-1187
    "deepseek-harness": _is_deepseek_harness_tool_error,
    # Harbor v0.30.0 src/harbor/agents/installed/pi.py:1072-1081
    "pi": _is_pi_tool_error,
    # Harbor v0.30.0 src/harbor/agents/installed/mini_swe_agent.py:143, 211-215, 253-259, 400-412（失敗の印なし）
    "mini-swe-agent": None,
    # localbench harbor_agents.py:569-608 + Harbor hermes.py:484-521（失敗の印なし）
    "hermes-agent": None,
    # localbench harbor_agents.py:267-290（Harbor antigravity_sdk_runner.py:243-265 と同じ構造、失敗の印なし）
    "antigravity-sdk": None,
}


def resolve_tool_error_rule(harness_id: str) -> tuple[str, ToolErrorPredicate | None]:
    """ハーネス ID に対応する規則名と判定関数を返す。未対応・判定不可は ("unsupported", None)。"""
    predicate = TOOL_ERROR_RULES.get(harness_id)
    if predicate is None:
        return UNSUPPORTED_RULE, None
    return harness_id, predicate


def _match_step_results(
    tool_calls: Sequence[Mapping[str, Any]],
    observation: Any,
) -> list[Mapping[str, Any] | None]:
    """ステップ内の各 tool_call に対応する ObservationResult を source_call_id で紐づける。

    全結果に source_call_id が無い場合（mini-swe-agent の chat completions 形式など）のみ順序で対応づける。
    """
    if observation is None:
        return [None] * len(tool_calls)
    if not isinstance(observation, Mapping):
        raise ValueError("軌跡ステップの observation がオブジェクトではない")

    raw_results = observation.get("results")
    if raw_results is None:
        return [None] * len(tool_calls)
    if not isinstance(raw_results, Sequence) or isinstance(raw_results, (str, bytes)):
        raise ValueError("軌跡ステップの observation.results が配列ではない")

    results_by_id: dict[str, Mapping[str, Any]] = {}
    unattributed: list[Mapping[str, Any]] = []
    for item in raw_results:
        if not isinstance(item, Mapping):
            raise ValueError("observation.results の要素がオブジェクトではない")
        source_call_id = item.get("source_call_id")
        if isinstance(source_call_id, str) and source_call_id:
            results_by_id.setdefault(source_call_id, item)
        else:
            unattributed.append(item)

    if not results_by_id and unattributed:
        return [unattributed[i] if i < len(unattributed) else None for i in range(len(tool_calls))]

    matched: list[Mapping[str, Any] | None] = []
    for tc in tool_calls:
        call_id = tc.get("tool_call_id")
        if isinstance(call_id, str) and call_id:
            matched.append(results_by_id.get(call_id))
        else:
            matched.append(None)
    return matched


def count_trajectory_tool_errors(trajectory: Mapping[str, Any], harness_id: str) -> TrajectoryToolStats:
    """ATIF 軌跡 dict 1つから、ツール呼び出し数・失敗数・結果の欠け数を数えて返す。

    agent のステップだけを対象にし、対応する結果が無い呼び出しは失敗数に入れず tool_results_missing に数える。
    判定規則が無いハーネスでは tool_errors を None、rule_name を "unsupported" とする。
    """
    steps = trajectory.get("steps")
    if not isinstance(steps, Sequence) or isinstance(steps, (str, bytes)):
        raise ValueError("軌跡 JSON に steps 配列が無い")

    rule_name, predicate = resolve_tool_error_rule(harness_id)
    total_calls = 0
    total_errors = 0
    missing_results = 0

    for step in steps:
        if not isinstance(step, Mapping):
            raise ValueError("軌跡 JSON の steps 要素がオブジェクトではない")
        if step.get("source") != "agent":
            continue

        raw_calls = step.get("tool_calls")
        if not raw_calls:
            continue
        if not isinstance(raw_calls, Sequence) or isinstance(raw_calls, (str, bytes)):
            raise ValueError("軌跡ステップの tool_calls が配列ではない")

        tool_calls: list[Mapping[str, Any]] = []
        for tc in raw_calls:
            if not isinstance(tc, Mapping):
                raise ValueError("軌跡ステップの tool_calls 要素がオブジェクトではない")
            tool_calls.append(tc)

        matched_results = _match_step_results(tool_calls, step.get("observation"))
        for tc, result in zip(tool_calls, matched_results, strict=True):
            total_calls += 1
            if result is None:
                missing_results += 1
                continue
            if predicate is not None and predicate(tc, result, step):
                total_errors += 1

    return TrajectoryToolStats(
        tool_calls=total_calls,
        tool_errors=total_errors if predicate is not None else None,
        tool_results_missing=missing_results,
        rule_name=rule_name,
    )
