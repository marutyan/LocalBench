"""Harbor の ATIF 軌跡からツール呼び出し数・失敗数・結果欠損を数える規則を確かめる。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from localbench.codebench.tool_errors import (
    TOOL_ERROR_RULES,
    count_trajectory_tool_errors,
)
from localbench.report.catalog import load_harnesses

# リポジトリ内の conf ディレクトリ
CONF_DIR = Path(__file__).resolve().parents[1] / "conf"


def _trajectory(agent_name: str, steps: list[dict[str, Any]]) -> dict[str, Any]:
    """ATIF 形式の最小の軌跡 dict を組み立てる。"""
    return {
        "schema_version": "ATIF-v1.7",
        "session_id": f"{agent_name}-session",
        "agent": {"name": agent_name, "version": "1.0.0", "model_name": "local"},
        "steps": steps,
    }


def test_rules_cover_all_conf_harnesses() -> None:
    conf_harness_ids = {h.id for h in load_harnesses(CONF_DIR)}
    assert set(TOOL_ERROR_RULES) == conf_harness_ids

    supported = {hid for hid, fn in TOOL_ERROR_RULES.items() if fn is not None}
    unsupported = {hid for hid, fn in TOOL_ERROR_RULES.items() if fn is None}
    assert supported == {"claude-code", "codex", "opencode", "deepseek-harness", "pi"}
    assert unsupported == {"mini-swe-agent", "hermes-agent", "antigravity-sdk"}


def test_claude_code_rule_counts_errors_missing_and_ignores_prose() -> None:
    traj = _trajectory(
        "claude-code",
        [
            {"step_id": 1, "source": "user", "message": "Fix bug"},
            {
                "step_id": 2,
                "source": "agent",
                "message": "Inspecting",
                "tool_calls": [
                    {
                        "tool_call_id": "toolu_ok",
                        "function_name": "Bash",
                        "arguments": {"command": "echo ok"},
                    },
                    {
                        "tool_call_id": "toolu_res_err",
                        "function_name": "Bash",
                        "arguments": {"command": "false"},
                    },
                    {
                        "tool_call_id": "toolu_use_err",
                        "function_name": "Read",
                        "arguments": {"path": "missing.py"},
                        "extra": {"tool_use_is_error": True},
                    },
                    {
                        "tool_call_id": "toolu_status_err",
                        "function_name": "Edit",
                        "arguments": {},
                        "extra": {"status": "failed"},
                    },
                    {
                        # 呼び出し側に失敗の印があっても、対応する結果が無ければ欠けに数え、分子に入れない
                        "tool_call_id": "toolu_missing",
                        "function_name": "Bash",
                        "arguments": {"command": "sleep 999"},
                        "extra": {"tool_use_is_error": True},
                    },
                ],
                "observation": {
                    "results": [
                        {
                            "source_call_id": "toolu_ok",
                            "content": "Traceback (most recent call last): Error: fake error in stdout",
                            "extra": {"tool_result_is_error": False},
                        },
                        {
                            "source_call_id": "toolu_res_err",
                            "content": "[error] tool reported failure",
                            "extra": {"tool_result_is_error": True},
                        },
                        {
                            "source_call_id": "toolu_use_err",
                            "content": "file not found",
                        },
                        {
                            "source_call_id": "toolu_status_err",
                            "content": "edit rejected",
                        },
                    ]
                },
            },
            # 孤立 tool_result（claude_code.py の kind=="tool_call" 経路）: step.extra に印が載る
            {
                "step_id": 3,
                "source": "agent",
                "message": "",
                "tool_calls": [
                    {"tool_call_id": "toolu_orphan_err", "function_name": "Bash", "arguments": {}},
                ],
                "observation": {
                    "results": [{"source_call_id": "toolu_orphan_err", "content": "exit 1"}],
                },
                "extra": {"tool_result_is_error": True},
            },
            {
                "step_id": 4,
                "source": "agent",
                "message": "",
                "tool_calls": [
                    {"tool_call_id": "toolu_orphan_ok", "function_name": "Bash", "arguments": {}},
                ],
                "observation": {
                    "results": [{"source_call_id": "toolu_orphan_ok", "content": "Error: not flagged"}],
                },
                "extra": {"status": "completed"},
            },
        ],
    )

    stats = count_trajectory_tool_errors(traj, "claude-code")
    assert stats.tool_calls == 7
    assert stats.tool_errors == 4
    assert stats.tool_results_missing == 1
    assert stats.rule_name == "claude-code"


def test_codex_rule_counts_bundled_single_call_errors_and_missing() -> None:
    traj = _trajectory(
        "codex",
        [
            {"step_id": 1, "source": "user", "message": "Fix bug"},
            # 通常（bundled）ステップ: step.extra.tool_call_details[call_id] に status / metadata が載る
            {
                "step_id": 2,
                "source": "agent",
                "message": "Running checks",
                "tool_calls": [
                    {"tool_call_id": "call_ok", "function_name": "shell", "arguments": {"command": "ls"}},
                    {"tool_call_id": "call_exit_err", "function_name": "shell", "arguments": {"command": "pytest"}},
                    {"tool_call_id": "call_status_err", "function_name": "web_search_call", "arguments": {}},
                    {"tool_call_id": "call_plain_ok", "function_name": "shell", "arguments": {"command": "cat a"}},
                    {"tool_call_id": "call_missing", "function_name": "shell", "arguments": {"command": "hang"}},
                ],
                "observation": {
                    "results": [
                        {"source_call_id": "call_ok", "content": "Error: text only"},
                        {"source_call_id": "call_exit_err", "content": "1 failed"},
                        {"source_call_id": "call_status_err"},
                        {"source_call_id": "call_plain_ok", "content": "Process exited with code 2"},
                    ]
                },
                "extra": {
                    "api_call_id": "api_call_1",
                    "tool_call_details": {
                        "call_ok": {"status": "completed", "metadata": {"exit_code": 0}},
                        "call_exit_err": {"status": "completed", "metadata": {"exit_code": 1}},
                        "call_status_err": {"status": "failed"},
                        # 結果が欠けている呼び出しは失敗に数えない
                        "call_missing": {"status": "failed", "metadata": {"exit_code": 1}},
                    },
                },
            },
            # 単一（kind=="tool_call"）ステップ: step.extra 直下に status / tool_metadata が載る
            {
                "step_id": 3,
                "source": "agent",
                "message": "",
                "tool_calls": [{"tool_call_id": "single_status_err", "function_name": "shell", "arguments": {}}],
                "observation": {"results": [{"source_call_id": "single_status_err", "content": "failed"}]},
                "extra": {"status": "error"},
            },
            {
                "step_id": 4,
                "source": "agent",
                "message": "",
                "tool_calls": [{"tool_call_id": "single_exit_err", "function_name": "shell", "arguments": {}}],
                "observation": {"results": [{"source_call_id": "single_exit_err", "content": "not found"}]},
                "extra": {"tool_metadata": {"exit_code": 127}},
            },
            {
                "step_id": 5,
                "source": "agent",
                "message": "",
                "tool_calls": [{"tool_call_id": "single_ok", "function_name": "shell", "arguments": {}}],
                "observation": {"results": [{"source_call_id": "single_ok", "content": "ok"}]},
                "extra": {"status": "completed", "tool_metadata": {"exit_code": 0}},
            },
        ],
    )

    stats = count_trajectory_tool_errors(traj, "codex")
    assert stats.tool_calls == 8
    assert stats.tool_errors == 4
    assert stats.tool_results_missing == 1
    assert stats.rule_name == "codex"


def test_opencode_rule_counts_extra_error_and_missing() -> None:
    traj = _trajectory(
        "opencode",
        [
            {"step_id": 1, "source": "user", "message": "Fix bug"},
            {
                "step_id": 2,
                "source": "agent",
                "message": "",
                "tool_calls": [
                    {"tool_call_id": "call_ok", "function_name": "bash", "arguments": {"command": "echo hi"}},
                    {"tool_call_id": "call_str_err", "function_name": "read", "arguments": {"path": "x"}},
                    {"tool_call_id": "call_dict_err", "function_name": "edit", "arguments": {}},
                    {"tool_call_id": "call_missing", "function_name": "bash", "arguments": {"command": "sleep 9"}},
                ],
                "observation": {
                    "results": [
                        {"source_call_id": "call_ok", "content": "Error: stderr line"},
                        {
                            "source_call_id": "call_str_err",
                            "content": "ENOENT: no such file",
                            "extra": {"error": "ENOENT: no such file"},
                        },
                        {
                            "source_call_id": "call_dict_err",
                            "content": "{'message': 'permission denied'}",
                            "extra": {"error": {"message": "permission denied"}},
                        },
                    ]
                },
            },
        ],
    )

    stats = count_trajectory_tool_errors(traj, "opencode")
    assert stats.tool_calls == 4
    assert stats.tool_errors == 2
    assert stats.tool_results_missing == 1
    assert stats.rule_name == "opencode"


def test_deepseek_harness_rule_counts_status_error_and_missing() -> None:
    traj = _trajectory(
        "deepseek-harness",
        [
            {"step_id": 1, "source": "user", "message": "Fix bug"},
            {
                "step_id": 2,
                "source": "agent",
                "message": "Checking workspace.",
                "tool_calls": [
                    {"tool_call_id": "call_ok", "function_name": "bash", "arguments": {"command": "ls"}},
                    {"tool_call_id": "call_both", "function_name": "bash", "arguments": {"command": "cat none"}},
                    {"tool_call_id": "call_status_only", "function_name": "bash", "arguments": {"command": "false"}},
                    {"tool_call_id": "call_error_only", "function_name": "read", "arguments": {"path": "x"}},
                    {"tool_call_id": "call_missing", "function_name": "bash", "arguments": {"command": "sleep 9"}},
                ],
                "observation": {
                    "results": [
                        {
                            "source_call_id": "call_ok",
                            "content": "Error: harmless text",
                            "extra": {"status": "completed"},
                        },
                        {
                            "source_call_id": "call_both",
                            "content": '{"code": "ENOENT", "message": "not found"}',
                            "extra": {
                                "status": "error",
                                "error": {"code": "ENOENT", "message": "not found"},
                            },
                        },
                        {
                            "source_call_id": "call_status_only",
                            "content": "",
                            "extra": {"status": "error"},
                        },
                        {
                            "source_call_id": "call_error_only",
                            "content": "timeout",
                            "extra": {"error": "timeout"},
                        },
                    ]
                },
            },
        ],
    )

    stats = count_trajectory_tool_errors(traj, "deepseek-harness")
    assert stats.tool_calls == 5
    assert stats.tool_errors == 3
    assert stats.tool_results_missing == 1
    assert stats.rule_name == "deepseek-harness"


def test_pi_rule_counts_is_error_and_missing() -> None:
    traj = _trajectory(
        "pi",
        [
            {"step_id": 1, "source": "user", "message": "Fix bug"},
            {
                "step_id": 2,
                "source": "agent",
                "message": "",
                "tool_calls": [
                    {"tool_call_id": "call_ok", "function_name": "bash", "arguments": {"command": "ls"}},
                    {"tool_call_id": "call_err", "function_name": "bash", "arguments": {"command": "false"}},
                    {"tool_call_id": "call_missing", "function_name": "bash", "arguments": {"command": "sleep 9"}},
                ],
                "observation": {
                    "results": [
                        {
                            "source_call_id": "call_ok",
                            "content": "Error: command failed",
                            "extra": {"tool_name": "bash", "is_error": False},
                        },
                        {
                            "source_call_id": "call_err",
                            "content": "exit code 1",
                            "extra": {"tool_name": "bash", "is_error": True},
                        },
                    ]
                },
            },
        ],
    )

    stats = count_trajectory_tool_errors(traj, "pi")
    assert stats.tool_calls == 3
    assert stats.tool_errors == 1
    assert stats.tool_results_missing == 1
    assert stats.rule_name == "pi"


@pytest.mark.parametrize(
    ("harness_id", "include_source_call_id"),
    [
        # mini-swe-agent の chat completions 変換は source_call_id を付けない
        ("mini-swe-agent", False),
        ("hermes-agent", True),
        ("antigravity-sdk", True),
        ("unknown-future-harness", True),
    ],
)
def test_unsupported_harnesses_return_none_errors_and_count_calls_and_missing(
    harness_id: str,
    include_source_call_id: bool,
) -> None:
    result_entry: dict[str, Any] = {"content": "Traceback: Error: failed"}
    if include_source_call_id:
        result_entry["source_call_id"] = "call_1"

    traj = _trajectory(
        harness_id,
        [
            {"step_id": 1, "source": "user", "message": "Fix bug"},
            {
                "step_id": 2,
                "source": "agent",
                "message": "Running",
                "tool_calls": [
                    {"tool_call_id": "call_1", "function_name": "bash", "arguments": {"command": "false"}},
                    {"tool_call_id": "call_2", "function_name": "bash", "arguments": {"command": "sleep 9"}},
                ],
                "observation": {"results": [result_entry]},
            },
        ],
    )

    stats = count_trajectory_tool_errors(traj, harness_id)
    assert stats.tool_calls == 2
    assert stats.tool_errors is None
    assert stats.tool_results_missing == 1
    assert stats.rule_name == "unsupported"


def test_type_guards_do_not_misclassify_bool_exit_code_or_string_flag() -> None:
    codex_traj = _trajectory(
        "codex",
        [
            {
                "step_id": 1,
                "source": "agent",
                "message": "",
                "tool_calls": [{"tool_call_id": "c1", "function_name": "shell", "arguments": {}}],
                "observation": {"results": [{"source_call_id": "c1", "content": "ok"}]},
                "extra": {"tool_call_details": {"c1": {"metadata": {"exit_code": True}}}},
            }
        ],
    )
    codex_stats = count_trajectory_tool_errors(codex_traj, "codex")
    assert codex_stats.tool_calls == 1
    assert codex_stats.tool_errors == 0
    assert codex_stats.tool_results_missing == 0

    pi_traj = _trajectory(
        "pi",
        [
            {
                "step_id": 1,
                "source": "agent",
                "message": "",
                "tool_calls": [{"tool_call_id": "c1", "function_name": "bash", "arguments": {}}],
                "observation": {
                    "results": [{"source_call_id": "c1", "content": "ok", "extra": {"is_error": "true"}}],
                },
            }
        ],
    )
    pi_stats = count_trajectory_tool_errors(pi_traj, "pi")
    assert pi_stats.tool_calls == 1
    assert pi_stats.tool_errors == 0
    assert pi_stats.tool_results_missing == 0
