"""localbench-queue の計画検証・コマンド組み立て・済み判定・順次実行・シグナル転送を確かめる。"""

from __future__ import annotations

import hashlib
import os
import signal
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from localbench.codebench.runner import build_harbor_command, load_harbor_agents
from localbench.queue import cli as queue_cli
from localbench.queue.plan import QueuePlan, load_plan
from localbench.queue.runner import (
    STATUS_DONE,
    STATUS_FAILED,
    STATUS_INTERRUPTED,
    STATUS_NOT_RUN,
    STATUS_SKIPPED,
    STATUS_TRIAL,
    check_item_status,
    check_plan_status,
    format_dry_run,
    format_status_table,
    format_summary_table,
    load_bench_records,
    run_queue,
)
from localbench.records import RunRecord, save_record
from localbench.report.catalog import load_servers

REPO_ROOT = Path(__file__).resolve().parents[1]
CONF = REPO_ROOT / "conf"
JST = timezone(timedelta(hours=9))


def _write_plan(tmp_path: Path, text: str, name: str = "plan.yaml") -> Path:
    """テスト用の計画 YAML を一時ディレクトリへ書く。"""
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def _make_record(
    *,
    run_id: str,
    bench_id: str,
    weights_id: str = "gemma4-26b-a4b-it-mxfp4",
    server_id: str = "gemma4-llamacpp-mxfp4-code-np1",
    status: str = "ok",
    harness_id: str | None = None,
    created_at: str = "2026-12-20T01:00:00+09:00",
    metrics: dict[str, Any] | None = None,
) -> RunRecord:
    """テスト用の RunRecord を組み立てる。"""
    return RunRecord(
        run_id=run_id,
        created_at=created_at,
        status=status,
        weights_id=weights_id,
        base_model_id="gemma4-26b-a4b-it",
        engine_id="llamacpp-20261207",
        server_id=server_id,
        bench_id=bench_id,
        host_id="emma",
        production_paused=True,
        metrics=metrics or {},
        harness_id=harness_id,
    )


# 偽の子プロセス。wait() 内で記録書き込みや OS シグナル送出を再現する
class _FakeProcess:
    def __init__(
        self,
        *,
        returncode: int = 0,
        on_wait: Callable[[_FakeProcess], int | None] | None = None,
    ) -> None:
        self._returncode = returncode
        self._on_wait = on_wait
        self._finished = False
        self.received_signals: list[int] = []
        self.cleanup_completed = False

    def poll(self) -> int | None:
        return self._returncode if self._finished else None

    def send_signal(self, sig: int) -> None:
        self.received_signals.append(sig)

    def wait(self) -> int:
        if self._on_wait is not None:
            override = self._on_wait(self)
            if override is not None:
                self._returncode = override
        self._finished = True
        return self._returncode


def _fake_clock(step: float = 12.5) -> Callable[[], float]:
    """呼ぶたびに一定秒数だけ進む偽の単調時計。"""
    current = 100.0

    def _tick() -> float:
        nonlocal current
        value = current
        current += step
        return value

    return _tick


def _fixed_now() -> datetime:
    return datetime(2026, 12, 20, 9, 0, 0, tzinfo=JST)


def test_example_plan_gemma4_coding() -> None:
    plan = load_plan(CONF / "queue" / "gemma4_coding.yaml", conf_dir=CONF)
    assert len(plan.items) == 4

    assert [(i.kind, i.weights_id, i.server_id, i.bench_id, i.harnesses, i.tts_ids) for i in plan.items] == [
        (
            "code",
            "gemma4-26b-a4b-it-mxfp4",
            "gemma4-llamacpp-mxfp4-code-np1",
            "code-swebench-verified",
            ("mini-swe-agent",),
            (),
        ),
        (
            "code",
            "gemma4-26b-a4b-it-mxfp4",
            "gemma4-llamacpp-mxfp4-code-np1",
            "code-terminal-bench",
            ("mini-swe-agent",),
            (),
        ),
        (
            "code",
            "gemma4-26b-a4b-it-mxfp4",
            "gemma4-llamacpp-mxfp4-code-np1",
            "code-own-tasks",
            ("mini-swe-agent",),
            (),
        ),
        (
            "manim",
            "gemma4-26b-a4b-it-mxfp4",
            "gemma4-llamacpp-mxfp4-code-np1",
            "manimbench",
            (),
            ("irodori-v5-small",),
        ),
    ]

    assert [i.command for i in plan.items] == [
        (
            "uv",
            "run",
            "localbench-code",
            "run",
            "mini-swe-agent",
            "-o",
            "weights=gemma4_26b_a4b_it_mxfp4",
            "-o",
            "server=gemma4_26b_a4b_it/llamacpp_mxfp4_code_np1",
            "-o",
            "bench=code_swebench_verified",
        ),
        (
            "uv",
            "run",
            "localbench-code",
            "run",
            "mini-swe-agent",
            "-o",
            "weights=gemma4_26b_a4b_it_mxfp4",
            "-o",
            "server=gemma4_26b_a4b_it/llamacpp_mxfp4_code_np1",
            "-o",
            "bench=code_terminal_bench",
        ),
        (
            "uv",
            "run",
            "localbench-code",
            "run",
            "mini-swe-agent",
            "-o",
            "weights=gemma4_26b_a4b_it_mxfp4",
            "-o",
            "server=gemma4_26b_a4b_it/llamacpp_mxfp4_code_np1",
            "-o",
            "bench=code_own_tasks",
        ),
        (
            "uv",
            "run",
            "localbench-manim",
            "run",
            "-o",
            "weights=gemma4_26b_a4b_it_mxfp4",
            "-o",
            "server=gemma4_26b_a4b_it/llamacpp_mxfp4_code_np1",
            "-o",
            "bench=manim_vit",
            "--tts",
            "irodori-v5-small",
        ),
    ]


def test_example_plan_speed_all() -> None:
    plan = load_plan(CONF / "queue" / "speed_all.yaml", conf_dir=CONF)
    assert len(plan.items) == 2

    servers_by_id = {s.id: s for s in load_servers(CONF)}
    for item in plan.items:
        assert item.kind == "speed"
        assert item.bench_id == "speed"
        assert servers_by_id[item.server_id].status == "candidate"

    assert [i.command for i in plan.items] == [
        (
            "uv",
            "run",
            "localbench",
            "weights=gemma4_26b_a4b_it_mxfp4",
            "server=gemma4_26b_a4b_it/llamacpp_mxfp4_code_np1",
            "bench=speed",
        ),
        (
            "uv",
            "run",
            "localbench",
            "weights=gemma4_26b_a4b_it_ud_iq4_xs",
            "server=gemma4_26b_a4b_it/llamacpp_iq4xs_np8_q4_mtp2",
            "bench=speed",
        ),
    ]


def test_load_plan_builds_commands_for_all_kinds(tmp_path: Path) -> None:
    path = _write_plan(
        tmp_path,
        """
description: 全5種類の組み立て確認
defaults:
  weights: gemma4_26b_a4b_it_mxfp4
  server: gemma4_26b_a4b_it/llamacpp_mxfp4_code_np1
items:
  - kind: speed
    overrides:
      - pause_production=false
  - kind: paperapp
    host: emma
  - kind: paperbot
    overrides:
      - server=gemma4_26b_a4b_it/llamacpp_mxfp4_np16
  - kind: code
    bench: code_swebench_verified
    harnesses: [claude-code, codex]
    limit: 2
    overrides:
      - bench.agent_timeout_multiplier=1.5
  - kind: manim
  - kind: manim
    tts: [irodori-v4.1-small, fish-s2-pro]
""",
    )
    plan = load_plan(path, conf_dir=CONF)
    assert [i.command for i in plan.items] == [
        (
            "uv",
            "run",
            "localbench",
            "weights=gemma4_26b_a4b_it_mxfp4",
            "server=gemma4_26b_a4b_it/llamacpp_mxfp4_code_np1",
            "bench=speed",
            "pause_production=false",
        ),
        (
            "uv",
            "run",
            "localbench",
            "host=emma",
            "weights=gemma4_26b_a4b_it_mxfp4",
            "server=gemma4_26b_a4b_it/llamacpp_mxfp4_code_np1",
            "bench=paperapp_accuracy",
        ),
        (
            "uv",
            "run",
            "localbench",
            "weights=gemma4_26b_a4b_it_mxfp4",
            "server=gemma4_26b_a4b_it/llamacpp_mxfp4_np16",
            "bench=paperbot_dryrun",
        ),
        (
            "uv",
            "run",
            "localbench-code",
            "run",
            "claude-code",
            "codex",
            "-o",
            "weights=gemma4_26b_a4b_it_mxfp4",
            "-o",
            "server=gemma4_26b_a4b_it/llamacpp_mxfp4_code_np1",
            "-o",
            "bench=code_swebench_verified",
            "-o",
            "bench.agent_timeout_multiplier=1.5",
            "--limit",
            "2",
        ),
        (
            "uv",
            "run",
            "localbench-manim",
            "run",
            "-o",
            "weights=gemma4_26b_a4b_it_mxfp4",
            "-o",
            "server=gemma4_26b_a4b_it/llamacpp_mxfp4_code_np1",
            "-o",
            "bench=manim_vit",
        ),
        (
            "uv",
            "run",
            "localbench-manim",
            "run",
            "-o",
            "weights=gemma4_26b_a4b_it_mxfp4",
            "-o",
            "server=gemma4_26b_a4b_it/llamacpp_mxfp4_code_np1",
            "-o",
            "bench=manim_vit",
            "--tts",
            "irodori-v4.1-small",
            "--tts",
            "fish-s2-pro",
        ),
    ]
    assert plan.items[1].bench_id == "paperapp"
    assert plan.items[2].bench_id == "paperbot"
    assert plan.items[2].server_id == "gemma4-llamacpp-mxfp4-np16"
    assert plan.items[4].explicit_tts == ()
    assert plan.items[4].tts_ids == ("irodori-v5-small",)
    assert plan.items[5].tts_ids == ("irodori-v4.1-small", "fish-s2-pro")


@pytest.mark.parametrize(
    ("yaml_text", "match"),
    [
        # 知らない種類
        (
            "items:\n  - kind: unknown\n    weights: gemma4_26b_a4b_it_mxfp4\n"
            "    server: gemma4_26b_a4b_it/llamacpp_mxfp4_code_np1\n",
            "知らない種類",
        ),
        # kind が無い
        (
            "items:\n  - weights: gemma4_26b_a4b_it_mxfp4\n    server: gemma4_26b_a4b_it/llamacpp_mxfp4_code_np1\n",
            "kind が指定されていない",
        ),
        # weights が無い
        (
            "items:\n  - kind: speed\n    server: gemma4_26b_a4b_it/llamacpp_mxfp4_code_np1\n",
            "weights が指定されていない",
        ),
        # server が無い
        (
            "items:\n  - kind: speed\n    weights: gemma4_26b_a4b_it_mxfp4\n",
            "server が指定されていない",
        ),
        # code で bench が無い
        (
            "items:\n  - kind: code\n    weights: gemma4_26b_a4b_it_mxfp4\n"
            "    server: gemma4_26b_a4b_it/llamacpp_mxfp4_code_np1\n    harness: mini-swe-agent\n",
            "bench の指定が必要",
        ),
        # code で harness が無い
        (
            "items:\n  - kind: code\n    weights: gemma4_26b_a4b_it_mxfp4\n"
            "    server: gemma4_26b_a4b_it/llamacpp_mxfp4_code_np1\n    bench: code_swebench_verified\n",
            "harness または harnesses の指定が必要",
        ),
        # code で知らないハーネス
        (
            "items:\n  - kind: code\n    weights: gemma4_26b_a4b_it_mxfp4\n"
            "    server: gemma4_26b_a4b_it/llamacpp_mxfp4_code_np1\n"
            "    bench: code_swebench_verified\n    harness: no-such-harness\n",
            "知らないハーネス ID",
        ),
        # manim で知らない TTS
        (
            "items:\n  - kind: manim\n    weights: gemma4_26b_a4b_it_mxfp4\n"
            "    server: gemma4_26b_a4b_it/llamacpp_mxfp4_code_np1\n    tts: [no-such-tts]\n",
            "知らない TTS ID",
        ),
        # 種類とベンチの不一致
        (
            "items:\n  - kind: speed\n    weights: gemma4_26b_a4b_it_mxfp4\n"
            "    server: gemma4_26b_a4b_it/llamacpp_mxfp4_code_np1\n    bench: paperapp_accuracy\n",
            "は指定できない",
        ),
        # speed に harness を書いた
        (
            "items:\n  - kind: speed\n    weights: gemma4_26b_a4b_it_mxfp4\n"
            "    server: gemma4_26b_a4b_it/llamacpp_mxfp4_code_np1\n    harness: mini-swe-agent\n",
            "harness / harnesses を指定できない",
        ),
        # code の limit が不正（0 や bool）
        (
            "items:\n  - kind: code\n    weights: gemma4_26b_a4b_it_mxfp4\n"
            "    server: gemma4_26b_a4b_it/llamacpp_mxfp4_code_np1\n"
            "    bench: code_swebench_verified\n    harness: mini-swe-agent\n    limit: 0\n",
            "1以上の整数",
        ),
        (
            "items:\n  - kind: code\n    weights: gemma4_26b_a4b_it_mxfp4\n"
            "    server: gemma4_26b_a4b_it/llamacpp_mxfp4_code_np1\n"
            "    bench: code_swebench_verified\n    harness: mini-swe-agent\n    limit: true\n",
            "1以上の整数",
        ),
        # code で harness と harnesses を同時指定
        (
            "items:\n  - kind: code\n    weights: gemma4_26b_a4b_it_mxfp4\n"
            "    server: gemma4_26b_a4b_it/llamacpp_mxfp4_code_np1\n"
            "    bench: code_swebench_verified\n    harness: codex\n    harnesses: [codex]\n",
            "同時に指定できない",
        ),
        # code に tts を指定
        (
            "items:\n  - kind: code\n    weights: gemma4_26b_a4b_it_mxfp4\n"
            "    server: gemma4_26b_a4b_it/llamacpp_mxfp4_code_np1\n"
            "    bench: code_swebench_verified\n    harness: codex\n    tts: [irodori-v4.1-small]\n",
            "tts を指定できない",
        ),
        # manim に limit を指定
        (
            "items:\n  - kind: manim\n    weights: gemma4_26b_a4b_it_mxfp4\n"
            "    server: gemma4_26b_a4b_it/llamacpp_mxfp4_code_np1\n    limit: 1\n",
            "limit を指定できない",
        ),
        # weights と overrides の weights= を二重指定
        (
            "items:\n  - kind: speed\n    weights: gemma4_26b_a4b_it_mxfp4\n"
            "    server: gemma4_26b_a4b_it/llamacpp_mxfp4_code_np1\n"
            "    overrides: [weights=gemma4_26b_a4b_it_mxfp4]\n",
            "同時に指定できない",
        ),
        # 重みと推論サーバ設定の不一致（for_weights 違反）
        (
            "items:\n  - kind: speed\n    weights: gemma4_26b_a4b_it_ud_iq4_xs\n"
            "    server: gemma4_26b_a4b_it/llamacpp_mxfp4_code_np1\n",
            "には使えない",
        ),
        # items が空
        ("items: []\n", "1件以上のリスト"),
        # 未知のキー
        ("unknown_root: 1\nitems: []\n", "知らないキー"),
    ],
)
def test_load_plan_validation_errors(tmp_path: Path, yaml_text: str, match: str) -> None:
    path = _write_plan(tmp_path, yaml_text)
    with pytest.raises(ValueError, match=match):
        load_plan(path, conf_dir=CONF)


def test_load_plan_missing_file(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="計画ファイルが無い"):
        load_plan(tmp_path / "does_not_exist.yaml", conf_dir=CONF)


def test_done_detection_across_kinds(tmp_path: Path) -> None:
    plan = load_plan(
        _write_plan(
            tmp_path,
            """
defaults:
  weights: gemma4_26b_a4b_it_mxfp4
  server: gemma4_26b_a4b_it/llamacpp_mxfp4_code_np1
items:
  - kind: speed
  - kind: code
    bench: code_swebench_verified
    harness: mini-swe-agent
  - kind: code
    bench: code_terminal_bench
    harnesses: [claude-code, codex]
  - kind: manim
    tts: [irodori-v4.1-small, fish-s2-pro]
""",
        ),
        conf_dir=CONF,
    )
    results_dir = tmp_path / "results"

    # 1. speed: failed や別サーバは一致せず、最新 ok だけ一致する
    save_record(_make_record(run_id="sp-fail", bench_id="speed", status="failed"), results_dir)
    save_record(
        _make_record(run_id="sp-other", bench_id="speed", server_id="gemma4-llamacpp-mxfp4-np16"),
        results_dir,
    )
    assert not check_item_status(plan.items[0], load_bench_records(results_dir, "speed")).done

    save_record(
        _make_record(run_id="sp-ok-old", bench_id="speed", created_at="2026-12-20T01:00:00+09:00"),
        results_dir,
    )
    save_record(
        _make_record(run_id="sp-ok-new", bench_id="speed", created_at="2026-12-20T02:00:00+09:00"),
        results_dir,
    )
    st_speed = check_item_status(plan.items[0], load_bench_records(results_dir, "speed"))
    assert st_speed.done
    assert st_speed.matched_run_ids == ("sp-ok-new",)

    # 2. code（単一ハーネス）: trial や別ハーネスでは済みにならず、同ハーネスの ok で済みになる
    save_record(
        _make_record(run_id="code-other-h", bench_id="code-swebench-verified", harness_id="claude-code", status="ok"),
        results_dir,
    )
    save_record(
        _make_record(
            run_id="code-trial", bench_id="code-swebench-verified", harness_id="mini-swe-agent", status="trial"
        ),
        results_dir,
    )
    assert not check_item_status(plan.items[1], load_bench_records(results_dir, "code-swebench-verified")).done

    save_record(
        _make_record(run_id="code-ok", bench_id="code-swebench-verified", harness_id="mini-swe-agent", status="ok"),
        results_dir,
    )
    st_code = check_item_status(plan.items[1], load_bench_records(results_dir, "code-swebench-verified"))
    assert st_code.done
    assert st_code.matched_run_ids == ("code-ok",)

    # 3. code（複数ハーネス）: 片方だけ ok なら一部済みで done=False、両方そろえば done=True
    save_record(
        _make_record(run_id="tb-cc", bench_id="code-terminal-bench", harness_id="claude-code", status="ok"),
        results_dir,
    )
    st_tb_partial = check_item_status(plan.items[2], load_bench_records(results_dir, "code-terminal-bench"))
    assert not st_tb_partial.done
    assert st_tb_partial.partial
    assert st_tb_partial.missing_targets == ("codex",)

    # 4. manim（複数 TTS）: 記録が ok でも TTS 個別が failed なら未済み。別記録（--skip-llm 等）で残りが ok になれば済み
    save_record(
        _make_record(
            run_id="manim-1",
            bench_id="manimbench",
            harness_id="claude-code",
            status="ok",
            metrics={
                "tts": {
                    "irodori-v4.1-small": {"status": "ok"},
                    "fish-s2-pro": {"status": "failed"},
                }
            },
        ),
        results_dir,
    )
    st_manim_partial = check_item_status(plan.items[3], load_bench_records(results_dir, "manimbench"))
    assert not st_manim_partial.done
    assert st_manim_partial.partial
    assert st_manim_partial.missing_targets == ("fish-s2-pro",)

    save_record(
        _make_record(
            run_id="manim-2",
            bench_id="manimbench",
            harness_id="claude-code",
            status="ok",
            created_at="2026-12-20T03:00:00+09:00",
            metrics={"tts": {"fish-s2-pro": {"status": "ok"}}},
        ),
        results_dir,
    )
    st_manim_done = check_item_status(plan.items[3], load_bench_records(results_dir, "manimbench"))
    assert st_manim_done.done
    assert st_manim_done.matched_run_ids == ("manim-1", "manim-2")

    statuses = check_plan_status(plan, repo_root=REPO_ROOT, results_dir=results_dir)
    table = format_status_table(statuses)
    assert "| 1 | speed | `speed` |" in table
    assert "一部済み（残り: codex）" in table
    assert "合計: 4 件（済み: 3、未計測: 1）" in table


def test_run_queue_skips_done_and_continues_after_failures(tmp_path: Path) -> None:
    plan = load_plan(
        _write_plan(
            tmp_path,
            """
defaults:
  weights: gemma4_26b_a4b_it_mxfp4
  server: gemma4_26b_a4b_it/llamacpp_mxfp4_code_np1
items:
  - kind: speed
  - kind: code
    bench: code_swebench_verified
    harness: mini-swe-agent
  - kind: code
    bench: code_terminal_bench
    harness: mini-swe-agent
  - kind: manim
    tts: [irodori-v4.1-small]
""",
            name="mixed.yaml",
        ),
        conf_dir=CONF,
    )
    results_dir = tmp_path / "results"
    log_dir = tmp_path / "logs"

    # 1件目（speed）は既に ok 記録がある -> 飛ばす
    save_record(_make_record(run_id="existing-speed", bench_id="speed"), results_dir)

    spawned: list[list[str]] = []

    def fake_popen(cmd: list[str], **_kwargs: Any) -> _FakeProcess:
        spawned.append(cmd)
        # 2件目: 非ゼロ終了で失敗
        if "-o" in cmd and "bench=code_swebench_verified" in cmd:
            return _FakeProcess(returncode=1)
        # 3件目: 終了コード 0 だが記録が incomplete（ok にならない） -> 失敗扱い
        if "-o" in cmd and "bench=code_terminal_bench" in cmd:

            def _write_incomplete(_p: _FakeProcess) -> int:
                save_record(
                    _make_record(
                        run_id="tb-incomplete",
                        bench_id="code-terminal-bench",
                        harness_id="mini-swe-agent",
                        status="incomplete",
                    ),
                    results_dir,
                )
                return 0

            return _FakeProcess(on_wait=_write_incomplete)
        # 4件目: 前の2つが失敗しても実行され、ok 記録を保存して成功
        if "localbench-manim" in cmd:

            def _write_manim_ok(_p: _FakeProcess) -> int:
                save_record(
                    _make_record(
                        run_id="manim-ok",
                        bench_id="manimbench",
                        harness_id="claude-code",
                        status="ok",
                        metrics={"tts": {"irodori-v4.1-small": {"status": "ok"}}},
                    ),
                    results_dir,
                )
                return 0

            return _FakeProcess(on_wait=_write_manim_ok)
        raise AssertionError(f"予期しないコマンド: {cmd}")

    result = run_queue(
        plan,
        repo_root=REPO_ROOT,
        results_dir=results_dir,
        log_dir=log_dir,
        popen_factory=fake_popen,
        now_fn=_fixed_now,
        clock=_fake_clock(10.0),
    )

    assert result.interrupted_signal is None
    assert len(spawned) == 3
    assert [o.status for o in result.outcomes] == [STATUS_SKIPPED, STATUS_FAILED, STATUS_FAILED, STATUS_DONE]
    assert result.outcomes[1].returncode == 1
    assert "終了コード 1" in (result.outcomes[1].detail or "")
    assert result.outcomes[2].returncode == 0
    assert "記録が ok にならない" in (result.outcomes[2].detail or "")
    assert result.outcomes[3].detail == "manim-ok"

    summary = format_summary_table(result.outcomes)
    assert "合計: 4 件（済み: 1、飛ばした: 1、失敗: 2、合計時間: 30.0s）" in summary

    assert result.log_path.is_file()
    assert result.log_path.name == "20261220T090000__mixed.log"
    log_text = result.log_path.read_text(encoding="utf-8")
    assert "飛ばした: speed" in log_text
    assert "失敗 (10.0s): 終了コード 1" in log_text
    assert "記録が ok にならない" in log_text
    assert "済み (10.0s): manim-ok" in log_text
    assert "合計: 4 件（済み: 1、飛ばした: 1、失敗: 2、合計時間: 30.0s）" in log_text


def test_run_queue_force_reruns_existing_ok_and_requires_new_ok_record(tmp_path: Path) -> None:
    plan = load_plan(
        _write_plan(
            tmp_path,
            """
items:
  - kind: speed
    weights: gemma4_26b_a4b_it_mxfp4
    server: gemma4_26b_a4b_it/llamacpp_mxfp4_code_np1
  - kind: paperbot
    weights: gemma4_26b_a4b_it_mxfp4
    server: gemma4_26b_a4b_it/llamacpp_mxfp4_np16
""",
            name="force.yaml",
        ),
        conf_dir=CONF,
    )
    results_dir = tmp_path / "results"
    save_record(_make_record(run_id="old-speed", bench_id="speed"), results_dir)
    save_record(
        _make_record(run_id="old-bot", bench_id="paperbot", server_id="gemma4-llamacpp-mxfp4-np16"),
        results_dir,
    )

    # dry-run で --force の表示を確かめる
    dry_text = format_dry_run(plan, check_plan_status(plan, repo_root=REPO_ROOT, results_dir=results_dir), force=True)
    assert "実行（--force、既存: old-speed）" in dry_text
    assert "合計: 2 件（実行予定: 2、飛ばす: 0）" in dry_text

    spawned: list[list[str]] = []

    def fake_popen(cmd: list[str], **_kwargs: Any) -> _FakeProcess:
        spawned.append(cmd)
        if "bench=speed" in cmd:

            def _write_new_speed(_p: _FakeProcess) -> int:
                save_record(
                    _make_record(run_id="new-speed", bench_id="speed", created_at="2026-12-20T10:00:00+09:00"),
                    results_dir,
                )
                return 0

            return _FakeProcess(on_wait=_write_new_speed)
        # paperbot は終了コード 0 だが新しい記録を書かない -> 古い ok に惑わされず失敗にする
        return _FakeProcess(returncode=0)

    result = run_queue(
        plan,
        force=True,
        repo_root=REPO_ROOT,
        results_dir=results_dir,
        log_dir=tmp_path / "logs",
        popen_factory=fake_popen,
        now_fn=_fixed_now,
        clock=_fake_clock(5.0),
    )

    assert len(spawned) == 2
    assert [o.status for o in result.outcomes] == [STATUS_DONE, STATUS_FAILED]
    assert result.outcomes[0].detail == "new-speed"
    assert "新規の記録なし" in (result.outcomes[1].detail or "")


def test_run_queue_code_limit_accepts_trial_record(tmp_path: Path) -> None:
    plan = load_plan(
        _write_plan(
            tmp_path,
            """
items:
  - kind: code
    weights: gemma4_26b_a4b_it_mxfp4
    server: gemma4_26b_a4b_it/llamacpp_mxfp4_code_np1
    bench: code_swebench_verified
    harness: mini-swe-agent
    limit: 1
""",
            name="trial.yaml",
        ),
        conf_dir=CONF,
    )
    results_dir = tmp_path / "results"

    def fake_popen(cmd: list[str], **_kwargs: Any) -> _FakeProcess:
        assert "--limit" in cmd and "1" in cmd

        def _write_trial(_p: _FakeProcess) -> int:
            save_record(
                _make_record(
                    run_id="swe-trial-1",
                    bench_id="code-swebench-verified",
                    harness_id="mini-swe-agent",
                    status="trial",
                ),
                results_dir,
            )
            return 0

        return _FakeProcess(on_wait=_write_trial)

    result = run_queue(
        plan,
        repo_root=REPO_ROOT,
        results_dir=results_dir,
        log_dir=tmp_path / "logs",
        popen_factory=fake_popen,
        now_fn=_fixed_now,
        clock=_fake_clock(2.0),
    )
    assert [o.status for o in result.outcomes] == [STATUS_TRIAL]
    # trial 記録は status 上では「未計測」のまま（正式な ok 記録ではない）
    assert not check_plan_status(plan, repo_root=REPO_ROOT, results_dir=results_dir)[0].done


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGHUP])
def test_run_queue_forwards_signal_and_waits_for_child_cleanup(tmp_path: Path, sig: signal.Signals) -> None:
    plan = load_plan(
        _write_plan(
            tmp_path,
            """
defaults:
  weights: gemma4_26b_a4b_it_mxfp4
  server: gemma4_26b_a4b_it/llamacpp_mxfp4_code_np1
items:
  - kind: code
    bench: code_swebench_verified
    harness: mini-swe-agent
  - kind: code
    bench: code_terminal_bench
    harness: mini-swe-agent
""",
            name="signal_test.yaml",
        ),
        conf_dir=CONF,
    )
    results_dir = tmp_path / "results"
    prev_handler = signal.getsignal(sig)
    spawned_procs: list[_FakeProcess] = []
    events: list[str] = []

    def fake_popen(cmd: list[str], **kwargs: Any) -> _FakeProcess:
        assert kwargs.get("start_new_session") is True

        def _on_wait(proc: _FakeProcess) -> int:
            events.append("child_running")
            # 実行中の親（localbench-queue）へ本物のシグナルを2回送る。子への転送は1回だけに抑える
            os.kill(os.getpid(), sig)
            os.kill(os.getpid(), sig)
            assert proc.received_signals == [int(sig)]
            events.append("child_cleanup_done")
            proc.cleanup_completed = True
            return 128 + int(sig)

        proc = _FakeProcess(on_wait=_on_wait)
        spawned_procs.append(proc)
        return proc

    result = run_queue(
        plan,
        repo_root=REPO_ROOT,
        results_dir=results_dir,
        log_dir=tmp_path / "logs",
        popen_factory=fake_popen,
        now_fn=_fixed_now,
        clock=_fake_clock(3.0),
    )

    # シグナルハンドラが元に戻されていること
    assert signal.getsignal(sig) == prev_handler
    # 1件目の子だけが起動され、同じシグナルが1回だけ転送され、後始末完了まで待ってから止まったこと
    assert len(spawned_procs) == 1
    assert spawned_procs[0].received_signals == [int(sig)]
    assert spawned_procs[0].cleanup_completed is True
    assert events == ["child_running", "child_cleanup_done"]
    assert result.interrupted_signal == int(sig)
    # 2件目は開始されず未実行になること
    assert [o.status for o in result.outcomes] == [STATUS_INTERRUPTED, STATUS_NOT_RUN]
    assert sig.name in (result.outcomes[0].detail or "")
    assert result.log_path.is_file()
    assert f"シグナル {sig.name} で中断" in result.log_path.read_text(encoding="utf-8")


def test_run_queue_manim_partial_tts_failure_is_failed(tmp_path: Path) -> None:
    """ManimBench の記録全体が ok でも、指定した TTS の一部が失敗なら失敗扱いにすることを確かめる。"""
    plan = load_plan(
        _write_plan(
            tmp_path,
            """
items:
  - kind: manim
    weights: gemma4_26b_a4b_it_mxfp4
    server: gemma4_26b_a4b_it/llamacpp_mxfp4_code_np1
    tts: [irodori-v4.1-small, fish-s2-pro]
""",
            name="manim_partial.yaml",
        ),
        conf_dir=CONF,
    )
    results_dir = tmp_path / "results"

    def fake_popen(_cmd: list[str], **_kwargs: Any) -> _FakeProcess:
        def _write_partial(_p: _FakeProcess) -> int:
            save_record(
                _make_record(
                    run_id="manim-partial",
                    bench_id="manimbench",
                    harness_id="claude-code",
                    status="ok",
                    metrics={
                        "tts": {
                            "irodori-v4.1-small": {"status": "ok"},
                            "fish-s2-pro": {"status": "failed"},
                        }
                    },
                ),
                results_dir,
            )
            return 0

        return _FakeProcess(on_wait=_write_partial)

    result = run_queue(
        plan,
        repo_root=REPO_ROOT,
        results_dir=results_dir,
        log_dir=tmp_path / "logs",
        popen_factory=fake_popen,
        now_fn=_fixed_now,
        clock=_fake_clock(4.0),
    )
    assert [o.status for o in result.outcomes] == [STATUS_FAILED]
    assert "fish-s2-pro" in (result.outcomes[0].detail or "")


@pytest.mark.parametrize(
    ("sig", "received", "child_sig"),
    [(signal.SIGTERM, 15, 15), (signal.SIGHUP, 1, 1), (signal.SIGINT, 2, 15)],
)
def test_run_queue_forwards_real_signal_to_dummy_subprocess(
    tmp_path: Path, sig: signal.Signals, received: int, child_sig: int
) -> None:
    """本物の subprocess.Popen（偽の Python 子プロセス）でシグナルの転送と後始末待機を通しで確かめる。

    端末の Ctrl-C（SIGINT）は、子の `uv run` が計測プロセスへ渡さないことがあるため、子へは SIGTERM を送る。
    """
    import subprocess
    import sys
    import threading
    import time

    plan = load_plan(
        _write_plan(
            tmp_path,
            """
items:
  - kind: speed
    weights: gemma4_26b_a4b_it_mxfp4
    server: gemma4_26b_a4b_it/llamacpp_mxfp4_code_np1
""",
            name="real_sig.yaml",
        ),
        conf_dir=CONF,
    )
    ready_file = tmp_path / "ready"
    cleaned_file = tmp_path / "cleaned"
    dummy_script = (
        "import pathlib, signal, sys, time\n"
        f"ready = pathlib.Path({str(ready_file)!r})\n"
        f"cleaned = pathlib.Path({str(cleaned_file)!r})\n"
        "def on_sig(signum, _frame):\n"
        "    time.sleep(0.1)\n"
        "    cleaned.write_text(str(signum))\n"
        "    sys.exit(128 + signum)\n"
        "signal.signal(signal.SIGTERM, on_sig)\n"
        "signal.signal(signal.SIGHUP, on_sig)\n"
        "ready.write_text('ready')\n"
        "deadline = time.monotonic() + 5.0\n"
        "while time.monotonic() < deadline:\n"
        "    time.sleep(0.05)\n"
        "sys.exit(99)\n"
    )

    def spawn_dummy(_cmd: list[str], **kwargs: Any) -> subprocess.Popen[Any]:
        return subprocess.Popen([sys.executable, "-c", dummy_script], **kwargs)

    def send_signal_when_ready() -> None:
        deadline = time.monotonic() + 5.0
        while not ready_file.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        os.kill(os.getpid(), sig)

    sender = threading.Thread(target=send_signal_when_ready, daemon=True)
    sender.start()
    result = run_queue(
        plan,
        repo_root=REPO_ROOT,
        results_dir=tmp_path / "results",
        log_dir=tmp_path / "logs",
        popen_factory=spawn_dummy,
        now_fn=_fixed_now,
    )
    sender.join(timeout=5.0)

    assert cleaned_file.is_file()
    assert cleaned_file.read_text() == str(child_sig)
    assert result.interrupted_signal == received
    assert [o.status for o in result.outcomes] == [STATUS_INTERRUPTED]
    assert result.outcomes[0].returncode == 128 + child_sig


def test_cli_status_and_dry_run_and_exit_codes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    plan_path = _write_plan(
        tmp_path,
        """
items:
  - kind: speed
    weights: gemma4_26b_a4b_it_mxfp4
    server: gemma4_26b_a4b_it/llamacpp_mxfp4_code_np1
""",
        name="cli_plan.yaml",
    )
    results_dir = tmp_path / "results"
    log_dir = tmp_path / "logs"

    monkeypatch.setattr(queue_cli, "load_plan", lambda p: load_plan(p, conf_dir=CONF))
    monkeypatch.setattr(
        queue_cli,
        "check_plan_status",
        lambda plan, **_kw: check_plan_status(plan, repo_root=REPO_ROOT, results_dir=results_dir),
    )

    # status: 何も実行せず表だけ出す
    queue_cli.main(["status", str(plan_path)])
    out = capsys.readouterr().out
    assert "| 1 | speed | `speed` | `gemma4-26b-a4b-it-mxfp4` |" in out
    assert "未計測" in out

    # --dry-run: 実行予定とコマンドを出し、ログも作らない
    queue_cli.main(["run", str(plan_path), "--dry-run"])
    out = capsys.readouterr().out
    assert "uv run localbench weights=gemma4_26b_a4b_it_mxfp4" in out
    assert not log_dir.exists()

    # run で失敗したら終了コード 1
    def _run_failed(plan: QueuePlan, **_kw: Any):
        return run_queue(
            plan,
            repo_root=REPO_ROOT,
            results_dir=results_dir,
            log_dir=log_dir,
            popen_factory=lambda *_a, **_k: _FakeProcess(returncode=2),
            now_fn=_fixed_now,
            clock=_fake_clock(1.0),
        )

    monkeypatch.setattr(queue_cli, "run_queue", _run_failed)
    with pytest.raises(SystemExit) as exc_info:
        queue_cli.main(["run", str(plan_path)])
    assert exc_info.value.code == 1
    out = capsys.readouterr().out
    assert "失敗" in out
    assert "ログ:" in out

    # run で SIGTERM 中断なら終了コード 143（128 + 15）
    def _run_sigterm(plan: QueuePlan, **_kw: Any):
        return run_queue(
            plan,
            repo_root=REPO_ROOT,
            results_dir=results_dir,
            log_dir=log_dir,
            popen_factory=lambda *_a, **_k: _FakeProcess(
                on_wait=lambda _p: (os.kill(os.getpid(), signal.SIGTERM), 143)[1]
            ),
            now_fn=_fixed_now,
            clock=_fake_clock(1.0),
        )

    monkeypatch.setattr(queue_cli, "run_queue", _run_sigterm)
    with pytest.raises(SystemExit) as exc_info:
        queue_cli.main(["run", str(plan_path)])
    assert exc_info.value.code == 128 + int(signal.SIGTERM)


def test_terminal_bench_t3_plan_changes_only_the_time_limit() -> None:
    """制限時間3倍の計画が、元の Terminal-Bench と同じ課題を使い、id と倍率だけを変えることを確かめる。"""
    plan = load_plan(CONF / "queue" / "terminal_bench_t3.yaml", conf_dir=CONF)
    assert [i.bench_id for i in plan.items] == ["code-terminal-bench-t3"] * 3
    others = [o for o in plan.items[0].overrides if not o.startswith("bench=")]
    with initialize_config_dir(config_dir=str(CONF.resolve()), version_base=None):
        base, t3 = (
            OmegaConf.to_container(compose("config", overrides=[f"bench={name}", *others]).bench)
            for name in ("code_terminal_bench", "code_terminal_bench_t3")
        )
    assert t3 == {**base, "id": "code-terminal-bench-t3", "agent_timeout_multiplier": 3.0}


def test_pi_opencode_plan_uses_the_first_ten_tasks_by_name_hash() -> None:
    """Pi と OpenCode の計画が、課題名の SHA-256 の順で先頭の10問だけを使い、ほかの条件を変えないことを確かめる。"""
    plan = load_plan(CONF / "queue" / "glimmer_pi_opencode_20261225.yaml", conf_dir=CONF)
    assert [(i.bench_id, i.harnesses[0]) for i in plan.items] == [
        ("code-terminal-bench-h10", "pi"),
        ("code-terminal-bench-h10", "opencode"),
        ("code-swebench-verified-h10", "opencode"),
        ("code-swebench-verified-h10", "pi"),
    ]
    others = [o for o in plan.items[0].overrides if not o.startswith("bench=")]
    with initialize_config_dir(config_dir=str(CONF.resolve()), version_base=None):
        for name in ("code_terminal_bench", "code_swebench_verified"):
            base, h10 = (
                OmegaConf.to_container(compose("config", overrides=[f"bench={bench}", *others]).bench)
                for bench in (name, f"{name}_h10")
            )
            first_ten = sorted(base["task_ids"], key=lambda task: hashlib.sha256(task.encode()).hexdigest())[:10]
            assert h10 == {**base, "id": f"{base['id']}-h10", "n_tasks": 10, "task_ids": first_ten}


def test_pi_opencode_plan_passes_one_output_limit_to_both_harnesses(tmp_path: Path) -> None:
    """計画の1か所の値を変えると、4項目すべてで Pi と OpenCode の両方へ同じ出力上限が渡ることを確かめる。"""
    text = (CONF / "queue" / "glimmer_pi_opencode_20261225.yaml").read_text(encoding="utf-8")
    assert text.count("bench.max_output_tokens=8192") == 1
    agents = load_harbor_agents(CONF)
    for limit in (8192, 16384):
        path = tmp_path / f"{limit}.yaml"
        path.write_text(text.replace("max_output_tokens=8192", f"max_output_tokens={limit}"), encoding="utf-8")
        for item in load_plan(path, conf_dir=CONF).items:
            with initialize_config_dir(config_dir=str(CONF.resolve()), version_base=None):
                bench = OmegaConf.to_container(compose("config", overrides=list(item.overrides)).bench)
            command = build_harbor_command(
                harbor_bin="harbor",
                agent_cfg=agents[item.harnesses[0]],
                bench_cfg=bench,
                host_gateway_compose="x",
                jobs_dir="j",
                job_name="n",
                server_port=1,
                context_window=81920,
            )
            expected = {"pi": f"max_output_tokens={limit}", "opencode": f'"output":{limit}}}'}[item.harnesses[0]]
            assert sum(expected in word for word in command) == 1
