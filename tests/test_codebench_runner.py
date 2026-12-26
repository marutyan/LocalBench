"""Harbor でコードベンチを実行するコマンド組み立て・隔離環境・実行手順を確かめる。"""

from __future__ import annotations

import json
import re
import signal
import subprocess
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest
from omegaconf import OmegaConf

from localbench.codebench import run_cli as code_cli
from localbench.codebench import runner
from localbench.harness.check import context_window

REPO_ROOT = Path(__file__).resolve().parents[1]
CONF = REPO_ROOT / "conf"
SRC = REPO_ROOT / "src"
HARBOR_BIN = Path("/home/emma/.local/share/localbench/harnesses/harbor/0.30.0/bin/harbor")
HARBOR_HOME = Path("/home/emma/.local/share/localbench/harbor/home")
JOBS_DIR = Path("/home/emma/.local/share/localbench/harbor/jobs")
DOCKER_CONFIG = Path("/home/emma/.docker")
HOSTGW = CONF / "harbor" / "hostgw.yaml"

# 本物のホームの dotfiles とバイナリ置き場。Harbor の環境変数に一切含めてはいけない
FORBIDDEN_HOME_PATHS = [
    "/home/emma/.claude",
    "/home/emma/.codex",
    "/home/emma/.gemini",
    "/home/emma/.agents",
    "/home/emma/.config",
    "/home/emma/.local/bin",
]


def _load_yaml(rel: str) -> dict[str, Any]:
    return OmegaConf.to_container(OmegaConf.load(CONF / rel), resolve=True)


def _flag_value(cmd: list[str], flag: str) -> str:
    idx = cmd.index(flag)
    return cmd[idx + 1]


def _flag_values(cmd: list[str], flag: str) -> list[str]:
    return [cmd[i + 1] for i, token in enumerate(cmd) if token == flag]


def test_harbor_configs_match_design_constants():
    harness_ids = sorted(
        OmegaConf.to_container(OmegaConf.load(p), resolve=True)["id"] for p in (CONF / "harness").glob("*.yaml")
    )
    agent_ids = sorted(runner.load_harbor_agents(CONF))
    assert (
        agent_ids
        == harness_ids
        == [
            "antigravity-sdk",
            "claude-code",
            "codex",
            "deepseek-harness",
            "hermes-agent",
            "mini-swe-agent",
            "opencode",
            "pi",
        ]
    )

    assert _load_yaml("harbor/hostgw.yaml") == {
        "services": {"main": {"extra_hosts": ["host.docker.internal:host-gateway"]}}
    }

    host = _load_yaml("host/emma.yaml")
    assert host["harbor_home"] == "~/.local/share/localbench/harbor/home"
    assert host["harbor_jobs_dir"] == "~/.local/share/localbench/harbor/jobs"
    assert host["docker_config"] == "/home/emma/.docker"
    assert host["docker_bridge_host"] == "172.17.0.1"
    assert host["code_server_port"] == 18181

    swe = _load_yaml("bench/code_swebench_verified.yaml")
    assert swe["harbor_dataset"] == (
        "swe-bench/swe-bench-verified@sha256:b934b0cc3dc800fe945eaf9f1623329db97ee3133c706d20644524c7759fb341"
    )
    # 選定済みの20問が固定されている（scripts/select_tasks.py、シード 20261220）
    assert len(swe["task_ids"]) == 20 and len(set(swe["task_ids"])) == 20
    assert swe["agent_timeout_multiplier"] == 1.0

    tb = _load_yaml("bench/code_terminal_bench.yaml")
    assert tb["harbor_dataset"] == (
        "terminal-bench/terminal-bench-2@sha256:c6fc2e2382c1dbae99b2d5ecd2f4f4a60c3c01e0d84642d69b4afd92e99d078b"
    )
    assert len(tb["task_ids"]) == 20 and len(set(tb["task_ids"])) == 20
    assert tb["agent_timeout_multiplier"] == 1.0

    own = _load_yaml("bench/code_own_tasks.yaml")
    assert own["harbor_path"] == "~/.local/share/localbench/own-tasks"
    assert len(own["task_ids"]) == 20 and len(set(own["task_ids"])) == 20
    assert all(re.fullmatch(r"own-(paperapp|paperbot)-\d{2}", tid) for tid in own["task_ids"])
    assert own["agent_timeout_multiplier"] == 1.0


@pytest.mark.parametrize(
    ("harness_id", "expected"),
    [
        (
            "claude-code",
            {
                "agent": "claude-code",
                "model": "anthropic/local",
                "base_url": "http://host.docker.internal:18181",
                "api_format": "anthropic_messages",
                "api_key_name": "ANTHROPIC_AUTH_TOKEN",
                "ak": [
                    "version=2.1.353",
                    "reasoning_effort=xhigh",
                    "disallowed_tools=WebSearch,WebFetch",
                    r"""config={"hooks":{"PreToolUse":[{"matcher":"Read","hooks":[{"type":"command","command":"""
                    r""""grep -qiE '\"file_path\": *\"[^\"]*[.](png|jpe?g|gif|webp|bmp)\"' || exit 0; """
                    r"""echo 'This model does not support image input. Inspect the image with command-line tools """
                    r"""or a script instead.' >&2; exit 2"}]}]}}""",
                ],
                "ae": [
                    "ANTHROPIC_AUTH_TOKEN=sk-local",
                    "CLAUDE_CODE_MAX_CONTEXT_TOKENS=81920",
                    "CLAUDE_CODE_MAX_OUTPUT_TOKENS=8192",
                    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1",
                    "CLAUDE_CODE_ATTRIBUTION_HEADER=0",
                ],
            },
        ),
        (
            "codex",
            {
                "agent": "codex",
                "model": "openai/local",
                "base_url": "http://host.docker.internal:18181/v1",
                "api_format": "openai_responses",
                "api_key_name": None,
                "ak": [
                    "version=0.179.0",
                    "web_search=disabled",
                    'config={"model_context_window":81920,"model_provider":"localbench","model_providers":{"localbench":'
                    '{"name":"LocalBench llama-server","env_key":"OPENAI_API_KEY","wire_api":"responses"}},'
                    '"features":{"view_image":false},"allow_login_shell":false,"analytics":{"enabled":false},'
                    '"check_for_update_on_startup":false}',
                ],
                "ae": ["OPENAI_API_KEY=sk-local"],
            },
        ),
        (
            "opencode",
            {
                "agent": "opencode",
                "model": "llama/local",
                "base_url": "http://host.docker.internal:18181/v1",
                "api_format": "openai_chat_completions",
                "api_key_name": None,
                "ak": [
                    "version=1.19.6",
                    "disable_web_search=true",
                    'opencode_config={"agent":{"title":{"disable":true}},"provider":{"llama":{"models":{"local":'
                    '{"tool_call":true,"limit":{"context":81920,"output":8192}}}}}}',
                ],
                "ae": [
                    "OPENAI_API_KEY=sk-local",
                    "OPENCODE_DISABLE_AUTOUPDATE=1",
                    "OPENCODE_DISABLE_MODELS_FETCH=1",
                ],
            },
        ),
        (
            "pi",
            {
                "agent": "pi",
                "model": "openai/local",
                "base_url": "http://host.docker.internal:18181/v1",
                "api_format": "openai_chat_completions",
                "api_key_name": None,
                "ak": ["version=1.10.0", "context_window=81920", "max_output_tokens=8192"],
                "ae": ["OPENAI_API_KEY=sk-local", "PI_SKIP_VERSION_CHECK=1"],
            },
        ),
        (
            "deepseek-harness",
            {
                "agent": "deepseek-harness",
                "model": "openai/local",
                "base_url": "http://host.docker.internal:18181/v1",
                "api_format": "openai_chat_completions",
                "api_key_name": None,
                "ak": ["version=0.3.0-rc.4", "context_window=81920", "max_tokens=8192"],
                "ae": ["OPENAI_API_KEY=sk-local", "DSH_TELEMETRY_DISABLED=1"],
            },
        ),
        (
            "mini-swe-agent",
            {
                "agent": "mini-swe-agent",
                "model": "openai/local",
                "base_url": "http://host.docker.internal:18181/v1",
                "api_format": "openai_chat_completions",
                "api_key_name": "OPENAI_API_KEY",
                "ak": ["version=3.1.0", "max_tokens=8192", 'config={"model":{"context_window":81920}}'],
                "ae": ["OPENAI_API_KEY=sk-local", "LITELLM_LOCAL_MODEL_COST_MAP=True"],
            },
        ),
        (
            "hermes-agent",
            {
                "agent": "localbench.codebench.harbor_agents:HermesLocal",
                "model": "openai/local",
                "base_url": "http://host.docker.internal:18181/v1",
                "api_format": "openai_chat_completions",
                "api_key_name": None,
                "ak": ["version=v2026.7.20", "context_length=81920"],
                "ae": ["OPENAI_API_KEY=sk-local", "HERMES_MAX_TOKENS=8192"],
            },
        ),
        (
            "antigravity-sdk",
            {
                "agent": "localbench.codebench.harbor_agents:AntigravitySdkLocal",
                "model": "openai/local",
                "base_url": "http://host.docker.internal:18181/v1",
                "api_format": "openai_chat_completions",
                "api_key_name": None,
                "ak": ["version=0.1.24"],
                "ae": ["OPENAI_API_KEY=sk-local"],
            },
        ),
    ],
)
def test_build_harbor_command_for_all_eight_harnesses_on_swebench(harness_id: str, expected: dict[str, Any]):
    agents = runner.load_harbor_agents(CONF)
    bench = _load_yaml("bench/code_swebench_verified.yaml")
    bench["task_ids"] = ["django__django-11099", "sympy__sympy-20590"]

    cmd = runner.build_harbor_command(
        harbor_bin=HARBOR_BIN,
        agent_cfg=agents[harness_id],
        bench_cfg=bench,
        host_gateway_compose=HOSTGW,
        jobs_dir=JOBS_DIR,
        job_name=f"20261220T000000-{harness_id}-code-swebench-verified",
        server_port=18181,
        context_window=81920,
    )

    assert cmd[:2] == [str(HARBOR_BIN), "run"]
    assert _flag_value(cmd, "-n") == "1"
    assert _flag_value(cmd, "-o") == "/home/emma/.local/share/localbench/harbor/jobs"
    assert _flag_value(cmd, "--job-name") == f"20261220T000000-{harness_id}-code-swebench-verified"
    assert _flag_value(cmd, "--extra-docker-compose") == str(HOSTGW)
    assert _flag_value(cmd, "-d") == (
        "swe-bench/swe-bench-verified@sha256:b934b0cc3dc800fe945eaf9f1623329db97ee3133c706d20644524c7759fb341"
    )
    assert "-p" not in cmd
    assert _flag_values(cmd, "-i") == ["django__django-11099", "sympy__sympy-20590"]
    assert "-l" not in cmd
    assert _flag_value(cmd, "--agent-timeout-multiplier") == "1.0"
    assert _flag_value(cmd, "-a") == expected["agent"]
    assert _flag_value(cmd, "-m") == expected["model"]
    assert _flag_value(cmd, "--base-url") == expected["base_url"]
    assert _flag_value(cmd, "--api-format") == expected["api_format"]
    if expected["api_key_name"] is None:
        assert "--api-key-name" not in cmd
    else:
        assert _flag_value(cmd, "--api-key-name") == expected["api_key_name"]
    assert _flag_values(cmd, "--ak") == expected["ak"]
    assert _flag_values(cmd, "--ae") == expected["ae"]

    # JSON 形式の --ak 引数が Harbor 側でそのままパースできることも確かめる
    for item in _flag_values(cmd, "--ak"):
        key, val = item.split("=", 1)
        if key in {"config", "opencode_config"}:
            assert isinstance(json.loads(val), dict)


@pytest.mark.parametrize("harness_id", sorted(runner.load_harbor_agents(CONF)))
def test_build_harbor_command_for_terminal_bench_and_own_tasks(harness_id: str):
    agents = runner.load_harbor_agents(CONF)

    tb = _load_yaml("bench/code_terminal_bench.yaml")
    tb["agent_timeout_multiplier"] = 1.5
    tb_cmd = runner.build_harbor_command(
        harbor_bin=HARBOR_BIN,
        agent_cfg=agents[harness_id],
        bench_cfg=tb,
        host_gateway_compose=HOSTGW,
        jobs_dir=JOBS_DIR,
        job_name=f"20261220T000000-{harness_id}-code-terminal-bench",
        server_port=18181,
        context_window=65536,
        limit=3,
    )
    assert _flag_value(tb_cmd, "-d") == (
        "terminal-bench/terminal-bench-2@sha256:c6fc2e2382c1dbae99b2d5ecd2f4f4a60c3c01e0d84642d69b4afd92e99d078b"
    )
    assert "-p" not in tb_cmd
    assert _flag_value(tb_cmd, "-l") == "3"
    assert _flag_value(tb_cmd, "--agent-timeout-multiplier") == "1.5"
    assert _flag_value(tb_cmd, "--extra-docker-compose") == str(HOSTGW)

    own = _load_yaml("bench/code_own_tasks.yaml")
    own["harbor_path"] = "/home/emma/.local/share/localbench/own-tasks"
    own_cmd = runner.build_harbor_command(
        harbor_bin=HARBOR_BIN,
        agent_cfg=agents[harness_id],
        bench_cfg=own,
        host_gateway_compose=HOSTGW,
        jobs_dir=JOBS_DIR,
        job_name=f"20261220T000000-{harness_id}-code-own-tasks",
        server_port=18181,
        context_window=65536,
        limit=2,
    )
    assert _flag_value(own_cmd, "-p") == "/home/emma/.local/share/localbench/own-tasks"
    assert "-d" not in own_cmd
    assert _flag_value(own_cmd, "-l") == "2"
    assert _flag_value(own_cmd, "--extra-docker-compose") == str(HOSTGW)


def test_build_harbor_command_uses_non_unified_context_window():
    # KV 非共有の 32768 / 4並列 = 8192 トークンが Codex と Pi に渡ることを確かめる
    window = context_window({"ctx-size": 32768, "parallel": 4, "kv-unified": False})
    assert window == 8192
    agents = runner.load_harbor_agents(CONF)
    bench = _load_yaml("bench/code_swebench_verified.yaml")

    codex_cmd = runner.build_harbor_command(
        harbor_bin=HARBOR_BIN,
        agent_cfg=agents["codex"],
        bench_cfg=bench,
        host_gateway_compose=HOSTGW,
        jobs_dir=JOBS_DIR,
        job_name="job",
        server_port=18181,
        context_window=window,
        limit=1,
    )
    assert any(v.startswith('config={"model_context_window":8192,') for v in _flag_values(codex_cmd, "--ak"))


def test_build_harbor_command_rejects_missing_task_ids_and_limit():
    agents = runner.load_harbor_agents(CONF)
    bench = _load_yaml("bench/code_swebench_verified.yaml")
    bench["task_ids"] = None

    with pytest.raises(ValueError, match="task_ids"):
        runner.build_harbor_command(
            harbor_bin=HARBOR_BIN,
            agent_cfg=agents["claude-code"],
            bench_cfg=bench,
            host_gateway_compose=HOSTGW,
            jobs_dir=JOBS_DIR,
            job_name="job",
            server_port=18181,
            context_window=81920,
            limit=None,
        )

    bench["task_ids"] = []
    with pytest.raises(ValueError, match="task_ids"):
        runner.build_harbor_command(
            harbor_bin=HARBOR_BIN,
            agent_cfg=agents["claude-code"],
            bench_cfg=bench,
            host_gateway_compose=HOSTGW,
            jobs_dir=JOBS_DIR,
            job_name="job",
            server_port=18181,
            context_window=81920,
            limit=None,
        )

    with pytest.raises(ValueError, match="--limit"):
        runner.build_harbor_command(
            harbor_bin=HARBOR_BIN,
            agent_cfg=agents["claude-code"],
            bench_cfg=bench,
            host_gateway_compose=HOSTGW,
            jobs_dir=JOBS_DIR,
            job_name="job",
            server_port=18181,
            context_window=81920,
            limit=0,
        )


def test_build_harbor_command_rejects_non_code_bench():
    agents = runner.load_harbor_agents(CONF)
    speed = _load_yaml("bench/speed.yaml")
    with pytest.raises(ValueError, match="コードベンチ以外"):
        runner.build_harbor_command(
            harbor_bin=HARBOR_BIN,
            agent_cfg=agents["claude-code"],
            bench_cfg=speed,
            host_gateway_compose=HOSTGW,
            jobs_dir=JOBS_DIR,
            job_name="job",
            server_port=18181,
            context_window=81920,
            limit=1,
        )


def test_build_harbor_env_is_isolated_and_disables_telemetry():
    env = runner.build_harbor_env(
        harbor_home=HARBOR_HOME,
        harbor_bin_dir=HARBOR_BIN.parent,
        docker_config=DOCKER_CONFIG,
        pythonpath_src=SRC,
    )

    assert env["HOME"] == "/home/emma/.local/share/localbench/harbor/home"
    assert env["XDG_CONFIG_HOME"] == "/home/emma/.local/share/localbench/harbor/home/.config"
    assert env["XDG_CACHE_HOME"] == "/home/emma/.local/share/localbench/harbor/home/.cache"
    assert env["XDG_DATA_HOME"] == "/home/emma/.local/share/localbench/harbor/home/.local/share"
    assert env["HARBOR_TELEMETRY"] == "off"
    assert env["DOCKER_CONFIG"] == "/home/emma/.docker"
    assert env["PYTHONPATH"] == str(SRC)
    assert "/home/emma/.local/bin" not in env["PATH"].split(":")

    for key, value in env.items():
        if key == "DOCKER_CONFIG":
            continue
        if key == "PATH":
            for entry in value.split(":"):
                assert not any(entry.startswith(bad) for bad in FORBIDDEN_HOME_PATHS), entry
            continue
        assert not any(value.startswith(bad) for bad in FORBIDDEN_HOME_PATHS), (key, value)
        if value.startswith("/home/emma"):
            assert value.startswith("/home/emma/.local/share/localbench/harbor/home"), (key, value)


def test_build_code_server_config_copies_without_mutating_and_forbids_wildcard_bind():
    original = {
        "id": "gemma4-llamacpp-mxfp4-code-np1",
        "engine": {"id": "llamacpp-20261207", "kind": "llamacpp", "host": "127.0.0.1", "port": 0},
        "args": {"ctx-size": 81920, "parallel": 1},
    }
    copied = runner.build_code_server_config(original, "172.17.0.1", 18181)
    assert copied["engine"]["host"] == "172.17.0.1"
    assert copied["engine"]["port"] == 18181
    # 元の設定は 127.0.0.1・自動ポートのまま変わらない
    assert original["engine"]["host"] == "127.0.0.1"
    assert original["engine"]["port"] == 0

    for bad_host in ("0.0.0.0", "::", "", "  0.0.0.0  "):
        with pytest.raises(ValueError, match="待ち受け先"):
            runner.build_code_server_config(original, bad_host, 18181)

    with pytest.raises(ValueError, match="ポート"):
        runner.build_code_server_config(original, "172.17.0.1", 0)


# 試験で固定する実行 ID（実行ごとに一意な ID の代わり）
FIXED_RUN_ID = "20261220T010203-abc123"
SWE_REF = "swe-bench/swe-bench-verified@sha256:b934b0cc3dc800fe945eaf9f1623329db97ee3133c706d20644524c7759fb341"


def _write_dataset(datasets_root: Path, names: list[str]) -> Path:
    """digest で固定した SWE-bench Verified を取得済みにした偽の課題定義を書き、課題の親ディレクトリを返す。"""
    task_root = runner.dataset_export_dir(datasets_root, SWE_REF) / "swe-bench-verified"
    for name in names:
        task_dir = task_root / name.split("/")[-1]
        task_dir.mkdir(parents=True)
        (task_dir / "task.toml").write_text(f'version = "1.0"\n\n[task]\nname = "{name}"\n')
    return task_root


class _FakeServer:
    """llama-server の起動と停止を events に記録する偽物。"""

    def __init__(self, events: list[str], server_cfg: dict[str, Any]) -> None:
        self.events = events
        self.server_cfg = server_cfg
        self.base_url = f"http://{server_cfg['engine']['host']}:{server_cfg['engine']['port']}"

    def command(self) -> list[str]:
        engine = self.server_cfg["engine"]
        return [engine["binary"], "--host", engine["host"], "--port", str(engine["port"])]

    def start(self) -> None:
        engine = self.server_cfg["engine"]
        self.events.append(f"server_start:{engine['host']}:{engine['port']}")

    def is_running(self) -> bool:
        return True

    def stop(self) -> None:
        self.events.append("server_stop")

    def stats(self) -> dict[str, Any]:
        return {}


def _prepare_host(tmp_path: Path, *, dataset_names: list[str] | None = None) -> list[str]:
    """重み・Harbor 本体・取得済みデータセットを tmp_path に用意し、run_codebench へ渡す上書きを返す。"""
    weights_dir = tmp_path / "models/gemma4-26b-a4b-it-mxfp4"
    weights_dir.mkdir(parents=True)
    weights_file = weights_dir / "gemma-4-26B-A4B-it-MXFP4.gguf"
    weights_file.write_bytes(b"dummy")

    harness_root = tmp_path / "harnesses"
    harbor_bin = harness_root / "harbor/0.30.0/bin/harbor"
    harbor_bin.parent.mkdir(parents=True)
    harbor_bin.write_text("#!/bin/sh\n")

    if dataset_names is None:
        dataset_names = _load_yaml("bench/code_swebench_verified.yaml")["task_ids"]
    _write_dataset(tmp_path / "harbor/datasets", dataset_names)
    return [
        "bench=code_swebench_verified",
        "server=gemma4_26b_a4b_it/llamacpp_mxfp4_code_np1",
        f"weights.path={weights_file}",
        f"host.harness_root={harness_root}",
        f"host.harbor_home={tmp_path / 'harbor/home'}",
        f"host.harbor_jobs_dir={tmp_path / 'harbor/jobs'}",
        f"host.harbor_datasets_dir={tmp_path / 'harbor/datasets'}",
        f"host.lock_file={tmp_path / 'run.lock'}",
    ]


def _fake_commit(path: str | Path) -> str:
    """git の commit を読む代わりに、パスの末尾から決まった値を返す。"""
    return f"commit-of-{Path(path).name}"


def test_run_codebench_orchestrates_lifecycle_and_calls_importer(tmp_path: Path):
    events: list[str] = []
    imported: list[runner.HarborJobContext] = []

    @contextmanager
    def fake_pause(services):
        events.append("pause_enter")
        try:
            yield
        finally:
            events.append("pause_exit")

    def fake_gpu_check(devices: str) -> None:
        events.append(f"gpu_check:{devices}")

    def fake_run_cmd(cmd: list[str], *, env: dict[str, str], stdin: Any) -> subprocess.CompletedProcess:
        events.append(f"harbor:{_flag_value(cmd, '-a')}")
        assert env["HARBOR_TELEMETRY"] == "off"
        assert env["PYTHONPATH"] == str(SRC)
        return subprocess.CompletedProcess(cmd, 0 if "claude-code" in cmd else 2)

    def fake_importer(context: runner.HarborJobContext) -> str:
        events.append(f"import:{context.harness_id}")
        imported.append(context)
        return "ok"

    fixed_now = datetime(2026, 12, 20, 1, 2, 3, tzinfo=timezone(timedelta(hours=9)))
    server_cmd, outcomes = runner.run_codebench(
        ["claude-code", "codex"],
        _prepare_host(tmp_path),
        limit=None,
        dry_run=False,
        on_job_complete=fake_importer,
        run_cmd=fake_run_cmd,
        server_factory=lambda cfg, model, log: _FakeServer(events, cfg),
        pause_factory=fake_pause,
        gpu_check=fake_gpu_check,
        commit_reader=_fake_commit,
        now=fixed_now,
        run_id=FIXED_RUN_ID,
    )

    assert "--host" in server_cmd and server_cmd[server_cmd.index("--host") + 1] == "172.17.0.1"
    assert "--port" in server_cmd and server_cmd[server_cmd.index("--port") + 1] == "18181"
    assert events == [
        "pause_enter",
        "gpu_check:0",
        "server_start:172.17.0.1:18181",
        "harbor:claude-code",
        "import:claude-code",
        "harbor:codex",
        "import:codex",
        "server_stop",
        "pause_exit",
    ]
    assert [o.returncode for o in outcomes] == [0, 2]
    assert [o.record_status for o in outcomes] == ["ok", "ok"]
    assert outcomes[1].error == "harbor run が終了コード 2 で終了した"

    first, second = imported
    assert first.job_name == (
        "20261220T010203-abc123__gemma4-26b-a4b-it-mxfp4__gemma4-llamacpp-mxfp4-code-np1"
        "__claude-code__code-swebench-verified"
    )
    assert first.job_dir == tmp_path / "harbor/jobs" / first.job_name
    assert (first.weights_id, first.base_model_id, first.server_id, first.engine_id) == (
        "gemma4-26b-a4b-it-mxfp4",
        "gemma4-26b-a4b-it",
        "gemma4-llamacpp-mxfp4-code-np1",
        "llamacpp-20261207",
    )
    assert (first.bench_id, first.harness_id, first.host_id) == ("code-swebench-verified", "claude-code", "emma")
    assert first.production_paused is True
    assert (first.harbor_returncode, second.harbor_returncode) == (0, 2)
    assert first.limit is None
    assert first.expected_n_tasks == 20
    assert first.expected_task_ids is not None and len(first.expected_task_ids) == 20
    assert first.config["server"]["id"] == "gemma4-llamacpp-mxfp4-code-np1"
    assert first.config["pause_production"] is True
    assert first.environment == {
        "engine_commit": "commit-of-llamacpp-20261207",
        "localbench_commit": f"commit-of-{REPO_ROOT.name}",
        "harbor_version": "0.30.0",
        "dataset_ref": SWE_REF,
        "trial": False,
        "limit": None,
        "started_at": "2026-12-20T01:02:03+09:00",
    }
    assert second.job_name.endswith("__codex__code-swebench-verified")


def test_run_codebench_without_pause_records_production_not_paused(tmp_path: Path):
    imported: list[runner.HarborJobContext] = []

    def must_not_pause(services):
        raise AssertionError("pause_production=false なのに本番を止めようとした")

    runner.run_codebench(
        ["claude-code"],
        [*_prepare_host(tmp_path), "pause_production=false"],
        limit=1,
        on_job_complete=lambda context: imported.append(context) or "trial",
        run_cmd=lambda cmd, *, env, stdin: subprocess.CompletedProcess(cmd, 0),
        server_factory=lambda cfg, model, log: _FakeServer([], cfg),
        pause_factory=must_not_pause,
        gpu_check=lambda _: None,
        commit_reader=_fake_commit,
        run_id=FIXED_RUN_ID,
    )
    assert imported[0].production_paused is False
    assert imported[0].config["pause_production"] is False
    assert imported[0].limit == 1
    assert imported[0].environment["trial"] is True
    assert imported[0].environment["limit"] == 1


def test_run_codebench_restores_production_and_stops_server_on_failure(tmp_path: Path):
    events: list[str] = []

    @contextmanager
    def fake_pause(services):
        events.append("pause_enter")
        try:
            yield
        finally:
            events.append("pause_exit")

    def boom(cmd: list[str], *, env: dict[str, str], stdin: Any) -> subprocess.CompletedProcess:
        events.append("harbor_boom")
        raise SystemExit("signal 15")

    with pytest.raises(SystemExit, match="signal 15"):
        runner.run_codebench(
            ["claude-code"],
            _prepare_host(tmp_path),
            limit=1,
            dry_run=False,
            run_cmd=boom,
            server_factory=lambda cfg, model, log: _FakeServer(events, cfg),
            pause_factory=fake_pause,
            gpu_check=lambda _: None,
            commit_reader=_fake_commit,
        )

    assert events == ["pause_enter", "server_start:172.17.0.1:18181", "harbor_boom", "server_stop", "pause_exit"]


class _DyingServer(_FakeServer):
    """最初のハーネスの harbor run の間に落ちる推論サーバの偽物。"""

    def is_running(self) -> bool:
        return "harbor" not in self.events


@pytest.mark.parametrize(
    ("server_class", "statuses", "errors"),
    [
        # 同じ20問の不合格でも、サーバが動いていれば正式な結果になる
        (_FakeServer, ["ok", "ok"], [None, None]),
        (
            _DyingServer,
            ["incomplete", None],
            [runner.SERVER_DIED, f"{runner.SERVER_DIED}ため実行していない"],
        ),
    ],
)
def test_server_death_makes_record_incomplete_and_stops_following_harnesses(
    tmp_path: Path, monkeypatch, server_class: type[_FakeServer], statuses: list, errors: list
):
    events: list[str] = []
    task_ids = _load_yaml("bench/code_swebench_verified.yaml")["task_ids"]
    monkeypatch.setattr(code_cli, "_REPO_ROOT", tmp_path)

    def fake_harbor(cmd: list[str], *, env: dict[str, str], stdin: Any) -> subprocess.CompletedProcess:
        """サーバが落ちた後も harbor は正常終了し、予定した20問すべての不合格を書き終えた状態を作る。"""
        events.append("harbor")
        job = tmp_path / "harbor/jobs" / _flag_value(cmd, "--job-name")
        for name in task_ids:
            trial = job / name.split("/")[-1]
            trial.mkdir(parents=True)
            result = {"task_name": name, "trial_name": trial.name, "verifier_result": {"rewards": {"reward": 0.0}}}
            (trial / "result.json").write_text(json.dumps(result))
        (job / "result.json").write_text(json.dumps({"n_total_trials": 20, "finished_at": "2026-12-25T00:00:00"}))
        return subprocess.CompletedProcess(cmd, 0)

    _, outcomes = runner.run_codebench(
        ["claude-code", "codex"],
        [*_prepare_host(tmp_path), "pause_production=false"],
        on_job_complete=code_cli.import_job_into_results,
        run_cmd=fake_harbor,
        server_factory=lambda cfg, model, log: server_class(events, cfg),
        gpu_check=lambda _: None,
        commit_reader=_fake_commit,
        run_id=FIXED_RUN_ID,
    )
    assert [o.record_status for o in outcomes] == statuses
    assert [o.error for o in outcomes] == errors
    # 落ちた後は次のハーネスを実行しない
    assert events.count("harbor") == sum(status is not None for status in statuses)
    record = tmp_path / "results/code-swebench-verified" / f"{outcomes[0].plan.job_name}.json"
    assert json.loads(record.read_text())["error"] == errors[0]


def test_run_while_server_alive_stops_command_when_server_dies(monkeypatch):
    monkeypatch.setattr(runner, "SERVER_CHECK_INTERVAL_S", 0.05)
    alive = _FakeServer([], {"engine": {"host": "h", "port": 1}})
    args = {"env": {}, "stdin": subprocess.DEVNULL}
    # サーバが動いている間は、確認の間隔より長いコマンドも最後まで待つ
    assert runner.run_while_server_alive(["/bin/sleep", "0.2"], **args, server=alive).returncode == 0
    dead = _DyingServer(["harbor"], {"engine": {"host": "h", "port": 1}})
    assert runner.run_while_server_alive(["/bin/sleep", "60"], **args, server=dead).returncode == -signal.SIGTERM


def test_run_ids_differ_within_the_same_second():
    fixed_now = datetime(2026, 12, 20, 1, 2, 3, tzinfo=timezone(timedelta(hours=9)))
    ids = {runner.new_run_id(fixed_now) for _ in range(20)}
    assert len(ids) == 20
    assert all(run_id.startswith("20261220T010203-") for run_id in ids)


def test_existing_job_dir_fails_unless_resume_is_given(tmp_path: Path):
    overrides = _prepare_host(tmp_path)
    job_name = runner.build_job_name(
        run_id=FIXED_RUN_ID,
        weights_id="gemma4-26b-a4b-it-mxfp4",
        server_id="gemma4-llamacpp-mxfp4-code-np1",
        harness_id="claude-code",
        bench_id="code-swebench-verified",
    )
    (tmp_path / "harbor/jobs" / job_name).mkdir(parents=True)

    with pytest.raises(ValueError, match="同名のジョブディレクトリが既にある"):
        runner.run_codebench(["claude-code"], overrides, dry_run=True, run_id=FIXED_RUN_ID)

    _, outcomes = runner.run_codebench(["claude-code"], overrides, dry_run=True, resume_run_id=FIXED_RUN_ID)
    assert outcomes[0].plan.job_name == job_name


def test_mismatched_task_ids_stop_before_pausing_production(tmp_path: Path):
    names = _load_yaml("bench/code_swebench_verified.yaml")["task_ids"]
    # データセット側の1件の名前を変え、ベンチ設定の1件が一致しない状態を作る
    overrides = _prepare_host(tmp_path, dataset_names=[*names[:-1], "swe-bench/sympy__sympy-99999"])
    events: list[str] = []

    @contextmanager
    def fake_pause(services):
        events.append("pause_enter")
        yield

    with pytest.raises(SystemExit, match="データセットに無い課題名: swe-bench/sympy__sympy-24213"):
        runner.run_codebench(
            ["claude-code"],
            overrides,
            run_cmd=lambda cmd, *, env, stdin: pytest.fail("harbor を呼んではいけない"),
            server_factory=lambda cfg, model, log: _FakeServer(events, cfg),
            pause_factory=fake_pause,
            gpu_check=lambda _: None,
            commit_reader=_fake_commit,
            run_id=FIXED_RUN_ID,
        )
    assert events == []


def test_find_task_id_problems_reports_count_duplicates_and_globs():
    dataset = ["tb/a-1", "tb/a-2", "tb/b"]
    assert runner.find_task_id_problems(["tb/a-1", "tb/b"], 2, dataset) == []
    assert runner.find_task_id_problems(["tb/a-1", "tb/a-1"], 3, dataset) == [
        "task_ids が 2 件で、n_tasks=3 と合わない",
        "task_ids が重複している: tb/a-1",
    ]
    # 名前としては無いが fnmatch では2件に一致する指定も、データセットに無いものとして止める
    assert runner.find_task_id_problems(["tb/a-*"], 1, dataset) == ["データセットに無い課題名: tb/a-*"]


def test_dataset_is_downloaded_into_digest_named_dir_when_missing(tmp_path: Path):
    datasets_root = tmp_path / "datasets"
    datasets_root.mkdir()
    calls: list[list[str]] = []

    def fake_download(cmd: list[str], *, env: dict[str, str], stdin: Any) -> subprocess.CompletedProcess:
        calls.append(cmd)
        out = Path(cmd[cmd.index("-o") + 1]) / "swe-bench-verified" / "astropy__astropy-14096"
        out.mkdir(parents=True)
        (out / "task.toml").write_text('[task]\nname = "swe-bench/astropy__astropy-14096"\n')
        return subprocess.CompletedProcess(cmd, 0)

    bench = {
        "id": "code-swebench-verified",
        "harbor_dataset": SWE_REF,
        "n_tasks": 1,
        "task_ids": ["swe-bench/astropy__astropy-14096"],
    }
    runner.verify_bench_task_ids(
        bench,
        datasets_root=datasets_root,
        harbor_bin=HARBOR_BIN,
        env={"HOME": "/h"},
        run_cmd=fake_download,
        run_id=FIXED_RUN_ID,
    )
    target = datasets_root / (
        "swe-bench-verified@sha256-b934b0cc3dc800fe945eaf9f1623329db97ee3133c706d20644524c7759fb341"
    )
    assert calls == [
        [
            str(HARBOR_BIN),
            "datasets",
            "download",
            SWE_REF,
            "-o",
            f"{target}.partial-{FIXED_RUN_ID}",
            "--export",
        ]
    ]
    assert (target / "swe-bench-verified/astropy__astropy-14096/task.toml").is_file()
    assert not Path(f"{target}.partial-{FIXED_RUN_ID}").exists()

    # 2回目は取得済みなので Harbor を呼ばない
    runner.verify_bench_task_ids(
        bench,
        datasets_root=datasets_root,
        harbor_bin=HARBOR_BIN,
        env={"HOME": "/h"},
        run_cmd=lambda cmd, *, env, stdin: pytest.fail("再取得してはいけない"),
        run_id="another",
    )


def test_dry_run_skips_pause_server_start_and_harbor_execution(capsys: pytest.CaptureFixture[str]):
    code_cli.main(["run", "claude-code", "-o", "bench=code_swebench_verified", "--limit", "1", "--dry-run"])
    out = capsys.readouterr().out
    assert "--host 172.17.0.1 --port 18181" in out
    assert "--extra-docker-compose" in out
    assert "HARBOR_TELEMETRY=off" in out
    assert "DOCKER_CONFIG=/home/emma/.docker" in out
    assert "ANTHROPIC_AUTH_TOKEN=sk-local" in out
    assert "0.0.0.0" not in out


def test_cli_rejects_without_task_ids_or_limit():
    with pytest.raises(SystemExit) as excinfo:
        code_cli.main(
            ["run", "claude-code", "-o", "bench=code_swebench_verified", "-o", "bench.task_ids=null", "--dry-run"]
        )
    assert "task_ids" in str(excinfo.value)
