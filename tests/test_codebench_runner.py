"""Harbor でコードベンチを実行するコマンド組み立て・隔離環境・実行手順を確かめる。"""

from __future__ import annotations

import json
import re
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
                "ak": ["version=2.1.353"],
                "ae": ["ANTHROPIC_AUTH_TOKEN=sk-local"],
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
                "ak": ["version=0.179.0", 'config={"model_context_window":81920}'],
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
                    'opencode_config={"provider":{"llama":{"models":{"local":'
                    '{"tool_call":true,"limit":{"context":81920,"output":8192}}}}}}',
                ],
                "ae": ["OPENAI_API_KEY=sk-local"],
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
                "ae": ["OPENAI_API_KEY=sk-local"],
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
                "ae": ["OPENAI_API_KEY=sk-local"],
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
                "ak": ["version=3.1.0"],
                "ae": ["OPENAI_API_KEY=sk-local"],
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
                "ak": ["context_length=81920"],
                "ae": ["OPENAI_API_KEY=sk-local"],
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
    assert 'config={"model_context_window":8192}' in _flag_values(codex_cmd, "--ak")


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


def test_run_codebench_orchestrates_lifecycle_and_calls_importer(tmp_path: Path):
    events: list[str] = []
    imported: list[tuple[Path, str, str, str, str, str]] = []

    weights_dir = tmp_path / "models/gemma4-26b-a4b-it-mxfp4"
    weights_dir.mkdir(parents=True)
    weights_file = weights_dir / "gemma-4-26B-A4B-it-MXFP4.gguf"
    weights_file.write_bytes(b"dummy")

    harness_root = tmp_path / "harnesses"
    harbor_bin = harness_root / "harbor/0.30.0/bin/harbor"
    harbor_bin.parent.mkdir(parents=True)
    harbor_bin.write_text("#!/bin/sh\n")

    class FakeServer:
        def __init__(self, server_cfg: dict[str, Any], model_path: str, log_path: Path) -> None:
            self.server_cfg = server_cfg
            self.model_path = model_path
            self.log_path = log_path
            self.base_url = f"http://{server_cfg['engine']['host']}:{server_cfg['engine']['port']}"

        def command(self) -> list[str]:
            return [
                self.server_cfg["engine"]["binary"],
                "--host",
                self.server_cfg["engine"]["host"],
                "--port",
                str(self.server_cfg["engine"]["port"]),
            ]

        def start(self) -> None:
            events.append(f"server_start:{self.server_cfg['engine']['host']}:{self.server_cfg['engine']['port']}")

        def stop(self) -> None:
            events.append("server_stop")

        def stats(self) -> dict[str, Any]:
            return {}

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
        return subprocess.CompletedProcess(cmd, 0)

    def fake_importer(
        job_dir: Path, weights_id: str, server_id: str, engine_id: str, bench_id: str, harness_id: str
    ) -> None:
        events.append(f"import:{harness_id}")
        imported.append((job_dir, weights_id, server_id, engine_id, bench_id, harness_id))

    fixed_now = datetime(2026, 12, 20, 1, 2, 3, tzinfo=timezone(timedelta(hours=9)))
    overrides = [
        "bench=code_swebench_verified",
        "server=gemma4_26b_a4b_it/llamacpp_mxfp4_code_np1",
        f"weights.path={weights_file}",
        f"host.harness_root={harness_root}",
        f"host.harbor_home={tmp_path / 'harbor/home'}",
        f"host.harbor_jobs_dir={tmp_path / 'harbor/jobs'}",
        f"host.lock_file={tmp_path / 'run.lock'}",
    ]
    server_cmd, outcomes = runner.run_codebench(
        ["claude-code", "codex"],
        overrides,
        limit=1,
        dry_run=False,
        on_job_complete=fake_importer,
        run_cmd=fake_run_cmd,
        server_factory=FakeServer,
        pause_factory=fake_pause,
        gpu_check=fake_gpu_check,
        now=fixed_now,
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
    assert [o.returncode for o in outcomes] == [0, 0]
    assert imported == [
        (
            tmp_path / "harbor/jobs/20261220T010203-claude-code-code-swebench-verified",
            "gemma4-26b-a4b-it-mxfp4",
            "gemma4-llamacpp-mxfp4-code-np1",
            "llamacpp-20261207",
            "code-swebench-verified",
            "claude-code",
        ),
        (
            tmp_path / "harbor/jobs/20261220T010203-codex-code-swebench-verified",
            "gemma4-26b-a4b-it-mxfp4",
            "gemma4-llamacpp-mxfp4-code-np1",
            "llamacpp-20261207",
            "code-swebench-verified",
            "codex",
        ),
    ]


def test_run_codebench_restores_production_and_stops_server_on_failure(tmp_path: Path):
    events: list[str] = []

    weights_dir = tmp_path / "models/gemma4-26b-a4b-it-mxfp4"
    weights_dir.mkdir(parents=True)
    weights_file = weights_dir / "gemma-4-26B-A4B-it-MXFP4.gguf"
    weights_file.write_bytes(b"dummy")

    harness_root = tmp_path / "harnesses"
    harbor_bin = harness_root / "harbor/0.30.0/bin/harbor"
    harbor_bin.parent.mkdir(parents=True)
    harbor_bin.write_text("#!/bin/sh\n")

    class FakeServer:
        def __init__(self, server_cfg: dict[str, Any], model_path: str, log_path: Path) -> None:
            self.base_url = "http://172.17.0.1:18181"

        def command(self) -> list[str]:
            return ["llama-server", "--host", "172.17.0.1", "--port", "18181"]

        def start(self) -> None:
            events.append("server_start")

        def stop(self) -> None:
            events.append("server_stop")

        def stats(self) -> dict[str, Any]:
            return {}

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

    overrides = [
        "bench=code_swebench_verified",
        "server=gemma4_26b_a4b_it/llamacpp_mxfp4_code_np1",
        f"weights.path={weights_file}",
        f"host.harness_root={harness_root}",
        f"host.harbor_home={tmp_path / 'harbor/home'}",
        f"host.harbor_jobs_dir={tmp_path / 'harbor/jobs'}",
        f"host.lock_file={tmp_path / 'run.lock'}",
    ]
    with pytest.raises(SystemExit, match="signal 15"):
        runner.run_codebench(
            ["claude-code"],
            overrides,
            limit=1,
            dry_run=False,
            run_cmd=boom,
            server_factory=FakeServer,
            pause_factory=fake_pause,
            gpu_check=lambda _: None,
        )

    assert events == ["pause_enter", "server_start", "harbor_boom", "server_stop", "pause_exit"]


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
