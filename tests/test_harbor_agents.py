"""Harbor 独自エージェント（AntigravitySdkLocal、HermesLocal）の生成・設定・接続宣言を確かめる。"""

from __future__ import annotations

import ast
import asyncio
import importlib.util
import json
import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

pytest.importorskip("harbor")

import yaml  # noqa: E402
from harbor.agents.agent_auth_resolution import ResolvedModelConnection  # noqa: E402
from harbor.agents.factory import AgentFactory  # noqa: E402
from harbor.agents.installed.hermes import Hermes  # noqa: E402
from harbor.environments.base import ExecResult  # noqa: E402
from harbor.models.agent.context import AgentContext  # noqa: E402
from harbor.models.model_api_format import ModelApiFormat  # noqa: E402
from harbor.models.trajectories import Trajectory  # noqa: E402
from harbor.models.trial.config import AgentConfig  # noqa: E402

from localbench.codebench.harbor_agents import (  # noqa: E402
    AntigravitySdkLocal,
    HermesLocal,
)


class _FakeEnvironment:
    """Docker を起動せずに upload_file と exec の呼び出しを記録する偽の実行環境。"""

    def __init__(self, *, uv_installed: bool = True) -> None:
        self.default_user: str | None = None
        self.uv_installed = uv_installed
        self.uploads: dict[str, str] = {}
        self.exec_calls: list[dict[str, object]] = []

    async def upload_file(self, source_path: Path | str, target_path: str) -> None:
        """アップロードされたファイルの本文を target_path ごとに記録する。"""
        self.uploads[target_path] = Path(source_path).read_text(encoding="utf-8")

    async def exec(
        self,
        command: str,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        user: str | int | None = None,
    ) -> ExecResult:
        """コマンド実行を記録し、確認コマンドに応じて終了コードを返す。"""
        self.exec_calls.append(
            {
                "command": command,
                "cwd": cwd,
                "env": dict(env) if env is not None else None,
                "timeout_sec": timeout_sec,
                "user": user,
            }
        )
        if command == "command -v uv >/dev/null 2>&1":
            return ExecResult(return_code=0 if self.uv_installed else 1, stdout="", stderr="")
        if "for manager in apt-get dnf yum apk" in command:
            return ExecResult(return_code=0, stdout="apt-get", stderr="")
        return ExecResult(return_code=0, stdout="", stderr="")


def _extract_hermes_config_yaml(exec_calls: list[dict[str, object]]) -> dict[str, object]:
    """Hermes.run が書き出した /tmp/hermes/config.yaml の内容を辞書として取り出す。"""
    for call in exec_calls:
        cmd = str(call["command"])
        if "cat > /tmp/hermes/config.yaml << 'EOF'\n" in cmd:
            body = cmd.split("cat > /tmp/hermes/config.yaml << 'EOF'\n", 1)[1]
            assert body.endswith("\nEOF")
            return yaml.safe_load(body.removesuffix("EOF"))
    raise AssertionError("config.yaml の書き込みコマンドが見つからない")


def test_antigravity_connection_spec_and_capabilities(tmp_path: Path) -> None:
    """AntigravitySdkLocal の接続宣言と capability が仕様どおりであることを確かめる。"""
    assert AntigravitySdkLocal.name() == "antigravity-sdk-local"
    assert AntigravitySdkLocal.capabilities.base_url is True
    assert AntigravitySdkLocal.capabilities.atif is True

    spec = AntigravitySdkLocal.MODEL_CONNECTION
    assert spec is not None
    assert spec.default_provider == "openai"
    assert spec.supported_api_formats == [ModelApiFormat.OPENAI_CHAT_COMPLETIONS]

    with pytest.raises(ValueError, match="Unsupported API format"):
        agent = AntigravitySdkLocal(
            logs_dir=tmp_path,
            model_name="openai/local",
            base_url="http://host.docker.internal:18080/v1",
            model_api_format="openai_responses",
        )
        _ = agent.model_connection


def test_antigravity_factory_preflight_and_creation(tmp_path: Path) -> None:
    """AgentFactory 経由で preflight を通過し、既定版と接続先が解決されることを確かめる。"""
    with patch.dict(os.environ, {}, clear=True):
        config = AgentConfig(
            name="localbench.codebench.harbor_agents:AntigravitySdkLocal",
            model_name="openai/local",
            base_url="http://host.docker.internal:18080/v1",
        )
        AgentFactory.run_preflight(config)
        agent = AgentFactory.create_agent_from_config(config, logs_dir=tmp_path)

        assert isinstance(agent, AntigravitySdkLocal)
        assert agent.version() == "0.1.24"
        assert agent.get_version_command() == "uv run --script /installed-agent/run_agent.py --version"
        assert agent.parse_version("Installed 12 packages in 1.2s\n0.1.24\n") == "0.1.24"
        assert agent.model_connection.provider == "openai"
        assert agent.model_connection.model_id == "local"
        assert agent.model_connection.execution_base_url == "http://host.docker.internal:18080/v1"

        bare_config = AgentConfig(
            name="localbench.codebench.harbor_agents:AntigravitySdkLocal",
            model_name="local",
            base_url="http://host.docker.internal:18080/v1",
        )
        AgentFactory.run_preflight(bare_config)
        bare_agent = AgentFactory.create_agent_from_config(bare_config, logs_dir=tmp_path)
        assert bare_agent.model_connection.provider == "openai"
        assert bare_agent.model_connection.model_id == "local"


def test_antigravity_install_installs_uv_only_when_missing(tmp_path: Path) -> None:
    """uv が無い環境では curl 経由で導入し、既にある環境では導入を省くことを確かめる。"""
    agent = AntigravitySdkLocal(
        logs_dir=tmp_path,
        model_name="openai/local",
        base_url="http://host.docker.internal:18080/v1",
    )

    missing_env = _FakeEnvironment(uv_installed=False)
    asyncio.run(agent.install(missing_env))
    commands = [str(call["command"]) for call in missing_env.exec_calls]
    assert any("https://astral.sh/uv/install.sh" in cmd and "UV_INSTALL_DIR=/usr/local/bin" in cmd for cmd in commands)

    present_env = _FakeEnvironment(uv_installed=True)
    asyncio.run(agent.install(present_env))
    present_commands = [str(call["command"]) for call in present_env.exec_calls]
    assert not any("astral.sh/uv/install.sh" in cmd for cmd in present_commands)


def test_antigravity_configure_uploads_script_with_base_url_model_and_version(tmp_path: Path) -> None:
    """configure が配置する uv script に版・base_url・モデル名が正しく入ることを確かめる。"""
    env = _FakeEnvironment()
    agent = AntigravitySdkLocal(
        logs_dir=tmp_path / "default",
        model_name="openai/local",
        base_url="http://host.docker.internal:18080/v1",
    )
    asyncio.run(agent.configure(env))

    assert "/installed-agent/run_agent.py" in env.uploads
    script = env.uploads["/installed-agent/run_agent.py"]
    ast.parse(script)
    assert '# requires-python = ">=3.12"' in script
    assert '# dependencies = ["google-antigravity==0.1.24"]' in script
    assert 'DEFAULT_BASE_URL = "http://host.docker.internal:18080/v1"' in script
    assert 'DEFAULT_MODEL = "local"' in script
    assert "LocalOpenAIAgentConfig" in script
    assert "allow_all" in script
    assert "config.eval(thinking_level=None)" in script

    exec_commands = [str(call["command"]) for call in env.exec_calls]
    assert any("chmod +x /installed-agent/run_agent.py" in cmd for cmd in exec_commands)
    assert any("uv run --script /installed-agent/run_agent.py --version" in cmd for cmd in exec_commands)

    custom_env = _FakeEnvironment()
    custom_agent = AntigravitySdkLocal(
        logs_dir=tmp_path / "custom",
        model_name="openai/gemma4-local",
        base_url="http://host.docker.internal:19090/v1",
        version="0.1.25",
        skip_install=True,
    )
    asyncio.run(custom_agent.configure(custom_env))

    assert custom_agent.version() == "0.1.25"
    custom_script = custom_env.uploads["/installed-agent/run_agent.py"]
    ast.parse(custom_script)
    assert '# dependencies = ["google-antigravity==0.1.25"]' in custom_script
    assert 'DEFAULT_BASE_URL = "http://host.docker.internal:19090/v1"' in custom_script
    assert 'DEFAULT_MODEL = "gemma4-local"' in custom_script
    assert not any("--version" in str(call["command"]) for call in custom_env.exec_calls)


def test_antigravity_run_invokes_uv_script_and_requires_base_url(tmp_path: Path) -> None:
    """run がプロンプトテンプレートを適用して uv script を実行し、ログを /logs/agent へ出すことを確かめる。"""
    template = tmp_path / "prompt.j2"
    template.write_text("TASK: {{ instruction }}", encoding="utf-8")

    env = _FakeEnvironment()
    agent = AntigravitySdkLocal(
        logs_dir=tmp_path / "logs",
        model_name="openai/local",
        base_url="http://host.docker.internal:18080/v1",
        prompt_template_path=template,
    )
    asyncio.run(agent.run("fix bug", env, AgentContext()))

    assert len(env.exec_calls) == 1
    cmd = str(env.exec_calls[0]["command"])
    assert "uv run --script /installed-agent/run_agent.py" in cmd
    assert "--instruction='TASK: fix bug'" in cmd
    assert "--base-url=http://host.docker.internal:18080/v1" in cmd
    assert "--model=local" in cmd
    assert "--logs-dir=/logs/agent" in cmd
    assert "--trajectory-path=/logs/agent/trajectory.json" in cmd
    assert "tee /logs/agent/antigravity_sdk_local.txt" in cmd

    with patch.dict(os.environ, {}, clear=True):
        no_url_agent = AntigravitySdkLocal(logs_dir=tmp_path / "no-url", model_name="openai/local")
        with pytest.raises(ValueError, match="--base-url"):
            asyncio.run(no_url_agent.run("fix bug", _FakeEnvironment(), AgentContext()))


def test_antigravity_generated_runner_writes_atif_and_populates_context(tmp_path: Path) -> None:
    """生成された uv script が ATIF 軌跡を書き、populate_context_post_run でトークン数を返すことを確かめる。"""
    logs_dir = tmp_path / "logs"
    workdir = tmp_path / "testbed"
    workdir.mkdir()

    env = _FakeEnvironment()
    agent = AntigravitySdkLocal(
        logs_dir=logs_dir,
        model_name="openai/local",
        base_url="http://host.docker.internal:18080/v1",
        skip_install=True,
    )
    asyncio.run(agent.configure(env))

    script_path = logs_dir / "run_agent.py"
    spec = importlib.util.spec_from_file_location("localbench_test_antigravity_runner", script_path)
    assert spec is not None and spec.loader is not None
    runner_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner_mod)

    captured: dict[str, object] = {}

    class _FakeStepSource:
        USER = "user"
        MODEL = "model"
        SYSTEM = "system"

    class _FakeStepStatus:
        ACTIVE = "active"
        DONE = "done"

    class _FakeConfig:
        def __init__(self, **kwargs: object) -> None:
            captured["config_kwargs"] = kwargs
            self.eval_calls: list[dict[str, object]] = []

        def eval(self, **kwargs: object) -> _FakeConfig:
            self.eval_calls.append(kwargs)
            if "thinking_level" in kwargs:
                raise TypeError("thinking_level not supported")
            captured["eval_calls"] = list(self.eval_calls)
            return self

    class _FakeResponse:
        async def text(self) -> str:
            return "patched successfully"

        async def resolve(self) -> None:
            captured["resolved"] = True

    class _FakeAgent:
        def __init__(self, config: _FakeConfig) -> None:
            usage = SimpleNamespace(
                prompt_token_count=1200,
                candidates_token_count=300,
                thoughts_token_count=50,
                cached_content_token_count=400,
                total_token_count=1550,
            )
            step = SimpleNamespace(
                status=_FakeStepStatus.DONE,
                source=_FakeStepSource.MODEL,
                content="patched successfully",
                thinking="check testbed",
                usage_metadata=usage,
                tool_calls=[
                    SimpleNamespace(
                        id="call_1",
                        name="run_command",
                        args={"command": "pytest"},
                        output="1 passed",
                    )
                ],
            )
            self.conversation = SimpleNamespace(history=[step], total_usage=usage)

        async def __aenter__(self) -> _FakeAgent:
            return self

        async def __aexit__(self, *exc: object) -> None:
            return None

        async def chat(self, instruction: str) -> _FakeResponse:
            captured["instruction"] = instruction
            return _FakeResponse()

    fake_google = types.ModuleType("google")
    fake_ag = types.ModuleType("google.antigravity")
    fake_ag.Agent = _FakeAgent
    fake_ag.LocalOpenAIAgentConfig = _FakeConfig
    fake_policy = types.ModuleType("google.antigravity.policy")
    fake_policy.allow_all = lambda: "ALLOW_ALL"
    fake_types = types.ModuleType("google.antigravity.types")
    fake_types.StepSource = _FakeStepSource
    fake_types.StepStatus = _FakeStepStatus
    fake_modules = {
        "google": fake_google,
        "google.antigravity": fake_ag,
        "google.antigravity.policy": fake_policy,
        "google.antigravity.types": fake_types,
    }

    trajectory_path = logs_dir / "trajectory.json"
    args = SimpleNamespace(
        instruction="solve the task",
        base_url=None,
        model=None,
        logs_dir=str(logs_dir),
        trajectory_path=str(trajectory_path),
        workspace=str(workdir),
    )

    with patch.dict(sys.modules, fake_modules):
        asyncio.run(runner_mod.run_agent(args))

    assert captured["config_kwargs"] == {
        "base_url": "http://host.docker.internal:18080/v1",
        "model": "local",
        "workspaces": [str(workdir.resolve())],
        "save_dir": str((logs_dir / "session").resolve()),
        "app_data_dir": str((logs_dir / "app_data").resolve()),
        "policies": ["ALLOW_ALL"],
    }
    assert captured["eval_calls"] == [{"thinking_level": None}, {}]
    assert captured["instruction"] == "solve the task"
    assert captured["resolved"] is True

    traj_data = json.loads(trajectory_path.read_text(encoding="utf-8"))
    validated = Trajectory.model_validate(traj_data)
    assert validated.agent.name == "antigravity-sdk-local"
    assert validated.agent.model_name == "local"
    assert len(validated.steps) == 2

    context = AgentContext()
    agent.populate_context_post_run(context)
    assert context.n_input_tokens == 1200
    assert context.n_output_tokens == 350
    assert context.n_cache_tokens == 400
    assert context.cost_usd == 0.0


def test_hermes_local_capabilities_and_factory_creation(tmp_path: Path) -> None:
    """HermesLocal が標準 Hermes を継承し、接続宣言と既定の文脈長を持つことを確かめる。"""
    assert issubclass(HermesLocal, Hermes)
    assert HermesLocal.name() == "hermes-local"
    assert HermesLocal.capabilities.base_url is True
    assert HermesLocal.capabilities.atif is True
    assert HermesLocal.MODEL_CONNECTION is not None
    assert ModelApiFormat.OPENAI_CHAT_COMPLETIONS in HermesLocal.MODEL_CONNECTION.supported_api_formats

    config = AgentConfig(
        name="localbench.codebench.harbor_agents:HermesLocal",
        model_name="openai/local",
        base_url="http://host.docker.internal:18080/v1",
        model_api_format="openai_chat_completions",
        env={"OPENAI_API_KEY": "sk-local"},
    )
    AgentFactory.run_preflight(config)
    agent = AgentFactory.create_agent_from_config(config, logs_dir=tmp_path)

    assert isinstance(agent, HermesLocal)
    assert agent.options.context_length == 81920
    assert agent.version() is None


def test_hermes_local_config_yaml_contains_context_length_base_url_and_model(tmp_path: Path) -> None:
    """HermesLocal の config.yaml に base_url・モデル名・文脈長が正しく入ることを確かめる。"""
    env = _FakeEnvironment()
    agent = HermesLocal(
        logs_dir=tmp_path / "default",
        model_name="openai/local",
        base_url="http://host.docker.internal:18080/v1",
        model_api_format="openai_chat_completions",
        extra_env={"OPENAI_API_KEY": "sk-local"},
    )
    asyncio.run(agent.run("fix bug", env, AgentContext()))

    cfg = _extract_hermes_config_yaml(env.exec_calls)
    assert cfg["model"] == {"default": "local", "context_length": 81920}
    assert cfg["provider"] == "custom:runtime"
    assert cfg["custom_providers"] == [
        {
            "api_mode": "chat_completions",
            "base_url": "http://host.docker.internal:18080/v1",
            "key_env": "OPENAI_API_KEY",
            "model": "local",
            "name": "runtime",
        }
    ]

    custom_env = _FakeEnvironment()
    custom_agent = HermesLocal(
        logs_dir=tmp_path / "custom",
        model_name="openai/gemma4-local",
        base_url="http://host.docker.internal:19090/v1",
        model_api_format="openai_chat_completions",
        extra_env={"OPENAI_API_KEY": ""},
        context_length="131072",
    )
    asyncio.run(custom_agent.run("fix bug", custom_env, AgentContext()))

    custom_cfg = _extract_hermes_config_yaml(custom_env.exec_calls)
    assert custom_cfg["model"] == {"default": "gemma4-local", "context_length": 131072}
    assert custom_cfg["custom_providers"][0]["base_url"] == "http://host.docker.internal:19090/v1"
    assert custom_cfg["custom_providers"][0]["model"] == "gemma4-local"
    assert custom_cfg["custom_providers"][0]["api_key"] == "no-key-required"

    plain_env = _FakeEnvironment()
    plain_agent = HermesLocal(
        logs_dir=tmp_path / "plain",
        model_name="openai/local",
        base_url="http://host.docker.internal:18080/v1",
        extra_env={"OPENAI_API_KEY": "sk-local"},
    )
    asyncio.run(plain_agent.run("fix bug", plain_env, AgentContext()))
    plain_cfg = _extract_hermes_config_yaml(plain_env.exec_calls)
    assert plain_cfg["model"] == {"default": "local", "context_length": 81920}
    run_call = next(call for call in plain_env.exec_calls if "hermes --yolo chat" in str(call["command"]))
    assert isinstance(run_call["env"], dict)
    assert run_call["env"]["OPENAI_BASE_URL"] == "http://host.docker.internal:18080/v1"

    with pytest.raises(ValueError, match="context_length"):
        HermesLocal(
            logs_dir=tmp_path / "bad",
            model_name="openai/local",
            context_length=0,
        )

    # 親クラスが model を辞書で返す経路（execution_base_url なし + api_format あり）でも既存キーを保つ。
    dict_model_yaml = plain_agent._build_config_yaml(
        "local",
        connection=ResolvedModelConnection(
            provider="openai",
            model_id="local",
            model_api_format=ModelApiFormat.OPENAI_CHAT_COMPLETIONS,
        ),
    )
    dict_model_cfg = yaml.safe_load(dict_model_yaml)
    assert dict_model_cfg["model"] == {
        "default": "local",
        "provider": "openai",
        "api_mode": "chat_completions",
        "context_length": 81920,
    }


def test_hermes_local_install_follows_standard_version_branch(tmp_path: Path) -> None:
    """HermesLocal の版指定が標準 Hermes と同様に install.sh の --branch に渡されることを確かめる。"""
    default_env = _FakeEnvironment()
    default_agent = HermesLocal(logs_dir=tmp_path / "default", model_name="openai/local")
    asyncio.run(default_agent.install(default_env))
    default_install_cmd = str(default_env.exec_calls[-1]["command"])
    assert "NousResearch/hermes-agent/main/scripts/install.sh" in default_install_cmd
    assert "--branch" not in default_install_cmd

    pinned_env = _FakeEnvironment()
    pinned_agent = HermesLocal(logs_dir=tmp_path / "pinned", model_name="openai/local", version="v0.19.0")
    asyncio.run(pinned_agent.install(pinned_env))
    pinned_install_cmd = str(pinned_env.exec_calls[-1]["command"])
    assert "--skip-setup --branch v0.19.0" in pinned_install_cmd
