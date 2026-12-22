"""ローカルの llama-server へ接続するための Harbor 独自エージェント。

Harbor 標準の antigravity-sdk は Gemini API 専用であり、hermes は config.yaml に文脈長を書かない。
コンテナ内からローカルの OpenAI 互換サーバ（chat completions）へつなぐ2つの実装をここで提供する。
"""

from __future__ import annotations

import json
import shlex
from pathlib import Path
from typing import Any, override

import yaml
from harbor.agents.agent_auth_resolution import (
    ModelConnectionSpec,
    ProviderAccess,
    ResolvedModelConnection,
)
from harbor.agents.capabilities import AgentCapabilities
from harbor.agents.installed.base import BaseInstalledAgent, with_prompt_template
from harbor.agents.installed.hermes import Hermes, HermesOptions
from harbor.agents.options import InstalledAgentOptions
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext
from harbor.models.model_api_format import ModelApiFormat
from pydantic import Field

# conf/harness/antigravity_sdk.yaml で動作確認済みの既定 SDK 版。
_DEFAULT_ANTIGRAVITY_VERSION = "0.1.24"

# Hermes Agent が起動時に 64,000 未満の文脈長を拒否するため、既定値をコード向けサーバ設定の 80K に合わせる。
_DEFAULT_HERMES_CONTEXT_LENGTH = 81920

# コンテナ内へ配置する Antigravity SDK 実行用 uv script のパス。
_ANTIGRAVITY_RUNNER_REMOTE_PATH = "/installed-agent/run_agent.py"

# コンテナ内で uv run --script から実行するスクリプトのひな形。
# LocalOpenAIAgentConfig でローカルサーバへ接続し、ATIF 軌跡とセッション集計を /logs/agent へ保存する。
_ANTIGRAVITY_RUNNER_TEMPLATE = """#!/usr/bin/env -S uv run --script
#
# /// script
# requires-python = ">=3.12"
# dependencies = [__SDK_DEP__]
# ///
\"\"\"コンテナ内で LocalOpenAIAgentConfig を使って Antigravity SDK を実行するスクリプト。\"\"\"

import argparse
import asyncio
import json
import logging
import os
import sys
from importlib.metadata import version
from pathlib import Path
from typing import Any

# configure 時点で解決した既定の接続先とモデル名。実行時に引数で上書きできる。
DEFAULT_BASE_URL = __DEFAULT_BASE_URL__
DEFAULT_MODEL = __DEFAULT_MODEL__
AGENT_NAME = __AGENT_NAME__

# Harbor 標準の antigravity_sdk_runner と同じセッション集計の注記。
_ACCOUNTING_NOTES = (
    "final_metrics token totals are taken from the SDK session aggregate "
    "(conversation.total_usage), which includes model calls not represented "
    "by an individual step (in-progress updates, compaction, system steps). "
    "They can therefore exceed the sum of per-step metrics. "
    "Completion tokens include thinking tokens; final_metrics.extra keeps the "
    "candidates/thoughts split. If final_metrics.extra.accounting.complete is "
    "false, the run did not finish and totals only cover usage reported before "
    "it stopped."
)


def snapshot_session_usage(conversation: Any) -> Any:
    \"\"\"SDK の会話オブジェクトから累積トークン集計を取得する。取得できない場合は None を返す。\"\"\"
    if conversation is None:
        return None
    try:
        return conversation.total_usage
    except Exception as exc:
        print(f"Warning: could not read SDK session usage: {exc}", file=sys.stderr)
        return None


def _count(usage: Any, field: str) -> int | None:
    \"\"\"UsageMetadata のカウンタを読み出す。未設定または欠落時は None を返す。\"\"\"
    return getattr(usage, field, None)


def _generated_tokens(usage: Any) -> int | None:
    \"\"\"候補トークン数と思考トークン数の合計を返す。両方とも未報告なら None を返す。\"\"\"
    candidates = _count(usage, "candidates_token_count")
    thoughts = _count(usage, "thoughts_token_count")
    if candidates is None and thoughts is None:
        return None
    return (candidates or 0) + (thoughts or 0)


def step_metrics_from_usage(usage: Any) -> dict[str, Any]:
    \"\"\"ステップ単位の UsageMetadata を ATIF の metrics 辞書へ変換する。\"\"\"
    return {
        "prompt_tokens": _count(usage, "prompt_token_count"),
        "completion_tokens": _generated_tokens(usage),
        "cached_tokens": _count(usage, "cached_content_token_count"),
        "extra": {
            "candidates_tokens": _count(usage, "candidates_token_count"),
            "thoughts_tokens": _count(usage, "thoughts_token_count"),
        },
    }


def final_metrics_from_usage(usage: Any, completed: bool) -> dict[str, Any]:
    \"\"\"セッション全体の UsageMetadata を ATIF の final_metrics 用トークン辞書へ変換する。\"\"\"
    accounting: dict[str, Any] = {
        "source": "sdk_session_total_usage",
        "complete": completed,
    }
    if usage is None:
        return {
            "total_prompt_tokens": None,
            "total_completion_tokens": None,
            "total_cached_tokens": None,
            "extra": {"accounting": accounting},
        }
    return {
        "total_prompt_tokens": _count(usage, "prompt_token_count"),
        "total_completion_tokens": _generated_tokens(usage),
        "total_cached_tokens": _count(usage, "cached_content_token_count"),
        "extra": {
            "candidates_tokens": _count(usage, "candidates_token_count"),
            "thoughts_tokens": _count(usage, "thoughts_token_count"),
            "sdk_total_tokens": _count(usage, "total_token_count"),
            "accounting": accounting,
        },
    }


def write_trajectory(path: Path, trajectory: dict[str, Any]) -> None:
    \"\"\"途中の破損ファイルが残らないよう一時ファイル経由で軌跡 JSON を保存する。\"\"\"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    tmp_path.write_text(json.dumps(trajectory, indent=2), encoding="utf-8")
    os.replace(tmp_path, path)


def build_atif_trajectory(
    steps: list[dict[str, Any]],
    final_metrics: dict[str, Any],
    *,
    model_name: str | None = None,
    notes: str | None = None,
    agent_version: str | None = None,
) -> dict[str, Any]:
    \"\"\"会話ステップと集計から ATIF-v1.7 形式の軌跡辞書を組み立てる。\"\"\"
    if agent_version is None:
        try:
            agent_version = version("google-antigravity")
        except Exception:
            agent_version = __DEFAULT_SDK_VERSION__
    for index, step in enumerate(steps):
        step["step_id"] = index + 1

    agent_info: dict[str, Any] = {
        "name": AGENT_NAME,
        "version": agent_version,
    }
    if model_name:
        agent_info["model_name"] = model_name

    trajectory: dict[str, Any] = {
        "schema_version": "ATIF-v1.7",
        "session_id": os.environ.get("SESSION_ID", "agent-session"),
        "agent": agent_info,
        "steps": steps,
        "final_metrics": {
            "total_steps": len(steps),
            "total_cost_usd": 0.0,
            **final_metrics,
        },
    }
    if notes:
        trajectory["notes"] = notes
    return trajectory


async def run_agent(args: argparse.Namespace) -> None:
    \"\"\"LocalOpenAIAgentConfig でエージェントを起動し、課題を解いて軌跡を書き出す。\"\"\"
    from google.antigravity import Agent, LocalOpenAIAgentConfig

    try:
        from google.antigravity.policy import allow_all
    except ImportError:
        from google.antigravity.hooks.policy import allow_all

    try:
        from google.antigravity.types import StepSource, StepStatus
    except ImportError:
        StepSource = None
        StepStatus = None

    logging.getLogger().setLevel(logging.ERROR)

    base_url = args.base_url or os.environ.get("OPENAI_BASE_URL") or DEFAULT_BASE_URL
    model = args.model or os.environ.get("MODEL_NAME") or DEFAULT_MODEL
    if not base_url:
        print("Error: base_url is not configured", file=sys.stderr)
        sys.exit(1)
    if not model:
        print("Error: model is not configured", file=sys.stderr)
        sys.exit(1)

    logs_dir = Path(args.logs_dir).resolve()
    logs_dir.mkdir(parents=True, exist_ok=True)
    session_dir = logs_dir / "session"
    app_data_dir = logs_dir / "app_data"
    session_dir.mkdir(parents=True, exist_ok=True)
    app_data_dir.mkdir(parents=True, exist_ok=True)

    raw_workspace = (getattr(args, "workspace", None) or "").strip()
    workspace = Path(raw_workspace).resolve() if raw_workspace else Path.cwd().resolve()
    workspace.mkdir(parents=True, exist_ok=True)

    steps: list[dict[str, Any]] = [
        {
            "step_id": 1,
            "timestamp": None,
            "source": "user",
            "message": args.instruction,
        }
    ]
    step_id = 2

    trajectory_path = Path(args.trajectory_path).resolve()
    session_usage = None
    completed = False
    final_output = ""

    def _append_step(step: Any) -> None:
        nonlocal step_id
        if StepStatus is not None and getattr(step, "status", None) != StepStatus.DONE:
            return
        source = getattr(step, "source", None)
        if StepSource is not None and source == StepSource.USER:
            return

        is_model = StepSource is not None and source == StepSource.MODEL
        step_dict: dict[str, Any] = {
            "step_id": step_id,
            "timestamp": None,
            "source": "agent" if is_model else "system",
            "message": getattr(step, "content", None) or "",
        }

        if is_model:
            step_dict["model_name"] = model

            usage = getattr(step, "usage_metadata", None)
            if usage is not None:
                step_dict["metrics"] = step_metrics_from_usage(usage)

            thinking = getattr(step, "thinking", None)
            if thinking:
                step_dict["reasoning_content"] = thinking

            tool_calls = getattr(step, "tool_calls", None)
            if tool_calls:
                tool_calls_list = []
                observation_results = []
                for tc in tool_calls:
                    tool_calls_list.append(
                        {
                            "tool_call_id": tc.id,
                            "function_name": tc.name,
                            "arguments": tc.args or {},
                        }
                    )
                    tc_output = getattr(tc, "output", None)
                    if tc_output is not None:
                        observation_results.append(
                            {
                                "source_call_id": tc.id,
                                "content": tc_output,
                            }
                        )
                step_dict["tool_calls"] = tool_calls_list
                if observation_results:
                    step_dict["observation"] = {"results": observation_results}

        steps.append(step_dict)
        step_id += 1

    prev_cwd = Path.cwd()
    os.chdir(workspace)
    try:
        # 既定のポリシーはシェル実行を拒否するため、課題を解けるよう全て許可する。
        config = LocalOpenAIAgentConfig(
            base_url=base_url,
            model=model,
            workspaces=[str(workspace)],
            save_dir=str(session_dir),
            app_data_dir=str(app_data_dir),
            policies=[allow_all()],
        )
        try:
            config = config.eval(thinking_level=None)
        except TypeError:
            config = config.eval()

        async with Agent(config) as agent:
            try:
                response = await agent.chat(args.instruction)
                output = await response.text()
                if output:
                    final_output = output
                    print(output)
                (logs_dir / "output.txt").write_text(final_output or "", encoding="utf-8")
                if hasattr(response, "resolve"):
                    await response.resolve()
                completed = True
            finally:
                conversation = getattr(agent, "conversation", None)
                for step in getattr(conversation, "history", []) or []:
                    _append_step(step)
                session_usage = snapshot_session_usage(conversation)
    finally:
        if prev_cwd.exists():
            os.chdir(prev_cwd)
        trajectory = build_atif_trajectory(
            steps=steps,
            final_metrics=final_metrics_from_usage(session_usage, completed),
            model_name=model,
            notes=_ACCOUNTING_NOTES,
        )
        write_trajectory(trajectory_path, trajectory)


def main() -> None:
    \"\"\"CLI 引数を解釈し、版の表示またはエージェントの実行を行う。\"\"\"
    if "--version" in sys.argv:
        print(version("google-antigravity"))
        return

    parser = argparse.ArgumentParser(description="Run local Antigravity SDK agent")
    parser.add_argument("--instruction", required=True, help="Task instruction")
    parser.add_argument("--base-url", default=None, help="OpenAI-compatible base URL")
    parser.add_argument("--model", default=None, help="Model name")
    parser.add_argument("--logs-dir", default="/logs/agent", help="Directory for logs")
    parser.add_argument(
        "--trajectory-path",
        default="/logs/agent/trajectory.json",
        help="Path to save ATIF trajectory",
    )
    parser.add_argument("--workspace", default=None, help="Task workspace path")
    args = parser.parse_args()
    asyncio.run(run_agent(args))


if __name__ == "__main__":
    main()
"""


class AntigravitySdkLocalOptions(InstalledAgentOptions):
    """AntigravitySdkLocal のオプション。既定の google-antigravity の版を固定する。"""

    version: str | None = Field(
        default=_DEFAULT_ANTIGRAVITY_VERSION,
        description="コンテナへ導入する google-antigravity の版（既定 0.1.24）。",
    )


class AntigravitySdkLocal(BaseInstalledAgent):
    """LocalOpenAIAgentConfig を使ってローカルの OpenAI 互換サーバへ接続する Antigravity SDK エージェント。

    Harbor 標準の antigravity-sdk は Gemini API 専用で LocalOpenAIAgentConfig を選ばないため、
    uv script を配置してローカルの llama-server へつなぐ実装を独自に定義する。
    """

    capabilities = AgentCapabilities(base_url=True, atif=True)

    MODEL_CONNECTION = ModelConnectionSpec(
        default_provider="openai",
        agent_provider_access=ProviderAccess(
            api_key_candidate_names=["OPENAI_API_KEY"],
            base_url_candidate_names=["OPENAI_BASE_URL"],
        ),
        supported_api_formats=[ModelApiFormat.OPENAI_CHAT_COMPLETIONS],
        default_api_format_by_provider={
            "default": ModelApiFormat.OPENAI_CHAT_COMPLETIONS,
        },
    )

    options_model = AntigravitySdkLocalOptions
    options: AntigravitySdkLocalOptions

    _OUTPUT_FILENAME = "antigravity_sdk_local.txt"
    _TRAJECTORY_FILENAME = "trajectory.json"
    _RUNNER_REMOTE_PATH = _ANTIGRAVITY_RUNNER_REMOTE_PATH

    def __init__(
        self,
        logs_dir: Path,
        prompt_template_path: Path | str | None = None,
        version: str | None = _DEFAULT_ANTIGRAVITY_VERSION,
        extra_env: dict[str, str] | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        """既定の SDK 版を補ったうえで BaseInstalledAgent を初期化する。"""
        super().__init__(
            logs_dir,
            str(prompt_template_path) if prompt_template_path is not None else None,
            version or _DEFAULT_ANTIGRAVITY_VERSION,
            extra_env,
            *args,
            **kwargs,
        )

    @staticmethod
    @override
    def name() -> str:
        """Harbor の結果記録に使うエージェント名を返す。"""
        return "antigravity-sdk-local"

    @property
    def _sdk_version(self) -> str:
        """実行スクリプトの依存へ書き込む google-antigravity の版を返す。"""
        return self._version or _DEFAULT_ANTIGRAVITY_VERSION

    @override
    def get_version_command(self) -> str | None:
        """導入済みの google-antigravity の版をコンテナから取得するコマンドを返す。"""
        return f"uv run --script {self._RUNNER_REMOTE_PATH} --version"

    @override
    def parse_version(self, stdout: str) -> str:
        """uv の導入ログを除き、末尾行から版の文字列を取り出す。"""
        lines = [line.strip() for line in stdout.strip().splitlines() if line.strip()]
        text = lines[-1] if lines else ""
        if text.startswith("Version:"):
            return text.removeprefix("Version:").strip()
        return text

    def _render_runner_script(self) -> str:
        """SDK 版・接続先 URL・モデル名を埋め込んだ uv script の本文を生成する。"""
        sdk_version = self._sdk_version
        dep_spec = "google-antigravity" if sdk_version == "latest" else f"google-antigravity=={sdk_version}"
        connection = self.model_connection
        base_url = connection.execution_base_url
        model_id = connection.model_id
        return (
            _ANTIGRAVITY_RUNNER_TEMPLATE.replace("__SDK_DEP__", json.dumps(dep_spec))
            .replace("__DEFAULT_BASE_URL__", json.dumps(base_url) if base_url is not None else "None")
            .replace("__DEFAULT_MODEL__", json.dumps(model_id) if model_id is not None else "None")
            .replace("__AGENT_NAME__", json.dumps(self.name()))
            .replace("__DEFAULT_SDK_VERSION__", json.dumps(_DEFAULT_ANTIGRAVITY_VERSION))
        )

    @override
    async def install(self, environment: BaseEnvironment) -> None:
        """コンテナに uv が無ければ curl 経由で /usr/local/bin へ導入する。"""
        check_result = await environment.exec(command="command -v uv >/dev/null 2>&1")
        if check_result.return_code != 0:
            await self.ensure_system_dependencies(
                environment,
                ("curl", "ca_certificates", "python3"),
            )
            await self.exec_as_root(
                environment,
                command="curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR=/usr/local/bin sh",
            )

    @override
    async def configure(self, environment: BaseEnvironment) -> None:
        """uv script を /installed-agent/run_agent.py へ配置し、必要なら依存を事前解決する。"""
        script_text = self._render_runner_script()
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        local_copy = self.logs_dir / "run_agent.py"
        local_copy.write_text(script_text, encoding="utf-8")
        await environment.upload_file(
            source_path=local_copy,
            target_path=self._RUNNER_REMOTE_PATH,
        )
        await environment.exec(
            command=f"chmod -R 777 /installed-agent && chmod +x {self._RUNNER_REMOTE_PATH}",
            user="root",
        )
        if not self._skip_install:
            # run() の制限時間を圧迫しないよう、setup 段階で uv script の依存を導入してキャッシュする。
            await self.exec_as_agent(
                environment,
                command=f"uv run --script {self._RUNNER_REMOTE_PATH} --version",
                env={"UV_NO_CACHE": "0"},
            )
        if self._version == "latest":
            self._version = None

    @override
    def populate_context_post_run(self, context: AgentContext) -> None:
        """実行後に同期された trajectory.json からトークン数を読み取り AgentContext へ設定する。"""
        trajectory_file = self.logs_dir / self._TRAJECTORY_FILENAME
        if not trajectory_file.exists():
            self.logger.debug(f"No trajectory file found at {trajectory_file}")
            return

        try:
            trajectory_data = json.loads(trajectory_file.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            self.logger.error(f"Failed to parse trajectory file: {exc}")
            return

        final_metrics = trajectory_data.get("final_metrics", {})
        context.cost_usd = final_metrics.get("total_cost_usd")
        context.n_input_tokens = final_metrics.get("total_prompt_tokens")
        context.n_output_tokens = final_metrics.get("total_completion_tokens")
        context.n_cache_tokens = final_metrics.get("total_cached_tokens")

    @override
    @with_prompt_template
    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        """配置した uv script をコンテナの作業ディレクトリで実行し、出力と軌跡を /logs/agent へ残す。"""
        connection = self.model_connection
        base_url = connection.execution_base_url
        if not base_url:
            raise ValueError(
                "AntigravitySdkLocal には接続先 URL が必要です。--base-url または OPENAI_BASE_URL を指定してください。"
            )
        model_id = connection.model_id
        if not model_id:
            raise ValueError("AntigravitySdkLocal にはモデル名が必要です。--model を指定してください。")

        logs_dir = str(self.environment_logs_dir)
        trajectory_path = str(self.environment_logs_dir / self._TRAJECTORY_FILENAME)
        output_path = str(self.environment_logs_dir / self._OUTPUT_FILENAME)

        env: dict[str, str] = {
            **connection.env,
            "UV_NO_CACHE": "0",
        }
        command = (
            f"uv run --script {self._RUNNER_REMOTE_PATH} "
            f"--instruction={shlex.quote(instruction)} "
            f"--base-url={shlex.quote(base_url)} "
            f"--model={shlex.quote(model_id)} "
            f"--logs-dir={shlex.quote(logs_dir)} "
            f"--trajectory-path={shlex.quote(trajectory_path)} "
            f"2>&1 | tee {shlex.quote(output_path)}"
        )
        await self.exec_as_agent(environment, command=command, env=env)


class HermesLocalOptions(HermesOptions):
    """HermesLocal のオプション。config.yaml の model に設定する文脈長を追加する。"""

    context_length: int = Field(
        default=_DEFAULT_HERMES_CONTEXT_LENGTH,
        gt=0,
        description="config.yaml の model に設定する文脈長（トークン、既定 81920）。",
    )


class HermesLocal(Hermes):
    """config.yaml の model に context_length を書き足してローカルの llama-server で動かす Hermes エージェント。

    Hermes Agent は文脈長 64,000 未満のモデルを起動時に拒み、llama-server の報告値を自動で読めない場合がある。
    Harbor 標準の Hermes を継承し、生成する config.yaml にだけ文脈長を補う。
    """

    options_model = HermesLocalOptions
    options: HermesLocalOptions

    @staticmethod
    @override
    def name() -> str:
        """Harbor の結果記録に使うエージェント名を返す。"""
        return "hermes-local"

    @override
    def _build_config_yaml(
        self,
        model: str,
        max_turns: int | None = None,
        *,
        connection: ResolvedModelConnection | None = None,
    ) -> str:
        """標準の Hermes が作る config.yaml の model へ context_length を追加して返す。"""
        base_yaml = super()._build_config_yaml(
            model,
            max_turns,
            connection=connection,
        )
        config = yaml.safe_load(base_yaml)
        model_entry = config.get("model")
        if isinstance(model_entry, dict):
            model_entry["context_length"] = self.options.context_length
        else:
            config["model"] = {
                "default": model_entry if model_entry is not None else model,
                "context_length": self.options.context_length,
            }
        return yaml.safe_dump(config, default_flow_style=False, sort_keys=False)
