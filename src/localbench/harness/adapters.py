"""ハーネスごとに、ローカルの推論サーバへつなぐ設定を作り、対話画面なしで1課題を実行するコマンドを組み立てる。

設定ファイルはすべて実行ごとの一時ホーム（run_home）の中に書き、本物のホームや dotfiles には触れない。
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path


# 1回の実行に必要な情報。base_url は llama-server の根の URL（/v1 を含まない）
@dataclass(frozen=True)
class RunContext:
    bin_path: Path | None
    prefix: Path
    run_home: Path
    workdir: Path
    base_url: str
    model: str
    prompt: str
    # 1本の会話に使える文脈長（トークン）。ハーネスに渡すモデル情報に使う
    context_window: int
    # 1回の応答の出力上限（トークン）
    max_output: int = 8192


# 実行するコマンドと、基本の隔離環境に足す環境変数
@dataclass(frozen=True)
class Invocation:
    command: list[str]
    env: dict[str, str]


def _claude_code(ctx: RunContext) -> Invocation:
    """Claude Code の起動方法を作る。

    接続先は環境変数で渡す。設定の置き場（CLAUDE_CONFIG_DIR）は一時ホームの中にし、普段の ~/.claude を読ませない。
    """
    env = {
        "CLAUDE_CONFIG_DIR": str(ctx.run_home / ".claude"),
        "ANTHROPIC_BASE_URL": ctx.base_url,
        "ANTHROPIC_AUTH_TOKEN": "localbench",
        "ANTHROPIC_MODEL": ctx.model,
        "ANTHROPIC_DEFAULT_OPUS_MODEL": ctx.model,
        "ANTHROPIC_DEFAULT_SONNET_MODEL": ctx.model,
        "ANTHROPIC_DEFAULT_HAIKU_MODEL": ctx.model,
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
        "DISABLE_AUTOUPDATER": "1",
    }
    command = [
        str(ctx.bin_path),
        "-p",
        ctx.prompt,
        "--output-format",
        "json",
        # 編集は確認なしで許し、シェルは python3 の実行だけに限る
        "--permission-mode",
        "acceptEdits",
        "--allowedTools",
        "Read,Edit,Write,Glob,Grep,Bash(python3:*)",
    ]
    return Invocation(command, env)


def _codex(ctx: RunContext) -> Invocation:
    """Codex CLI の起動方法を作る。

    設定の置き場（CODEX_HOME）を一時ホームの中にし、普段の ~/.codex/config.toml を読ませない。
    """
    codex_home = ctx.run_home / ".codex"
    codex_home.mkdir(parents=True, exist_ok=True)
    (codex_home / "config.toml").write_text(
        f'model = "{ctx.model}"\n'
        'model_provider = "localbench"\n\n'
        "[model_providers.localbench]\n"
        'name = "LocalBench llama-server"\n'
        f'base_url = "{ctx.base_url}/v1"\n'
        'wire_api = "responses"\n'
    )
    # 先頭の設定（model_provider より前）に置く必要があるので、ファイルの頭へ足す
    config = codex_home / "config.toml"
    config.write_text(
        f"model_context_window = {ctx.context_window}\n"
        # codex exec は承認の依頼を自動で却下するので、依頼を出さない
        'approval_policy = "never"\n' + config.read_text()
    )
    command = [
        str(ctx.bin_path),
        "exec",
        "--skip-git-repo-check",
        # emma（Ubuntu 24.04）では AppArmor が Codex の OS サンドボックスを拒否し、全コマンドが失敗する。
        # そのため OS サンドボックスは使わず、隔離は一時ホームと一時作業ディレクトリで行う
        "--sandbox",
        "danger-full-access",
        "--cd",
        str(ctx.workdir),
        "--json",
        ctx.prompt,
    ]
    return Invocation(command, {"CODEX_HOME": str(codex_home)})


def _opencode(ctx: RunContext) -> Invocation:
    """opencode の起動方法を作る。

    1.19.6 は V1 形式の設定を XDG_CONFIG_HOME/opencode/opencode.json から読む（Web の資料は新しい V2 形式で合わない）。
    """
    config_dir = ctx.run_home / ".config/opencode"
    config_dir.mkdir(parents=True, exist_ok=True)
    config = {
        "provider": {
            "llama": {
                "npm": "@ai-sdk/openai-compatible",
                "name": "llama-server",
                "options": {"baseURL": f"{ctx.base_url}/v1", "apiKey": "sk-local"},
                "models": {
                    ctx.model: {
                        "name": ctx.model,
                        "tool_call": True,
                        "limit": {"context": ctx.context_window, "output": ctx.max_output},
                    }
                },
            }
        },
        "model": f"llama/{ctx.model}",
        # 作業ディレクトリの外とネットワークへの操作は拒否し、それ以外は確認なしで許す
        "permission": {
            "edit": "allow",
            "bash": "allow",
            "external_directory": "deny",
            "doom_loop": "allow",
            "webfetch": "deny",
        },
    }
    (config_dir / "opencode.json").write_text(json.dumps(config, indent=2))
    env = {
        "OPENCODE_DISABLE_AUTOUPDATE": "1",
        "OPENCODE_DISABLE_MODELS_FETCH": "1",
        "OPENCODE_DISABLE_CLAUDE_CODE": "1",
    }
    command = [str(ctx.bin_path), "run", "--pure", "--dir", str(ctx.workdir), "-m", f"llama/{ctx.model}"]
    return Invocation([*command, "--format", "json", ctx.prompt], env)


def _pi(ctx: RunContext) -> Invocation:
    """pi の起動方法を作る。

    接続先は <agent-dir>/models.json に書く。agent-dir は PI_CODING_AGENT_DIR で一時ホームの中へ向ける。
    """
    agent_dir = ctx.run_home / ".pi/agent"
    agent_dir.mkdir(parents=True, exist_ok=True)
    models = {
        "providers": {
            "llama": {
                "baseUrl": f"{ctx.base_url}/v1",
                "api": "openai-completions",
                # 空だとモデルが使えない扱いになるため、ダミーの値を入れる
                "apiKey": "sk-local",
                "compat": {"maxTokensField": "max_tokens"},
                "models": [{"id": ctx.model, "contextWindow": ctx.context_window, "maxTokens": ctx.max_output}],
            }
        }
    }
    (agent_dir / "models.json").write_text(json.dumps(models, indent=2))
    env = {"PI_CODING_AGENT_DIR": str(agent_dir), "PI_OFFLINE": "1"}
    command = [str(ctx.bin_path), "-p", "--mode", "json", "--model", f"llama/{ctx.model}"]
    return Invocation([*command, "--no-session", "--no-approve", ctx.prompt], env)


def _deepseek_harness(ctx: RunContext) -> Invocation:
    """DeepSeek Harness の起動方法を作る。

    headless プロファイルに、接続先と既定モデルを上書きするパッチを重ねる（プロファイル自体は書き換えない）。
    """
    patch = ctx.run_home / "dsh-local.yml"
    patch.write_text(
        "- id: llm-pi-ai\n"
        "  config:\n"
        "    providers:\n"
        "      llama:\n"
        "        api: openai-completions\n"
        f"        baseURL: {ctx.base_url}/v1\n"
        "        apiKeyEnv: LOCAL_LLM_API_KEY\n"
        "        compat:\n"
        "          maxTokensField: max_tokens\n"
        "        models:\n"
        f"          - id: {ctx.model}\n"
        f"            contextWindow: {ctx.context_window}\n"
        f"            maxTokens: {ctx.max_output}\n"
        "- id: agent-default-model\n"
        "  config:\n"
        "    provider: llama\n"
        f"    model: {ctx.model}\n"
    )
    env = {"DSH_HOME": str(ctx.run_home / ".dsh"), "LOCAL_LLM_API_KEY": "sk-local"}
    command = [str(ctx.bin_path), "--profile", "headless", "--patch", str(patch)]
    # 作業ディレクトリ内の書き込みは確認なしで許し、それ以外の承認が要る操作は自動で拒否する
    flags = ["--permission-mode", "workspace-write", "--approval-policy", "never", "--json"]
    return Invocation([*command, *flags, ctx.prompt], env)


def _mini_swe_agent(ctx: RunContext) -> Invocation:
    """mini-SWE-agent の起動方法を作る。既定の mini.yaml に、接続先と作業ディレクトリを決める設定を重ねる。"""
    local = ctx.run_home / "mini-local.yaml"
    local.write_text(
        "model:\n"
        "  model_class: litellm\n"
        f"  model_name: openai/{ctx.model}\n"
        "  cost_tracking: ignore_errors\n"
        f"  context_window: {ctx.context_window}\n"
        "  model_kwargs:\n"
        f"    api_base: {ctx.base_url}/v1\n"
        "    api_key: sk-local\n"
        "environment:\n"
        "  environment_class: local\n"
        f"  cwd: {ctx.workdir}\n"
        "  timeout: 120\n"
        "agent:\n"
        "  mode: yolo\n"
        "  confirm_exit: false\n"
        "  cost_limit: 0\n"
        "  step_limit: 100\n"
    )
    # MSWEA_CONFIGURED が無いと、初回の対話式の設定が始まって止まる
    env = {"MSWEA_CONFIGURED": "1", "MSWEA_SILENT_STARTUP": "1", "LITELLM_LOCAL_MODEL_COST_MAP": "True"}
    command = [str(ctx.bin_path), "-c", "mini.yaml", "-c", str(local), "-t", ctx.prompt, "--yolo"]
    return Invocation([*command, "--exit-immediately", "-o", str(ctx.run_home / "trajectory.json")], env)


def _hermes_agent(ctx: RunContext) -> Invocation:
    """Hermes Agent の起動方法を作る。

    接続先は HERMES_HOME/config.yaml に書く。文脈が 64,000 未満のモデルは起動時に拒否される。
    """
    hermes_home = ctx.run_home / ".hermes"
    hermes_home.mkdir(parents=True, exist_ok=True)
    (hermes_home / "config.yaml").write_text(
        "model:\n"
        "  provider: custom\n"
        f"  base_url: {ctx.base_url}/v1\n"
        f"  default: {ctx.model}\n"
        f"  context_length: {ctx.context_window}\n"
    )
    command = [str(ctx.bin_path), "-z", ctx.prompt, "-t", "terminal,file", "--ignore-rules"]
    return Invocation([*command, "--usage-file", str(ctx.run_home / "usage.json")], {"HERMES_HOME": str(hermes_home)})


# Antigravity SDK はライブラリなので、1課題を解かせる最小のスクリプトを書いて venv の Python で動かす
_ANTIGRAVITY_SCRIPT = """
import asyncio, sys
from google.antigravity import Agent, LocalOpenAIAgentConfig
try:
    from google.antigravity.policy import allow_all
except ImportError:
    from google.antigravity.hooks.policy import allow_all

async def main(base_url, model, workdir, run_home, task):
    config = LocalOpenAIAgentConfig(
        base_url=base_url, model=model, workspaces=[workdir],
        save_dir=run_home + "/save", app_data_dir=run_home + "/appdata",
        # 既定はシェル実行を拒否するので、課題を解けるように全て許す
        policies=[allow_all()],
    )
    try:
        config = config.eval(thinking_level=None)
    except TypeError:
        config = config.eval()
    async with Agent(config) as agent:
        response = await agent.chat(task)
        print(await response.text())
    return 0

sys.exit(asyncio.run(main(*sys.argv[1:6])))
"""


def _antigravity_sdk(ctx: RunContext) -> Invocation:
    """Antigravity SDK の起動方法を作る。

    1課題を解かせるスクリプトを一時ホームへ書き、導入先の venv の Python で動かす。
    """
    script = ctx.run_home / "run_antigravity.py"
    script.write_text(_ANTIGRAVITY_SCRIPT)
    python = ctx.prefix / "bin/python"
    args = [f"{ctx.base_url}/v1", ctx.model, str(ctx.workdir), str(ctx.run_home), ctx.prompt]
    return Invocation([str(python), str(script), *args], {})


# ハーネス ID から起動方法を引く
ADAPTERS: dict[str, Callable[[RunContext], Invocation]] = {
    "claude-code": _claude_code,
    "codex": _codex,
    "opencode": _opencode,
    "pi": _pi,
    "deepseek-harness": _deepseek_harness,
    "mini-swe-agent": _mini_swe_agent,
    "hermes-agent": _hermes_agent,
    "antigravity-sdk": _antigravity_sdk,
}


def describe(invocation: Invocation) -> str:
    """記録用に、コマンドと足した環境変数を1つの文字列にする（認証の値は入れていない）。"""
    return json.dumps({"command": invocation.command, "env": invocation.env}, ensure_ascii=False)
