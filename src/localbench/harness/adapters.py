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


# 実行するコマンドと、基本の隔離環境に足す環境変数
@dataclass(frozen=True)
class Invocation:
    command: list[str]
    env: dict[str, str]


def _claude_code(ctx: RunContext) -> Invocation:
    # 接続先は環境変数で渡す。設定の置き場（CLAUDE_CONFIG_DIR）は一時ホームの中にし、普段の ~/.claude を読ませない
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
    # 設定の置き場（CODEX_HOME）を一時ホームの中にし、普段の ~/.codex/config.toml を読ませない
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
    command = [
        str(ctx.bin_path),
        "exec",
        "--skip-git-repo-check",
        # 書き込みを作業ディレクトリの中に限る
        "--sandbox",
        "workspace-write",
        "--cd",
        str(ctx.workdir),
        "--json",
        ctx.prompt,
    ]
    return Invocation(command, {"CODEX_HOME": str(codex_home)})


# ハーネス ID から起動方法を引く。ここに無いハーネスは接続方法が未確認で、まだ実行できない
ADAPTERS: dict[str, Callable[[RunContext], Invocation]] = {
    "claude-code": _claude_code,
    "codex": _codex,
}


def describe(invocation: Invocation) -> str:
    """記録用に、コマンドと足した環境変数を1つの文字列にする（認証の値は入れていない）。"""
    return json.dumps({"command": invocation.command, "env": invocation.env}, ensure_ascii=False)
