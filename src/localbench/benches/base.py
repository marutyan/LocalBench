"""ベンチの共通インターフェースと、用途ベンチが外部のスクリプトを呼ぶための共通処理。

cli は Benchmark の型だけを見て、ベンチの中身を知らない。
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol

# 外部のスクリプトへ引き継ぐ環境変数。Slack の token などの秘密を子プロセスへ渡さないよう、これ以外は渡さない
_INHERITED_ENV = ("PATH", "HOME", "LANG", "LC_ALL", "TZ")


# 起動済みの推論サーバの URL を受け取り、測定値を dict で返すベンチ。
class Benchmark(Protocol):
    def run(self, base_url: str) -> dict[str, Any]:
        """計測を行い、RunRecord.metrics に入れる値を返す。"""


def clean_env(extra: Mapping[str, str]) -> dict[str, str]:
    """外部のスクリプトに渡す環境変数を、最小限の引き継ぎ分と extra だけで作る。"""
    env = {key: os.environ[key] for key in _INHERITED_ENV if key in os.environ}
    # 読むだけのリポジトリへ __pycache__ を書かせない
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return {**env, **extra}


def run_logged(
    command: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str],
    log_path: Path,
    timeout_s: float,
) -> None:
    """command を実行し、標準出力と標準エラーを log_path に残す。

    終了コードが 0 でなければ、ログの末尾を添えて失敗させる。
    """
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as log:
        result = subprocess.run(
            list(command),
            cwd=cwd,
            env=dict(env),
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=timeout_s,
        )
    if result.returncode != 0:
        tail = "\n".join(log_path.read_text(errors="replace").splitlines()[-20:])
        raise RuntimeError(f"{command[0]} が終了コード {result.returncode} で終わった。ログ: {log_path}\n{tail}")
