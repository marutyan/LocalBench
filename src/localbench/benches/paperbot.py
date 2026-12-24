"""paperbot の記事生成を Slack へ投稿せずに流し、投稿できる形の出力がそろった割合を求めるベンチ。

paperbot のリポジトリは読むだけで、commit 済みの木（bench.ref）を一時ディレクトリへ書き出して動かす。
入力は paperbot に commit 済みの固定の論文（evals/fixtures/issue-0019-paper-eval.json、20本）で、
論文の収集や外部の論文 API は使わない。生成は paperbot の .venv の Python で paperbot_driver.py を通して行う。
"""

from __future__ import annotations

import hashlib
import io
import json
import subprocess
import tarfile
import tempfile
import time
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from localbench.benches.base import clean_env, run_logged

# paperbot の .venv で実行する駆動部。localbench を import しない単独のスクリプト
_DRIVER = Path(__file__).with_name("paperbot_driver.py")


def _git(repo: Path, *args: str) -> bytes:
    """repo で git の読み取りコマンドを実行し、標準出力を返す。

    読むだけのリポジトリの index を書き換えないよう、任意のロックを取らない。
    """
    return subprocess.run(
        ["git", "--no-optional-locks", "-C", str(repo), *args], capture_output=True, check=True
    ).stdout


def export_tree(repo: Path, commit: str, dest: Path) -> None:
    """repo の commit の木を dest へ書き出す。作業中の未 commit の変更と、.env などの追跡外のファイルは含まれない。"""
    dest.mkdir(parents=True)
    archive = _git(repo, "archive", "--format=tar", commit)
    with tarfile.open(fileobj=io.BytesIO(archive)) as tar:
        tar.extractall(dest, filter="data")


def refuse_dotenv(start: Path) -> None:
    """paperbot の設定読み込み（python-dotenv）がさかのぼって探す場所に .env が無いことを確かめる。

    paperbot は自分の場所から親へ .env を探して読むので、どこかにあれば Slack の token が読み込まれうる。
    ファイルの有無だけを見て、中身は読まない。
    """
    for directory in (start, *start.parents):
        if (directory / ".env").exists():
            raise RuntimeError(f"{directory} に .env がある。秘密を読み込ませないため、paperbot を動かさない")


def summarize_paperbot(result: Mapping[str, Any], elapsed_s: float) -> dict[str, Any]:
    """駆動部の出力から RunRecord.metrics に入れる値を作る。score は投稿できる形の出力がそろった割合 × 100。"""
    cases = result["cases"]
    n = len(cases)
    post_ready = sum(c["post_ready"] for c in cases)
    return {
        "score": round(100 * post_ready / n, 2) if n else None,
        "papers": n,
        "post_ready": post_ready,
        # 4回までの生成のどこかで schema に合う記事が返った数と、1回目で合った数
        "schema_valid": sum(c["schema_valid"] for c in cases),
        "first_pass_schema_valid": sum(c["first_pass_schema_valid"] for c in cases),
        "generation_calls": sum(c["generation_calls"] for c in cases),
        "errors": dict(Counter(c["error"] for c in cases if c["error"])),
        "s_per_paper": round(elapsed_s / n, 2) if n else None,
        "elapsed_s": round(elapsed_s, 1),
        "cases": cases,
    }


# paperbot の固定の論文20本で記事を生成し、投稿できる形の割合を測る。Slack へは送らない。
class PaperbotDryRunBench:
    def __init__(self, bench_cfg: Mapping[str, Any], work_dir: Path) -> None:
        self._cfg = bench_cfg
        self._work_dir = work_dir
        self._repo = Path(bench_cfg["paperbot_dir"])

    def run(self, base_url: str) -> dict[str, Any]:
        """指定した commit の paperbot を一時ディレクトリへ写して記事を生成させ、投稿できる割合を metrics の形で返す。"""
        commit = _git(self._repo, "rev-parse", str(self._cfg["ref"])).decode().strip()
        output = self._work_dir / "paperbot-eval.json"
        with tempfile.TemporaryDirectory(prefix="localbench-paperbot-") as tmp:
            copy = Path(tmp) / "paperbot"
            export_tree(self._repo, commit, copy)
            refuse_dotenv(copy / "src" / "paperbot")
            fixture = copy / self._cfg["fixture"]
            fixture_sha256 = hashlib.sha256(fixture.read_bytes()).hexdigest()
            env = clean_env(
                {
                    "LOCAL_LLM_BACKEND": str(self._cfg["backend"]),
                    "LOCAL_LLM_BASE_URL": f"{base_url}/v1",
                }
            )
            started = time.monotonic()
            run_logged(
                [
                    str(self._repo / ".venv/bin/python"),
                    "-I",
                    "-B",
                    str(_DRIVER),
                    "--repo",
                    str(copy),
                    "--fixture",
                    str(fixture),
                    "--output",
                    str(output),
                ],
                cwd=copy,
                env=env,
                log_path=self._work_dir / "paperbot-eval.log",
                timeout_s=float(self._cfg["timeout_s"]),
            )
            elapsed = time.monotonic() - started
        result = json.loads(output.read_text())
        return {
            **summarize_paperbot(result, elapsed),
            "paperbot_commit": commit,
            "backend": str(self._cfg["backend"]),
            "fixture": {
                "path": str(self._cfg["fixture"]),
                "version": result["fixture_version"],
                "sha256": fixture_sha256,
            },
            "runtime": result["runtime"],
        }
