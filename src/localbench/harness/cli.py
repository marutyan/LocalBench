"""ハーネスと関連ツール（Harbor など）の導入と確認のコマンド。

例（emma で実行する）:
  uv run localbench-harness install            # conf/harness と conf/tool の全部を導入する
  uv run localbench-harness install harbor     # 指定したものだけ
  uv run localbench-harness status             # 導入先と、各コマンドの --version を表示する
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from localbench import REPO_ROOT
from localbench.harness import install as inst
from localbench.preflight import raise_on_signal

# 設定ディレクトリの根。conf/host・conf/harness・conf/tool をここから読む
_CONF = REPO_ROOT / "conf"


def load_installables(conf_dir: Path = _CONF) -> list[dict[str, Any]]:
    """install / status の対象となる conf/harness/*.yaml と conf/tool/*.yaml をすべて読む。"""
    items: list[dict[str, Any]] = []
    for subdir in ("harness", "tool"):
        directory = conf_dir / subdir
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.yaml")):
            items.append(OmegaConf.to_container(OmegaConf.load(path), resolve=True))
    return items


def _load(host_name: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """指定ホストの設定と、導入対象のハーネス・ツール一覧を返す。"""
    host = OmegaConf.to_container(OmegaConf.load(_CONF / "host" / f"{host_name}.yaml"), resolve=True)
    return host, load_installables(_CONF)


def _select(targets: list[dict[str, Any]], ids: list[str]) -> list[dict[str, Any]]:
    """指定された ID の項目だけを順に返す。未指定なら全部返す。"""
    if not ids:
        return targets
    known = {item["id"]: item for item in targets}
    unknown = [i for i in ids if i not in known]
    if unknown:
        raise SystemExit(f"ID が無い: {', '.join(unknown)}（あるもの: {', '.join(known)}）")
    return [known[i] for i in ids]


def _probe(bin_path: Path, env: dict[str, str]) -> str:
    """隔離した環境でコマンドを起動し、版の表示を返す。--version が無いコマンドは --help で起動だけ確かめる。"""
    # Harbor の起動確認でも利用統計を送らないよう、テレメトリを無効にする
    probe_env = {**env, "HARBOR_TELEMETRY": "off"}
    for flag in ("--version", "--help"):
        result = subprocess.run([str(bin_path), flag], env=probe_env, capture_output=True, text=True, timeout=60)
        if result.returncode == 0:
            first = (result.stdout or result.stderr).strip().splitlines()
            return first[0] if flag == "--version" and first else "起動OK（--version 非対応）"
    return "起動失敗"


def _run_check(ids: list[str], overrides: list[str], timeout_s: int) -> None:
    """各ハーネスの接続確認を行い、合否と所要時間を1行ずつ表示する。

    計測と同じく、SIGTERM や ssh 切断でも本番サービスの再開とサーバの停止を通す。
    """
    import logging
    import signal

    from localbench.harness.check import check

    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, raise_on_signal)
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s][%(name)s][%(levelname)s] - %(message)s")
    for record in check(ids, overrides, timeout_s):
        m = record.metrics
        result = "合格" if m.get("passed") else ("未対応" if m.get("status") == "skipped" else "不合格")
        print(f"{record.harness_id:<18} {result:<4} {m.get('duration_s', '-')}秒 {m.get('reason', '')[:200]}")


def main() -> None:
    """localbench-harness の入口。導入、版の確認、接続確認を行い、導入に失敗したハーネスがあれば異常終了する。"""
    parser = argparse.ArgumentParser(prog="localbench-harness", description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="emma")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("install", "status", "check"):
        p = sub.add_parser(name)
        p.add_argument("ids", nargs="*", help="ハーネス ID（省略時は全部）")
    sub.choices["check"].add_argument(
        "-o",
        "--override",
        action="append",
        default=[],
        help="Hydra の上書き（例: -o server=gemma4_26b_a4b_it/llamacpp_mxfp4_code_np1）",
    )
    sub.choices["check"].add_argument("--timeout", type=int, default=600, help="1ハーネスあたりの上限（秒）")
    args = parser.parse_args()
    if args.command == "check":
        _run_check(args.ids, args.override, args.timeout)
        return

    host, harnesses = _load(args.host)
    root = Path(host["harness_root"]).expanduser()
    uv_bin = shutil.which("uv") or "uv"
    targets = _select(harnesses, args.ids)
    needs_node = any(h["install"]["kind"] == "npm" for h in targets)
    node_dir = inst.ensure_node(root, str(host["node_version"])) if needs_node and args.command == "install" else None
    if node_dir is None and needs_node:
        candidate = root / inst.RUNTIMES / f"node-v{host['node_version']}-linux-x64"
        node_dir = candidate if candidate.exists() else None

    failed = []
    for harness in targets:
        where = inst.layout(root, harness)
        if args.command == "install":
            try:
                inst.install(root, harness, node_dir, uv_bin)
            except RuntimeError as exc:
                failed.append(harness["id"])
                print(f"失敗: {exc}")
                continue
        version = "（コマンド無し）"
        if where.bin_path is None:
            installed = (where.prefix / ".localbench-installed").exists()
            version = "導入済み（ライブラリ）" if installed else "未導入"
        elif where.bin_path.exists():
            version = _probe(where.bin_path, inst.sandbox_env(root, node_dir))
        else:
            version = "未導入"
        print(f"{harness['id']:<18} 固定版 {where.version:<12} {version}")
    if failed:
        raise SystemExit(f"導入に失敗したハーネス: {', '.join(failed)}")
