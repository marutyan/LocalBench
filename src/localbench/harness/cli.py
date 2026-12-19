"""ハーネスの導入と確認のコマンド。

例（emma で実行する）:
  uv run localbench-harness install            # conf/harness の全ハーネスを導入する
  uv run localbench-harness install codex pi   # 指定したものだけ
  uv run localbench-harness status             # 導入先と、各コマンドの --version を表示する
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from localbench.harness import install as inst

_CONF = Path(__file__).resolve().parents[3] / "conf"


def _load(host_name: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    host = OmegaConf.to_container(OmegaConf.load(_CONF / "host" / f"{host_name}.yaml"), resolve=True)
    harnesses = [
        OmegaConf.to_container(OmegaConf.load(p), resolve=True) for p in sorted((_CONF / "harness").glob("*.yaml"))
    ]
    return host, harnesses


def _select(harnesses: list[dict[str, Any]], ids: list[str]) -> list[dict[str, Any]]:
    if not ids:
        return harnesses
    known = {h["id"]: h for h in harnesses}
    unknown = [i for i in ids if i not in known]
    if unknown:
        raise SystemExit(f"ハーネス ID が無い: {', '.join(unknown)}（あるもの: {', '.join(known)}）")
    return [known[i] for i in ids]


def _probe(bin_path: Path, env: dict[str, str]) -> str:
    """隔離した環境でコマンドを起動し、版の表示を返す。--version が無いコマンドは --help で起動だけ確かめる。"""
    for flag in ("--version", "--help"):
        result = subprocess.run([str(bin_path), flag], env=env, capture_output=True, text=True, timeout=60)
        if result.returncode == 0:
            first = (result.stdout or result.stderr).strip().splitlines()
            return first[0] if flag == "--version" and first else "起動OK（--version 非対応）"
    return "起動失敗"


def main() -> None:
    parser = argparse.ArgumentParser(prog="localbench-harness", description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="emma")
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("install", "status"):
        p = sub.add_parser(name)
        p.add_argument("ids", nargs="*", help="ハーネス ID（省略時は全部）")
    args = parser.parse_args()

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
