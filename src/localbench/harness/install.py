"""ハーネスを LocalBench 専用の場所へ、版を固定して導入する。

dotfiles で管理している普段の環境（~/.claude、~/.codex、~/.gemini、~/.local/bin など）に影響を出さないため、
導入先は harness_root の下だけとし、導入中の HOME・XDG・キャッシュもすべて harness_root/_home へ向ける。
npm の `-g` は使わない。
"""

from __future__ import annotations

import hashlib
import subprocess
import tarfile
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# 導入と実行の両方で使う、隔離したホームのディレクトリ名（harness_root の直下）
SANDBOX_HOME = "_home"
# LocalBench 専用の実行環境（Node.js など）を置くディレクトリ名（harness_root の直下）
RUNTIMES = "_runtimes"

CommandRunner = Callable[..., subprocess.CompletedProcess]


# 1つのハーネスの導入先と、そのコマンドの場所
@dataclass(frozen=True)
class HarnessLayout:
    harness_id: str
    version: str
    prefix: Path
    # コマンドの実体。ライブラリだけのハーネス（Antigravity SDK など）は None
    bin_path: Path | None


def sandbox_env(
    root: Path, node_dir: Path | None, home: Path | None = None, extra_path: Path | None = None
) -> dict[str, str]:
    """本物のホームの設定ファイルを読み書きさせないための環境変数を作る。

    home を省くと導入用の共通ホーム（harness_root/_home）を使う。課題の実行では、実行ごとの一時ホームを渡す。
    """
    home = home or root / SANDBOX_HOME
    path = ["/usr/local/bin", "/usr/bin", "/bin"]
    if node_dir is not None:
        path.insert(0, str(node_dir / "bin"))
    if extra_path is not None:
        path.insert(0, str(extra_path))
    return {
        "HOME": str(home),
        "XDG_CONFIG_HOME": str(home / ".config"),
        "XDG_DATA_HOME": str(home / ".local/share"),
        "XDG_CACHE_HOME": str(home / ".cache"),
        "XDG_STATE_HOME": str(home / ".local/state"),
        "npm_config_cache": str(home / ".npm"),
        "npm_config_update_notifier": "false",
        "UV_CACHE_DIR": str(home / ".cache/uv"),
        "UV_PYTHON_INSTALL_DIR": str(home / ".local/share/uv/python"),
        "PATH": ":".join(path),
        "LANG": "C.UTF-8",
    }


def layout(root: Path, harness: Mapping[str, Any]) -> HarnessLayout:
    """ハーネスの導入先とコマンドの場所を、id と版から決める。"""
    spec = harness["install"]
    prefix = root / harness["id"] / str(spec["version"])
    bin_name = spec.get("bin")
    if not bin_name:
        bin_path = None
    elif spec["kind"] == "npm":
        bin_path = prefix / "node_modules/.bin" / bin_name
    else:
        bin_path = prefix / "bin" / bin_name
    return HarnessLayout(harness["id"], str(spec["version"]), prefix, bin_path)


def install_commands(root: Path, harness: Mapping[str, Any], uv_bin: str) -> list[list[str]]:
    """導入に使うコマンドを順に返す。npm は --prefix、pip は専用の仮想環境へ入れる。"""
    spec = harness["install"]
    where = layout(root, harness)
    package = (
        f"{spec['package']}@{spec['version']}" if spec["kind"] == "npm" else f"{spec['package']}=={spec['version']}"
    )
    if spec["kind"] == "npm":
        return [["npm", "install", "--prefix", str(where.prefix), "--no-fund", "--no-audit", package]]
    if spec["kind"] == "pip":
        python = spec.get("python", "3.12")
        return [
            [uv_bin, "venv", "--python", python, str(where.prefix)],
            [uv_bin, "pip", "install", "--python", str(where.prefix / "bin/python"), package],
        ]
    raise ValueError(f"未対応の導入方法: {spec['kind']}")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def ensure_node(root: Path, version: str) -> Path:
    """公式配布の Node.js を sha256 を照合して harness_root/_runtimes に置き、そのディレクトリを返す。"""
    name = f"node-v{version}-linux-x64"
    target = root / RUNTIMES / name
    if (target / "bin/node").exists():
        return target
    base = f"https://nodejs.org/dist/v{version}"
    download = root / RUNTIMES / f"{name}.tar.xz"
    download.parent.mkdir(parents=True, exist_ok=True)
    urllib.request.urlretrieve(f"{base}/{name}.tar.xz", download)
    sums = urllib.request.urlopen(f"{base}/SHASUMS256.txt").read().decode()
    expected = next(line.split()[0] for line in sums.splitlines() if line.endswith(f"  {name}.tar.xz"))
    if _sha256(download) != expected:
        download.unlink()
        raise RuntimeError(f"Node.js の sha256 が公式の値と一致しない: {name}")
    with tarfile.open(download) as archive:
        archive.extractall(target.parent, filter="tar")
    download.unlink()
    return target


def install(
    root: Path, harness: Mapping[str, Any], node_dir: Path | None, uv_bin: str, run: CommandRunner = subprocess.run
) -> HarnessLayout:
    """ハーネスを導入する。既に同じ版が入っていれば何もしない。"""
    where = layout(root, harness)
    marker = where.prefix / ".localbench-installed"
    if marker.exists():
        return where
    env = sandbox_env(root, node_dir)
    Path(env["HOME"]).mkdir(parents=True, exist_ok=True)
    for command in install_commands(root, harness, uv_bin):
        result = run(command, env=env, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(f"{harness['id']} の導入に失敗した: {' '.join(command)}\n{result.stderr[-2000:]}")
    marker.write_text(f"{harness['install']['package']} {where.version}\n")
    return where
