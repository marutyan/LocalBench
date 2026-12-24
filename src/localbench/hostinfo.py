"""計測環境（GPU、ドライバ、エンジンの commit）を読み取る。読むだけで状態は変えない。"""

from __future__ import annotations

import subprocess
from pathlib import Path


def _nvidia_smi(query: str, *extra: str) -> list[list[str]]:
    """nvidia-smi の問い合わせ結果を、行ごとの値のリストにして返す。"""
    out = subprocess.run(
        ["nvidia-smi", f"--query-{query}", "--format=csv,noheader,nounits", *extra],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return [[c.strip() for c in line.split(",")] for line in out.strip().splitlines() if line]


def gpu_inventory() -> list[dict[str, str]]:
    """全GPUの番号、名前、UUID、ドライバ、VRAM総量(MiB)を返す。"""
    rows = _nvidia_smi("gpu=index,name,uuid,driver_version,memory.total")
    keys = ["index", "name", "uuid", "driver", "memory_total_mib"]
    return [dict(zip(keys, row, strict=True)) for row in rows]


def gpu_memory_used_mib() -> dict[str, int]:
    """GPU番号ごとの使用中VRAM(MiB)を返す。"""
    return {row[0]: int(row[1]) for row in _nvidia_smi("gpu=index,memory.used")}


def compute_processes_on(gpu_indices: list[str]) -> list[str]:
    """指定GPU上で動いている計算プロセスを "pid name" の形で返す。空なら計測に使ってよい。"""
    uuid_to_index = {g["uuid"]: g["index"] for g in gpu_inventory()}
    procs = _nvidia_smi("compute-apps=gpu_uuid,pid,process_name")
    return [
        f"GPU{uuid_to_index.get(uuid)} pid={pid} {name}"
        for uuid, pid, name in procs
        if uuid_to_index.get(uuid) in gpu_indices
    ]


def git_commit(path: str | Path) -> str | None:
    """path が git 管理下なら短い commit ID を、変更があれば末尾に -dirty を付けて返す。"""
    try:
        commit = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            # 読むだけの他リポジトリ（paperapp など）の index を書き換えないよう、任意のロックを取らない
            ["git", "--no-optional-locks", "-C", str(path), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None
    return f"{commit}-dirty" if dirty else commit
