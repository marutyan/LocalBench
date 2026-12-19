"""重みファイルの配置規則。ローカルは <models_root>/<重み ID>/<ファイル>、Drive は <リモート>:<重み ID>/<ファイル>。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


# 置き場の処理に必要な重みの情報。conf/weights/*.yaml の id、files、sha256 から作る
@dataclass(frozen=True)
class WeightsFiles:
    id: str
    files: tuple[str, ...]
    # 先頭ファイルの sha256。分割ファイルでも先頭ファイルの値として扱い、null なら照合しない
    sha256: str | None


def local_dir(models_root: Path, weights: WeightsFiles) -> Path:
    """重み1つ分のファイルを置くローカルのディレクトリを返す。"""
    return models_root / weights.id


def local_paths(models_root: Path, weights: WeightsFiles) -> list[Path]:
    """files の順に、各ファイルのローカルのパスを返す。"""
    return [local_dir(models_root, weights) / name for name in weights.files]


def remote_dir(remote: str, weights_id: str) -> str:
    """重み1つ分のファイルを置く rclone のリモート上のディレクトリを返す。"""
    return f"{remote}:{weights_id}"


def remote_file(remote: str, weights_id: str, name: str) -> str:
    """rclone のリモート上の1ファイルの場所を返す。"""
    return f"{remote_dir(remote, weights_id)}/{name}"
