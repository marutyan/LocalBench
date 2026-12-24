"""重みや配布物の改ざん・破損を検知するためのファイルハッシュ計算。"""

from __future__ import annotations

import hashlib
from pathlib import Path

# 大きな GGUF ファイルでもメモリを圧迫しないよう、8 MiB ずつ分割して読み込む
_CHUNK_BYTES = 8 * 1024 * 1024


def sha256_file(path: Path) -> str:
    """ファイルの sha256 を 16 進の小文字文字列で返す。大きいファイルでも分割読み込みする。"""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()
