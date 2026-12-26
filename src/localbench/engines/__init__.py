"""推論サーバ設定の engine.kind から推論サーバの実装を選ぶ。"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from localbench.engines.basalt import BasaltServer
from localbench.engines.base import InferenceServer
from localbench.engines.llamacpp import LlamaCppServer


def build_server(server_cfg: Mapping[str, Any], model_path: str, log_path: Path) -> InferenceServer:
    """server.engine.kind に対応する推論サーバを作る。新しいエンジン（独自サーバを含む）はここに分岐を足す。"""
    kind = server_cfg["engine"]["kind"]
    if kind == "basalt":
        return BasaltServer(server_cfg, model_path, log_path)
    if kind == "llamacpp":
        return LlamaCppServer(server_cfg, model_path, log_path)
    raise ValueError(f"未対応のエンジン: {kind}（設定の記録のみで、LocalBench からはまだ起動できない）")
