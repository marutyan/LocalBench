"""設定の engine.kind から推論サーバの実装を選ぶ。"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from localbench.engines.base import InferenceServer
from localbench.engines.llamacpp import LlamaCppServer


def build_server(
    engine_cfg: Mapping[str, Any], accel_cfg: Mapping[str, Any], model_path: str, log_path: Path
) -> InferenceServer:
    """engine.kind に対応する推論サーバを作る。新しいエンジンはここに分岐を足す。"""
    kind = engine_cfg["kind"]
    if kind == "llamacpp":
        return LlamaCppServer(engine_cfg, accel_cfg, model_path, log_path)
    raise ValueError(f"未対応のエンジン: {kind}")
