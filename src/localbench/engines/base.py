"""推論エンジンの共通インターフェース。ベンチはこの型だけを見て、エンジンの種類を知らない。"""

from __future__ import annotations

from typing import Any, Protocol


# 起動して接続先を提供し、停止できる推論サーバ。llama.cpp 以外のエンジンもこの形で追加する。
class InferenceServer(Protocol):
    # ベンチが接続する URL（例: http://127.0.0.1:18080）
    base_url: str

    def start(self) -> None:
        """サーバを起動し、リクエストを受け付けられる状態まで待つ。"""

    def is_running(self) -> bool:
        """start の後、サーバのプロセスがまだ動いているかを返す。長い計測の途中で落ちたことに気づくために使う。"""

    def stop(self) -> None:
        """サーバを止める。何度呼んでもよい。"""

    def stats(self) -> dict[str, Any]:
        """読み込み時間やメモリ使用量など、エンジン側で測った値を返す。"""
