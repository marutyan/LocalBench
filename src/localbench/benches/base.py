"""ベンチの共通インターフェース。cli はこの型だけを見て、ベンチの中身を知らない。"""

from __future__ import annotations

from typing import Any, Protocol


# 起動済みの推論サーバの URL を受け取り、測定値を dict で返すベンチ。
class Benchmark(Protocol):
    def run(self, base_url: str) -> dict[str, Any]:
        """計測を行い、RunRecord.metrics に入れる値を返す。"""
