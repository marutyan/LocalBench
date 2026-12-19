"""設定の bench.kind からベンチの実装を選ぶ。"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from localbench.benches.base import Benchmark
from localbench.benches.speed import SpeedBench


def build_bench(bench_cfg: Mapping[str, Any], server_args: Mapping[str, Any]) -> Benchmark:
    """bench.kind に対応するベンチを作る。新しいベンチはここに分岐を足す。"""
    kind = bench_cfg["kind"]
    if kind == "speed":
        return SpeedBench(bench_cfg, server_args)
    raise ValueError(f"未対応のベンチ: {kind}")
