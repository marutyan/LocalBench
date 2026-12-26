"""設定の bench.kind からベンチの実装を選ぶ。"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from localbench.benches.base import Benchmark
from localbench.benches.paperapp import PaperappAccuracyBench
from localbench.benches.paperbot import PaperbotDryRunBench
from localbench.benches.speed import SpeedBench


def build_bench(
    bench_cfg: Mapping[str, Any],
    server_args: Mapping[str, Any],
    work_dir: Path,
    engine_kind: str = "llamacpp",
) -> Benchmark:
    """bench.kind に対応するベンチを作る。新しいベンチはここに分岐を足す。

    work_dir は計測ごとの出力ディレクトリで、用途ベンチが生成結果などの中間ファイルを置く。
    """
    kind = bench_cfg["kind"]
    if kind == "speed":
        return SpeedBench(bench_cfg, server_args, engine_kind=engine_kind)
    if kind == "paperapp_accuracy":
        return PaperappAccuracyBench(bench_cfg, work_dir)
    if kind == "paperbot_dryrun":
        return PaperbotDryRunBench(bench_cfg, work_dir)
    raise ValueError(f"未対応のベンチ: {kind}")
