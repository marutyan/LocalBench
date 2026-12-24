"""1回の計測結果を、設定と環境ごと JSON に残すための型と入出力。"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


# 1回の実行の記録。results/<bench>/<run_id>.json に1ファイルずつ保存し、README の表はここから作る。
@dataclass
class RunRecord:
    run_id: str
    created_at: str
    # "ok"、"failed"、またはコードベンチの "trial"（試走）・"incomplete"（未完了・予定と不一致）。表は "ok" だけを使う
    status: str
    weights_id: str
    base_model_id: str
    engine_id: str
    # 推論サーバ設定（conf/server/ の id）。エンジンと起動オプションの組
    server_id: str
    bench_id: str
    host_id: str
    # 本番サービスを止めて測ったか。false の結果は他の負荷が混ざった参考値
    production_paused: bool
    # llama.cpp の commit、GPU、ドライバなど、再現に必要な環境情報
    environment: dict[str, Any] = field(default_factory=dict)
    # 読み込み時間、VRAM、ピークRSS など、エンジン側で測る値
    engine_stats: dict[str, Any] = field(default_factory=dict)
    # ベンチごとの測定値。形はベンチの種類で決まる
    metrics: dict[str, Any] = field(default_factory=dict)
    # Hydra が確定させた設定の全体（再実行用の控え）
    config: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    # コードベンチで使ったハーネス（conf/harness/ の id）。速度ベンチなどでは None
    harness_id: str | None = None


def save_record(record: RunRecord, results_dir: Path) -> Path:
    """記録を results_dir/<bench_id>/<run_id>.json に書き、書いたパスを返す。"""
    path = results_dir / record.bench_id / f"{record.run_id}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(record), ensure_ascii=False, indent=2) + "\n")
    return path


def load_records(results_dir: Path) -> list[RunRecord]:
    """results_dir 以下の記録をすべて読み、作成日時の昇順で返す。"""
    records = [RunRecord(**json.loads(p.read_text())) for p in sorted(results_dir.glob("*/*.json"))]
    return sorted(records, key=lambda r: r.created_at)


def load_bench_records(
    results_dir: Path,
    bench_id: str,
    *,
    sort_by_created_at: bool = True,
) -> list[RunRecord]:
    """results_dir/<bench_id>/ 以下の記録を読む。ディレクトリが無ければ空を返し、指定時は作成日時の昇順に並べる。"""
    bench_dir = results_dir / bench_id
    if not bench_dir.is_dir():
        return []
    records = [RunRecord(**json.loads(p.read_text(encoding="utf-8"))) for p in sorted(bench_dir.glob("*.json"))]
    return sorted(records, key=lambda r: r.created_at) if sort_by_created_at else records
