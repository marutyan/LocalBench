"""重みごとに、コーディングの成績と生成速度を1行にまとめる。README の表と図の元になる。

入出力を持たない計算だけの処理。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from localbench.report import upstream
from localbench.report.catalog import WeightsInfo
from localbench.report.tables import ConfigRow, speed_point

# 測っていない値のセルに出す記号
_NA = "—"


# 重み1つの要約。コーディングの値は、基準のハーネスでコードベンチを測った推論サーバ設定のもの
@dataclass(frozen=True)
class ModelSummary:
    weights_id: str
    name: str
    quant: str
    size_gb: float
    hf_repo: str | None
    # 全コードベンチの合格率の平均（%）。そろっていないモデルは None
    coding: float | None
    # コードベンチ id ごとの (合格数, 問題数)。測っていないベンチは入れない
    code_passed: dict[str, tuple[int, int]]
    # SWE-bench で上流から取得した課題の数と、除いた合格数。測っていないか未判定なら None
    upstream: upstream.Tally | None
    # コーディングを測った推論サーバ設定の生成速度（tok/s）。散布図で使う
    coding_decode_tps: float | None
    # 全ての推論サーバ設定のうち最も速い生成速度（tok/s）
    best_decode_tps: float | None


def _code_results(row: ConfigRow, harness_id: str, bench_ids: Sequence[str]) -> dict[str, tuple[int, int]]:
    """1つの構成について、測ったベンチごとの (合格数, 問題数) を返す。測っていないベンチは含めない。"""
    results = {}
    for bench_id in bench_ids:
        record = row.code.get((harness_id, bench_id))
        if record is not None:
            results[bench_id] = (int(record.metrics["passed"]), int(record.metrics["total"]))
    return results


def _coding_score(results: Mapping[str, tuple[int, int]], bench_ids: Sequence[str]) -> float | None:
    """合格率のベンチごとの平均（%）を返す。一部しか測っていなければ、比較を誤らせないよう None を返す。"""
    if len(results) < len(bench_ids):
        return None
    return 100 * sum(passed / total for passed, total in results.values()) / len(bench_ids)


def summarize_models(
    rows: Sequence[ConfigRow],
    weights: Mapping[str, WeightsInfo],
    report_cfg: Mapping[str, Any],
    verdicts: upstream.Verdicts,
) -> list[ModelSummary]:
    """記録のある重みごとに要約を作り、コーディングの高い順、次に生成速度の速い順に並べる。

    1つの重みに複数の推論サーバ設定があれば、コーディングは測ったベンチが多く平均の高い設定、
    速度は最も速い設定の値を使う。
    """
    bench_ids = [b["id"] for b in report_cfg.get("code_benches", [])]
    harness_id = report_cfg["code_reference_harness"]
    head = report_cfg["headline_speed"]

    by_weights: dict[str, list[ConfigRow]] = {}
    for row in rows:
        if row.weights_id in weights:
            by_weights.setdefault(row.weights_id, []).append(row)

    summaries = []
    for weights_id, weight_rows in by_weights.items():
        info = weights[weights_id]
        # (測ったベンチの数, 合格率の平均) が最も大きい設定を、コーディングの代表にする
        coded = [(row, _code_results(row, harness_id, bench_ids)) for row in weight_rows]
        coded = [(row, results) for row, results in coded if results]
        code_row, code_passed = max(
            coded,
            key=lambda c: (len(c[1]), sum(p / t for p, t in c[1].values())),
            default=(None, {}),
        )
        decodes = [
            (speed_point(row, head["input_tokens"], head["concurrency"]) or {}).get("decode_tps") for row in weight_rows
        ]
        known = [d for d in decodes if d is not None]
        code_point = speed_point(code_row, head["input_tokens"], head["concurrency"]) if code_row else None
        swe_record = code_row.code.get((harness_id, upstream.SWE_BENCH)) if code_row else None
        summaries.append(
            ModelSummary(
                weights_id=weights_id,
                name=info.name,
                quant=info.quant,
                size_gb=info.size_gb,
                hf_repo=info.hf_repo,
                coding=_coding_score(code_passed, bench_ids),
                code_passed=code_passed,
                upstream=upstream.tally_record(swe_record, verdicts) if swe_record else None,
                coding_decode_tps=(code_point or {}).get("decode_tps"),
                best_decode_tps=max(known) if known else None,
            )
        )
    return sorted(summaries, key=lambda s: (s.coding is None, -(s.coding or 0.0), -(s.best_decode_tps or 0.0)))


def _bench_cells(summary: ModelSummary, bench_id: str) -> list[str]:
    """ベンチ1つ分のマス。SWE-bench だけ、上流から取得した課題を除いた合格数と、取得した数を続ける。"""
    passed = summary.code_passed.get(bench_id)
    cells = [f"{passed[0]}/{passed[1]}" if passed else _NA]
    if bench_id != upstream.SWE_BENCH:
        return cells
    if passed is None:
        return [*cells, _NA]
    t = summary.upstream
    if t is None:
        return [*cells, "未判定"]
    return [*cells, "{}/{} ({}+{})".format(*t.passed_without_fetched, t.diff, t.file)]


def overview_table(summaries: Sequence[ModelSummary], report_cfg: Mapping[str, Any]) -> str:
    """README に載せる、1行が1つの重みの表。詳しい構成や条件は載せない。"""
    benches = report_cfg.get("code_benches", [])
    bench_header = []
    for b in benches:
        bench_header.append(b["label"])
        if b["id"] == upstream.SWE_BENCH:
            bench_header.append("取得を除く合格 (取得数)")
    header = [
        "#",
        "モデル",
        "量子化",
        "コーディング",
        *bench_header,
        "生成速度 (tok/s)",
        "サイズ (GB)",
    ]
    align = ["---:", "---", "---", "---:", *["---:"] * len(bench_header), "---:", "---:"]
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(align) + "|"]
    for rank, s in enumerate(summaries, start=1):
        name = f"[{s.name}](https://huggingface.co/{s.hf_repo})" if s.hf_repo else s.name
        cells = [
            str(rank),
            name,
            s.quant,
            f"**{s.coding:.0f}%**" if s.coding is not None else _NA,
            *[cell for b in benches for cell in _bench_cells(s, b["id"])],
            f"{s.best_decode_tps:.0f}" if s.best_decode_tps is not None else _NA,
            f"{s.size_gb:.0f}",
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
