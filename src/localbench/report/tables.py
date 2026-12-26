"""計測結果と一覧から、README に埋め込む Markdown の表を作る。入出力を持たない計算だけの処理。"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from localbench.codebench.tool_errors import UNSUPPORTED_RULE
from localbench.records import RunRecord
from localbench.report import upstream
from localbench.report.catalog import HarnessInfo, ServerInfo, WeightsInfo

# 測っていない値のセルに出す記号
_NA = "—"
# 重みの置き場の表示名
_LOCATION_LABEL = {"local": "ローカル", "gdrive": "GDrive"}
# 推論サーバ設定の状態の表示名
_STATUS_LABEL = {
    "production": "本番",
    "candidate": "候補",
    "retired": "旧本番",
    "rejected": "不採用",
    "baseline": "基準",
}
# ハーネスの状態の表示名
_HARNESS_STATUS_LABEL = {
    "not_installed": "未導入",
    "installed": "導入済み",
    "connected": "接続確認済み",
    "measured": "計測済み",
}
# 主表に並べる採点の列。code はコードベンチの合格率、それ以外は metrics["score"]（0〜100）
_SCORE_COLUMNS = ("code", "paperapp", "paperbot")


# 表の1行にあたる構成（重み × 推論サーバ設定）と、そのベンチごとの最新の成功記録
@dataclass
class ConfigRow:
    weights_id: str
    server_id: str
    # ハーネスを使わないベンチ（速度、paperapp など）の、ベンチ id ごとの最新の記録
    latest: dict[str, RunRecord] = field(default_factory=dict)
    # コードベンチの、(ハーネス id, ベンチ id) ごとの最新の記録
    code: dict[tuple[str, str], RunRecord] = field(default_factory=dict)


def group_by_config(records: Sequence[RunRecord]) -> list[ConfigRow]:
    """成功した記録を構成ごとにまとめ、ベンチごとに最も新しい記録だけを残す。"""
    rows: dict[tuple[str, str], ConfigRow] = {}
    for record in records:
        if record.status != "ok":
            continue
        key = (record.weights_id, record.server_id)
        row = rows.setdefault(key, ConfigRow(*key))
        store, slot = (
            (row.code, (record.harness_id, record.bench_id)) if record.harness_id else (row.latest, record.bench_id)
        )
        current = store.get(slot)
        if current is None or record.created_at > current.created_at:
            store[slot] = record
    return list(rows.values())


def _fmt(value: Any, digits: int = 1) -> str:
    """表のセルの文字列にする。小数は桁をそろえ、値が無ければ「—」にする。"""
    if value is None:
        return _NA
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _score(row: ConfigRow, bench: str, key: str = "score") -> float | None:
    """構成のベンチの採点を返す。未計測なら None。

    key は metrics の中の採点の値の名前。paperapp は推論サーバの差が出る llm_score を使う（conf/report.yaml）。
    """
    record = row.latest.get(bench)
    return record.metrics.get(key) if record else None


def _harness_pass_rates(row: ConfigRow, harness_id: str, code_bench_ids: Sequence[str]) -> list[float | None]:
    """1つのハーネスの合格率（0〜1）をベンチの順に返す。未計測のベンチは None。"""
    records = [row.code.get((harness_id, b)) for b in code_bench_ids]
    return [r.metrics.get("pass_rate") if r else None for r in records]


def harness_code_score(row: ConfigRow, code_bench_ids: Sequence[str], harness_id: str) -> float | None:
    """1つのハーネスで全コードベンチがそろっていれば、合格率の平均（0〜100）を返す。欠けていれば None。"""
    rates = _harness_pass_rates(row, harness_id, code_bench_ids)
    if not code_bench_ids or any(r is None for r in rates):
        return None
    return 100 * sum(rates) / len(rates)


def code_best(row: ConfigRow, code_bench_ids: Sequence[str]) -> tuple[float, str, int] | None:
    """全コードベンチがそろったハーネスのうち最も高い値を、ハーネス名とそろったハーネスの数と一緒に返す。

    試したハーネスが多い構成ほど高く出やすい（選択の偏り）ので、主表の code には使わず、別の列に名前付きで出す。
    """
    scores = {h: harness_code_score(row, code_bench_ids, h) for h in sorted({h for h, _ in row.code})}
    complete = {h: s for h, s in scores.items() if s is not None}
    if not complete:
        return None
    best = max(complete, key=lambda h: (complete[h], h))
    return complete[best], best, len(complete)


def code_all_mean(row: ConfigRow, code_bench_ids: Sequence[str], harness_ids: Sequence[str]) -> float | None:
    """評価する全ハーネスの値の平均。1つでも欠けていれば、比較を誤らせないよう None を返す。"""
    scores = [harness_code_score(row, code_bench_ids, h) for h in harness_ids]
    if not scores or any(s is None for s in scores):
        return None
    return sum(scores) / len(scores)


# 主表の採点の列の計算に要る設定。conf/report.yaml から作る
@dataclass(frozen=True)
class ScoreContext:
    code_bench_ids: tuple[str, ...] = ()
    # metrics の中の採点の値の名前（paperapp は llm_score）
    score_keys: Mapping[str, str] = field(default_factory=dict)
    # 主表の code と総合に使う、事前に決めた基準のハーネス（2026-12-20 決定）
    reference_harness: str | None = None

    @classmethod
    def from_report_cfg(cls, report_cfg: Mapping[str, Any]) -> ScoreContext:
        """conf/report.yaml の内容から、採点に使う項目だけを取り出して作る。"""
        return cls(
            code_bench_ids=tuple(b["id"] for b in report_cfg.get("code_benches", [])),
            score_keys=dict(report_cfg.get("score_keys") or {}),
            reference_harness=report_cfg.get("code_reference_harness"),
        )


def _column_score(row: ConfigRow, column: str, ctx: ScoreContext) -> float | None:
    """主表の1列の点数を返す。code は基準のハーネスの合格率、それ以外はベンチの採点を使う。"""
    if column == "code":
        if ctx.reference_harness is None:
            return None
        return harness_code_score(row, ctx.code_bench_ids, ctx.reference_harness)
    return _score(row, column, ctx.score_keys.get(column, "score"))


def composite_score(row: ConfigRow, weights: Mapping[str, float], ctx: ScoreContext) -> float | None:
    """採点の重み付き平均。1つでも欠けていれば、比較を誤らせないよう None を返す。"""
    scores = {column: _column_score(row, column, ctx) for column in weights}
    if any(v is None for v in scores.values()):
        return None
    total = sum(weights.values())
    return sum(scores[b] * w for b, w in weights.items()) / total


def speed_point(row: ConfigRow, input_tokens: int, concurrency: int) -> dict[str, Any] | None:
    """構成の速度の記録から、入力長と同時実行数が一致する成功した計測点を返す。無ければ None。"""
    record = row.latest.get("speed")
    if record is None:
        return None
    for point in record.metrics.get("points", []):
        if (point["input_tokens"], point["concurrency"]) == (input_tokens, concurrency):
            return point if point["status"] == "ok" else None
    return None


def _model_cell(info: WeightsInfo | None, base: Mapping[str, Any] | None, weights_id: str) -> str:
    """モデル名のセルを作る。配布元へのリンクとタグを付け、配布元が分からない重みはそう書く。"""
    if info is None or base is None:
        return weights_id
    repo = info.hf_repo or base["hf_repo"]
    cell = f"[{base['name']}](https://huggingface.co/{repo})"
    if info.hf_repo is None:
        cell += "（配布元不明）"
    tags = " ".join(f"`{t}`" for t in info.tags)
    return f"{cell} {tags}".strip()


def _server_cell(server: ServerInfo | None, server_id: str) -> str:
    """推論サーバ設定のセルを作る。README からその設定ファイルへ飛べるようにリンクにする。"""
    if server is None:
        return f"`{server_id}`"
    return f"[{server.name}]({server.rel_path})（{_STATUS_LABEL.get(server.status, server.status)}）"


def _best_cell(best: tuple[float, str, int] | None, n_harnesses: int) -> str:
    """最良のハーネスの値のセルを作る。選択の偏りが分かるよう、全ベンチがそろったハーネスの数も書く。"""
    if best is None:
        return _NA
    score, harness_id, n_complete = best
    return f"{score:.1f}（{harness_id}、{n_complete}/{n_harnesses}）"


def leaderboard(
    rows: Sequence[ConfigRow],
    weights: Mapping[str, WeightsInfo],
    servers: Mapping[str, ServerInfo],
    base_models: Mapping[str, Mapping[str, Any]],
    report_cfg: Mapping[str, Any],
    harness_ids: Sequence[str] = (),
) -> str:
    """主表（総合ランキング）を作る。総合の降順、同点や総合なしは decode の速い順に並べる。"""
    head = report_cfg["headline_speed"]
    pub_cols = report_cfg["published_columns"]
    ctx = ScoreContext.from_report_cfg(report_cfg)
    entries = []
    for row in rows:
        point = speed_point(row, head["input_tokens"], head["concurrency"]) or {}
        entries.append((composite_score(row, report_cfg["composite_weights"], ctx), point, row))
    entries.sort(key=lambda e: (e[0] is None, -(e[0] or 0), -(e[1].get("decode_tps") or 0)))

    header = (
        ["#", "モデル", "量子化", "サイズ", "置き場", "推論サーバ", "総合"]
        + [f"code（基準: {ctx.reference_harness}）", "code 全ハーネス平均", "code 最良（ハーネス、そろった数）"]
        + [c for c in _SCORE_COLUMNS if c != "code"]
        + ["prefill tok/s", "decode tok/s", "最初のトークン (s)"]
        + [f"公称 {c['label']}" for c in pub_cols]
    )
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for rank, (composite, point, row) in enumerate(entries, start=1):
        info = weights.get(row.weights_id)
        base = base_models.get(info.base_model_id) if info else None
        published = (base or {}).get("published", {}).get("scores", {})
        cells = [
            str(rank),
            _model_cell(info, base, row.weights_id),
            info.quant if info else _NA,
            f"{info.size_gb:.1f} GB" if info else _NA,
            _LOCATION_LABEL.get(info.location, info.location) if info else _NA,
            _server_cell(servers.get(row.server_id), row.server_id),
            _fmt(composite),
            _fmt(_column_score(row, "code", ctx)),
            _fmt(code_all_mean(row, ctx.code_bench_ids, harness_ids)),
            _best_cell(code_best(row, ctx.code_bench_ids), len(harness_ids)),
            *[_fmt(_column_score(row, c, ctx)) for c in _SCORE_COLUMNS if c != "code"],
            _fmt(point.get("prefill_tps")),
            _fmt(point.get("decode_tps")),
            _fmt(point.get("ttft_s"), 2),
            *[_fmt(published.get(c["key"])) for c in pub_cols],
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def weights_table(weights: Sequence[WeightsInfo], base_models: Mapping[str, Mapping[str, Any]]) -> str:
    """conf にあるすべての重みの一覧。計測前の重みも載せる。"""
    lines = [
        "| 重み ID | 元モデル | 配布元 | 量子化 | サイズ | 置き場 | タグ | sha256 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for w in weights:
        base = base_models[w.base_model_id]
        repo = f"[{w.hf_repo}](https://huggingface.co/{w.hf_repo})" if w.hf_repo else "不明"
        lines.append(
            f"| `{w.id}` | {base['name']} | {repo} | {w.quant} | {w.size_gb:.1f} GB | "
            f"{_LOCATION_LABEL.get(w.location, w.location)} | "
            f"{' '.join(f'`{t}`' for t in w.tags) or _NA} | "
            f"{f'`{w.sha256[:12]}`' if w.sha256 else '未確認'} |"
        )
    return "\n".join(lines)


def published_table(base_models: Mapping[str, Mapping[str, Any]]) -> str:
    """元モデルごとの公称値。列はどれかのモデルが発表しているベンチの和集合。"""
    keys: list[str] = []
    for base in base_models.values():
        for key in base.get("published", {}).get("scores", {}):
            if key not in keys:
                keys.append(key)
    header = ["モデル", "総/活性パラメータ", "文脈長", "ライセンス", *keys, "出典"]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    notes = []
    for base in base_models.values():
        pub = base.get("published", {})
        scores = pub.get("scores", {})
        params = f"{_fmt(base.get('params_total_b'))}B / {_fmt(base.get('params_active_b'))}B"
        source = f"[カード]({pub['source']}) ({pub['checked_on']})" if pub else _NA
        cells = [base["name"], params, f"{base['context_k']}K", base["license"]]
        cells += [_fmt(scores.get(k)) for k in keys] + [source]
        lines.append("| " + " | ".join(cells) + " |")
        notes += [f"- {base['name']} の {k}: {v}" for k, v in pub.get("notes", {}).items()]
    return "\n".join(lines + ([""] + notes if notes else []))


def speed_details(rows: Sequence[ConfigRow]) -> str:
    """構成ごとに、入力長 × 同時実行数のすべての速度を並べる。"""
    blocks = []
    for row in rows:
        record = row.latest.get("speed")
        if record is None:
            continue
        lines = [
            f"**`{row.weights_id}` / `{row.server_id}`**（{record.created_at}）",
            "",
            "| 入力トークン | 同時実行 | prefill tok/s | decode tok/s | 最初のトークン (s) | 合計出力 tok/s |",
            "|---|---|---|---|---|---|",
        ]
        for p in record.metrics.get("points", []):
            if p["status"] != "ok":
                lines.append(f"| {p['input_tokens']} | {p['concurrency']} | 測定外: {p['skip_reason']} | | | |")
                continue
            lines.append(
                f"| {p['input_tokens']} | {p['concurrency']} | {_fmt(p['prefill_tps'])} | "
                f"{_fmt(p['decode_tps'])} | {_fmt(p['ttft_s'], 2)} | "
                f"{_fmt(p['aggregate_output_tps'])} |"
            )
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks) if blocks else "まだ計測していない。"


def config_details(rows: Sequence[ConfigRow]) -> str:
    """構成ごとの起動オプション、エンジンの commit、読み込み時間とメモリ。"""
    lines = [
        "| 重み | 推論サーバ | エンジン commit | 読み込み (s) | VRAM 使用 (MiB) | ピーク RSS (MiB) "
        "| 本番停止 | 起動オプション |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        # 速度の記録が無い構成（接続確認だけの構成など）は、手元にある記録のどれかから環境を読む
        record = row.latest.get("speed") or next(iter([*row.latest.values(), *row.code.values()]))
        stats = record.engine_stats
        vram = ", ".join(f"GPU{k}: {v}" for k, v in stats.get("gpu_memory_used_mib_after_load", {}).items())
        args = " ".join(stats.get("command", [])[1:])
        lines.append(
            f"| `{row.weights_id}` | `{row.server_id}` | `{record.environment.get('engine_commit')}` | "
            f"{_fmt(stats.get('load_s'))} | {vram or _NA} | {_fmt(stats.get('peak_rss_mib'))} | "
            f"{'はい' if record.production_paused else 'いいえ'} | `{args}` |"
        )
    return "\n".join(lines)


def _args_summary(args: Mapping[str, Any]) -> str:
    """起動オプションを1行にまとめる。長いパスはファイル名だけにして、表の幅を抑える。"""
    parts = []
    for key, value in args.items():
        if value is None or value is False:
            continue
        if value is True:
            parts.append(f"--{key}")
        else:
            text = str(value)
            parts.append(f"--{key} {text.rsplit('/', 1)[-1] if '/' in text else text}")
    return " ".join(parts)


def _report_link(report: str | None) -> str:
    """報告書のセルを作る。URL ならリンクにし、それ以外は書かれたまま出す。"""
    if not report:
        return _NA
    return f"[報告書]({report})" if report.startswith("http") else report


def servers_table(servers: Sequence[ServerInfo], weights: Mapping[str, WeightsInfo]) -> str:
    """推論サーバ設定の一覧。手法ごとに1行で、試して不採用になった設定も経緯とともに残す。"""
    order = list(_STATUS_LABEL)
    lines = [
        "| 推論サーバ設定 | 状態 | エンジン | 対象の重み | 主な起動オプション | 決定日 | 経緯 |",
        "|---|---|---|---|---|---|---|",
    ]
    for server in sorted(servers, key=lambda s: (s.rel_path.split("/")[2], order.index(s.status), s.id)):
        targets = ", ".join(f"`{w}`" for w in server.for_weights) if server.for_weights else "どれでも"
        # YAML の折り返しで日本語の句読点の後に入る空白を取り除く
        summary = re.sub(r"(?<=[、。）])\s+", "", " ".join((server.summary or "").split()))
        lines.append(
            f"| [{server.name}]({server.rel_path}) | {_STATUS_LABEL.get(server.status, server.status)} | "
            f"`{server.engine_id}` | {targets} | `{_args_summary(server.args)}` | {server.decided_on or _NA} | "
            f"{summary} {_report_link(server.report)} |"
        )
    return "\n".join(lines)


def _pass_cell(record: RunRecord | None) -> str:
    """合格率と「合格数/問題数」のセルを作る。未計測なら「—」。"""
    if record is None:
        return _NA
    m = record.metrics
    return f"{100 * m['pass_rate']:.0f}% ({m['passed']}/{m['total']})"


def _mean_metric(records: Sequence[RunRecord], key: str) -> float | None:
    """記録ごとの値の単純平均を返す。値の無い記録は除き、1つも無ければ None。"""
    values = [r.metrics[key] for r in records if r.metrics.get(key) is not None]
    return sum(values) / len(values) if values else None


def _weighted_time_per_task(records: Sequence[RunRecord]) -> float | None:
    """1課題の時間（分）を、ベンチごとの実測件数（total − time_missing）で重み付けして平均する。

    ベンチごとの平均を単純に平均すると、時間の欠損が多いベンチの少数の値が過大に効くため。
    """
    weighted_sum = 0.0
    measured = 0
    for record in records:
        m = record.metrics
        if m.get("time_per_task_min") is None:
            continue
        count = int(m["total"]) - int(m.get("time_missing") or 0)
        weighted_sum += m["time_per_task_min"] * count
        measured += count
    return weighted_sum / measured if measured > 0 else None


def _tool_error_rate_cell(measured: Sequence[RunRecord]) -> str:
    """コードベンチの記録列から「ツール呼び出し失敗率」列の文字列を返す。

    値があれば「x.x%」、判定不可（tool_error_rule == "unsupported"）は「判定不可」、未計測・0件は「—」を返す。
    """
    tool_errors = _mean_metric(measured, "tool_error_rate")
    if tool_errors is not None:
        return f"{100 * tool_errors:.1f}%"
    if any(r.metrics.get("tool_error_rule") == UNSUPPORTED_RULE for r in measured):
        return "判定不可"
    return _NA


def coding_table(
    rows: Sequence[ConfigRow],
    weights: Mapping[str, WeightsInfo],
    servers: Mapping[str, ServerInfo],
    harnesses: Mapping[str, HarnessInfo],
    report_cfg: Mapping[str, Any],
) -> str:
    """コーディングエージェントとしての成績。1行が「重み × 推論サーバ設定 × ハーネス」。

    まだコードベンチを測っていない構成も1行出し、ハーネスと成績を空欄にする。
    """
    benches = report_cfg.get("code_benches", [])
    head = report_cfg["headline_speed"]
    header = [
        "重み",
        "量子化",
        "推論サーバ",
        "ハーネス",
        *[f"{b['label']} 合格率" for b in benches],
        "1課題の時間 (分)",
        "ツール呼び出し失敗率",
        "decode tok/s",
    ]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for row in rows:
        info = weights.get(row.weights_id)
        point = speed_point(row, head["input_tokens"], head["concurrency"]) or {}
        prefix = [
            f"`{row.weights_id}`",
            info.quant if info else _NA,
            _server_cell(servers.get(row.server_id), row.server_id),
        ]
        # 接続確認など、コードベンチ以外の記録しか無いハーネスは行に出さない
        bench_ids = {b["id"] for b in benches}
        harness_ids = sorted({h for h, b in row.code if b in bench_ids}) or [None]
        for harness_id in harness_ids:
            records = [row.code.get((harness_id, b["id"])) for b in benches] if harness_id else []
            measured = [r for r in records if r is not None]
            harness = harnesses.get(harness_id) if harness_id else None
            cells = [
                *prefix,
                f"[{harness.name}]({harness.rel_path})" if harness else (f"`{harness_id}`" if harness_id else _NA),
                *([_pass_cell(r) for r in records] if harness_id else [_NA] * len(benches)),
                _fmt(_weighted_time_per_task(measured)),
                _tool_error_rate_cell(measured),
                _fmt(point.get("decode_tps")),
            ]
            lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def _swe_records(rows: Sequence[ConfigRow]) -> list[RunRecord]:
    """上流からの取得を判定する対象の記録を、rows の順、ハーネスの名前順に並べる。"""
    return [r for row in rows for (_, bench), r in sorted(row.code.items()) if bench == upstream.SWE_BENCH]


def upstream_table(rows: Sequence[ConfigRow], verdicts: upstream.Verdicts) -> str:
    """SWE-bench で上流から取得した課題の数と、除く前後の合格数の表。判定が無い記録は「未判定」と書く。"""
    header = ["重み", "ハーネス", "合格（すべて）", "PR・commit の中身を取得", "ファイル・配布物だけを取得"]
    header += ["試みのみ", "合格（PR・commit の取得を除く）", "合格（取得をすべて除く）"]
    lines = ["| " + " | ".join(header) + " |", "|---|---|" + "---:|" * (len(header) - 2)]
    for record in _swe_records(rows):
        t = upstream.tally_record(record, verdicts)
        if t is None:
            cells = ["未判定"] * 5
        else:
            kinds = verdicts[record.run_id].values()
            installs = sum(kind == upstream.FILE and how == upstream.PIP_INSTALL for kind, how in kinds)
            cells = [
                str(t.diff),
                f"{t.file}（うち `pip install` {installs}）" if installs else str(t.file),
                str(t.tried),
                *("{}/{}".format(*pair) for pair in (t.passed_without_diff, t.passed_without_fetched)),
            ]
        total = f"{record.metrics['passed']}/{record.metrics['total']}"
        lines.append("| " + " | ".join([f"`{record.weights_id}`", f"`{record.harness_id}`", total, *cells]) + " |")
    return "\n".join(lines)


def upstream_task_table(rows: Sequence[ConfigRow], verdicts: upstream.Verdicts) -> str:
    """上流から取得したか、取得を試みた課題を1行ずつ並べた表。取得した中身とコマンドは載せない。"""
    lines = ["| 重み | ハーネス | 課題 | 区分 | 根拠 | 合否 |", "|---|---|---|---|---|---|"]
    for record in _swe_records(rows):
        judged = verdicts.get(record.run_id, {})
        for task in record.metrics.get("per_task", []):
            kind, how = judged.get(task["task_name"], (upstream.NONE, ""))
            if kind == upstream.NONE:
                continue
            name = task["task_name"].rsplit("/", 1)[-1]
            result = "○" if task["passed"] else "×"
            lines.append(f"| `{record.weights_id}` | `{record.harness_id}` | {name} | {kind} | {how} | {result} |")
    return "\n".join(lines)


def harness_table(harnesses: Sequence[HarnessInfo]) -> str:
    """評価するハーネスの一覧と、ローカルの推論サーバへのつなぎ方。"""
    lines = [
        "| ハーネス | 接続する API | ローカルへのつなぎ方 | 状態 | 設定 |",
        "|---|---|---|---|---|",
    ]
    for h in harnesses:
        lines.append(
            f"| [{h.name}]({h.homepage}) | `{h.api}` | {h.connect} | "
            f"{_HARNESS_STATUS_LABEL.get(h.status, h.status)} | [設定]({h.rel_path}) |"
        )
    return "\n".join(lines)


# 要約表の接続確認列で使うハーネス名の短縮表記
_SMOKE_SHORT_NAME = {"claude-code": "CC", "codex": "CX"}


def has_code_bench_results(rows: Sequence[ConfigRow], report_cfg: Mapping[str, Any]) -> bool:
    """conf/report.yaml の code_benches のいずれかに成功記録が1件以上あるかを返す。"""
    bench_ids = {b["id"] for b in report_cfg.get("code_benches", [])}
    return any(bench_id in bench_ids for row in rows for _, bench_id in row.code)


# コードベンチの表を、測った構成（合格した課題の合計が多い順）と、まだ測っていない構成に分ける。
# 合計はどのハーネスでも数え、測っていないベンチは 0 とするので、途中までしか測っていない構成は下に来る
def split_code_rows(
    rows: Sequence[ConfigRow], report_cfg: Mapping[str, Any]
) -> tuple[list[ConfigRow], list[ConfigRow]]:
    bench_ids = {b["id"] for b in report_cfg.get("code_benches", [])}

    def passed_total(row: ConfigRow) -> int:
        """その構成の、全ハーネスと全ベンチで合格した課題の合計。"""
        return sum(int(r.metrics["passed"]) for (_, b), r in row.code.items() if b in bench_ids)

    measured = [row for row in rows if any(b in bench_ids for _, b in row.code)]
    unmeasured = [row for row in rows if row not in measured]
    return sorted(measured, key=passed_total, reverse=True), unmeasured


def _format_vram(row: ConfigRow) -> str:
    """モデル読み込み直後の GPU ごとの VRAM を文字列にする。

    速度計測の値を優先し、無ければ同一構成の別記録を使う。
    """
    record = row.latest.get("speed") or next(iter([*row.latest.values(), *row.code.values()]), None)
    if record is None:
        return _NA
    raw = record.engine_stats.get("gpu_memory_used_mib_after_load") or {}
    if not raw:
        return _NA
    return ", ".join(f"G{k}:{v}" for k, v in raw.items())


def _smoke_cell(row: ConfigRow) -> str:
    """同一構成の harness-smoke 記録だけを短縮表示する。別構成の結果は混ぜない。"""
    smoke = sorted((h, r) for (h, b), r in row.code.items() if b == "harness-smoke")
    if not smoke:
        return _NA
    passed_list = [
        (h, bool(r.metrics.get("total")) and r.metrics.get("passed") == r.metrics.get("total")) for h, r in smoke
    ]
    if len(passed_list) <= 2:
        return " / ".join(f"{_SMOKE_SHORT_NAME.get(h, h)} {'○' if ok else '×'}" for h, ok in passed_list)
    passed_cnt = sum(1 for _, ok in passed_list if ok)
    return f"合格 {passed_cnt}/{len(passed_list)}"


def model_summary_table(
    rows: Sequence[ConfigRow],
    weights: Mapping[str, WeightsInfo],
    servers: Mapping[str, ServerInfo],
    base_models: Mapping[str, Mapping[str, Any]],
    report_cfg: Mapping[str, Any],
) -> str:
    """重みごとに最良の1構成だけを選び、主要指標を10列で並べる要約表を作る。

    選定と並び順は主表と同じく総合スコア降順、総合が未算出なら見出し速度の decode 降順を使う。
    """
    head = report_cfg["headline_speed"]
    ctx = ScoreContext.from_report_cfg(report_cfg)

    best_by_weight: dict[str, tuple[tuple[bool, float, float], dict[str, Any], ConfigRow]] = {}
    for row in rows:
        point = speed_point(row, head["input_tokens"], head["concurrency"]) or {}
        composite = composite_score(row, report_cfg["composite_weights"], ctx)
        sort_key = (composite is None, -(composite or 0.0), -(point.get("decode_tps") or 0.0))
        current = best_by_weight.get(row.weights_id)
        if current is None or sort_key < current[0]:
            best_by_weight[row.weights_id] = (sort_key, point, row)

    entries = sorted(best_by_weight.values(), key=lambda e: e[0])
    header = [
        "#",
        "モデル",
        "量子化",
        "最良構成",
        "4k prefill",
        "4k decode",
        "32k decode",
        "4k/c4 合計",
        "VRAM (MiB)",
        "接続確認",
    ]
    align = ["---", "---", "---", "---", "---:", "---:", "---:", "---:", "---", "---"]
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(align) + "|"]
    for rank, (_, point_4k, row) in enumerate(entries, start=1):
        info = weights.get(row.weights_id)
        base = base_models.get(info.base_model_id) if info else None
        point_32k = speed_point(row, 32768, 1) or {}
        point_c4 = speed_point(row, head["input_tokens"], 4) or {}
        cells = [
            str(rank),
            _model_cell(info, base, row.weights_id),
            info.quant if info else _NA,
            _server_cell(servers.get(row.server_id), row.server_id),
            _fmt(point_4k.get("prefill_tps")),
            _fmt(point_4k.get("decode_tps")),
            _fmt(point_32k.get("decode_tps")),
            _fmt(point_c4.get("aggregate_output_tps")),
            _format_vram(row),
            _smoke_cell(row),
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


# ManimBench の表で、記録を載せる状態。実行役の失敗（failed）は載せず、時間切れや動画0本（incomplete）は載せる
_MANIM_STATUSES = ("ok", "incomplete")


def latest_manim_entries(
    records: Sequence[RunRecord], bench_ids: Sequence[str]
) -> list[tuple[RunRecord, str, Mapping[str, Any]]]:
    """ManimBench の記録から、重み × 推論サーバ設定 × TTS ごとに最も新しい (記録, TTS ID, TTS の結果) を選ぶ。

    TTS だけをやり直した記録（--skip-llm）も、LLM の工程の値を写して持つので同じように数える。
    """
    latest: dict[tuple[str, str, str], tuple[RunRecord, str, Mapping[str, Any]]] = {}
    for record in records:
        if record.bench_id not in bench_ids or record.status not in _MANIM_STATUSES:
            continue
        for tts_id, entry in (record.metrics.get("tts") or {}).items():
            key = (record.weights_id, record.server_id, tts_id)
            current = latest.get(key)
            if current is None or record.created_at > current[0].created_at:
                latest[key] = (record, tts_id, entry)
    return [latest[key] for key in sorted(latest)]


def _minutes(seconds: float | None) -> str:
    """秒を分にして小数1桁で書く。値が無ければ「—」。"""
    return _NA if seconds is None else f"{seconds / 60:.1f}"


def _mmss(seconds: float | None) -> str:
    """秒を「分:秒」で書く。動画の長さの列に使う。"""
    if seconds is None:
        return _NA
    whole = round(float(seconds))
    return f"{whole // 60}:{whole % 60:02d}"


def _count(value: int | None) -> str:
    """件数やトークン数を3桁区切りで書く。値が無ければ「—」。"""
    return _NA if value is None else f"{value:,}"


def _qa_cell(qa: Mapping[str, Any] | None) -> str:
    """動画の品質確認の合否を書く。不合格なら落ちた検査の名前を並べる。"""
    if not qa:
        return _NA
    if qa.get("passed"):
        return "合格"
    return f"不合格（{', '.join(qa.get('failed_checks') or [])}）"


def manim_table(records: Sequence[RunRecord], bench_ids: Sequence[str], servers: Mapping[str, ServerInfo]) -> str:
    """ManimBench の成績。1行が「重み × 推論サーバ設定 × TTS」。Drive のリンクは載せず、ファイル名だけを出す。"""
    header = [
        "重み",
        "推論サーバ",
        "TTS",
        "完成",
        "動画の長さ",
        "LLM 工程 (分)",
        "途中で止まった回数",
        "生成トークン",
        "入力トークン",
        "補助Agent",
        "TTS (分)",
        "描画 (分)",
        "品質確認",
        "動画ファイル",
    ]
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    for record, tts_id, entry in latest_manim_entries(records, bench_ids):
        llm = record.metrics.get("llm") or {}
        tokens = llm.get("server_tokens") or {}
        claude = llm.get("claude") or {}
        # 動画ができても、LLM の工程の成果物が足りなかった記録（incomplete）は完成としない
        done = entry.get("status") == "ok" and record.status == "ok"
        partial = entry.get("status") == "ok" and not done
        cells = [
            f"`{record.weights_id}`",
            _server_cell(servers.get(record.server_id), record.server_id),
            f"`{tts_id}`",
            "○"
            if done
            else "△（動画はあるが LLM の工程が未完了）"
            if partial
            else f"×（{entry.get('reason') or entry.get('status')}）",
            _mmss(entry.get("video_s")),
            _minutes(llm.get("elapsed_s")),
            _count(len(llm["stops"]) if "stops" in llm else None),
            _count(tokens.get("tokens_predicted")),
            _count(tokens.get("prompt_tokens")),
            _count(claude.get("subagent_launches")),
            _minutes((entry.get("synth") or {}).get("elapsed_s")),
            _minutes((entry.get("render") or {}).get("elapsed_s")),
            _qa_cell(entry.get("qa")),
            f"`{entry['video_file']}`" if entry.get("video_file") else _NA,
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)
