"""計測結果と一覧から、README に埋め込む Markdown の表を作る。入出力を持たない計算だけの処理。"""

from __future__ import annotations

import re

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from localbench.records import RunRecord
from localbench.report.catalog import ServerInfo, WeightsInfo

_NA = "—"
_LOCATION_LABEL = {"local": "ローカル", "gdrive": "GDrive"}
# 推論サーバ設定の状態の表示名
_STATUS_LABEL = {
    "production": "本番",
    "candidate": "候補",
    "retired": "旧本番",
    "rejected": "不採用",
    "baseline": "基準",
}
# 用途・コードの採点ベンチ。metrics["score"]（0〜100）を総合の材料にする
_SCORE_BENCHES = ("code", "paperapp", "paperbot")


# 表の1行にあたる構成（重み × 推論サーバ設定）と、そのベンチごとの最新の成功記録
@dataclass
class ConfigRow:
    weights_id: str
    server_id: str
    latest: dict[str, RunRecord] = field(default_factory=dict)


def group_by_config(records: Sequence[RunRecord]) -> list[ConfigRow]:
    """成功した記録を構成ごとにまとめ、ベンチごとに最も新しい記録だけを残す。"""
    rows: dict[tuple[str, str], ConfigRow] = {}
    for record in records:
        if record.status != "ok":
            continue
        key = (record.weights_id, record.server_id)
        row = rows.setdefault(key, ConfigRow(*key))
        current = row.latest.get(record.bench_id)
        if current is None or record.created_at > current.created_at:
            row.latest[record.bench_id] = record
    return list(rows.values())


def _fmt(value: Any, digits: int = 1) -> str:
    if value is None:
        return _NA
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def _score(row: ConfigRow, bench: str) -> float | None:
    record = row.latest.get(bench)
    return record.metrics.get("score") if record else None


def composite_score(row: ConfigRow, weights: Mapping[str, float]) -> float | None:
    """採点ベンチの重み付き平均。1つでも欠けていれば、比較を誤らせないよう None を返す。"""
    scores = {bench: _score(row, bench) for bench in weights}
    if any(v is None for v in scores.values()):
        return None
    total = sum(weights.values())
    return sum(scores[b] * w for b, w in weights.items()) / total


def _speed_point(row: ConfigRow, input_tokens: int, concurrency: int) -> dict[str, Any] | None:
    record = row.latest.get("speed")
    if record is None:
        return None
    for point in record.metrics.get("points", []):
        if (point["input_tokens"], point["concurrency"]) == (input_tokens, concurrency):
            return point if point["status"] == "ok" else None
    return None


def _model_cell(info: WeightsInfo | None, base: Mapping[str, Any] | None, weights_id: str) -> str:
    if info is None or base is None:
        return weights_id
    repo = info.hf_repo or base["hf_repo"]
    cell = f"[{base['name']}](https://huggingface.co/{repo})"
    if info.hf_repo is None:
        cell += "（配布元不明）"
    tags = " ".join(f"`{t}`" for t in info.tags)
    return f"{cell} {tags}".strip()


def _server_cell(server: ServerInfo | None, server_id: str) -> str:
    # README からその設定ファイルへ飛べるようにリンクにする
    if server is None:
        return f"`{server_id}`"
    return f"[{server.name}]({server.rel_path})（{_STATUS_LABEL.get(server.status, server.status)}）"


def leaderboard(
    rows: Sequence[ConfigRow],
    weights: Mapping[str, WeightsInfo],
    servers: Mapping[str, ServerInfo],
    base_models: Mapping[str, Mapping[str, Any]],
    report_cfg: Mapping[str, Any],
) -> str:
    """主表（総合ランキング）を作る。総合の降順、同点や総合なしは decode の速い順に並べる。"""
    head = report_cfg["headline_speed"]
    pub_cols = report_cfg["published_columns"]
    entries = []
    for row in rows:
        point = _speed_point(row, head["input_tokens"], head["concurrency"]) or {}
        entries.append((composite_score(row, report_cfg["composite_weights"]), point, row))
    entries.sort(key=lambda e: (e[0] is None, -(e[0] or 0), -(e[1].get("decode_tps") or 0)))

    header = (
        ["#", "モデル", "量子化", "サイズ", "置き場", "推論サーバ", "総合"]
        + list(_SCORE_BENCHES)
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
            *[_fmt(_score(row, b)) for b in _SCORE_BENCHES],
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
        record = row.latest.get("speed") or next(iter(row.latest.values()))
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
    # 長いパスはファイル名だけにして、表の幅を抑える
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
