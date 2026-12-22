"""results/ と conf/ から一覧表を作り、README.md の目印で囲んだ範囲だけを書き換える。

例: uv run localbench-report
"""

from __future__ import annotations

import re
from pathlib import Path

from omegaconf import OmegaConf

from localbench.records import load_records
from localbench.report import tables
from localbench.report.catalog import load_base_models, load_harnesses, load_servers, load_weights

_REPO_ROOT = Path(__file__).resolve().parents[3]
# README の中で自動生成する範囲。この2行の間は手で編集しない
START_MARKER = "<!-- localbench:report:start -->"
END_MARKER = "<!-- localbench:report:end -->"


def render(repo_root: Path) -> str:
    """README に埋め込む自動生成部分の Markdown を作る。"""
    conf_dir = repo_root / "conf"
    report_cfg = OmegaConf.to_container(OmegaConf.load(conf_dir / "report.yaml"), resolve=True)
    base_models = load_base_models(conf_dir)
    weights = load_weights(conf_dir)
    weights_by_id = {w.id: w for w in weights}
    servers = load_servers(conf_dir)
    servers_by_id = {s.id: s for s in servers}
    harnesses = load_harnesses(conf_dir)
    # ManimBench の記録は1つに複数の TTS の結果を持つので、構成ごとの表とは分けて別の表にする
    manim_ids = [b["id"] for b in report_cfg.get("manim_benches", [])]
    records = load_records(repo_root / "results")
    rows = tables.group_by_config([r for r in records if r.bench_id not in manim_ids])
    manim_records = [r for r in records if r.bench_id in manim_ids]
    head = report_cfg["headline_speed"]
    has_code = tables.has_code_bench_results(rows, report_cfg)
    coding_section: list[str]
    if not rows:
        coding_section = ["まだ計測していない。"]
    elif has_code:
        measured_rows, unmeasured_rows = tables.split_code_rows(rows, report_cfg)
        coding_section = [
            "ハーネスにローカルの LLM を積み、コードの課題を解かせた成績。"
            "1行が「重み × 推論サーバ設定 × ハーネス」。合格率は課題のテストの合否で決める。"
            "合格した課題の合計が多い順に並べ、まだ測っていないベンチは空欄にする。",
            "",
            tables.coding_table(measured_rows, weights_by_id, servers_by_id, {h.id: h for h in harnesses}, report_cfg),
        ]
        if unmeasured_rows:
            coding_section += [
                "",
                f"<details><summary>未計測の構成一覧（{len(unmeasured_rows)} 構成）</summary>",
                "",
                tables.coding_table(
                    unmeasured_rows, weights_by_id, servers_by_id, {h.id: h for h in harnesses}, report_cfg
                ),
                "",
                "</details>",
            ]
    else:
        coding_section = [
            "本番コードベンチ（SWE-bench Verified / Terminal-Bench / 自前課題）はまだ未計測です。",
            "",
            f"<details><summary>未計測の構成一覧（{len(rows)} 構成）</summary>",
            "",
            tables.coding_table(rows, weights_by_id, servers_by_id, {h.id: h for h in harnesses}, report_cfg),
            "",
            "</details>",
        ]

    sections = [
        "### モデル別の最良構成（要約）",
        "",
        f"重みごとに最良の 1 構成だけを抽出（速度は入力 {head['input_tokens']} トークン・同時実行 "
        f"{head['concurrency']}、32k は 32768 トークン・同時実行 1、c4 は 4 並列合計の中央値）。"
        "接続確認は同一構成の最小課題結果（`CC`=Claude Code、`CX`=Codex、`○`=合格、`×`=不合格）。",
        "",
        tables.model_summary_table(rows, weights_by_id, servers_by_id, base_models, report_cfg)
        if rows
        else "まだ計測していない。",
        "",
        "### コーディングエージェント（本番ベンチ）",
        "",
        *coding_section,
        "",
        "### 解説動画（ManimBench）",
        "",
        "1つのローカル LLM に、Vision Transformer の解説動画の構成案、台本、事実確認、Manim の場面のコード、"
        "見た目の確認までを Claude Code の上で通しで行わせ、できた台本と場面から TTS ごとに動画を作った結果。"
        "1行が「重み × 推論サーバ設定 × TTS」。トークンは llama-server が数えた値で、"
        "入力はキャッシュから再利用した分を除く。"
        "動画は Google Drive の保存先フォルダに動画ファイルの名前で置く。",
        "",
        tables.manim_table(manim_records, manim_ids, servers_by_id)
        if manim_records
        else "公開している記録はまだ無い。計測の状況は [docs/design.md](docs/design.md) の ManimBench の節にある。",
        "",
        "### 詳細一覧・カタログ",
        "",
        f"<details><summary>総合ランキング（全 {len(rows)} 構成・基準ハーネス / 公称値つき）</summary>",
        "",
        f"速度の列は入力 {head['input_tokens']} トークン・同時実行 {head['concurrency']} の中央値。"
        "公称の列は量子化前の元モデルについて配布元が発表した値で、ここで測った値ではない。",
        "",
        tables.leaderboard(rows, weights_by_id, servers_by_id, base_models, report_cfg, [h.id for h in harnesses])
        if rows
        else "まだ計測していない。",
        "",
        "</details>",
        "",
        f"<details><summary>推論サーバ設定の一覧（{len(servers)} 件・不採用含む）</summary>",
        "",
        "モデルごとに調整した推論サーバの起動設定。設定名から conf/server/ の設定ファイルへ飛べる。"
        "試して不採用になった手法も、経緯を残すために載せている。",
        "",
        tables.servers_table(servers, weights_by_id),
        "",
        "</details>",
        "",
        f"<details><summary>重みの一覧（{len(weights)} 件）</summary>",
        "",
        tables.weights_table(weights, base_models),
        "",
        "</details>",
        "",
        f"<details><summary>公称ベンチ（元モデル・{len(base_models)} 件）</summary>",
        "",
        tables.published_table(base_models),
        "",
        "</details>",
        "",
        f"<details><summary>評価するハーネス一覧（{len(harnesses)} 件）</summary>",
        "",
        tables.harness_table(harnesses),
        "",
        "</details>",
        "",
        f"<details><summary>速度の詳細（全 {len(rows)} 構成・入力長 × 同時実行）</summary>",
        "",
        tables.speed_details(rows),
        "",
        "</details>",
        "",
        "<details><summary>構成の詳細（commit・VRAM・起動オプション）</summary>",
        "",
        tables.config_details(rows) if rows else "まだ計測していない。",
        "",
        "</details>",
    ]
    return "\n".join(sections)


def replace_between_markers(text: str, body: str) -> str:
    """text の目印の間を body で置き換える。目印が無ければ誤って README を壊さないよう失敗させる。"""
    pattern = re.compile(re.escape(START_MARKER) + r".*?" + re.escape(END_MARKER), re.S)
    if not pattern.search(text):
        raise ValueError("README に自動生成範囲の目印が無い")
    return pattern.sub(lambda _: f"{START_MARKER}\n{body}\n{END_MARKER}", text)


def main() -> None:
    readme = _REPO_ROOT / "README.md"
    readme.write_text(replace_between_markers(readme.read_text(), render(_REPO_ROOT)))
    print(f"更新した: {readme}")
