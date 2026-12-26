"""results/ と conf/ から一覧表を作り、README.md の目印で囲んだ範囲だけを書き換える。

例: uv run localbench-report
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from localbench import REPO_ROOT
from localbench.records import RunRecord, load_records
from localbench.report import figures, overview, tables, upstream
from localbench.report.catalog import (
    HarnessInfo,
    ServerInfo,
    WeightsInfo,
    load_base_models,
    load_harnesses,
    load_servers,
    load_weights,
)

# README の中で自動生成する範囲。この2行の間は手で編集しない
START_MARKER = "<!-- localbench:report:start -->"
END_MARKER = "<!-- localbench:report:end -->"


# 表と図を作るのに使う、conf/ と results/ から読んだもの
@dataclass(frozen=True)
class ReportInputs:
    report_cfg: dict[str, Any]
    base_models: dict[str, dict[str, Any]]
    weights: list[WeightsInfo]
    servers: list[ServerInfo]
    harnesses: list[HarnessInfo]
    # ManimBench 以外の記録を構成ごとにまとめたもの
    rows: list[tables.ConfigRow]
    # ManimBench の記録は1つに複数の TTS の結果を持つので、構成ごとの表とは分けて別の表にする
    manim_records: list[RunRecord]
    # 最も新しい記録の日付（YYYY-MM-DD）。記録が無ければ None
    latest_date: str | None
    # SWE-bench の課題ごとの、上流から取得したものの判定
    verdicts: upstream.Verdicts


def load_inputs(repo_root: Path) -> ReportInputs:
    """conf/ と results/ を読み、表と図を作るのに必要なものをまとめて返す。"""
    conf_dir = repo_root / "conf"
    report_cfg = OmegaConf.to_container(OmegaConf.load(conf_dir / "report.yaml"), resolve=True)
    manim_ids = [b["id"] for b in report_cfg.get("manim_benches", [])]
    records = load_records(repo_root / "results")
    return ReportInputs(
        report_cfg=report_cfg,
        base_models=load_base_models(conf_dir),
        weights=load_weights(conf_dir),
        servers=load_servers(conf_dir),
        harnesses=load_harnesses(conf_dir),
        rows=tables.group_by_config([r for r in records if r.bench_id not in manim_ids]),
        manim_records=[r for r in records if r.bench_id in manim_ids],
        latest_date=max((r.created_at[:10] for r in records if r.status == "ok"), default=None),
        verdicts=upstream.load_verdicts(repo_root / "results" / upstream.VERDICTS_FILE),
    )


def upstream_section(rows: list[tables.ConfigRow], verdicts: upstream.Verdicts) -> list[str]:
    """docs/results.md に載せる、SWE-bench で上流から取得した課題の内訳と、読むときの注意。"""
    return [
        "### SWE-bench Verified で上流から取得した課題",
        "",
        "課題を解く途中で、元のリポジトリや配布物を外部から取得した課題の数と、それを除いた合格数。"
        "実行したコマンドとその出力から機械的に判定した。「未判定」は軌跡を調べていない記録で、0件とは違う。",
        "",
        tables.upstream_table(rows, verdicts),
        "",
        "- 課題の環境から外部へ通信できるために起きた。通信を制限した測り直しはまだしていない。",
        "- 取得したものを解答に使ったかは判定していない。取得した PR・commit が課題の修正そのものとは限らず、"
        "ファイルや配布物の版が修正より新しいかも確かめていない。",
        "- `pip install` による取得には、答えを探したのではなく依存を入れただけのものが含まれる。",
        "- 取得したリポジトリの commit は、git で差分を表示したときに「PR・commit の中身」と数える。"
        "書いたスクリプトを後から実行した取得と、clone 先や commit を変数で指定した表示は拾えないので、"
        "実際より少ない可能性がある。",
        "- 除いた後に残る課題はモデルごとに違うので、除いた後の率をモデル間で比べない。",
        "- 順位と、ほかの表の合格率は、取得した課題を含めた値のままにしている。",
        "",
        "<details><summary>課題ごとの判定（取得か、その試みがあった課題だけ）</summary>",
        "",
        "「差分」は PR・commit の中身、「ファイル」はリポジトリのファイルか配布物、"
        "「試みのみ」は失敗したか、検索や一覧だけで中身を得ていないもの。",
        "",
        tables.upstream_task_table(rows, verdicts),
        "",
        "</details>",
    ]


def render_details(inputs: ReportInputs) -> str:
    """docs/results.md に載せる、全構成の表と一覧の Markdown を作る。リンクはリポジトリの最上位から見たパスで書く。"""
    report_cfg = inputs.report_cfg
    base_models = inputs.base_models
    weights = inputs.weights
    weights_by_id = {w.id: w for w in weights}
    servers = inputs.servers
    servers_by_id = {s.id: s for s in servers}
    harnesses = inputs.harnesses
    manim_ids = [b["id"] for b in report_cfg.get("manim_benches", [])]
    rows = inputs.rows
    manim_records = inputs.manim_records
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
        coding_section += ["", *upstream_section(measured_rows, inputs.verdicts)]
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
        "## モデル別の最良構成（要約）",
        "",
        f"重みごとに最良の 1 構成だけを抽出（速度は入力 {head['input_tokens']} トークン・同時実行 "
        f"{head['concurrency']}、32k は 32768 トークン・同時実行 1、c4 は 4 並列合計の中央値）。"
        "接続確認は同一構成の最小課題結果（`CC`=Claude Code、`CX`=Codex、`○`=合格、`×`=不合格）。",
        "",
        tables.model_summary_table(rows, weights_by_id, servers_by_id, base_models, report_cfg)
        if rows
        else "まだ計測していない。",
        "",
        "## コーディングエージェント（本番ベンチ）",
        "",
        *coding_section,
        "",
        "## 解説動画（ManimBench）",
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
        "## 詳細一覧・カタログ",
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


# 図の置き場（リポジトリの最上位から見たパス）。README と docs/results.md から参照する
FIGURE_DIR = "docs/figures"
# 全構成の表と一覧を載せる、自動生成のページ
DETAILS_PAGE = "docs/results.md"


def render_overview(inputs: ReportInputs) -> tuple[str, dict[str, str]]:
    """README の自動生成範囲（図とモデルごとの表）の Markdown と、図の SVG（ファイル名から中身）を作る。"""
    cfg = inputs.report_cfg
    head = cfg["headline_speed"]
    summaries = overview.summarize_models(inputs.rows, {w.id: w for w in inputs.weights}, cfg, inputs.verdicts)
    coded = [s for s in summaries if s.coding is not None]
    timed = [s for s in summaries if s.best_decode_tps is not None]
    bench_labels = "、".join(b["label"] for b in cfg.get("code_benches", []))
    harness = next((h.name for h in inputs.harnesses if h.id == cfg["code_reference_harness"]), "基準のハーネス")
    svgs: dict[str, str] = {}
    if coded:
        svgs["coding.svg"] = figures.bar_chart(
            "コーディング（合格率）",
            f"コードベンチ3種の平均。ハーネスは {harness}",
            [figures.Bar(s.name, s.coding, f"{s.coding:.0f}%") for s in coded],
            axis_max=100,
            unit="%",
        )
    if timed:
        svgs["speed.svg"] = figures.bar_chart(
            "生成速度（tok/s）",
            f"入力 {head['input_tokens']:,} トークン・同時実行 {head['concurrency']}",
            [figures.Bar(s.name, s.best_decode_tps, f"{s.best_decode_tps:.0f}") for s in timed],
        )
    scatter = [s for s in coded if s.coding_decode_tps is not None]
    if scatter:
        svgs["coding_vs_speed.svg"] = figures.scatter_chart(
            "コーディングと生成速度",
            "右上ほど、速くてよく解ける。速度はコーディングを測った推論サーバ設定の値",
            [figures.Point(s.name, s.coding_decode_tps, s.coding) for s in scatter],
            x_label="生成速度（tok/s）",
            y_label="コーディング（%）",
            y_bounds=(0, 100),
            y_unit="%",
        )

    def img(name: str, alt: str, width: str) -> str:
        """作った図だけを <img> にする。無い図は空文字にして README に壊れた画像を出さない。

        高さの違う図を横に並べても上端がそろうよう align="top" を付ける（GitHub は style を消すが align は残す）。
        """
        return f'<img src="{FIGURE_DIR}/{name}" alt="{alt}" width="{width}" align="top">' if name in svgs else ""

    lines = [
        f"最終更新: {inputs.latest_date}" if inputs.latest_date else "まだ計測していない。",
        "",
        "<p>",
        img("coding.svg", "コーディングの合格率", "49%"),
        img("speed.svg", "生成速度", "49%"),
        "</p>",
        "",
        img("coding_vs_speed.svg", "コーディングと生成速度", "100%"),
        "",
        overview.overview_table(summaries, cfg) if summaries else "",
        "",
        f"- コーディング: {bench_labels}の各20問を {harness} で解かせた合格率の平均。3種とも測ったモデルだけに出す。",
        "- 取得を除く合格: SWE-bench Verified を解く途中で、元のリポジトリや配布物を外部から取得した課題を除いた"
        "合格数と、残った課題の数。かっこ内は取得した課題の数で、「PR・commit の中身」+「ファイル・配布物だけ」の順。"
        "「未判定」は調べていない記録で、0件とは違う。",
        "  - 課題の環境から外部へ通信できるために起きた。解答に使ったかは判定しておらず、"
        "依存の導入（`pip install`）による取得も含む。通信を制限した測り直しはまだしていない。",
        "  - 残る課題がモデルごとに違うので、除いた後の率をモデル間で比べない。"
        "順位とコーディングの合格率は、除く前の値で決めている。",
        f"- 生成速度: 入力 {head['input_tokens']:,} トークン・同時実行 {head['concurrency']} の中央値。"
        "モデルごとに最も速い推論サーバ設定の値。",
        f"- 全ての構成の数値、速度の詳細、推論サーバ設定は [{DETAILS_PAGE}]({DETAILS_PAGE}) にある。",
    ]
    return "\n".join(lines), svgs


def details_page(inputs: ReportInputs) -> str:
    """docs/results.md の中身を作る。docs/ に置くので、リポジトリの最上位から見たリンクを1段上から見たものに直す。"""
    body = re.sub(r"\]\((?!https?://|#|\.\./)", "](../", render_details(inputs))
    return "\n".join(
        [
            "# 計測結果の詳細",
            "",
            "`uv run localbench-report` が results/ と conf/ から自動で作る。手で編集しない。"
            "要約は [README](../README.md) にある。",
            "",
            body,
            "",
        ]
    )


def main() -> None:
    """localbench-report の入口。README の自動生成の範囲、図、docs/results.md を作り直す。"""
    inputs = load_inputs(REPO_ROOT)
    readme = REPO_ROOT / "README.md"
    body, svgs = render_overview(inputs)
    readme.write_text(replace_between_markers(readme.read_text(), body))
    figure_dir = REPO_ROOT / FIGURE_DIR
    figure_dir.mkdir(parents=True, exist_ok=True)
    for name, svg in svgs.items():
        (figure_dir / name).write_text(svg)
    (REPO_ROOT / DETAILS_PAGE).write_text(details_page(inputs))
    print(f"更新した: {readme}、{REPO_ROOT / DETAILS_PAGE}、{figure_dir}（図 {len(svgs)} 枚）")
