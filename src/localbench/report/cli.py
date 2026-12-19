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
    rows = tables.group_by_config(load_records(repo_root / "results"))
    head = report_cfg["headline_speed"]
    sections = [
        "### 総合ランキング",
        "",
        f"速度の列は入力 {head['input_tokens']} トークン・同時実行 {head['concurrency']} の中央値。"
        "公称の列は量子化前の元モデルについて配布元が発表した値で、ここで測った値ではない。",
        "",
        tables.leaderboard(rows, weights_by_id, servers_by_id, base_models, report_cfg, [h.id for h in harnesses])
        if rows
        else "まだ計測していない。",
        "",
        "### コーディングエージェント",
        "",
        "ハーネスにローカルの LLM を積み、コードの課題を解かせた成績。1行が「重み × 推論サーバ設定 × ハーネス」。"
        "合格率は課題のテストの合否で決める。まだ測っていない構成は空欄。",
        "",
        tables.coding_table(rows, weights_by_id, servers_by_id, {h.id: h for h in harnesses}, report_cfg)
        if rows
        else "まだ計測していない。",
        "",
        "評価するハーネス:",
        "",
        tables.harness_table(harnesses),
        "",
        "### 推論サーバ設定",
        "",
        "モデルごとに調整した推論サーバの起動設定。設定名から conf/server/ の設定ファイルへ飛べる。"
        "試して不採用になった手法も、経緯を残すために載せている。",
        "",
        tables.servers_table(servers, weights_by_id),
        "",
        "### 重みの一覧",
        "",
        tables.weights_table(weights, base_models),
        "",
        "### 公称ベンチ（元モデル）",
        "",
        tables.published_table(base_models),
        "",
        "<details><summary>速度の詳細</summary>",
        "",
        tables.speed_details(rows),
        "",
        "</details>",
        "",
        "<details><summary>構成の詳細</summary>",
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
