"""paperbot の固定の論文で記事を生成し、Slack へ投稿できる形の出力がそろうかを確かめる駆動部。

LocalBench の環境ではなく paperbot の .venv の Python（-I -B）で実行するので、localbench を import しない。
生成と schema の検証は paperbot の scripts/run_issue19_model_eval.py の run() に任せ、
生成できた記事から Slack の block を組み立てられたものを「投稿できる形」とみなす。
Slack へ送る処理（paperbot.slack_post）、投稿履歴（paperbot.state）、本番の入口（paperbot.main）は
import できないようにしてから動かす。
"""

from __future__ import annotations

import argparse
import importlib.abc
import json
import sys
from pathlib import Path

# 投稿と投稿履歴につながる module。読み込まれた時点で止め、ベンチから Slack へ届く経路を断つ
_BLOCKED_MODULES = ("paperbot.slack_post", "paperbot.state", "paperbot.main")


# _BLOCKED_MODULES の import を拒む。どこから import されても、投稿の経路がベンチの中で開かないようにする。
class _BlockPostingModules(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        """投稿につながる module なら ImportError で止め、それ以外は通常の探し方に任せる。"""
        if fullname in _BLOCKED_MODULES:
            raise ImportError(f"{fullname} はベンチでは使わない（Slack への投稿と投稿履歴の経路を断つ）")
        return None


def _parse_args() -> argparse.Namespace:
    """写した paperbot、固定の論文、出力先の場所を引数から読む。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True, help="一時ディレクトリへ写した paperbot")
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    """固定の論文で記事を生成し、Slack の block まで組み立てられたかを1本ずつ調べて JSON に書き出す。"""
    args = _parse_args()
    repo = args.repo.resolve()
    sys.meta_path.insert(0, _BlockPostingModules())
    # .venv には元のリポジトリの src を指す editable install があるので、写した側を先に探させる
    sys.path[:0] = [str(repo / "src"), str(repo / "scripts")]

    import paperbot

    if not Path(paperbot.__file__).resolve().is_relative_to(repo):
        raise SystemExit(f"写した paperbot ではなく {paperbot.__file__} を読み込んだ")

    from paperbot.config import load_config
    from paperbot.generate import get_provider
    from paperbot.models import GeneratedContent, PaperPost, PaperRecord
    from paperbot.slack_format import build_blocks, build_detail_blocks, build_header_blocks
    from run_issue19_model_eval import run

    cfg = load_config(repo / "config")
    fixture = json.loads(args.fixture.read_text(encoding="utf-8"))
    result = run(fixture, get_provider(cfg.runtime.llm_provider, cfg), cfg)

    inputs = {case["id"]: case for case in fixture["cases"]}
    rows = []
    for item in result["cases"]:
        error = item["error"]
        post_ready = False
        if item["content"] is not None:
            # run() と同じ形で論文の記録を作り、本番の投稿と同じ block を組み立てる
            payload = {k: v for k, v in inputs[item["case_id"]].items() if k != "id"}
            payload["source_signal"] = "issue19-fixed-eval"
            try:
                post = PaperPost(
                    paper=PaperRecord.model_validate(payload),
                    content=GeneratedContent.model_validate(item["content"]),
                )
                post_ready = bool(build_header_blocks(post) and build_detail_blocks(post) and build_blocks(post))
            except Exception as exc:  # noqa: BLE001 - 組み立ての失敗も「投稿できない」として数える
                error = f"slack_format:{type(exc).__name__}"
        rows.append(
            {
                "case_id": item["case_id"],
                "post_ready": post_ready,
                "schema_valid": item["schema_valid"],
                "first_pass_schema_valid": item["first_pass_schema_valid"],
                "generation_calls": item["generation_calls"],
                "latency_s": round(item["latency_ms"] / 1000, 3),
                "error": error,
            }
        )
    output = {
        "fixture_version": fixture["fixture_version"],
        "runtime": cfg.runtime.model_dump(mode="json"),
        "cases": rows,
    }
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
