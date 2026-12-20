"""計画ファイルに沿って計測を無人で順に流すコマンド localbench-queue の入口。

例:
  uv run localbench-queue status conf/queue/gemma4_coding.yaml
  uv run localbench-queue run conf/queue/gemma4_coding.yaml --dry-run
  uv run localbench-queue run conf/queue/gemma4_coding.yaml
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

from localbench.queue.plan import load_plan
from localbench.queue.runner import (
    STATUS_FAILED,
    check_plan_status,
    format_dry_run,
    format_status_table,
    format_summary_table,
    run_queue,
)

_REPO_ROOT = Path(__file__).resolve().parents[3]


def build_parser() -> argparse.ArgumentParser:
    """localbench-queue のコマンドライン引数パーサを作る。"""
    parser = argparse.ArgumentParser(prog="localbench-queue", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    run_parser = sub.add_parser("run", help="計画ファイルの各項目を上から順に実行する")
    run_parser.add_argument("plan", type=Path, help="計画 YAML のパス（例: conf/queue/gemma4_coding.yaml）")
    run_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="何も実行せず、各項目で実行・スキップする予定とコマンドを表示する",
    )
    run_parser.add_argument(
        "--force",
        action="store_true",
        help="すでに ok の記録がある項目も飛ばさずに実行する",
    )

    status_parser = sub.add_parser("status", help="計画ファイルの各項目に ok の記録があるかを表で表示する")
    status_parser.add_argument("plan", type=Path, help="計画 YAML のパス（例: conf/queue/gemma4_coding.yaml）")
    return parser


def _resolve_plan_path(plan: Path, repo_root: Path = _REPO_ROOT) -> Path:
    """相対パスを現在ディレクトリ優先、無ければリポジトリの根基準で解決する。"""
    if plan.is_absolute():
        return plan
    if plan.exists():
        return plan.resolve()
    return repo_root / plan


def main(argv: Sequence[str] | None = None) -> None:
    """localbench-queue の入口。"""
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s][%(name)s][%(levelname)s] - %(message)s")

    plan_path = _resolve_plan_path(args.plan)
    try:
        plan = load_plan(plan_path)
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc)) from None

    if args.command == "status":
        statuses = check_plan_status(plan, repo_root=_REPO_ROOT)
        print(format_status_table(statuses))
        return

    if args.dry_run:
        statuses = check_plan_status(plan, repo_root=_REPO_ROOT)
        print(format_dry_run(plan, statuses, force=args.force))
        return

    result = run_queue(plan, force=args.force, repo_root=_REPO_ROOT)
    print("")
    print(format_summary_table(result.outcomes))
    print(f"ログ: {result.log_path}")

    if result.interrupted_signal is not None:
        raise SystemExit(128 + result.interrupted_signal)
    if any(outcome.status == STATUS_FAILED for outcome in result.outcomes):
        raise SystemExit(1)
