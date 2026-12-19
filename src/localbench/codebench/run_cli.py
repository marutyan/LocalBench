"""Harbor でコードベンチを実行するコマンド。

例（emma で実行する）:
  uv run localbench-code run claude-code -o bench=code_swebench_verified --limit 1 --dry-run
  uv run localbench-code run claude-code codex -o bench=code_swebench_verified \\
    -o server=gemma4_26b_a4b_it/llamacpp_mxfp4_code_np1 --limit 2
"""

from __future__ import annotations

import argparse
import logging
import shlex
import signal
from collections.abc import Sequence
from pathlib import Path

from localbench.cli import _raise_on_signal
from localbench.codebench.harbor_results import import_harbor_job
from localbench.codebench.runner import HarborJobOutcome, run_codebench

_REPO_ROOT = Path(__file__).resolve().parents[3]


def format_dry_run(server_command: Sequence[str], outcomes: Sequence[HarborJobOutcome]) -> str:
    """dry-run 時に表示する llama-server の起動コマンドと、各ハーネスの Harbor コマンド・環境変数を整形する。"""
    lines = ["=== llama-server ===", shlex.join(server_command)]
    for outcome in outcomes:
        plan = outcome.plan
        lines.append("")
        lines.append(f"=== {plan.harness_id} ({plan.job_name}) ===")
        lines.append(f"job_dir: {plan.job_dir}")
        lines.append("command:")
        lines.append("  " + shlex.join(plan.command))
        lines.append("env:")
        for key, value in plan.env.items():
            lines.append(f"  {key}={value}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """localbench-code のコマンドライン引数パーサを作る。"""
    parser = argparse.ArgumentParser(prog="localbench-code", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run_parser = sub.add_parser("run", help="指定したハーネスでコードベンチを実行する")
    run_parser.add_argument("harness_ids", nargs="*", help="ハーネス ID（省略時は全8ハーネス）")
    run_parser.add_argument(
        "-o",
        "--override",
        action="append",
        default=[],
        help="Hydra の上書き（例: -o bench=code_swebench_verified -o server=... -o weights=...）",
    )
    run_parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="実行する課題数の上限（task_ids が未設定のベンチでは必須）",
    )
    run_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="本番停止や実行は行わず、組み立てたコマンドと環境変数を表示する",
    )
    return parser


def import_job_into_results(
    job_dir: Path, weights_id: str, server_id: str, engine_id: str, bench_id: str, harness_id: str
) -> None:
    """Harbor のジョブ1つを集計し、LocalBench の記録として results/<ベンチ>/ へ保存する。"""
    _, path = import_harbor_job(
        job_dir,
        _REPO_ROOT / "results",
        weights_id=weights_id,
        server_id=server_id,
        engine_id=engine_id,
        bench_id=bench_id,
        harness_id=harness_id,
    )
    logging.getLogger(__name__).info("結果を取り込んだ: %s", path)


def main(argv: Sequence[str] | None = None) -> None:
    """localbench-code の入口。SIGTERM / SIGHUP でも本番サービスの復帰を通す。"""
    args = build_parser().parse_args(argv)
    # 計測と同じく、SIGTERM や ssh 切断（SIGHUP）でも finally を通して本番サービスを戻す
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, _raise_on_signal)
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s][%(name)s][%(levelname)s] - %(message)s")

    try:
        server_command, outcomes = run_codebench(
            args.harness_ids,
            args.override,
            limit=args.limit,
            dry_run=args.dry_run,
            on_job_complete=import_job_into_results,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from None

    if args.dry_run:
        print(format_dry_run(server_command, outcomes))
        return

    failed = []
    for outcome in outcomes:
        status = "完了" if outcome.error is None else f"失敗 ({outcome.error})"
        print(f"{outcome.plan.harness_id:<18} {outcome.plan.job_name} {status}")
        if outcome.error is not None:
            failed.append(outcome.plan.harness_id)
    if failed:
        raise SystemExit(f"コードベンチに失敗したハーネス: {', '.join(failed)}")
