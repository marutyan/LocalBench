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
from typing import Any

from localbench.cli import _raise_on_signal
from localbench.codebench.harbor_results import STATUS_INCOMPLETE, import_harbor_job, load_harbor_job_config
from localbench.codebench.runner import HarborJobContext, HarborJobOutcome, run_codebench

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
    run_parser.add_argument(
        "--resume",
        metavar="RUN_ID",
        default=None,
        help="中断した実行の ID（ジョブ名の先頭）を指定し、同名のジョブディレクトリから続きを実行する",
    )
    return parser


def import_job_into_results(context: HarborJobContext) -> str:
    """Harbor のジョブ1つを集計し、実行条件とともに LocalBench の記録として results/<ベンチ>/ へ保存する。

    記録の run_id には実行ごとに一意なジョブ名を使い、保存した記録の status（ok / trial / incomplete）を返す。
    """
    config: dict[str, Any] = {**context.config, "job_dir": str(context.job_dir)}
    harbor_config = load_harbor_job_config(context.job_dir)
    if harbor_config is not None:
        config["harbor_config"] = harbor_config
    record, path = import_harbor_job(
        context.job_dir,
        _REPO_ROOT / "results",
        weights_id=context.weights_id,
        server_id=context.server_id,
        engine_id=context.engine_id,
        bench_id=context.bench_id,
        harness_id=context.harness_id,
        expected_task_ids=context.expected_task_ids,
        expected_n_tasks=context.expected_n_tasks,
        limit=context.limit,
        harbor_returncode=context.harbor_returncode,
        incomplete_reason=context.incomplete_reason,
        base_model_id=context.base_model_id,
        host_id=context.host_id,
        production_paused=context.production_paused,
        environment=context.environment,
        config=config,
        run_id=context.job_name,
    )
    log = logging.getLogger(__name__)
    log.info("結果を取り込んだ: %s (status=%s)", path, record.status)
    if record.error:
        log.warning("正式な結果にしない理由: %s", record.error)
    return record.status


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
            resume_run_id=args.resume,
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
        print(f"{outcome.plan.harness_id:<18} {outcome.plan.job_name} {status} 記録={outcome.record_status}")
        # 試走（trial）は失敗にしないが、未完了・予定との不一致（incomplete）は本計測の失敗として扱う
        if outcome.error is not None or outcome.record_status == STATUS_INCOMPLETE:
            failed.append(outcome.plan.harness_id)
    if failed:
        raise SystemExit(f"コードベンチに失敗したハーネス: {', '.join(failed)}")
