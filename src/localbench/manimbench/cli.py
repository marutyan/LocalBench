"""ManimBench を実行するコマンド。

例（emma で実行する）:
  uv run localbench-manim run -o weights=gemma4_26b_a4b_it_mxfp4 \\
    -o server=gemma4_26b_a4b_it/llamacpp_mxfp4_code_np1 --dry-run
  uv run localbench-manim run -o weights=... -o server=... --tts irodori-v4.1-small
  uv run localbench-manim run -o weights=... -o server=... --tts <新しい TTS ID> --skip-llm <前の実行の run_id>
  uv run localbench-manim run -o weights=... -o server=... --continue-run <途中で止まった実行の run_id>
"""

from __future__ import annotations

import argparse
import logging
import signal
from collections.abc import Sequence

from localbench.manimbench.runner import build_plan, format_dry_run, run_manimbench
from localbench.preflight import raise_on_signal


def build_parser() -> argparse.ArgumentParser:
    """localbench-manim のコマンドライン引数パーサを作る。"""
    parser = argparse.ArgumentParser(prog="localbench-manim", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run_parser = sub.add_parser("run", help="1つの重みと推論サーバ設定で ManimBench を実行する")
    run_parser.add_argument(
        "-o",
        "--override",
        action="append",
        default=[],
        help="Hydra の上書き（例: -o weights=... -o server=...。bench の既定は manim_vit）",
    )
    run_parser.add_argument(
        "--tts",
        action="append",
        default=None,
        metavar="TTS_ID",
        help="使う TTS の ID（conf/tts/*.yaml の id）。複数回指定できる。省略時はベンチ設定の tts_ids",
    )
    run_parser.add_argument(
        "--dry-run",
        action="store_true",
        help="本番停止や実行は行わず、組み立てたコマンド、作業場所、Drive への転送の判断を表示する",
    )
    run_parser.add_argument(
        "--skip-llm",
        metavar="RUN_ID",
        default=None,
        help="LLM の工程を行わず、前の実行（run_id）の video/ から TTS 以降だけを行う",
    )
    run_parser.add_argument(
        "--continue-run",
        metavar="RUN_ID",
        default=None,
        help="途中で止まった前の実行（run_id）の作業場所と会話を引き継いで続きを促し、TTS 以降まで行う（別の記録）",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    """localbench-manim の入口。SIGTERM / SIGHUP でも本番サービスの復帰と子プロセスの停止を通す。"""
    args = build_parser().parse_args(argv)
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, raise_on_signal)
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s][%(name)s][%(levelname)s] - %(message)s")
    try:
        plan = build_plan(args.override, args.tts, skip_llm=args.skip_llm, continue_run=args.continue_run)
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
    if args.dry_run:
        print(format_dry_run(plan))
        return
    record = run_manimbench(plan)
    print(f"{record.run_id} status={record.status} 動画={record.metrics.get('n_videos')}本")
    if record.status != "ok":
        raise SystemExit(1)
