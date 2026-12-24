"""localbench-tune の CLI。モデル取得とパラメータ探索・昇格計測を1コマンドで行う。"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from localbench import REPO_ROOT
from localbench.tune import fetch, sweep


def main() -> None:
    """localbench-tune の入口。fetch（重みの取得）と sweep（設定の探索）を振り分ける。"""
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s][%(name)s][%(levelname)s] - %(message)s")
    parser = argparse.ArgumentParser(prog="localbench-tune", description="モデルの取得と推論サーバ設定の自動探索")
    sub = parser.add_subparsers(dest="command", required=True)

    p_fetch = sub.add_parser("fetch", help="conf/weights の重みと補助ファイルを /mnt/models へ取得する")
    p_fetch.add_argument("weights", help="conf/weights/ のファイル名（拡張子なし）")
    p_fetch.add_argument("--aux", action="append", default=[], help="補助ファイル <hf_repo>:<remote_path>（複数可）")
    p_fetch.add_argument("--host", default="emma")
    p_fetch.add_argument("--no-verify", action="store_true", help="sha256 照合を省略する")

    p_sweep = sub.add_parser("sweep", help="探索定義 YAML に従ってプローブ計測し、上位構成を昇格・本計測する")
    p_sweep.add_argument("spec", type=Path, help="探索定義 YAML のパス")
    p_sweep.add_argument("--host", default="emma")
    p_sweep.add_argument("--promote", type=int, default=0, help="全体の上位 N 件を conf/server へ昇格して本計測する")
    p_sweep.add_argument("--promote-per-role", action="store_true", help="role ごとの最上位 1 件を昇格して本計測する")
    p_sweep.add_argument("--harness", action="append", default=[], help="昇格後に接続確認するハーネス ID（複数可）")
    p_sweep.add_argument("--skip-full-bench", action="store_true", help="昇格時にフル速度ベンチを実行しない")
    p_sweep.add_argument("--dry-run", action="store_true", help="展開された候補を表示して終了する")

    args = parser.parse_args()
    if args.command == "fetch":
        dest = fetch.fetch_weights(
            REPO_ROOT, args.weights, aux_specs=args.aux, host_name=args.host, verify_sha256=not args.no_verify
        )
        print(f"取得完了: {dest}")
    elif args.command == "sweep":
        spec_path = args.spec if args.spec.is_absolute() else REPO_ROOT / args.spec
        out_dir = sweep.run_sweep(
            REPO_ROOT,
            spec_path,
            host_name=args.host,
            promote=args.promote,
            promote_per_role=args.promote_per_role,
            harnesses=args.harness,
            dry_run=args.dry_run,
            skip_full_bench=args.skip_full_bench,
        )
        if out_dir is not None:
            print(f"スイープ完了: {out_dir / 'summary.md'}")
