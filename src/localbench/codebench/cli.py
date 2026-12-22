"""Harbor の実行結果を LocalBench の記録 JSON へ取り込むコマンド localbench-harbor-import の入口。

例:
  uv run localbench-harbor-import /path/to/jobs/my-job \
    --weights gemma4-26b-a4b-it-mxfp4 \
    --server gemma4-llamacpp-mxfp4-code-np1 \
    --bench code-swebench-verified \
    --harness claude-code
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from localbench import hostinfo
from localbench.codebench.harbor_results import STATUS_OK, import_harbor_job, load_harbor_job_config
from localbench.codebench.tool_errors import UNSUPPORTED_RULE
from localbench.records import RunRecord
from localbench.report.catalog import load_harnesses, load_servers, load_weights

# このファイルから見たリポジトリの根と既定の設定・保存先ディレクトリ
_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_CONF_DIR = _REPO_ROOT / "conf"
_DEFAULT_RESULTS_DIR = _REPO_ROOT / "results"


def _load_code_benches(conf_dir: Path) -> dict[str, dict[str, Any]]:
    """conf/bench/*.yaml のうち種別が code のベンチ設定を、ベンチ ID をキーにして返す。"""
    benches: dict[str, dict[str, Any]] = {}
    for path in sorted((conf_dir / "bench").glob("*.yaml")):
        data = OmegaConf.to_container(OmegaConf.load(path), resolve=True)
        if isinstance(data, dict) and data.get("kind") == "code" and data.get("id"):
            benches[str(data["id"])] = data
    return benches


def _require_known(label: str, value: str, known: list[str]) -> None:
    """指定された ID が conf/ に存在することを確かめ、無ければ候補を示して止める。"""
    if value not in known:
        raise ValueError(f"{label} が conf/ に無い: {value}（あるもの: {', '.join(known)}）")


def format_summary(record: RunRecord, saved_path: Path) -> str:
    """取り込んだ結果の保存先と要約（合格数/総数、無効、例外、時間切れ、時間、ツール失敗率）を整形する。"""
    m = record.metrics
    pct = 100.0 * m["pass_rate"]
    time_min = m["time_per_task_min"]
    time_text = f"{time_min:.1f}分" if time_min is not None else "—"
    if m["time_missing"]:
        time_text += f" (欠損 {m['time_missing']})"
    if m.get("tool_error_rule") == UNSUPPORTED_RULE:
        tool_text = "判定不可"
    elif m.get("tool_error_rate") is not None:
        tool_text = f"{100.0 * m['tool_error_rate']:.1f}% ({m['tool_errors']}/{m['tool_calls']})"
    else:
        tool_text = "—"
    if m.get("tool_trajectory_missing"):
        tool_text += f" (軌跡欠損 {m['tool_trajectory_missing']})"
    lines = [
        f"保存した: {saved_path}",
        f"状態: {record.status}" + (f"（表には出さない: {record.error}）" if record.status != STATUS_OK else ""),
        f"結果: {m['passed']}/{m['total']} ({pct:.1f}%) | "
        f"無効 {m['invalid']} | 例外 {m['errors']} | 時間切れ {m['timeouts']} | "
        f"1課題 {time_text} | ツール失敗 {tool_text}",
    ]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """localbench-harbor-import の引数を定義する。"""
    parser = argparse.ArgumentParser(
        prog="localbench-harbor-import",
        description="Harbor のジョブディレクトリを集計し、LocalBench の RunRecord を results/ へ保存する。",
    )
    parser.add_argument(
        "job_dir",
        type=Path,
        help="Harbor のジョブディレクトリ（config.json や result.json がある場所）",
    )
    parser.add_argument("--weights", required=True, help="重み ID（conf/weights/ の id）")
    parser.add_argument("--server", required=True, help="推論サーバ設定 ID（conf/server/ の id）")
    parser.add_argument("--bench", required=True, help="コードベンチ ID（例: code-swebench-verified）")
    parser.add_argument("--harness", required=True, help="ハーネス ID（conf/harness/ の id）")
    parser.add_argument("--base-model", default=None, help="元モデル ID（省略時は conf/weights/ から自動解決）")
    parser.add_argument("--engine", default=None, help="エンジン ID（省略時は conf/server/ から自動解決）")
    parser.add_argument("--host", default="emma", help="計測したホスト ID（既定: emma）")
    parser.add_argument(
        "--production-paused",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="計測中に本番サービスを止めていたか（既定: --production-paused）",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=_DEFAULT_RESULTS_DIR,
        help=f"記録 JSON の保存先ディレクトリ（既定: {_DEFAULT_RESULTS_DIR}）",
    )
    parser.add_argument(
        "--conf-dir",
        type=Path,
        default=_DEFAULT_CONF_DIR,
        help=f"conf ディレクトリ（既定: {_DEFAULT_CONF_DIR}）",
    )
    parser.add_argument("--run-id", default=None, help="実行 ID（省略時は日時と各 ID から自動生成）")
    parser.add_argument("--created-at", default=None, help="作成日時 ISO 8601（省略時は現在時刻）")
    return parser


def run_cli(args: argparse.Namespace) -> tuple[RunRecord, Path]:
    """引数の ID を conf/ と照合・解決し、Harbor のジョブ結果を RunRecord として保存する。"""
    conf_dir = args.conf_dir.expanduser()
    weights_by_id = {w.id: w for w in load_weights(conf_dir)}
    servers_by_id = {s.id: s for s in load_servers(conf_dir)}
    harnesses_by_id = {h.id: h for h in load_harnesses(conf_dir)}
    code_benches = _load_code_benches(conf_dir)

    _require_known("重み ID", args.weights, sorted(weights_by_id))
    _require_known("推論サーバ設定 ID", args.server, sorted(servers_by_id))
    _require_known("コードベンチ ID", args.bench, sorted(code_benches))
    _require_known("ハーネス ID", args.harness, sorted(harnesses_by_id))

    base_model_id = args.base_model or weights_by_id[args.weights].base_model_id
    engine_id = args.engine or servers_by_id[args.server].engine_id
    job_dir = args.job_dir.expanduser()

    record_config: dict[str, Any] = {"job_dir": str(job_dir)}
    harbor_config = load_harbor_job_config(job_dir)
    if harbor_config is not None:
        record_config["harbor_config"] = harbor_config

    environment = {"localbench_commit": hostinfo.git_commit(_REPO_ROOT)}
    bench = code_benches[args.bench]
    # 自動取り込みと同じく、ベンチ設定の task_ids・n_tasks と照合して正式な結果かを判定する。
    # 試走かどうかはジョブの config.json の datasets[].n_tasks（-l）から読む
    return import_harbor_job(
        job_dir,
        args.results_dir.expanduser(),
        weights_id=args.weights,
        base_model_id=base_model_id,
        engine_id=engine_id,
        server_id=args.server,
        bench_id=args.bench,
        harness_id=args.harness,
        expected_task_ids=bench.get("task_ids"),
        expected_n_tasks=bench.get("n_tasks"),
        host_id=args.host,
        production_paused=bool(args.production_paused),
        environment=environment,
        config=record_config,
        run_id=args.run_id,
        created_at=args.created_at,
    )


def main(argv: list[str] | None = None) -> None:
    """コマンドライン引数を処理し、変換結果の要約を標準出力へ出す。"""
    args = build_parser().parse_args(argv)
    try:
        record, saved_path = run_cli(args)
    except (FileNotFoundError, ValueError, json.JSONDecodeError) as exc:
        print(f"エラー: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    print(format_summary(record, saved_path))
