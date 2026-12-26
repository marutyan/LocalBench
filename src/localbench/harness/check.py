"""ハーネスの接続確認。本番停止 → 推論サーバ起動 → 各ハーネスに最小の課題を解かせて採点 → 記録 → 本番復旧。

各ハーネスは実行ごとの一時ホームと作業ディレクトリ（harness_root/_runs/<実行ID>/<ハーネス>）の中で動かす。
"""

from __future__ import annotations

import contextlib
import logging
import subprocess
import time
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

from localbench import cli as bench_cli
from localbench import hostinfo, lock
from localbench.engines import build_server
from localbench.harness import adapters, smoke
from localbench.harness import install as inst
from localbench.production import ProductionPause
from localbench.records import RunRecord, save_record

log = logging.getLogger(__name__)
_REPO_ROOT = Path(__file__).resolve().parents[3]
# 接続確認の記録を置くベンチ ID（results/harness-smoke/）
BENCH_ID = "harness-smoke"


def load_config(overrides: list[str]) -> DictConfig:
    """計測と同じ conf/ から、重みと推論サーバ設定を合成する。"""
    with initialize_config_dir(config_dir=str(_REPO_ROOT / "conf"), version_base=None):
        return compose("config", overrides=overrides)


def context_window(server_args: dict[str, Any]) -> int:
    """1本の会話に使える文脈長。KV を共有しない設定では、総文脈長をスロット数で割った値になる。"""
    ctx_size = int(server_args["ctx-size"] if "ctx-size" in server_args else server_args["max-context"])
    if server_args.get("kv-unified"):
        return ctx_size
    return ctx_size // int(server_args.get("parallel", server_args.get("max-running")) or 1)


def run_one(
    harness: dict[str, Any],
    root: Path,
    node_dir: Path | None,
    run_dir: Path,
    base_url: str,
    timeout_s: int,
    window: int,
) -> dict[str, Any]:
    """1つのハーネスに最小の課題を解かせ、合否と所要時間を返す。"""
    where = inst.layout(root, harness)
    if harness["id"] not in adapters.ADAPTERS:
        return {"status": "skipped", "reason": "接続方法が未確認"}
    home, workdir = run_dir / "home", run_dir / "work"
    home.mkdir(parents=True, exist_ok=True)
    test_sha = smoke.create(workdir)
    ctx = adapters.RunContext(where.bin_path, where.prefix, home, workdir, base_url, "local", smoke.PROMPT, window)
    invocation = adapters.ADAPTERS[harness["id"]](ctx)
    env = {**inst.sandbox_env(root, node_dir, home=home, extra_path=where.prefix / "bin"), **invocation.env}
    (run_dir / "invocation.json").write_text(adapters.describe(invocation))
    started = time.monotonic()
    try:
        result = subprocess.run(
            invocation.command,
            cwd=workdir,
            env=env,
            # 標準入力を待つハーネス（Codex など）が止まらないよう、空の入力を渡す
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        exit_code, stdout, stderr = result.returncode, result.stdout, result.stderr
    except subprocess.TimeoutExpired as exc:
        exit_code, stdout, stderr = None, str(exc.stdout or ""), f"{timeout_s} 秒で打ち切った"
    duration = round(time.monotonic() - started, 1)
    (run_dir / "stdout.txt").write_text(stdout)
    (run_dir / "stderr.txt").write_text(stderr)
    passed, reason = smoke.verify(workdir, test_sha)
    return {
        "status": "ok",
        "passed": int(passed),
        "total": 1,
        "pass_rate": float(passed),
        "reason": reason,
        "exit_code": exit_code,
        "duration_s": duration,
        "run_dir": str(run_dir),
    }


def check(harness_ids: list[str], overrides: list[str], timeout_s: int) -> list[RunRecord]:
    """指定したハーネスを順に確かめ、ハーネスごとの記録を results/harness-smoke/ に残す。"""
    cfg = load_config(overrides)
    bench_cli._check_server_fits_weights(cfg)
    bench_cli._require_weights_files(cfg.weights)
    root = Path(cfg.host.harness_root).expanduser()
    node_dir = root / inst.RUNTIMES / f"node-v{cfg.host.node_version}-linux-x64"
    harnesses = [
        OmegaConf.to_container(OmegaConf.load(p), resolve=True)
        for p in sorted((_REPO_ROOT / "conf/harness").glob("*.yaml"))
    ]
    if harness_ids:
        harnesses = [h for h in harnesses if h["id"] in harness_ids]
    now = datetime.now().astimezone()
    stamp = now.strftime("%Y%m%dT%H%M%S")
    runs_dir = root / "_runs" / stamp
    server = build_server(cfg.server, cfg.weights.path, runs_dir / "llama-server.log")
    pause = ProductionPause(cfg.host.production_services) if cfg.pause_production else contextlib.nullcontext()
    outcomes: dict[str, dict[str, Any]] = {}
    window = context_window(OmegaConf.to_container(cfg.server.args, resolve=True))
    engine_stats: dict[str, Any] = {}
    with lock.exclusive(cfg.host.lock_file), pause:
        bench_cli._check_gpus_free(str(cfg.server.cuda_visible_devices))
        try:
            server.start()
            for harness in harnesses:
                log.info("接続確認: %s", harness["id"])
                try:
                    outcomes[harness["id"]] = run_one(
                        harness, root, node_dir, runs_dir / harness["id"], server.base_url, timeout_s, window
                    )
                except Exception:
                    outcomes[harness["id"]] = {"status": "error", "reason": traceback.format_exc()[-1500:]}
                log.info("結果: %s %s", harness["id"], outcomes[harness["id"]].get("reason"))
        finally:
            server.stop()
            engine_stats = server.stats()

    records = []
    for harness in harnesses:
        outcome = outcomes.get(harness["id"], {"status": "error", "reason": "実行されなかった"})
        record = RunRecord(
            run_id=f"{stamp}__{cfg.weights.id}__{cfg.server.id}__{harness['id']}",
            created_at=now.isoformat(timespec="seconds"),
            status="ok" if outcome["status"] == "ok" else "failed",
            weights_id=cfg.weights.id,
            base_model_id=cfg.weights.base_model.id,
            engine_id=cfg.server.engine.id,
            server_id=cfg.server.id,
            bench_id=BENCH_ID,
            host_id=cfg.host.id,
            production_paused=bool(cfg.pause_production),
            environment={
                "engine_commit": hostinfo.git_commit(cfg.server.engine.source_dir),
                "localbench_commit": hostinfo.git_commit(_REPO_ROOT),
                "harness_version": str(harness["install"]["version"]),
            },
            engine_stats=engine_stats,
            metrics=outcome,
            config=OmegaConf.to_container(cfg, resolve=True),
            error=None if outcome["status"] == "ok" else outcome.get("reason"),
            harness_id=harness["id"],
        )
        save_record(record, _REPO_ROOT / cfg.results_dir)
        records.append(record)
    return records
