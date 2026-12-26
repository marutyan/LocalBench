"""1回の計測を実行する入口。本番停止 → エンジン起動 → ベンチ → 記録保存、の順に進める。

例: uv run localbench weights=gemma4_26b_a4b_it_mxfp4 server=gemma4_26b_a4b_it/llamacpp_mxfp4_np16 bench=speed
複数条件は Hydra の multirun で流す:
  uv run localbench -m server=generic/baseline_gpu0,gemma4_26b_a4b_it/llamacpp_mxfp4_np16
"""

from __future__ import annotations

import contextlib
import logging
import signal
import traceback
from datetime import datetime
from pathlib import Path

import hydra
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf

from localbench import REPO_ROOT, hostinfo, lock, preflight
from localbench.benches import build_bench
from localbench.engines import build_server
from localbench.production import ProductionPause
from localbench.records import RunRecord, save_record

log = logging.getLogger(__name__)


def _run_id(cfg: DictConfig, now: datetime) -> str:
    """日時、重み、推論サーバ設定から記録の ID を作る。結果のファイル名にも使う。"""
    parts = [now.strftime("%Y%m%dT%H%M%S"), cfg.weights.id, cfg.server.id]
    return "__".join(parts)


def run(cfg: DictConfig) -> RunRecord:
    """1回の計測を行い、記録を results/ へ保存して返す。計測中の例外は failed の記録として残す。"""
    now = datetime.now().astimezone()
    output_dir = Path(HydraConfig.get().runtime.output_dir)
    record = RunRecord(
        run_id=_run_id(cfg, now),
        created_at=now.isoformat(timespec="seconds"),
        status="failed",
        weights_id=cfg.weights.id,
        base_model_id=cfg.weights.base_model.id,
        engine_id=cfg.server.engine.id,
        server_id=cfg.server.id,
        bench_id=cfg.bench.id,
        host_id=cfg.host.id,
        production_paused=bool(cfg.pause_production),
        config=OmegaConf.to_container(cfg, resolve=True),
    )
    record.environment = {
        "gpus": hostinfo.gpu_inventory(),
        "engine_commit": hostinfo.git_commit(cfg.server.engine.source_dir),
        "localbench_commit": hostinfo.git_commit(REPO_ROOT),
    }
    # 計測中も止めない本番サービス（paperapp のベンチが使う PLaMo など）
    kept_services = list(cfg.bench.get("keep_services") or [])
    record.environment["kept_services"] = kept_services
    server_args = OmegaConf.to_container(cfg.server.args, resolve=True)
    pause = (
        ProductionPause(cfg.host.production_services, keep=kept_services)
        if cfg.pause_production
        else contextlib.nullcontext()
    )
    server = build_server(cfg.server, cfg.weights.path, output_dir / "llama-server.log")
    try:
        with lock.exclusive(cfg.host.lock_file), pause:
            preflight.check_gpus_free(str(cfg.server.cuda_visible_devices))
            try:
                server.start()
                record.metrics = build_bench(
                    cfg.bench, server_args, output_dir, engine_kind=str(cfg.server.engine.kind)
                ).run(server.base_url)
            finally:
                server.stop()
                record.engine_stats = server.stats()
        record.status = "ok"
    except Exception:
        record.error = traceback.format_exc()
        log.error("計測に失敗した:\n%s", record.error)
    path = save_record(record, REPO_ROOT / cfg.results_dir)
    log.info("結果を保存: %s (status=%s)", path, record.status)
    return record


@hydra.main(config_path=str(REPO_ROOT / "conf"), config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    """localbench の入口。設定を確かめてから計測し、失敗したら終了コード 1 で止める。"""
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, preflight.raise_on_signal)
    # 設定の誤りは本番サービスを止める前に、失敗の記録を残さずに止める
    preflight.check_server_fits_weights(cfg)
    preflight.check_kept_services_gpus(cfg)
    preflight.require_weights_files(cfg.weights)
    record = run(cfg)
    if record.status != "ok":
        raise SystemExit(1)
