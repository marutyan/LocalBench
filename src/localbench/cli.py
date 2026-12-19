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

from localbench import hostinfo, lock
from localbench.benches import build_bench
from localbench.engines import build_server
from localbench.production import ProductionPause
from localbench.records import RunRecord, save_record

log = logging.getLogger(__name__)
_REPO_ROOT = Path(__file__).resolve().parents[2]


def _raise_on_signal(signum: int, frame: object) -> None:
    # SIGTERM や ssh 切断(SIGHUP)でも finally を通し、本番サービスの再開とエンジンの停止を確実に行う
    raise SystemExit(f"signal {signum}")


def _run_id(cfg: DictConfig, now: datetime) -> str:
    parts = [now.strftime("%Y%m%dT%H%M%S"), cfg.weights.id, cfg.server.id]
    return "__".join(parts)


def _check_gpus_free(cuda_visible_devices: str) -> None:
    """計測に使うGPUに他の計算プロセスが残っていないことを確かめる。残っていれば計測しない。"""
    busy = hostinfo.compute_processes_on(cuda_visible_devices.split(","))
    if busy:
        raise RuntimeError("計測に使うGPUが使用中: " + "; ".join(busy))


def _check_server_fits_weights(cfg: DictConfig) -> None:
    """推論サーバ設定が対象とする重みかを確かめる。別のモデル向けに調整した設定で測るのを防ぐ。"""
    allowed = cfg.server.for_weights
    if allowed is not None and cfg.weights.id not in allowed:
        raise ValueError(f"推論サーバ設定 {cfg.server.id} は {list(allowed)} 向けで、{cfg.weights.id} には使えない")


def _check_kept_services_gpus(cfg: DictConfig) -> None:
    """ベンチが止めずに残す本番サービスと、推論サーバ設定が同じ GPU を使わないことを確かめる。

    残したサービスの GPU は host.production_service_gpus で引く。重なると計測と本番が互いの VRAM と速度を奪う。
    """
    service_gpus = cfg.host.get("production_service_gpus") or {}
    server_gpus = set(str(cfg.server.cuda_visible_devices).split(","))
    for service in cfg.bench.get("keep_services") or []:
        if service not in service_gpus:
            raise ValueError(f"止めずに残す {service} の GPU が host.production_service_gpus に無い")
        shared = server_gpus & {str(g) for g in service_gpus[service]}
        if shared:
            raise ValueError(
                f"推論サーバ設定 {cfg.server.id} の GPU {sorted(shared)} は、止めずに残す {service} が使っている"
            )


def missing_weights_files(weights_cfg: DictConfig) -> list[Path]:
    """weights.path（先頭ファイル）と同じディレクトリにあるはずの files のうち、存在しないものを返す。"""
    directory = Path(weights_cfg.path).parent
    return [directory / name for name in weights_cfg.files if not (directory / name).exists()]


def _require_weights_files(weights_cfg: DictConfig) -> None:
    # 重みが無いまま本番を止めて計測を始めないよう、計測の前に止める。失敗の記録も残さない
    missing = missing_weights_files(weights_cfg)
    if missing:
        raise SystemExit(
            "重みのファイルが無い: "
            + ", ".join(str(p) for p in missing)
            + f"\n先に `localbench-models pull {weights_cfg.id}` か"
            + f" `localbench-models import {weights_cfg.id} <既存ファイルのパス>` を実行する。"
        )


def run(cfg: DictConfig) -> RunRecord:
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
        "localbench_commit": hostinfo.git_commit(_REPO_ROOT),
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
            _check_gpus_free(str(cfg.server.cuda_visible_devices))
            try:
                server.start()
                record.metrics = build_bench(cfg.bench, server_args, output_dir).run(server.base_url)
            finally:
                server.stop()
                record.engine_stats = server.stats()
        record.status = "ok"
    except Exception:
        record.error = traceback.format_exc()
        log.error("計測に失敗した:\n%s", record.error)
    path = save_record(record, _REPO_ROOT / cfg.results_dir)
    log.info("結果を保存: %s (status=%s)", path, record.status)
    return record


@hydra.main(config_path=str(_REPO_ROOT / "conf"), config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, _raise_on_signal)
    # 設定の誤りは本番サービスを止める前に、失敗の記録を残さずに止める
    _check_server_fits_weights(cfg)
    _check_kept_services_gpus(cfg)
    _require_weights_files(cfg.weights)
    record = run(cfg)
    if record.status != "ok":
        raise SystemExit(1)
