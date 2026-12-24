"""計測を始める前の事前確認と、終了シグナルで後始末を通す共通ハンドラ。

設定の不備と重みの欠落は本番サービスを止める前に、GPU の競合は止めた後、GPU を使い始める前に確かめる。
"""

from __future__ import annotations

from pathlib import Path

from omegaconf import DictConfig

from localbench import hostinfo


def raise_on_signal(signum: int, frame: object) -> None:
    """SIGTERM や ssh 切断（SIGHUP）でも finally を通して本番復帰・サーバ停止を行うため SystemExit を送出する。"""
    raise SystemExit(f"signal {signum}")


def check_gpus_free(cuda_visible_devices: str) -> None:
    """計測に使う GPU に他の計算プロセスが残っていないことを確かめる。残っていれば計測しない。"""
    busy = hostinfo.compute_processes_on(cuda_visible_devices.split(","))
    if busy:
        raise RuntimeError("計測に使うGPUが使用中: " + "; ".join(busy))


def check_server_fits_weights(cfg: DictConfig) -> None:
    """推論サーバ設定が対象とする重みかを確かめる。別のモデル向けに調整した設定で測るのを防ぐ。"""
    allowed = cfg.server.for_weights
    if allowed is not None and cfg.weights.id not in allowed:
        raise ValueError(f"推論サーバ設定 {cfg.server.id} は {list(allowed)} 向けで、{cfg.weights.id} には使えない")


def check_kept_services_gpus(cfg: DictConfig) -> None:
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


def require_weights_files(weights_cfg: DictConfig) -> None:
    """重みファイルが欠けている場合に、本番サービスを止める前で手順を示して終了する。"""
    missing = missing_weights_files(weights_cfg)
    if missing:
        raise SystemExit(
            "重みのファイルが無い: "
            + ", ".join(str(p) for p in missing)
            + f"\n先に `localbench-models pull {weights_cfg.id}` か"
            + f" `localbench-models import {weights_cfg.id} <既存ファイルのパス>` を実行する。"
        )
