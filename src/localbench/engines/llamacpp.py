"""llama.cpp の llama-server を子プロセスとして起動・停止する。"""

from __future__ import annotations

import logging
import os
import socket
import subprocess
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import httpx

from localbench import hostinfo

log = logging.getLogger(__name__)


def build_command(binary: str, model_path: str, host: str, port: int, args: Mapping[str, Any]) -> list[str]:
    """llama-server の起動コマンドを組み立てる。

    args は長いオプション名をキーに持つ。値が true ならフラグだけ、false または null なら指定しない。
    list / tuple は同じオプションを要素ごとに繰り返して渡す（--override-tensor や --lora など）。
    """
    command = [binary, "--model", model_path, "--host", host, "--port", str(port), "--no-webui"]
    for key, value in args.items():
        if value is None or value is False:
            continue
        if isinstance(value, (list, tuple)):
            for item in value:
                if item is None or item is False:
                    continue
                command.append(f"--{key}")
                if item is not True:
                    command.append(str(item))
            continue
        command.append(f"--{key}")
        if value is not True:
            command.append(str(value))
    return command


def free_port(host: str) -> int:
    """host で今空いている TCP ポートを OS に選ばせて返す。計測用サーバが本番や他のプロセスと衝突しないようにする。"""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return sock.getsockname()[1]


# 推論サーバ設定（エンジン + 起動オプション）から llama-server を起動し、/health が 200 を返すまで待つ。
# 読み込み時間とピークRSSも記録する。
class LlamaCppServer:
    def __init__(
        self,
        server_cfg: Mapping[str, Any],
        model_path: str,
        log_path: Path,
    ) -> None:
        self._server = server_cfg
        self._engine = server_cfg["engine"]
        self._model_path = model_path
        self._log_path = log_path
        self._process: subprocess.Popen | None = None
        self._stats: dict[str, Any] = {}
        # port が 0 なら空いているポートを選ぶ
        self._port = int(self._engine["port"]) or free_port(self._engine["host"])
        self.base_url = f"http://{self._engine['host']}:{self._port}"

    def command(self) -> list[str]:
        """この設定で起動する llama-server のコマンドを返す。dry-run の表示にも使う。"""
        return build_command(
            self._engine["binary"],
            self._model_path,
            self._engine["host"],
            self._port,
            self._server["args"],
        )

    def start(self) -> None:
        """llama-server を起動して受け付けられるまで待ち、読み込み時間と読み込み直後の VRAM を控える。"""
        env = {
            **os.environ,
            **{k: str(v) for k, v in self._engine.get("env", {}).items()},
            # nvidia-smi と同じ番号でGPUを選ぶ
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CUDA_VISIBLE_DEVICES": str(self._server["cuda_visible_devices"]),
        }
        command = self.command()
        self._stats["command"] = command
        log.info("llama-server を起動: %s", " ".join(command))
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        log_file = self._log_path.open("w")
        started = time.monotonic()
        self._process = subprocess.Popen(command, env=env, stdout=log_file, stderr=subprocess.STDOUT)
        self._wait_until_ready(started, float(self._engine["startup_timeout_s"]))
        self._stats["load_s"] = round(time.monotonic() - started, 2)
        self._stats["gpu_memory_used_mib_after_load"] = hostinfo.gpu_memory_used_mib()

    def _wait_until_ready(self, started: float, timeout_s: float) -> None:
        """/health が 200 を返すまで待つ。起動中に終了した場合と時間切れは、ログの場所を示して例外にする。"""
        while time.monotonic() - started < timeout_s:
            assert self._process is not None
            if self._process.poll() is not None:
                raise RuntimeError(
                    f"llama-server が起動中に終了した (code={self._process.returncode})。"
                    f"ログ: {self._log_path}\n{self._log_tail()}"
                )
            try:
                if httpx.get(f"{self.base_url}/health", timeout=2).status_code == 200:
                    return
            except httpx.TransportError:
                pass
            time.sleep(1)
        raise TimeoutError(f"llama-server が {timeout_s} 秒以内に起動しなかった。ログ: {self._log_path}")

    def _log_tail(self, lines: int = 20) -> str:
        """起動に失敗した原因を例外に載せるため、ログの末尾を返す。"""
        return "\n".join(self._log_path.read_text(errors="replace").splitlines()[-lines:])

    def _peak_rss_mib(self) -> int | None:
        """これまでの最大常駐メモリ（MiB）を返す。読めない環境では None。

        Linux の VmHWM はプロセス開始からの最大値で、CPU 側へ逃がした重みの量の目安になる。
        """
        assert self._process is not None
        status = Path(f"/proc/{self._process.pid}/status")
        if not status.exists():
            return None
        for line in status.read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1]) // 1024
        return None

    def is_running(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def stop(self) -> None:
        """ピーク RSS を控えてから止める。60秒で終わらなければ強制終了する。"""
        if self._process is None or self._process.poll() is not None:
            return
        self._stats["peak_rss_mib"] = self._peak_rss_mib()
        self._process.terminate()
        try:
            self._process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()

    def stats(self) -> dict[str, Any]:
        """起動コマンド、読み込み時間、VRAM、ピーク RSS のうち、これまでに控えた値の写しを返す。"""
        return dict(self._stats)
