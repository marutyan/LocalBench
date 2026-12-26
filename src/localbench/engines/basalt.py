"""Basalt の推論サーバを起動し、モデルの読み込み完了まで待つ。"""

from __future__ import annotations

import logging
import os
import subprocess
import time
from collections.abc import Mapping
from typing import Any

import httpx

from localbench import hostinfo
from localbench.engines.llamacpp import LlamaCppServer

log = logging.getLogger(__name__)


def build_command(
    binary: str, model_path: str, host: str, port: int, args: Mapping[str, Any], python: str | None = None
) -> list[str]:
    command = [binary, "serve", model_path]
    if python:
        command.extend(["--python", python])
    command.extend(["--host", host, "--port", str(port)])
    for key, value in args.items():
        if value is None or value is False:
            continue
        command.append(f"--{key}")
        if value is not True:
            command.append(str(value))
    return command


class BasaltServer(LlamaCppServer):
    """ポート選択、停止処理、統計の取得は llama-server と共通。"""

    def command(self) -> list[str]:
        return build_command(
            self._engine["binary"], self._model_path, self._engine["host"], self._port, self._server["args"],
            python=self._engine.get("python"),
        )

    def start(self) -> None:
        env = {
            **os.environ,
            **{k: str(v) for k, v in self._engine.get("env", {}).items()},
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
        }
        if self._server.get("cuda_visible_devices") is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(self._server["cuda_visible_devices"])
        command = self.command()
        self._stats["command"] = command
        log.info("Basalt を起動: %s", " ".join(command))
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        with self._log_path.open("w") as log_file:
            started = time.monotonic()
            self._process = subprocess.Popen(command, env=env, stdout=log_file, stderr=subprocess.STDOUT)
        self._wait_until_ready(started, float(self._engine["startup_timeout_s"]))
        self._stats["load_s"] = round(time.monotonic() - started, 2)
        self._stats["gpu_memory_used_mib_after_load"] = hostinfo.gpu_memory_used_mib()

    def _wait_until_ready(self, started: float, timeout_s: float) -> None:
        assert self._process is not None
        while time.monotonic() - started < timeout_s:
            if self._process.poll() is not None:
                raise RuntimeError(
                    f"Basalt が起動中に終了した (code={self._process.returncode})。"
                    f"ログ: {self._log_path}\n{self._log_tail()}"
                )
            try:
                response = httpx.get(f"{self.base_url}/health", timeout=2)
                if response.status_code == 200:
                    data = response.json()
                    if isinstance(data, dict) and data.get("loaded") is True:
                        return
            except (httpx.TransportError, ValueError):
                pass
            time.sleep(1)
        raise TimeoutError(f"Basalt が {timeout_s} 秒以内に起動しなかった。ログ: {self._log_path}")
