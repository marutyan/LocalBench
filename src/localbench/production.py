"""計測中に emma の本番サービス（systemd --user）を止め、終わったら必ず戻す。"""

from __future__ import annotations

import logging
import subprocess
from collections.abc import Callable, Sequence
from types import TracebackType

log = logging.getLogger(__name__)

# subprocess.run と同じ呼び方をする関数。テストで差し替えるために受け取る
CommandRunner = Callable[..., subprocess.CompletedProcess]


# with 文の間だけ本番サービスを止める。止める前に動いていたものだけを、止めた逆順で起動し直す。
# 計測が例外で終わっても __exit__ で戻すので、本番が止まったまま残らない。
# keep に挙げたサービスは止めない（paperapp のベンチが本番の PLaMo を使うときなど）。
class ProductionPause:
    def __init__(
        self,
        services: Sequence[str],
        run: CommandRunner = subprocess.run,
        keep: Sequence[str] = (),
    ) -> None:
        unknown = set(keep) - set(services)
        if unknown:
            # 名前の書き間違いで「残したつもりのサービス」が無いまま計測しないよう、先に止める
            raise ValueError(f"keep に本番サービスでない名前がある: {sorted(unknown)}")
        self._services = [s for s in services if s not in keep]
        self._run = run
        self.stopped: list[str] = []

    def _systemctl(self, *args: str) -> subprocess.CompletedProcess:
        return self._run(["systemctl", "--user", *args], capture_output=True, text=True)

    def __enter__(self) -> ProductionPause:
        for service in self._services:
            if self._systemctl("is-active", "--quiet", service).returncode != 0:
                continue
            result = self._systemctl("stop", service)
            if result.returncode != 0:
                # 一部だけ止めた状態で計測へ進まないよう、止めた分を戻してから失敗させる
                self._restart()
                raise RuntimeError(f"{service} を止められなかった: {result.stderr.strip()}")
            self.stopped.append(service)
            log.info("本番サービスを停止: %s", service)
        return self

    def _restart(self) -> list[str]:
        failed = []
        for service in reversed(self.stopped):
            if self._systemctl("start", service).returncode == 0:
                log.info("本番サービスを再開: %s", service)
            else:
                failed.append(service)
        self.stopped = []
        return failed

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        failed = self._restart()
        if failed:
            message = f"本番サービスを再開できなかった: {', '.join(failed)}"
            log.error(message)
            # 計測自体の例外を隠さないため、元の例外がないときだけ送出する
            if exc is None:
                raise RuntimeError(message)
