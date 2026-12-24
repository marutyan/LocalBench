"""計測中に emma の本番サービス（systemd --user）を止め、終わったら必ず戻す。"""

from __future__ import annotations

import contextlib
import logging
import signal
import subprocess
from collections.abc import Callable, Iterator, Sequence
from types import TracebackType

log = logging.getLogger(__name__)

# subprocess.run と同じ呼び方をする関数。テストで差し替えるために受け取る
CommandRunner = Callable[..., subprocess.CompletedProcess]


# 停止と再開の途中で保留するシグナル。計測の CLI はこれらで SystemExit を送出するので、途中で割り込まれると
# 「止めたが戻す一覧に載っていない」サービスが生じうる。保留した分は区間の終わりに届く。
_DEFERRED_SIGNALS = {signal.SIGTERM, signal.SIGHUP}


@contextlib.contextmanager
def _signals_deferred() -> Iterator[None]:
    """with の間だけ SIGTERM と SIGHUP を保留する。抜けると保留していたシグナルが届く。"""
    previous = signal.pthread_sigmask(signal.SIG_BLOCK, _DEFERRED_SIGNALS)
    try:
        yield
    finally:
        signal.pthread_sigmask(signal.SIG_SETMASK, previous)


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
        """ユーザーの systemd に対して systemctl を実行し、結果を返す。"""
        return self._run(["systemctl", "--user", *args], capture_output=True, text=True)

    def __enter__(self) -> ProductionPause:
        # __enter__ の途中の例外では __exit__ が呼ばれないので、ここで止めた分を戻してから例外を伝える。
        # シグナルによる SystemExit も含めるため BaseException で受ける
        try:
            with _signals_deferred():
                self._stop_all()
        except BaseException:
            self._restart_logged()
            raise
        return self

    def _stop_all(self) -> None:
        """動いている対象サービスを順に止める。1つでも止められなければ例外を送出する。"""
        for service in self._services:
            if self._systemctl("is-active", "--quiet", service).returncode != 0:
                continue
            # stop を出す前に戻す一覧へ載せる。stop の途中で中断されても再開の対象から漏れない
            # （動いているサービスへの start は何もしないので、載せすぎても害は無い）
            self.stopped.append(service)
            result = self._systemctl("stop", service)
            if result.returncode != 0:
                # 一部だけ止めた状態で計測へ進まないよう、呼び出し元で止めた分を戻してから失敗させる
                raise RuntimeError(f"{service} を止められなかった: {result.stderr.strip()}")
            log.info("本番サービスを停止: %s", service)

    def _restart_logged(self) -> None:
        """止めた分を戻す。systemctl が失敗を返したサービスは、元の例外を隠さないよう、例外にせずログに残す。"""
        failed = self._restart()
        if failed:
            log.error("本番サービスを再開できなかった: %s", ", ".join(failed))

    def _restart(self) -> list[str]:
        """止めたサービスを逆順で起動し直し、起動できなかったサービスの名前を返す。"""
        failed = []
        # 再開の途中で割り込まれて一部が止まったまま残らないよう、シグナルを保留して最後まで流す
        with _signals_deferred():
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
