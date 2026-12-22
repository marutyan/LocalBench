"""emma で計測を1つずつ順に動かすための排他ロック。

計測は GPU と本番サービスの停止を使うので、複数の担当（人、Claude、Antigravity）が同時に流すと互いの結果を壊す。
後から来た計測は、先の計測が終わるまで待つ。
"""

from __future__ import annotations

import fcntl
import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

log = logging.getLogger(__name__)


@contextmanager
def exclusive(path: str | Path) -> Iterator[None]:
    """path のロックを取れるまで待ち、with の間だけ持つ。プロセスが落ちれば OS が自動で外す。"""
    lock_path = Path(path).expanduser()
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.seek(0)
            log.warning("別の計測が実行中のため待つ（%s: %s）", lock_path, handle.read().strip())
            fcntl.flock(handle, fcntl.LOCK_EX)
        handle.seek(0)
        handle.truncate()
        handle.write(f"pid={os.getpid()}\n")
        handle.flush()
        yield
