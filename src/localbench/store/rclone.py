"""rclone を subprocess で呼び、Google Drive 側の一覧、sha256、転送を行う。"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable
from pathlib import Path

from localbench.store.layout import remote_dir, remote_file

# subprocess.run と同じ呼び方をする関数。テストで差し替えるために受け取る
CommandRunner = Callable[..., subprocess.CompletedProcess]
# rclone の終了コード 3 は「ディレクトリが無い」。Drive にまだ置いていない重みとして扱う
_EXIT_DIRECTORY_NOT_FOUND = 3


# rclone の呼び出しに失敗したことを表す。localbench-models はこれを受けてエラーとして止まる
class RcloneError(RuntimeError):
    pass


def lsjson_command(rclone: str, target: str) -> list[str]:
    """target 直下のファイルの名前とサイズを JSON で出す rclone のコマンドを作る。"""
    return [rclone, "lsjson", "--files-only", target]


def hashsum_command(rclone: str, target: str) -> list[str]:
    """target 直下の各ファイルについて、リモートが持つ sha256 を出す rclone のコマンドを作る。"""
    return [rclone, "hashsum", "sha256", target]


def copyto_command(rclone: str, source: str, destination: str) -> list[str]:
    """1ファイルを source から destination へ、進み具合を表示しながら送る rclone のコマンドを作る。"""
    return [rclone, "copyto", "--progress", source, destination]


def parse_lsjson(text: str) -> dict[str, int]:
    """rclone lsjson の出力から、ファイル名からバイト数を引ける dict を作る。"""
    return {entry["Name"]: int(entry["Size"]) for entry in json.loads(text)}


def parse_hashsum(text: str) -> dict[str, str]:
    """rclone hashsum の出力（各行「ハッシュ  ファイル名」）から、ファイル名から sha256 を引ける dict を作る。

    リモートがハッシュを持たないファイルはハッシュ欄が空になるので、dict に入れない（照合できないものとして扱う）。
    """
    hashes = {}
    for line in text.splitlines():
        digest, sep, name = line.partition("  ")
        if sep and digest.strip() and name:
            hashes[name] = digest.strip().lower()
    return hashes


# rclone のリモート（emma では Google Drive の共有フォルダを根にした gdrive）を、配置規則に沿って操作する。
# localbench.store.ops.RemoteStore の実装で、テストでは同じ形の偽物に差し替える。
class RcloneRemote:
    def __init__(self, rclone: str, remote: str, run: CommandRunner = subprocess.run) -> None:
        self._rclone = rclone
        self._remote = remote
        self._run = run

    def _query(self, command: list[str]) -> str | None:
        """一覧とハッシュの取得用に rclone を実行し、標準出力を返す。

        ディレクトリが無ければ None を返し、それ以外の失敗はエラーにする。
        """
        result = self._run(command, capture_output=True, text=True)
        if result.returncode == _EXIT_DIRECTORY_NOT_FOUND:
            return None
        if result.returncode != 0:
            raise RcloneError(f"rclone が失敗した: {' '.join(command)}\n{result.stderr.strip()}")
        return result.stdout

    def _transfer(self, command: list[str]) -> None:
        """転送用に rclone を実行する。時間がかかるので、rclone の進み具合をそのまま端末へ出す。"""
        result = self._run(command)
        if result.returncode != 0:
            raise RcloneError(f"rclone が失敗した: {' '.join(command)}")

    def list_sizes(self, weights_id: str) -> dict[str, int]:
        out = self._query(lsjson_command(self._rclone, remote_dir(self._remote, weights_id)))
        return {} if out is None else parse_lsjson(out)

    def sha256sums(self, weights_id: str) -> dict[str, str]:
        out = self._query(hashsum_command(self._rclone, remote_dir(self._remote, weights_id)))
        return {} if out is None else parse_hashsum(out)

    def upload(self, local_path: Path, weights_id: str, name: str) -> None:
        self._transfer(copyto_command(self._rclone, str(local_path), remote_file(self._remote, weights_id, name)))

    def download(self, weights_id: str, name: str, local_path: Path) -> None:
        self._transfer(copyto_command(self._rclone, remote_file(self._remote, weights_id, name), str(local_path)))
