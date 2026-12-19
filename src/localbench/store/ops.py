"""重みの状態の確認と、ローカル（/mnt/models）と Drive の間の出し入れ。localbench-models の各サブコマンドの中身。"""

from __future__ import annotations

import hashlib
import shutil
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from localbench.store.layout import WeightsFiles, local_dir, local_paths

# sha256 の照合結果の表示。期待値が null なら照合を省いて「未確認」とする
SHA_MATCH = "一致"
SHA_MISMATCH = "不一致"
SHA_UNVERIFIED = "未確認"
SHA_ABSENT = "—"
# 転送やコピーの途中のファイルに付ける接尾辞。照合が済んでから本来の名前へ変えるので、途中のファイルを計測に使わない
PARTIAL_SUFFIX = ".partial"
_HASH_CHUNK_BYTES = 8 * 1024 * 1024


# 置き場の操作が前提を満たさず止めたことを表す。メッセージは利用者にそのまま見せる
class StoreError(RuntimeError):
    pass


# Drive 側の置き場の操作。配置規則 <リモート>:<重み ID>/<ファイル> は実装側が持つ。
# 本番は RcloneRemote、テストではディレクトリを使う偽物で差し替える。
class RemoteStore(Protocol):
    def list_sizes(self, weights_id: str) -> dict[str, int]:
        """重み ID のディレクトリにあるファイル名とバイト数を返す。ディレクトリが無ければ空。"""
        ...

    def sha256sums(self, weights_id: str) -> dict[str, str]:
        """重み ID のディレクトリにあるファイル名と、リモートが持つ sha256 を返す。ハッシュが無いファイルは含めない。"""
        ...

    def upload(self, local_path: Path, weights_id: str, name: str) -> None:
        """ローカルの1ファイルを、重み ID のディレクトリへ name として送る。"""
        ...

    def download(self, weights_id: str, name: str, local_path: Path) -> None:
        """重み ID のディレクトリの name を、ローカルの local_path へ取得する。"""
        ...


# status の1行分。ファイル数は weights の files のうち、それぞれの置き場にあるものの数
@dataclass(frozen=True)
class WeightsStatus:
    id: str
    total_files: int
    local_files: int
    remote_files: int
    # ローカルにすべてそろっていればローカルの合計、なければ Drive にそろっていれば Drive の合計。どちらも無ければ None
    size_bytes: int | None
    sha256: str


def sha256_file(path: Path) -> str:
    """ファイルの sha256 を16進の小文字で返す。重みは数十 GB あるので少しずつ読む。"""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(_HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def check_first_file(weights: WeightsFiles, path: Path) -> str:
    """先頭ファイルを weights の sha256 と照合し、表示用の結果を返す。"""
    if not path.exists():
        return SHA_ABSENT
    if weights.sha256 is None:
        return SHA_UNVERIFIED
    return SHA_MATCH if sha256_file(path) == weights.sha256.lower() else SHA_MISMATCH


def weights_status(weights: WeightsFiles, models_root: Path, remote: RemoteStore) -> WeightsStatus:
    """重み1つについて、ローカルと Drive にファイルがそろっているか、サイズ、先頭ファイルの sha256 を調べる。"""
    paths = local_paths(models_root, weights)
    present = [p for p in paths if p.exists()]
    remote_sizes = remote.list_sizes(weights.id)
    remote_present = [name for name in weights.files if name in remote_sizes]
    size = None
    if len(present) == len(paths):
        size = sum(p.stat().st_size for p in present)
    elif len(remote_present) == len(weights.files):
        size = sum(remote_sizes[name] for name in remote_present)
    return WeightsStatus(
        id=weights.id,
        total_files=len(weights.files),
        local_files=len(present),
        remote_files=len(remote_present),
        size_bytes=size,
        sha256=check_first_file(weights, paths[0]),
    )


def _place(destination: Path, write_partial: Callable[[Path], None], expected_sha256: str | None) -> None:
    # 途中のファイルを .partial に書き、期待値があれば照合してから本来の名前へ変える。
    # 不一致なら .partial を残して止める（原因を調べられるよう、消さない）
    partial = destination.with_name(destination.name + PARTIAL_SUFFIX)
    write_partial(partial)
    if expected_sha256 is not None:
        actual = sha256_file(partial)
        if actual != expected_sha256.lower():
            raise StoreError(
                f"sha256 が一致しない: {partial}\n  期待値: {expected_sha256}\n  実際:   {actual}\n"
                "ファイルは本来の名前に変えずに残した。"
            )
    partial.rename(destination)


def _expected_for(weights: WeightsFiles, index: int) -> str | None:
    # weights の sha256 は先頭ファイルの値なので、2つ目以降の分割ファイルは照合しない
    return weights.sha256 if index == 0 else None


def pull(weights: WeightsFiles, models_root: Path, remote: RemoteStore) -> list[Path]:
    """Drive からローカルへ、まだ無いファイルを取得し、先頭ファイルは sha256 を照合する。取得したパスを返す。"""
    remote_sizes = remote.list_sizes(weights.id)
    missing = [name for name in weights.files if name not in remote_sizes]
    if missing:
        raise StoreError(f"Drive に無いファイルがある: {weights.id}: {', '.join(missing)}")
    local_dir(models_root, weights).mkdir(parents=True, exist_ok=True)
    fetched = []
    for index, (name, path) in enumerate(zip(weights.files, local_paths(models_root, weights), strict=True)):
        if path.exists():
            continue
        _place(
            path, lambda partial, name=name: remote.download(weights.id, name, partial), _expected_for(weights, index)
        )
        fetched.append(path)
    return fetched


def import_files(weights: WeightsFiles, models_root: Path, source: Path) -> list[Path]:
    """既存の場所にある重みを、ローカルの置き場へコピーする。元のファイルは消さない。コピーしたパスを返す。

    source は weights の files のどれか1つのパスで、分割ファイルの残りは同じディレクトリから探す。
    """
    if not source.is_file():
        raise StoreError(f"ファイルが無い: {source}")
    if source.name not in weights.files:
        raise StoreError(f"{source.name} は {weights.id} の files に無い: {', '.join(weights.files)}")
    sources = [source.parent / name for name in weights.files]
    missing = [str(s) for s in sources if not s.is_file()]
    if missing:
        raise StoreError(f"分割ファイルの一部が無い: {', '.join(missing)}")
    local_dir(models_root, weights).mkdir(parents=True, exist_ok=True)
    copied = []
    for index, (src, path) in enumerate(zip(sources, local_paths(models_root, weights), strict=True)):
        if path.exists():
            continue
        _place(path, lambda partial, src=src: shutil.copyfile(src, partial), _expected_for(weights, index))
        copied.append(path)
    return copied


def push(weights: WeightsFiles, models_root: Path, remote: RemoteStore) -> None:
    """ローカルから Drive へ送り、Drive 側の sha256 がローカルと一致することを確かめる。"""
    paths = local_paths(models_root, weights)
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise StoreError(f"ローカルに無いファイルがある: {', '.join(missing)}")
    local_hashes = {name: sha256_file(path) for name, path in zip(weights.files, paths, strict=True)}
    # 壊れたファイルを Drive へ広げないよう、期待値のある先頭ファイルは送る前に照合する
    expected = weights.sha256
    if expected is not None and local_hashes[weights.files[0]] != expected.lower():
        raise StoreError(f"ローカルの先頭ファイルの sha256 が期待値と一致しないので送らない: {paths[0]}")
    for name, path in zip(weights.files, paths, strict=True):
        remote.upload(path, weights.id, name)
    remote_hashes = remote.sha256sums(weights.id)
    mismatched = [name for name, digest in local_hashes.items() if remote_hashes.get(name) != digest]
    if mismatched:
        raise StoreError(
            f"送信後の Drive 側の sha256 がローカルと一致しない、または取得できない: {', '.join(mismatched)}"
        )


def evict_targets(weights: WeightsFiles, models_root: Path) -> list[Path]:
    """evict で消す対象（ローカルにあるファイル）を返す。"""
    return [p for p in local_paths(models_root, weights) if p.exists()]


def evict(weights: WeightsFiles, models_root: Path, remote: RemoteStore) -> list[Path]:
    """Drive 側に同じ sha256 のファイルがあると確かめられたときだけ、ローカルのコピーを消す。消したパスを返す。"""
    targets = evict_targets(weights, models_root)
    if not targets:
        raise StoreError(f"ローカルに {weights.id} のファイルが無い")
    remote_hashes = remote.sha256sums(weights.id)
    unconfirmed = [p.name for p in targets if remote_hashes.get(p.name) != sha256_file(p)]
    if unconfirmed:
        raise StoreError(
            f"Drive 側に同じ sha256 のファイルを確認できないので消さない: {', '.join(unconfirmed)}\n"
            f"先に localbench-models push {weights.id} を実行する。"
        )
    for path in targets:
        path.unlink()
    directory = local_dir(models_root, weights)
    if not any(directory.iterdir()):
        directory.rmdir()
    return targets
