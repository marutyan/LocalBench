"""できた動画を Google Drive の保存先フォルダへ rclone で送り、md5 で照合する。

保存先のフォルダ ID は公開リポジトリに書かず、emma の非公開ファイル（{"folder_id": "..."}）から読む。
rclone、remote、そのファイルのどれかが無いときは送らず、理由を記録に残す（ベンチの失敗にはしない）。
"""

from __future__ import annotations

import hashlib
import json
import subprocess
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from localbench.store.rclone import copyto_command, parse_hashsum

# subprocess.run と同じ呼び方をする関数。テストで差し替えるために受け取る
CommandRunner = Callable[..., subprocess.CompletedProcess]


def video_file_name(weights_id: str, tts_id: str) -> str:
    """Drive に置く動画のファイル名 `<重みID>_<TTS ID>.mp4`。"""
    return f"{weights_id}_{tts_id}.mp4"


def read_folder_id(path: Path) -> str | None:
    """非公開の設定ファイルから保存先のフォルダ ID を読む。ファイルが無い、または値が空なら None。"""
    if not path.is_file():
        return None
    folder_id = json.loads(path.read_text()).get("folder_id")
    return str(folder_id) if folder_id else None


def parse_listremotes(text: str) -> list[str]:
    """`rclone listremotes` の出力（各行 `name:`）から remote の名前を読む。"""
    return [line.strip().removesuffix(":") for line in text.splitlines() if line.strip()]


def skip_reason(
    *, rclone_exists: bool, remotes: Sequence[str] | None, remote: str, folder_id: str | None, config_path: Path
) -> str | None:
    """Drive へ送らない理由を返す。送れるなら None。remotes が None は一覧を取れなかったことを表す。"""
    if not rclone_exists:
        return "rclone が無い"
    if remotes is None:
        return "rclone の remote の一覧を取れなかった"
    if remote not in remotes:
        return f"rclone の remote {remote} が無い"
    if folder_id is None:
        return f"保存先フォルダの設定ファイルが無い: {config_path}"
    return None


def list_remotes(rclone: str, run: CommandRunner = subprocess.run) -> list[str] | None:
    """remote の名前の一覧を返す。rclone が失敗したら None。設定ファイルの中身は読まない。"""
    result = run([rclone, "listremotes"], capture_output=True, text=True)
    return parse_listremotes(result.stdout) if result.returncode == 0 else None


def md5_file(path: Path) -> str:
    """手元のファイルの md5（Google Drive が持つハッシュと同じ種類）。"""
    digest = hashlib.md5()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def upload_video(
    local_path: Path,
    file_name: str,
    *,
    rclone: str,
    remote: str,
    folder_id: str,
    log_path: Path,
    run: CommandRunner = subprocess.run,
) -> dict[str, Any]:
    """動画を保存先フォルダの直下へ file_name で送り、Drive 側の md5 が手元と一致するかを確かめる。

    同じ名前のファイルがあれば上書きする（上書き前の版は Drive の版の履歴に残る）。
    フォルダ ID はコマンドの引数にだけ使い、戻り値（記録に残る）には入れない。
    """
    folder_flag = ["--drive-root-folder-id", folder_id]
    destination = f"{remote}:{file_name}"
    with log_path.open("w") as log:
        sent = run([*copyto_command(rclone, str(local_path), destination), *folder_flag], stdout=log, stderr=log)
    if sent.returncode != 0:
        return {
            "file_name": file_name,
            "uploaded": False,
            "md5_match": None,
            "reason": f"rclone が失敗した（{log_path}）",
        }
    listed = run([rclone, "md5sum", *folder_flag, destination], capture_output=True, text=True)
    remote_md5 = parse_hashsum(listed.stdout).get(file_name) if listed.returncode == 0 else None
    match = remote_md5 == md5_file(local_path) if remote_md5 else None
    if match:
        reason = None
    else:
        reason = "Drive 側の md5 を取れなかった" if match is None else "Drive 側の md5 が手元と一致しない"
    return {"file_name": file_name, "uploaded": True, "md5_match": match, "reason": reason}
