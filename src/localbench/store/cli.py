"""重みの置き場を操作するコマンド localbench-models の入口。

例: uv run localbench-models status
    uv run localbench-models import gemma4-26b-a4b-it-mxfp4 ~/PrivateDev/models/gguf/.../gemma-4-26B-A4B-it-MXFP4.gguf
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

from hydra import compose, initialize_config_dir

from localbench import REPO_ROOT
from localbench.store import ops
from localbench.store.layout import WeightsFiles, local_paths
from localbench.store.rclone import RcloneError, RcloneRemote

# host と重みの設定を読む場所
_CONF_DIR = REPO_ROOT / "conf"


# localbench-models が使う設定。conf/host/<host>.yaml と conf/weights/*.yaml から作る
@dataclass(frozen=True)
class StoreSettings:
    models_root: Path
    gdrive_remote: str
    rclone_bin: str
    weights: list[WeightsFiles]


def load_settings(host: str, conf_dir: Path = _CONF_DIR) -> StoreSettings:
    """Hydra の compose で、host と全ての重みを計測と同じ合成規則で読む。"""
    weights = []
    with initialize_config_dir(config_dir=str(conf_dir.resolve()), version_base=None):
        for path in sorted((conf_dir / "weights").glob("*.yaml")):
            cfg = compose(config_name="config", overrides=[f"host={host}", f"weights={path.stem}"])
            weights.append(WeightsFiles(id=cfg.weights.id, files=tuple(cfg.weights.files), sha256=cfg.weights.sha256))
    return StoreSettings(
        models_root=Path(cfg.host.models_root),
        gdrive_remote=cfg.host.gdrive_remote,
        rclone_bin=str(Path(cfg.host.rclone_bin).expanduser()),
        weights=weights,
    )


def find_weights(settings: StoreSettings, weights_id: str) -> WeightsFiles:
    """重み ID から重みを引く。無ければ使える ID を示して止める。"""
    for weights in settings.weights:
        if weights.id == weights_id:
            return weights
    known = ", ".join(w.id for w in settings.weights)
    raise ops.StoreError(f"重み ID が無い: {weights_id}（あるもの: {known}）")


def _files_label(present: int, total: int) -> str:
    """ファイルがそろっているかの表示を作る。

    分割ファイルの一部だけがある状態を「あり」と見誤らないよう、数を出す。
    """
    if present == total:
        return "あり"
    return "なし" if present == 0 else f"一部 ({present}/{total})"


def status_table(statuses: list[ops.WeightsStatus]) -> str:
    """status の結果を Markdown の表にする。"""
    lines = ["| 重み ID | ローカル | Drive | サイズ | sha256 |", "|---|---|---|---|---|"]
    for s in statuses:
        size = "—" if s.size_bytes is None else f"{s.size_bytes / 1e9:.1f} GB"
        local = _files_label(s.local_files, s.total_files)
        remote = _files_label(s.remote_files, s.total_files)
        lines.append(f"| `{s.id}` | {local} | {remote} | {size} | {s.sha256} |")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """サブコマンドと引数を定義する。"""
    parser = argparse.ArgumentParser(
        prog="localbench-models",
        description="重みの置き場（ローカルの models_root と Google Drive）を確かめ、出し入れする。",
    )
    parser.add_argument("--host", default="emma", help="conf/host/ の設定名（既定: emma）")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("status", help="全ての重みについて、ローカルと Drive にあるか、サイズ、sha256 の一致を表で出す")
    pull = sub.add_parser("pull", help="Drive からローカルへ取得し、sha256 を照合する")
    pull.add_argument("weights_id")
    push = sub.add_parser("push", help="ローカルから Drive へ送り、Drive 側の sha256 がローカルと一致するか確かめる")
    push.add_argument("weights_id")
    imp = sub.add_parser("import", help="既存の場所にある重みをローカルの置き場へコピーする（元は消さない）")
    imp.add_argument("weights_id")
    imp.add_argument("source", type=Path, help="既存の重みファイルのパス（分割ファイルはどれか1つ）")
    evict = sub.add_parser("evict", help="Drive に同じ sha256 のファイルがあるときだけ、ローカルのコピーを消す")
    evict.add_argument("weights_id")
    evict.add_argument("--yes", action="store_true", help="実際に消す。付けなければ消す対象を表示するだけ")
    return parser


def run_command(args: argparse.Namespace, settings: StoreSettings, remote: ops.RemoteStore) -> None:
    """解析済みの引数に従ってサブコマンドを実行し、結果を表示する。"""
    root = settings.models_root
    if args.command == "status":
        print(status_table([ops.weights_status(w, root, remote) for w in settings.weights]))
        return
    weights = find_weights(settings, args.weights_id)
    if args.command == "pull":
        fetched = ops.pull(weights, root, remote)
        print(f"取得した: {len(fetched)} ファイル（既にあったものは取得していない）")
        # 取得した先頭ファイルは pull の中で照合済みなので、既にあった場合だけ読み直して照合する
        first = local_paths(root, weights)[0]
        sha = ops.SHA_MATCH if first in fetched and weights.sha256 else ops.check_first_file(weights, first)
        print(f"先頭ファイルの sha256: {sha}")
    elif args.command == "push":
        ops.push(weights, root, remote)
        print(f"送信し、Drive 側の sha256 がローカルと一致することを確かめた: {weights.id}")
    elif args.command == "import":
        copied = ops.import_files(weights, root, args.source.expanduser())
        print(f"コピーした: {len(copied)} ファイル（既にあったものはコピーしていない。元のファイルは残っている）")
    elif args.command == "evict":
        if not args.yes:
            targets = ops.evict_targets(weights, root)
            print("消す対象（--yes を付けると、Drive 側の sha256 を確かめてから消す）:")
            print("\n".join(f"  {p}" for p in targets) if targets else "  ローカルにファイルが無い")
            return
        removed = ops.evict(weights, root, remote)
        print("消した:\n" + "\n".join(f"  {p}" for p in removed))


def main(argv: list[str] | None = None) -> None:
    """引数を読み、rclone のリモートでサブコマンドを実行する。失敗したら理由を表示して終了コード 1 で止める。"""
    args = build_parser().parse_args(argv)
    settings = load_settings(args.host)
    remote = RcloneRemote(settings.rclone_bin, settings.gdrive_remote)
    try:
        run_command(args, settings, remote)
    except (ops.StoreError, RcloneError) as e:
        print(f"エラー: {e}", file=sys.stderr)
        raise SystemExit(1) from e
