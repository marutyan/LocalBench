"""重みの置き場の配置規則、rclone のコマンド、出し入れの手順を、rclone と Drive を偽物に替えて確かめる。"""

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from localbench.preflight import missing_weights_files
from localbench.store import ops
from localbench.store.cli import StoreSettings, build_parser, load_settings, run_command, status_table
from localbench.store.layout import WeightsFiles, local_paths, remote_file
from localbench.store.rclone import (
    RcloneError,
    RcloneRemote,
    copyto_command,
    hashsum_command,
    lsjson_command,
    parse_hashsum,
    parse_lsjson,
)

CONF = Path(__file__).resolve().parents[1] / "conf"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class DirRemote:
    """Drive の代わりに一時ディレクトリを <root>/<重み ID>/<ファイル> として使う偽物。"""

    def __init__(self, root: Path, broken_hash: set[str] = frozenset()):
        self.root = root
        self.broken_hash = broken_hash
        self.uploads: list[str] = []

    def list_sizes(self, weights_id):
        d = self.root / weights_id
        return {p.name: p.stat().st_size for p in d.iterdir()} if d.exists() else {}

    def sha256sums(self, weights_id):
        d = self.root / weights_id
        if not d.exists():
            return {}
        return {p.name: _sha(p.read_bytes()) for p in d.iterdir() if p.name not in self.broken_hash}

    def upload(self, local_path, weights_id, name):
        self.uploads.append(name)
        (self.root / weights_id).mkdir(parents=True, exist_ok=True)
        shutil.copyfile(local_path, self.root / weights_id / name)

    def download(self, weights_id, name, local_path):
        shutil.copyfile(self.root / weights_id / name, local_path)


@pytest.fixture
def dirs(tmp_path):
    local, remote = tmp_path / "models", tmp_path / "drive"
    local.mkdir()
    remote.mkdir()
    return local, DirRemote(remote)


def _put(root: Path, weights: WeightsFiles, contents: dict[str, bytes]) -> None:
    (root / weights.id).mkdir(parents=True, exist_ok=True)
    for name, data in contents.items():
        (root / weights.id / name).write_bytes(data)


SINGLE = WeightsFiles(id="m-q4", files=("m.gguf",), sha256=_sha(b"weights"))
SPLIT = WeightsFiles(id="big", files=("big-1.gguf", "big-2.gguf"), sha256=None)


def test_layout_and_rclone_commands_follow_placement_rule():
    assert local_paths(Path("/mnt/models"), SPLIT) == [
        Path("/mnt/models/big/big-1.gguf"),
        Path("/mnt/models/big/big-2.gguf"),
    ]
    assert remote_file("gdrive", "big", "big-1.gguf") == "gdrive:big/big-1.gguf"
    assert lsjson_command("rclone", "gdrive:big") == ["rclone", "lsjson", "--files-only", "gdrive:big"]
    assert hashsum_command("rclone", "gdrive:big") == ["rclone", "hashsum", "sha256", "gdrive:big"]
    assert copyto_command("rclone", "/a", "gdrive:big/a") == ["rclone", "copyto", "--progress", "/a", "gdrive:big/a"]


def test_parse_rclone_outputs_and_skip_files_without_hash():
    assert parse_lsjson(json.dumps([{"Name": "a.gguf", "Size": 10, "Path": "a.gguf"}])) == {"a.gguf": 10}
    text = "ABC123  a.gguf\n" + " " * 64 + "  b.gguf\n"
    assert parse_hashsum(text) == {"a.gguf": "abc123"}


def test_rclone_remote_treats_missing_directory_as_empty_and_raises_on_other_failures():
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        code = 3 if cmd[1] == "lsjson" else 1
        return subprocess.CompletedProcess(cmd, code, stdout="", stderr="boom")

    remote = RcloneRemote("/bin/rclone", "gdrive", run=fake_run)
    assert remote.list_sizes("big") == {}
    with pytest.raises(RcloneError):
        remote.sha256sums("big")
    with pytest.raises(RcloneError):
        remote.upload(Path("/x/big-1.gguf"), "big", "big-1.gguf")
    assert calls[-1] == ["/bin/rclone", "copyto", "--progress", "/x/big-1.gguf", "gdrive:big/big-1.gguf"]


def test_status_reports_location_size_and_sha(dirs):
    local, remote = dirs
    _put(local, SINGLE, {"m.gguf": b"weights"})
    _put(remote.root, SPLIT, {"big-1.gguf": b"1", "big-2.gguf": b"22"})
    _put(local, SPLIT, {"big-1.gguf": b"1"})
    single = ops.weights_status(SINGLE, local, remote)
    split = ops.weights_status(SPLIT, local, remote)
    assert (single.local_files, single.remote_files, single.size_bytes, single.sha256) == (1, 0, 7, ops.SHA_MATCH)
    assert (split.local_files, split.remote_files, split.size_bytes, split.sha256) == (1, 2, 3, ops.SHA_UNVERIFIED)
    table = status_table([single, split])
    assert "| `m-q4` | あり | なし | 0.0 GB | 一致 |" in table
    assert "| `big` | 一部 (1/2) | あり | 0.0 GB | 未確認 |" in table


def test_status_detects_sha_mismatch(dirs):
    local, remote = dirs
    _put(local, SINGLE, {"m.gguf": b"broken"})
    assert ops.weights_status(SINGLE, local, remote).sha256 == ops.SHA_MISMATCH


def test_pull_fetches_missing_files_and_verifies_first_file(dirs):
    local, remote = dirs
    _put(remote.root, SINGLE, {"m.gguf": b"weights"})
    assert ops.pull(SINGLE, local, remote) == [local / "m-q4" / "m.gguf"]
    assert (local / "m-q4" / "m.gguf").read_bytes() == b"weights"
    assert ops.pull(SINGLE, local, remote) == []


def test_pull_keeps_partial_file_when_sha_mismatches(dirs):
    local, remote = dirs
    _put(remote.root, SINGLE, {"m.gguf": b"corrupt"})
    with pytest.raises(ops.StoreError, match="sha256 が一致しない"):
        ops.pull(SINGLE, local, remote)
    assert not (local / "m-q4" / "m.gguf").exists()
    assert (local / "m-q4" / "m.gguf.partial").exists()


def test_pull_fails_when_drive_lacks_a_file(dirs):
    local, remote = dirs
    _put(remote.root, SPLIT, {"big-1.gguf": b"1"})
    with pytest.raises(ops.StoreError, match="big-2.gguf"):
        ops.pull(SPLIT, local, remote)


def test_import_copies_all_split_files_and_keeps_originals(tmp_path):
    src = tmp_path / "old" / "gguf"
    src.mkdir(parents=True)
    (src / "big-1.gguf").write_bytes(b"1")
    (src / "big-2.gguf").write_bytes(b"22")
    copied = ops.import_files(SPLIT, tmp_path / "models", src / "big-1.gguf")
    assert copied == local_paths(tmp_path / "models", SPLIT)
    assert [p.read_bytes() for p in copied] == [b"1", b"22"]
    assert (src / "big-1.gguf").exists() and (src / "big-2.gguf").exists()


def test_import_rejects_unknown_file_and_wrong_hash(tmp_path):
    (tmp_path / "other.gguf").write_bytes(b"weights")
    (tmp_path / "m.gguf").write_bytes(b"not the weights")
    with pytest.raises(ops.StoreError, match="files に無い"):
        ops.import_files(SINGLE, tmp_path / "models", tmp_path / "other.gguf")
    with pytest.raises(ops.StoreError, match="sha256 が一致しない"):
        ops.import_files(SINGLE, tmp_path / "models", tmp_path / "m.gguf")
    assert not (tmp_path / "models" / "m-q4" / "m.gguf").exists()


def test_push_uploads_and_checks_drive_hashes(dirs):
    local, remote = dirs
    _put(local, SPLIT, {"big-1.gguf": b"1", "big-2.gguf": b"22"})
    ops.push(SPLIT, local, remote)
    assert remote.list_sizes("big") == {"big-1.gguf": 1, "big-2.gguf": 2}
    remote.broken_hash = {"big-2.gguf"}
    with pytest.raises(ops.StoreError, match="big-2.gguf"):
        ops.push(SPLIT, local, remote)


def test_push_refuses_local_file_with_wrong_hash(dirs):
    local, remote = dirs
    _put(local, SINGLE, {"m.gguf": b"broken"})
    with pytest.raises(ops.StoreError, match="送らない"):
        ops.push(SINGLE, local, remote)
    assert remote.uploads == []


def test_evict_deletes_only_when_drive_has_same_hash(dirs):
    local, remote = dirs
    _put(local, SINGLE, {"m.gguf": b"weights"})
    with pytest.raises(ops.StoreError, match="消さない"):
        ops.evict(SINGLE, local, remote)
    _put(remote.root, SINGLE, {"m.gguf": b"different"})
    with pytest.raises(ops.StoreError, match="消さない"):
        ops.evict(SINGLE, local, remote)
    assert (local / "m-q4" / "m.gguf").exists()
    _put(remote.root, SINGLE, {"m.gguf": b"weights"})
    assert ops.evict(SINGLE, local, remote) == [local / "m-q4" / "m.gguf"]
    assert not (local / "m-q4").exists()


def test_evict_without_yes_only_lists_targets(dirs, capsys):
    local, remote = dirs
    _put(local, SINGLE, {"m.gguf": b"weights"})
    _put(remote.root, SINGLE, {"m.gguf": b"weights"})
    settings = StoreSettings(models_root=local, gdrive_remote="gdrive", rclone_bin="rclone", weights=[SINGLE])
    run_command(build_parser().parse_args(["evict", "m-q4"]), settings, remote)
    assert str(local / "m-q4" / "m.gguf") in capsys.readouterr().out
    assert (local / "m-q4" / "m.gguf").exists()


def test_load_settings_reads_host_and_all_weights():
    settings = load_settings("emma")
    assert settings.models_root == Path("/mnt/models")
    assert settings.gdrive_remote == "gdrive"
    assert not settings.rclone_bin.startswith("~")
    ids = {w.id: w for w in settings.weights}
    assert len(ids) == len(list((CONF / "weights").glob("*.yaml")))
    assert ids["qwen38-flash-next-ud-iq4_xs"].sha256 is None
    assert len(ids["qwen38-flash-next-ud-iq4_xs"].files) == 3


def test_weights_path_interpolation_resolves_to_placement_rule_after_compose():
    settings = load_settings("emma")
    with initialize_config_dir(config_dir=str(CONF), version_base=None):
        for path in sorted((CONF / "weights").glob("*.yaml")):
            cfg = compose(config_name="config", overrides=[f"weights={path.stem}"])
            resolved = OmegaConf.to_container(cfg, resolve=True)
            weights = next(w for w in settings.weights if w.id == cfg.weights.id)
            assert resolved["weights"]["path"] == str(local_paths(settings.models_root, weights)[0])
        overridden = compose(config_name="config", overrides=["weights.path=/old/place/x.gguf"])
        assert overridden.weights.path == "/old/place/x.gguf"


def test_missing_weights_files_checks_all_split_files(tmp_path):
    (tmp_path / "big-1.gguf").write_bytes(b"1")
    cfg = OmegaConf.create({"id": "big", "path": str(tmp_path / "big-1.gguf"), "files": ["big-1.gguf", "big-2.gguf"]})
    assert missing_weights_files(cfg) == [tmp_path / "big-2.gguf"]
    (tmp_path / "big-2.gguf").write_bytes(b"2")
    assert missing_weights_files(cfg) == []
