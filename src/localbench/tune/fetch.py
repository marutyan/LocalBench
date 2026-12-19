"""conf/weights/*.yaml に従って重みと補助ファイル（ドラフタ・LoRA など）を /mnt/models へ取得する。"""

from __future__ import annotations

import hashlib
import logging
import shutil
import subprocess
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

log = logging.getLogger(__name__)


def sha256_file(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    """ファイルの sha256 を 16 進文字列で返す。大きい GGUF でもメモリを圧迫しないよう分割読み込みする。"""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def parse_aux_spec(spec: str) -> tuple[str, str]:
    """'<hf_repo>:<remote_path>' 形式の補助ファイル指定を分解する。"""
    if ":" not in spec:
        raise ValueError(f"aux 指定は <hf_repo>:<remote_path> 形式で渡す: {spec}")
    repo, remote_path = spec.split(":", 1)
    if not repo or not remote_path:
        raise ValueError(f"aux 指定の repo または path が空: {spec}")
    return repo, remote_path


def _download_to_flat_dir(repo: str, remote_paths: list[str], dest_dir: Path, hf_bin: str = "hf") -> list[Path]:
    """hf download で dest_dir へ取得し、サブディレクトリ内のファイルを直下へ移す。"""
    dest_dir.mkdir(parents=True, exist_ok=True)
    cmd = [hf_bin, "download", repo, *remote_paths, "--local-dir", str(dest_dir)]
    log.info("取得開始: %s", " ".join(cmd))
    subprocess.run(cmd, check=True)
    placed: list[Path] = []
    for rel in remote_paths:
        src = dest_dir / rel
        dst = dest_dir / Path(rel).name
        if src != dst and src.exists():
            shutil.move(str(src), str(dst))
            # 空になったサブディレクトリだけ掃除する
            parent = src.parent
            while parent != dest_dir:
                try:
                    parent.rmdir()
                except OSError:
                    break
                parent = parent.parent
        placed.append(dst)
    return placed


def _locate_remote_files(repo: str, filenames: list[str], hf_bin: str) -> list[str]:
    """weights.files の名前がリポジトリのサブディレクトリにある場合に備え、実パスを HF API から引く。"""
    import json
    import urllib.request

    url = f"https://huggingface.co/api/models/{repo}"
    with urllib.request.urlopen(url, timeout=20) as resp:
        siblings = json.loads(resp.read()).get("siblings", [])
    by_basename: dict[str, list[str]] = {}
    for entry in siblings:
        rfile = entry.get("rfilename", "")
        by_basename.setdefault(Path(rfile).name, []).append(rfile)
    resolved: list[str] = []
    for name in filenames:
        matches = by_basename.get(name, [])
        if not matches:
            raise FileNotFoundError(f"{repo} に {name} が見つからない")
        # 同じファイル名が複数ある場合は直下を優先し、無ければ短いパスを選ぶ
        matches.sort(key=lambda p: ("/" in p, len(p), p))
        resolved.append(matches[0])
    return resolved


def fetch_weights(
    repo_root: Path,
    weights_name: str,
    aux_specs: list[str] | None = None,
    host_name: str = "emma",
    hf_bin: str = "hf",
    verify_sha256: bool = True,
) -> Path:
    """weights と補助ファイルを <models_root>/<weights.id>/ へ取得し、先頭ファイルの sha256 を照合する。"""
    weights_path = repo_root / "conf" / "weights" / f"{weights_name}.yaml"
    host_path = repo_root / "conf" / "host" / f"{host_name}.yaml"
    wcfg: dict[str, Any] = OmegaConf.to_container(OmegaConf.load(weights_path), resolve=True)
    hcfg: dict[str, Any] = OmegaConf.to_container(OmegaConf.load(host_path), resolve=True)

    dest_dir = Path(hcfg["models_root"]) / wcfg["id"]
    files = list(wcfg["files"])
    missing = [name for name in files if not (dest_dir / name).exists()]
    if missing:
        repo = wcfg.get("hf_repo")
        if not repo:
            raise ValueError(f"{wcfg['id']} の hf_repo が未設定で、ローカルにも無い: {missing}")
        remote_paths = _locate_remote_files(repo, missing, hf_bin)
        _download_to_flat_dir(repo, remote_paths, dest_dir, hf_bin=hf_bin)
    else:
        log.info("本体ファイルは取得済み: %s", dest_dir)

    for spec in aux_specs or []:
        repo, remote_path = parse_aux_spec(spec)
        target = dest_dir / Path(remote_path).name
        if target.exists():
            log.info("補助ファイルは取得済み: %s", target)
            continue
        _download_to_flat_dir(repo, [remote_path], dest_dir, hf_bin=hf_bin)

    expected_sha = wcfg.get("sha256")
    if verify_sha256 and expected_sha:
        first_file = dest_dir / files[0]
        actual_sha = sha256_file(first_file)
        if actual_sha != expected_sha:
            raise RuntimeError(f"sha256 不一致: {first_file} expected={expected_sha} actual={actual_sha}")
        log.info("sha256 一致を確認: %s (%s)", first_file.name, actual_sha[:12])
    return dest_dir
