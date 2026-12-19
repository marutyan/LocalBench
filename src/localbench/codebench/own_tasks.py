"""過去の git 変更から Harbor v0.30.0 形式の自前課題を生成する。

対象リポジトリは private を想定するため、生成物は LocalBench の外へ書き出す。
コマンド `localbench-own-tasks` の入口もこの module が担う。
"""

from __future__ import annotations

import argparse
import io
import json
import math
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

# Harbor v0.30.0 の task.toml 形式版とパッケージ組織名。
HARBOR_SCHEMA_VERSION = "1.4"
HARBOR_TASK_ORG = "localbench"

# 仕様 YAML で省略したときに補う環境・時間制限の既定値。
DEFAULT_DOCKER_BASE = "python:3.12-slim"
DEFAULT_WORKDIR = "/workspace"
DEFAULT_AGENT_TIMEOUT_SEC = 1800.0
DEFAULT_VERIFIER_TIMEOUT_SEC = 600.0
DEFAULT_BUILD_TIMEOUT_SEC = 600.0
DEFAULT_CPUS: int = 2
DEFAULT_MEMORY_MB: int = 4096
DEFAULT_NETWORK_MODE = "public"

# 本生成器が許可する [environment].network_mode の値（allowlist は allowed_hosts が別途要るため対象外）。
_VALID_NETWORK_MODES = frozenset({"public", "no-network"})

# 課題 ID の制約。英小文字・数字・ハイフンのみとし、先頭を英数字にして Harbor のパッケージ名規則も満たす。
_TASK_ID_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")

# 候補探索でテスト格納ディレクトリとみなす階層名。
_TEST_DIR_NAMES = frozenset({"test", "tests", "__tests__"})

# pytest のテスト収集と設定に影響するファイル名。採点時にテストディレクトリの外にあるこれらを
# solution_commit の版へ戻し、エージェントが設定や conftest を書き換えて合格するのを防ぐ。
_TEST_CONFIG_NAMES = ("conftest.py", "pytest.ini", ".pytest.ini", "tox.ini", "setup.cfg", "pyproject.toml")

# 候補探索でディレクトリ名に関わらずテストファイルとみなす命名パターン。
_TEST_FILE_RES = (
    re.compile(r"^test_.+\.py$"),
    re.compile(r"^.+_test\.py$"),
    re.compile(r"^.+\.(?:test|spec)\.(?:[cm]?[jt]sx?)$"),
    re.compile(r"^.+_test\.(?:go|rs)$"),
    re.compile(r"^.+_spec\.rb$"),
    re.compile(r"^.+Test\.java$"),
)

# 仕様 YAML の 1 課題で受け付けるキー。誤記を黙って見逃さないよう検証に使う。
_SPEC_KEYS = frozenset(
    {
        "id",
        "repo",
        "base_commit",
        "solution_commit",
        "instruction",
        "test_files",
        "test_command",
        "docker_base",
        "setup",
        "workdir",
        "agent_timeout_sec",
        "verifier_timeout_sec",
        "build_timeout_sec",
        "cpus",
        "memory_mb",
        "network_mode",
    }
)


class OwnTaskError(RuntimeError):
    """自前課題の仕様不備、git 操作失敗、出力先衝突など、処理を止めるべき誤りを表す。"""


@dataclass(frozen=True)
class TaskSpec:
    """Harbor 形式の自前課題 1 件を生成するための検証済み仕様。"""

    id: str
    repo: Path
    base_commit: str
    solution_commit: str
    instruction: str
    test_files: tuple[str, ...]
    test_command: str
    docker_base: str = DEFAULT_DOCKER_BASE
    setup: tuple[str, ...] = ()
    workdir: str = DEFAULT_WORKDIR
    agent_timeout_sec: float = DEFAULT_AGENT_TIMEOUT_SEC
    verifier_timeout_sec: float = DEFAULT_VERIFIER_TIMEOUT_SEC
    build_timeout_sec: float = DEFAULT_BUILD_TIMEOUT_SEC
    cpus: int | float = DEFAULT_CPUS
    memory_mb: int = DEFAULT_MEMORY_MB
    network_mode: str = DEFAULT_NETWORK_MODE


@dataclass(frozen=True)
class Candidate:
    """リポジトリ履歴から抽出した自前課題の候補 1 件。"""

    id: str
    repo: Path
    base_commit: str
    solution_commit: str
    is_merge: bool
    subject: str
    committed_at: str
    test_files: tuple[str, ...]
    changed_files: tuple[str, ...]


def _toml_str(value: str) -> str:
    """文字列を TOML の基本文字列リテラルへ安全に整形する。"""
    return json.dumps(value, ensure_ascii=False)


def _require_non_empty_str(raw: Mapping[str, Any], key: str) -> str:
    """必須の文字列項目を取り出し、空や型違いならエラーにする。"""
    value = raw.get(key)
    if not isinstance(value, str) or not value.strip():
        raise OwnTaskError(f"仕様の `{key}` は空でない文字列が必要")
    return value


def _require_single_line_token(value: str, key: str) -> str:
    """改行や空白を含んではならない識別子（commit ref やイメージ名など）を検証する。"""
    stripped = value.strip()
    if not stripped or any(ch.isspace() for ch in stripped):
        raise OwnTaskError(f"仕様の `{key}` に空白や改行は入れられない: {value!r}")
    return stripped


def _parse_positive_number(value: Any, key: str) -> float:
    """正の有限数を受け取り float へそろえる（bool は int の派生なので明示的に弾く）。"""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise OwnTaskError(f"仕様の `{key}` は数値が必要: {value!r}")
    num = float(value)
    if not math.isfinite(num) or num <= 0:
        raise OwnTaskError(f"仕様の `{key}` は正の有限数が必要: {value!r}")
    return num


def _parse_cpus(value: Any) -> int | float:
    """CPU 数を検証し、整数値は int へ正規化する（Harbor の TaskConfig と合わせる）。"""
    num = _parse_positive_number(value, "cpus")
    return int(num) if num.is_integer() else num


def _parse_positive_int(value: Any, key: str) -> int:
    """正の整数を検証する（bool や小数は弾く）。"""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise OwnTaskError(f"仕様の `{key}` は正の整数が必要: {value!r}")
    return value


def _normalize_repo_relpath(raw_path: Any, *, field: str) -> str:
    """リポジトリ内の相対 POSIX パスを正規化し、ディレクトリ脱出や不正パスを拒否する。"""
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise OwnTaskError(f"`{field}` のパスは空でない文字列が必要: {raw_path!r}")
    if "\n" in raw_path or "\r" in raw_path or "\x00" in raw_path or "\\" in raw_path:
        raise OwnTaskError(f"`{field}` に不正な文字が含まれる: {raw_path!r}")
    posix = PurePosixPath(raw_path)
    if posix.is_absolute():
        raise OwnTaskError(f"`{field}` はリポジトリ起点の相対パスで指定する: {raw_path!r}")
    parts = [part for part in posix.parts if part != "."]
    if not parts or any(part == ".." for part in parts):
        raise OwnTaskError(f"`{field}` に `..` や空パスは使えない: {raw_path!r}")
    if ".git" in parts:
        raise OwnTaskError(f"`{field}` に `.git` 配下は指定できない: {raw_path!r}")
    return PurePosixPath(*parts).as_posix()


def _normalize_workdir(raw_workdir: Any) -> str:
    """コンテナ内の作業ディレクトリを絶対 POSIX パスとして検証・正規化する。"""
    if not isinstance(raw_workdir, str) or not raw_workdir.strip():
        raise OwnTaskError("仕様の `workdir` は空でない絶対パスが必要")
    if any(ch.isspace() for ch in raw_workdir) or "\x00" in raw_workdir or "\\" in raw_workdir:
        raise OwnTaskError(f"仕様の `workdir` に空白・改行・バックスラッシュは使えない: {raw_workdir!r}")
    if not raw_workdir.startswith("/"):
        raise OwnTaskError(f"仕様の `workdir` は `/` で始まる絶対パスが必要: {raw_workdir!r}")
    posix = PurePosixPath(raw_workdir)
    if any(part == ".." for part in posix.parts):
        raise OwnTaskError(f"仕様の `workdir` に `..` は使えない: {raw_workdir!r}")
    normalized = posix.as_posix()
    if normalized == "/":
        raise OwnTaskError("仕様の `workdir` にルート `/` 自体は指定できない")
    return normalized


def _parse_setup_commands(raw_setup: Any) -> tuple[str, ...]:
    """Dockerfile の RUN に並べる依存導入コマンド列を検証する。"""
    if raw_setup is None:
        return ()
    if not isinstance(raw_setup, list):
        raise OwnTaskError("仕様の `setup` はコマンド文字列のリストが必要")
    commands: list[str] = []
    for item in raw_setup:
        if not isinstance(item, str):
            raise OwnTaskError(f"仕様の `setup` の各要素は文字列が必要: {item!r}")
        cleaned = item.strip("\n").strip()
        if not cleaned:
            raise OwnTaskError("仕様の `setup` に空のコマンドは入れられない")
        if "\n" in cleaned or "\r" in cleaned:
            raise OwnTaskError("仕様の `setup` の各項目は 1 行のコマンドで書く（複数コマンドは要素を分ける）")
        commands.append(cleaned)
    return tuple(commands)


def parse_task_spec(raw: Mapping[str, Any], *, base_dir: Path | None = None) -> TaskSpec:
    """辞書形式の課題仕様 1 件を検証して TaskSpec を組み立てる。"""
    if not isinstance(raw, Mapping):
        raise OwnTaskError("課題の仕様はマッピング（辞書）形式が必要")
    unknown = sorted(set(raw.keys()) - _SPEC_KEYS)
    if unknown:
        raise OwnTaskError(f"仕様に未知の項目がある: {', '.join(unknown)}")

    task_id = _require_non_empty_str(raw, "id").strip()
    if not _TASK_ID_RE.fullmatch(task_id):
        raise OwnTaskError(f"仕様の `id` は英小文字・数字・ハイフン（先頭は英数字）のみ: {task_id!r}")

    repo_raw = raw.get("repo")
    if isinstance(repo_raw, Path):
        repo_path = repo_raw.expanduser()
    elif isinstance(repo_raw, str) and repo_raw.strip():
        repo_path = Path(repo_raw.strip()).expanduser()
    else:
        raise OwnTaskError("仕様の `repo` はローカルの git リポジトリのパスが必要")
    if not repo_path.is_absolute() and base_dir is not None:
        repo_path = (base_dir / repo_path).resolve()

    base_commit = _require_single_line_token(_require_non_empty_str(raw, "base_commit"), "base_commit")
    solution_commit = _require_single_line_token(_require_non_empty_str(raw, "solution_commit"), "solution_commit")
    if base_commit.startswith("-") or solution_commit.startswith("-"):
        raise OwnTaskError("`base_commit` / `solution_commit` は `-` で始められない")

    instruction = _require_non_empty_str(raw, "instruction")
    test_command = _require_non_empty_str(raw, "test_command").strip()

    raw_test_files = raw.get("test_files")
    if not isinstance(raw_test_files, (list, tuple)) or not raw_test_files:
        raise OwnTaskError("仕様の `test_files` は 1 件以上のテストファイルパスのリストが必要")
    normalized_tests: list[str] = []
    seen_tests: set[str] = set()
    for entry in raw_test_files:
        rel = _normalize_repo_relpath(entry, field="test_files")
        if rel in seen_tests:
            raise OwnTaskError(f"仕様の `test_files` に重複がある: {rel}")
        seen_tests.add(rel)
        normalized_tests.append(rel)

    raw_docker_base = raw.get("docker_base", DEFAULT_DOCKER_BASE)
    if raw_docker_base is None:
        docker_base = DEFAULT_DOCKER_BASE
    elif isinstance(raw_docker_base, str):
        docker_base = _require_single_line_token(raw_docker_base, "docker_base")
    else:
        raise OwnTaskError(f"仕様の `docker_base` は文字列が必要: {raw_docker_base!r}")

    setup = _parse_setup_commands(raw.get("setup"))
    raw_workdir = raw.get("workdir", DEFAULT_WORKDIR)
    workdir = _normalize_workdir(DEFAULT_WORKDIR if raw_workdir is None else raw_workdir)

    agent_timeout_sec = _parse_positive_number(
        raw.get("agent_timeout_sec", DEFAULT_AGENT_TIMEOUT_SEC)
        if raw.get("agent_timeout_sec") is not None
        else DEFAULT_AGENT_TIMEOUT_SEC,
        "agent_timeout_sec",
    )
    verifier_timeout_sec = _parse_positive_number(
        raw.get("verifier_timeout_sec", DEFAULT_VERIFIER_TIMEOUT_SEC)
        if raw.get("verifier_timeout_sec") is not None
        else DEFAULT_VERIFIER_TIMEOUT_SEC,
        "verifier_timeout_sec",
    )
    build_timeout_sec = _parse_positive_number(
        raw.get("build_timeout_sec", DEFAULT_BUILD_TIMEOUT_SEC)
        if raw.get("build_timeout_sec") is not None
        else DEFAULT_BUILD_TIMEOUT_SEC,
        "build_timeout_sec",
    )
    cpus = _parse_cpus(raw.get("cpus", DEFAULT_CPUS) if raw.get("cpus") is not None else DEFAULT_CPUS)
    memory_mb = _parse_positive_int(
        raw.get("memory_mb", DEFAULT_MEMORY_MB) if raw.get("memory_mb") is not None else DEFAULT_MEMORY_MB,
        "memory_mb",
    )
    network_mode = (
        raw.get("network_mode", DEFAULT_NETWORK_MODE) if raw.get("network_mode") is not None else DEFAULT_NETWORK_MODE
    )
    if not isinstance(network_mode, str) or network_mode not in _VALID_NETWORK_MODES:
        allowed = ", ".join(sorted(_VALID_NETWORK_MODES))
        raise OwnTaskError(f"仕様の `network_mode` は {allowed} のいずれかが必要: {network_mode!r}")

    return TaskSpec(
        id=task_id,
        repo=repo_path,
        base_commit=base_commit,
        solution_commit=solution_commit,
        instruction=instruction,
        test_files=tuple(normalized_tests),
        test_command=test_command,
        docker_base=docker_base,
        setup=setup,
        workdir=workdir,
        agent_timeout_sec=agent_timeout_sec,
        verifier_timeout_sec=verifier_timeout_sec,
        build_timeout_sec=build_timeout_sec,
        cpus=cpus,
        memory_mb=memory_mb,
        network_mode=network_mode,
    )


def load_specs(spec_path: Path) -> list[TaskSpec]:
    """仕様 YAML を読み込み、単一課題形式・`tasks:` 形式・トップレベル配列のいずれも検証して返す。"""
    if not spec_path.is_file():
        raise OwnTaskError(f"仕様ファイルが見つからない: {spec_path}")
    try:
        loaded = yaml.safe_load(spec_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise OwnTaskError(f"仕様 YAML の構文が不正: {spec_path}: {exc}") from exc

    if isinstance(loaded, Mapping) and "tasks" in loaded:
        extra = sorted(set(loaded.keys()) - {"tasks"})
        if extra:
            raise OwnTaskError(f"仕様 YAML のトップレベルに未知の項目がある: {', '.join(extra)}")
        entries = loaded["tasks"]
        if not isinstance(entries, list) or not entries:
            raise OwnTaskError("仕様 YAML の `tasks` は 1 件以上のリストが必要")
    elif isinstance(loaded, list):
        if not loaded:
            raise OwnTaskError("仕様 YAML の課題リストが空")
        entries = loaded
    elif isinstance(loaded, Mapping):
        entries = [loaded]
    else:
        raise OwnTaskError(f"仕様 YAML は課題の辞書またはリストである必要がある: {spec_path}")

    base_dir = spec_path.resolve().parent
    specs: list[TaskSpec] = []
    seen_ids: set[str] = set()
    for index, entry in enumerate(entries, start=1):
        try:
            spec = parse_task_spec(entry, base_dir=base_dir)
        except OwnTaskError as exc:
            raise OwnTaskError(f"{spec_path} の {index} 件目: {exc}") from exc
        if spec.id in seen_ids:
            raise OwnTaskError(f"仕様 YAML 内で課題 ID が重複している: {spec.id}")
        seen_ids.add(spec.id)
        specs.append(spec)
    return specs


def _git_bytes(repo: Path, args: Sequence[str]) -> bytes:
    """ローカル git リポジトリで git コマンドを実行し、標準出力を bytes のまま返す。"""
    if not repo.exists():
        raise OwnTaskError(f"リポジトリが見つからない: {repo}")
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        check=False,
    )
    if result.returncode != 0:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise OwnTaskError(f"git {' '.join(args)} が失敗した（{repo}）: {detail}")
    return result.stdout


def _git_text(repo: Path, args: Sequence[str]) -> str:
    """ローカル git リポジトリで git コマンドを実行し、UTF-8 文字列として返す。"""
    return _git_bytes(repo, args).decode("utf-8", errors="replace")


def _verify_git_repo(repo: Path) -> Path:
    """指定パスが有効な git リポジトリであることを確かめて解決済みパスを返す。"""
    _git_text(repo, ["rev-parse", "--git-dir"])
    return repo.resolve()


def _resolve_commit(repo: Path, ref: str) -> str:
    """ブランチ名や短縮ハッシュを完全な commit SHA へ解決し、commit の実在を確かめる。"""
    return _git_text(repo, ["rev-parse", "--verify", f"{ref}^{{commit}}"]).strip()


def _read_blob_from_commit(repo: Path, commit: str, rel_path: str) -> tuple[bytes, int]:
    """指定 commit の通常ファイル 1 件を、内容と実行権限（0o755 / 0o644）付きで取り出す。"""
    listing = _git_text(repo, ["ls-tree", commit, "--", rel_path]).strip()
    if not listing:
        raise OwnTaskError(f"`solution_commit` ({commit[:7]}) にテストファイルが無い: {rel_path}")
    header, _, _ = listing.partition("\t")
    parts = header.split()
    if len(parts) != 3:
        raise OwnTaskError(f"git ls-tree の出力を解釈できない: {listing!r}")
    mode_str, obj_type, obj_id = parts
    if obj_type != "blob" or mode_str not in {"100644", "100755"}:
        raise OwnTaskError(f"`test_files` は通常ファイルのみ対応（{rel_path} は mode={mode_str}, type={obj_type}）")
    content = _git_bytes(repo, ["cat-file", "blob", obj_id])
    file_mode = 0o755 if mode_str == "100755" else 0o644
    return content, file_mode


def _extract_commit_tree(repo: Path, commit: str, dest: Path, paths: Sequence[str] = ()) -> None:
    """`git archive` で指定 commit のツリー（paths を渡せばその部分だけ）を .git 無しで dest へ展開する。"""
    pathspecs = [f":(top,literal){path}" for path in paths]
    archive_bytes = _git_bytes(repo, ["archive", "--format=tar", commit, *(["--", *pathspecs] if paths else [])])
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:") as tf:
        tf.extractall(dest, filter="data")


def _path_exists_in_commit(repo: Path, commit: str, rel_path: str) -> bool:
    """指定 commit にファイルまたはディレクトリとして rel_path が存在するかを返す。"""
    return bool(_git_text(repo, ["ls-tree", commit, "--", rel_path]).strip())


def protected_test_paths(test_files: Sequence[str]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """採点時に solution_commit の版へ戻すテストディレクトリと、テスト設定ファイルの候補を決める。

    ディレクトリは各テストファイルの最も外側のテスト格納ディレクトリ（tests/ など）で、中の conftest.py・
    __init__.py・補助ファイルごと戻す。設定ファイルはリポジトリ直下からテストファイルまでの各階層にある
    _TEST_CONFIG_NAMES で、存在しないものは採点時に消す対象になる。
    """
    dirs: set[str] = set()
    for rel in test_files:
        parents = PurePosixPath(rel).parts[:-1]
        for index, part in enumerate(parents):
            if part.lower() in _TEST_DIR_NAMES:
                dirs.add(PurePosixPath(*parents[: index + 1]).as_posix())
                break

    files: set[str] = set()
    for rel in test_files:
        parents = PurePosixPath(rel).parts[:-1]
        for depth in range(len(parents) + 1):
            directory = PurePosixPath(*parents[:depth]).as_posix() if depth else ""
            # 保護ディレクトリの中はディレクトリごと戻すので、個別のファイルとしては扱わない。
            if any(directory == d or directory.startswith(f"{d}/") for d in dirs):
                break
            files.update(f"{directory}/{name}" if directory else name for name in _TEST_CONFIG_NAMES)
    return tuple(sorted(dirs)), tuple(sorted(files))


def _build_solution_patch(
    repo: Path,
    base_commit: str,
    solution_commit: str,
    test_files: Sequence[str],
) -> bytes:
    """base_commit..solution_commit の差分から test_files を除いたパッチを生成する。"""
    # リネームのみの変更でも `patch -p1` / `git apply` の両方で扱えるよう `--no-renames` を使う。
    # テストファイルはグロブ解釈を避けるため literal pathspec で完全一致除外する。
    excludes = [f":(top,exclude,literal){path}" for path in test_files]
    patch = _git_bytes(
        repo,
        ["diff", "--no-renames", "--binary", base_commit, solution_commit, "--", ".", *excludes],
    )
    if not patch.strip():
        raise OwnTaskError(
            f"base_commit ({base_commit[:7]}) と solution_commit ({solution_commit[:7]}) の間に "
            "test_files 以外の差分が無い"
        )
    return patch


def render_task_toml(spec: TaskSpec) -> str:
    """Harbor v0.30.0 の TaskConfig スキーマに従う task.toml 本文を作る。"""
    cpus_repr = str(spec.cpus)
    return (
        f"schema_version = {_toml_str(HARBOR_SCHEMA_VERSION)}\n"
        "\n"
        "[task]\n"
        f"name = {_toml_str(f'{HARBOR_TASK_ORG}/{spec.id}')}\n"
        "\n"
        "[verifier]\n"
        f"timeout_sec = {spec.verifier_timeout_sec}\n"
        'environment_mode = "shared"\n'
        "\n"
        "[agent]\n"
        f"timeout_sec = {spec.agent_timeout_sec}\n"
        "\n"
        "[environment]\n"
        f"network_mode = {_toml_str(spec.network_mode)}\n"
        f"cpus = {cpus_repr}\n"
        f"memory_mb = {spec.memory_mb}\n"
        f"build_timeout_sec = {spec.build_timeout_sec}\n"
    )


def render_dockerfile(spec: TaskSpec) -> str:
    """base_commit のリポジトリを環境へ入れ、依存導入コマンドを並べる Dockerfile を作る。"""
    lines = [
        f"FROM {spec.docker_base}",
        "",
        f"WORKDIR {spec.workdir}",
        "",
        "COPY repo/ ./",
    ]
    if spec.setup:
        lines.append("")
        lines.extend(f"RUN {cmd}" for cmd in spec.setup)
    return "\n".join(lines) + "\n"


def render_test_sh(spec: TaskSpec, protected_present: Sequence[str] = (), protected_absent: Sequence[str] = ()) -> str:
    """保護対象と隠しテストを作業場所へ戻し、test_command の成否で reward.txt を書く tests/test.sh を作る。

    protected_present は solution_commit にあり tests/protected/ から戻すパス、protected_absent は
    solution_commit に無いので消すパス（エージェントが足した conftest.py など）。
    """
    # 環境変数でパスを差し替え可能にし、Docker 無しのホスト模擬検証でも同じスクリプトをそのまま実行できるようにする。
    config_names = " ".join(shlex.quote(name) for name in _TEST_CONFIG_NAMES)
    lines = [
        "#!/bin/bash",
        "set -euo pipefail",
        "",
        f"DEFAULT_WORKDIR={shlex.quote(spec.workdir)}",
        'WORKDIR="${LOCALBENCH_WORKDIR:-$DEFAULT_WORKDIR}"',
        'TESTS_DIR="${LOCALBENCH_TESTS_DIR:-/tests}"',
        'REWARD_FILE="${LOCALBENCH_REWARD_FILE:-/logs/verifier/reward.txt}"',
        "",
        'TESTS_DIR="$(cd "$TESTS_DIR" && pwd -P)"',
        'mkdir -p "$(dirname "$REWARD_FILE")"',
        'REWARD_FILE="$(cd "$(dirname "$REWARD_FILE")" && pwd -P)/$(basename "$REWARD_FILE")"',
        "",
        'cd "$WORKDIR"',
        'WORKDIR="$(pwd -P)"',
        "",
        "# 作業場所より上の階層に pytest の設定や conftest があると収集が変わるため、見つけたら不合格にする",
        'dir="$(dirname "$WORKDIR")"',
        "while true; do",
        f"  for name in {config_names}; do",
        '    if [ -e "$dir/$name" ]; then',
        '      echo "作業場所の外にテスト設定がある: $dir/$name" >&2',
        '      echo 0 > "$REWARD_FILE"',
        "      exit 0",
        "    fi",
        "  done",
        '  [ "$dir" = "/" ] && break',
        '  dir="$(dirname "$dir")"',
        "done",
        "",
        "# テストディレクトリとテスト設定を solution_commit の版へ戻し、無かったものは消す",
    ]
    for rel_path in protected_present:
        parent = PurePosixPath(rel_path).parent.as_posix()
        quoted_rel = shlex.quote(rel_path)
        lines.append(f'rm -rf "$WORKDIR/"{quoted_rel}')
        if parent != ".":
            lines.append(f'mkdir -p "$WORKDIR/"{shlex.quote(parent)}')
        lines.append(f'cp -a "$TESTS_DIR/protected/"{quoted_rel} "$WORKDIR/"{quoted_rel}')
    for rel_path in protected_absent:
        lines.append(f'rm -rf "$WORKDIR/"{shlex.quote(rel_path)}')
    lines.extend(["", "# 隠しテストを solution_commit の版で作業場所へ上書きする"])
    for rel_path in spec.test_files:
        parent = PurePosixPath(rel_path).parent.as_posix()
        quoted_rel = shlex.quote(rel_path)
        if parent != ".":
            lines.append(f'mkdir -p "$WORKDIR/"{shlex.quote(parent)}')
        lines.append(f'rm -f "$WORKDIR/"{quoted_rel}')
        lines.append(f'cp "$TESTS_DIR/files/"{quoted_rel} "$WORKDIR/"{quoted_rel}')

    lines.extend(
        [
            "",
            "set +e",
            f"bash -c {shlex.quote(spec.test_command)}",
            "status=$?",
            "set -e",
            "",
            'if [ "$status" -eq 0 ]; then',
            '  echo 1 > "$REWARD_FILE"',
            "else",
            '  echo 0 > "$REWARD_FILE"',
            "fi",
            "",
        ]
    )
    return "\n".join(lines)


def render_solve_sh(spec: TaskSpec) -> str:
    """oracle 検証用に test_files 以外の差分を当てる solution/solve.sh を作る。"""
    # 親ディレクトリに無関係な .git があっても拾わないよう GIT_CEILING_DIRECTORIES で境界を切る。
    lines = [
        "#!/bin/bash",
        "set -euo pipefail",
        "",
        f"DEFAULT_WORKDIR={shlex.quote(spec.workdir)}",
        'WORKDIR="${LOCALBENCH_WORKDIR:-$DEFAULT_WORKDIR}"',
        'SOLUTION_DIR="${LOCALBENCH_SOLUTION_DIR:-/solution}"',
        'PATCH_FILE="$(cd "$SOLUTION_DIR" && pwd -P)/solution.patch"',
        "",
        'cd "$WORKDIR"',
        'CEILING="$(dirname "$(pwd -P)")"',
        "",
        "if command -v git >/dev/null 2>&1; then",
        '  GIT_CEILING_DIRECTORIES="$CEILING" git apply --whitespace=nowarn "$PATCH_FILE"',
        "elif command -v patch >/dev/null 2>&1; then",
        '  patch -p1 < "$PATCH_FILE"',
        "else",
        '  echo "差分を当てるための git または patch が見つからない" >&2',
        "  exit 1",
        "fi",
        "",
    ]
    return "\n".join(lines)


def generate_task(spec: TaskSpec, out_dir: Path, *, force: bool = False) -> Path:
    """TaskSpec 1 件から Harbor 形式の課題ディレクトリを out_dir/<id> へ書き出す。"""
    target_dir = out_dir / spec.id
    if target_dir.exists() and not force:
        raise OwnTaskError(f"出力先に同名の課題が既にある（上書きするには --force を付ける）: {target_dir}")

    repo = _verify_git_repo(spec.repo)
    base_sha = _resolve_commit(repo, spec.base_commit)
    solution_sha = _resolve_commit(repo, spec.solution_commit)
    if base_sha == solution_sha:
        raise OwnTaskError(f"base_commit と solution_commit が同じ commit を指している: {base_sha[:7]}")

    # 書き込みを始める前にテストファイルの実在と非テスト差分の有無をすべて確かめる。
    hidden_tests = [(rel, *_read_blob_from_commit(repo, solution_sha, rel)) for rel in spec.test_files]
    solution_patch = _build_solution_patch(repo, base_sha, solution_sha, spec.test_files)
    protected_dirs, protected_files = protected_test_paths(spec.test_files)
    protected = [*protected_dirs, *protected_files]
    protected_present = [path for path in protected if _path_exists_in_commit(repo, solution_sha, path)]
    protected_absent = [path for path in protected if path not in protected_present]

    out_dir.mkdir(parents=True, exist_ok=True)
    # 途中失敗で壊れたディレクトリや既存課題の喪失が起きないよう一時ディレクトリで構築してから差し替える。
    staging_dir = Path(tempfile.mkdtemp(prefix=f".{spec.id}.tmp-", dir=out_dir))
    try:
        (staging_dir / "task.toml").write_text(render_task_toml(spec), encoding="utf-8")
        (staging_dir / "instruction.md").write_text(spec.instruction.strip() + "\n", encoding="utf-8")

        env_dir = staging_dir / "environment"
        env_dir.mkdir()
        (env_dir / "Dockerfile").write_text(render_dockerfile(spec), encoding="utf-8")
        _extract_commit_tree(repo, base_sha, env_dir / "repo")

        tests_dir = staging_dir / "tests"
        tests_dir.mkdir()
        test_sh_path = tests_dir / "test.sh"
        test_sh_path.write_text(render_test_sh(spec, protected_present, protected_absent), encoding="utf-8")
        test_sh_path.chmod(0o755)
        if protected_present:
            _extract_commit_tree(repo, solution_sha, tests_dir / "protected", protected_present)
        for rel, content, mode in hidden_tests:
            dst = tests_dir / "files" / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(content)
            dst.chmod(mode)

        solution_dir = staging_dir / "solution"
        solution_dir.mkdir()
        solve_sh_path = solution_dir / "solve.sh"
        solve_sh_path.write_text(render_solve_sh(spec), encoding="utf-8")
        solve_sh_path.chmod(0o755)
        (solution_dir / "solution.patch").write_bytes(solution_patch)

        if target_dir.exists():
            if not force:
                raise OwnTaskError(f"出力先に同名の課題が既にある（上書きするには --force を付ける）: {target_dir}")
            if target_dir.is_dir() and not target_dir.is_symlink():
                shutil.rmtree(target_dir)
            else:
                target_dir.unlink()
        staging_dir.rename(target_dir)
    except Exception:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise
    return target_dir


def generate_from_spec(spec_path: Path, out_dir: Path, *, force: bool = False) -> list[Path]:
    """仕様 YAML を読み込み、含まれる全課題を out_dir 配下へ生成する。"""
    specs = load_specs(spec_path)
    if not force:
        collisions = [out_dir / spec.id for spec in specs if (out_dir / spec.id).exists()]
        if collisions:
            joined = ", ".join(str(p) for p in collisions)
            raise OwnTaskError(f"出力先に同名の課題が既にある（上書きするには --force を付ける）: {joined}")
    return [generate_task(spec, out_dir, force=force) for spec in specs]


def is_test_file(path: str) -> bool:
    """パスがテスト関連ファイル（tests/ 配下または代表的なテストファイル命名）かを判定する。"""
    posix = PurePosixPath(path)
    if any(part.lower() in _TEST_DIR_NAMES for part in posix.parts[:-1]):
        return True
    name = posix.name
    return any(pattern.fullmatch(name) for pattern in _TEST_FILE_RES)


def _slugify_candidate_id(subject: str, commit_sha: str, used: set[str]) -> str:
    """commit メッセージと短縮ハッシュから、課題 ID 規則を満たす一意な ID を作る。"""
    short = commit_sha[:7].lower()
    slug = re.sub(r"[^a-z0-9]+", "-", subject.lower()).strip("-")[:40].strip("-")
    base = f"{slug}-{short}" if slug else f"task-{short}"
    candidate_id = base
    suffix = 2
    while candidate_id in used:
        candidate_id = f"{base}-{suffix}"
        suffix += 1
    used.add(candidate_id)
    return candidate_id


def find_candidates(repo: Path, *, ref: str = "HEAD", limit: int | None = None) -> list[Candidate]:
    """履歴の first-parent から、テスト追加・変更と本体変更の両方を含む commit を候補として列挙する。"""
    if limit is not None and limit <= 0:
        raise OwnTaskError(f"`limit` は 1 以上の整数が必要: {limit}")
    resolved_repo = _verify_git_repo(repo)
    _resolve_commit(resolved_repo, ref)

    # `--first-parent` と `--diff-merges=first-parent` の併用により、merge commit は
    # 1 番目の親との差分（merge された変更全体）を、通常 commit は親との差分を 1 回の git log で取れる。
    raw = _git_bytes(
        resolved_repo,
        [
            "log",
            "--first-parent",
            "--diff-merges=first-parent",
            "--no-renames",
            "--name-status",
            "-z",
            "--format=%x1e%H%x1f%P%x1f%cI%x1f%s%x1f",
            ref,
        ],
    )

    candidates: list[Candidate] = []
    used_ids: set[str] = set()
    for record in raw.split(b"\x1e"):
        if not record:
            continue
        fields = record.split(b"\x1f", 4)
        if len(fields) != 5:
            continue
        commit_sha = fields[0].decode("utf-8", errors="replace").strip()
        parents = fields[1].decode("utf-8", errors="replace").split()
        committed_at = fields[2].decode("utf-8", errors="replace").strip()
        subject = fields[3].decode("utf-8", errors="replace").strip()
        files_blob = fields[4].strip(b"\x00\n")

        # 親が無い初回 commit は merge 前の状態が無いため候補にしない。
        if not parents or not files_blob:
            continue
        base_commit = parents[0]
        is_merge = len(parents) > 1

        tokens = [tok.decode("utf-8", errors="surrogateescape") for tok in files_blob.split(b"\x00") if tok]
        test_files: list[str] = []
        changed_files: list[str] = []
        for idx in range(0, len(tokens) - 1, 2):
            status, rel_path = tokens[idx], tokens[idx + 1]
            if is_test_file(rel_path):
                # solution_commit で消されたテストは隠しテストとして取り出せないため除外する。
                if not status.startswith("D"):
                    test_files.append(rel_path)
            else:
                changed_files.append(rel_path)

        if not test_files or not changed_files:
            continue

        candidates.append(
            Candidate(
                id=_slugify_candidate_id(subject, commit_sha, used_ids),
                repo=resolved_repo,
                base_commit=base_commit,
                solution_commit=commit_sha,
                is_merge=is_merge,
                subject=subject,
                committed_at=committed_at,
                test_files=tuple(sorted(set(test_files))),
                changed_files=tuple(sorted(set(changed_files))),
            )
        )
        if limit is not None and len(candidates) >= limit:
            break
    return candidates


def format_candidates_yaml(candidates: Sequence[Candidate]) -> str:
    """候補一覧を、そのまま編集して generate へ渡せる YAML 雛形（instruction は空）に整形する。"""
    if not candidates:
        return "tasks: []\n"

    blocks = ["tasks:"]
    for cand in candidates:
        kind = "merge" if cand.is_merge else "commit"
        preview = ", ".join(cand.changed_files[:5])
        if len(cand.changed_files) > 5:
            preview += f" ほか {len(cand.changed_files) - 5} 件"
        # 候補を選びやすいよう、commit の日付・種別・件名・変更ファイルを YAML コメントで添える。
        blocks.append(f"  # {cand.committed_at} [{kind}] {cand.subject} (変更: {preview})")
        entry = {
            "id": cand.id,
            "repo": str(cand.repo),
            "base_commit": cand.base_commit,
            "solution_commit": cand.solution_commit,
            "instruction": "",
            "test_files": list(cand.test_files),
            "test_command": "",
            "docker_base": DEFAULT_DOCKER_BASE,
            "setup": [],
            "workdir": DEFAULT_WORKDIR,
            "agent_timeout_sec": DEFAULT_AGENT_TIMEOUT_SEC,
            "verifier_timeout_sec": DEFAULT_VERIFIER_TIMEOUT_SEC,
            "build_timeout_sec": DEFAULT_BUILD_TIMEOUT_SEC,
            "cpus": DEFAULT_CPUS,
            "memory_mb": DEFAULT_MEMORY_MB,
        }
        dumped = yaml.safe_dump([entry], allow_unicode=True, sort_keys=False).rstrip("\n")
        indented = "\n".join(f"  {line}" for line in dumped.splitlines())
        blocks.append(indented)
    return "\n".join(blocks) + "\n"


def build_parser() -> argparse.ArgumentParser:
    """コマンド `localbench-own-tasks` のサブコマンドと引数を定義する。"""
    parser = argparse.ArgumentParser(
        prog="localbench-own-tasks",
        description="過去の git 変更から Harbor 形式の自前課題（private 資産向け）を探索・生成する。",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    cand = sub.add_parser(
        "candidates",
        help="テストファイルを変更した merge 済み変更を列挙し、仕様の雛形 YAML を標準出力へ出す",
    )
    cand.add_argument("repo", type=Path, help="ローカルの git リポジトリのパス")
    cand.add_argument("--ref", default="HEAD", help="履歴をたどる起点のブランチまたは commit（既定: HEAD）")
    cand.add_argument("--limit", type=int, default=None, help="出力する候補の最大件数（省略時は全件）")

    gen = sub.add_parser(
        "generate",
        help="仕様 YAML から Harbor 形式の課題ディレクトリを指定した出力先へ書き出す",
    )
    gen.add_argument("spec", type=Path, help="課題仕様の YAML ファイルのパス")
    gen.add_argument(
        "--out",
        type=Path,
        required=True,
        help="課題ディレクトリの出力先（private な中身を混ぜないようリポジトリの外を指定する）",
    )
    gen.add_argument("--force", action="store_true", help="出力先に同名の課題があっても上書きする")
    return parser


def main(argv: list[str] | None = None) -> None:
    """`localbench-own-tasks` の実行入口。失敗時は理由を標準エラーへ出して終了コード 1 で止める。"""
    args = build_parser().parse_args(argv)
    try:
        if args.command == "candidates":
            candidates = find_candidates(args.repo, ref=args.ref, limit=args.limit)
            sys.stdout.write(format_candidates_yaml(candidates))
            return
        if args.command == "generate":
            generated = generate_from_spec(args.spec, args.out, force=args.force)
            for path in generated:
                print(path)
            return
    except OwnTaskError as exc:
        print(f"エラー: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
