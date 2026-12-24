"""過去の git 変更から、自前課題にできそうな commit を探し、仕様 YAML の雛形にする。

課題の生成（localbench.codebench.own_tasks）の前段で、`localbench-own-tasks candidates` の中身。
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import yaml

from localbench.codebench.own_tasks import (
    DEFAULT_AGENT_TIMEOUT_SEC,
    DEFAULT_BUILD_TIMEOUT_SEC,
    DEFAULT_CPUS,
    DEFAULT_DOCKER_BASE,
    DEFAULT_MEMORY_MB,
    DEFAULT_VERIFIER_TIMEOUT_SEC,
    DEFAULT_WORKDIR,
    TEST_DIR_NAMES,
    OwnTaskError,
    git_bytes,
    resolve_commit,
    verify_git_repo,
)

# 候補探索でディレクトリ名に関わらずテストファイルとみなす命名パターン。
_TEST_FILE_RES = (
    re.compile(r"^test_.+\.py$"),
    re.compile(r"^.+_test\.py$"),
    re.compile(r"^.+\.(?:test|spec)\.(?:[cm]?[jt]sx?)$"),
    re.compile(r"^.+_test\.(?:go|rs)$"),
    re.compile(r"^.+_spec\.rb$"),
    re.compile(r"^.+Test\.java$"),
)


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


def is_test_file(path: str) -> bool:
    """パスがテスト関連ファイル（tests/ 配下または代表的なテストファイル命名）かを判定する。"""
    posix = PurePosixPath(path)
    if any(part.lower() in TEST_DIR_NAMES for part in posix.parts[:-1]):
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
    resolved_repo = verify_git_repo(repo)
    resolve_commit(resolved_repo, ref)

    # `--first-parent` と `--diff-merges=first-parent` の併用により、merge commit は
    # 1 番目の親との差分（merge された変更全体）を、通常 commit は親との差分を 1 回の git log で取れる。
    raw = git_bytes(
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
