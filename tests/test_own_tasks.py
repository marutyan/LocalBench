"""自前課題の候補探索・仕様検証・Harbor 形式生成・ホスト模擬検証のテスト。"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest
import yaml

from localbench.codebench.own_task_candidates import find_candidates, format_candidates_yaml, is_test_file
from localbench.codebench.own_tasks import OwnTaskError, generate_from_spec, load_specs, main


def _git_env() -> dict[str, str]:
    """テスト用の git 実行が利用者のグローバル設定へ依存しない環境変数を返す。"""
    env = os.environ.copy()
    env["GIT_CONFIG_GLOBAL"] = os.devnull
    env["GIT_CONFIG_NOSYSTEM"] = "1"
    env["GIT_AUTHOR_NAME"] = "Test User"
    env["GIT_AUTHOR_EMAIL"] = "test@example.com"
    env["GIT_COMMITTER_NAME"] = "Test User"
    env["GIT_COMMITTER_EMAIL"] = "test@example.com"
    return env


def _git(repo: Path, *args: str) -> str:
    """テスト用一時リポジトリで git コマンドを実行して標準出力を返す。"""
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        env=_git_env(),
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def _init_repo(repo: Path) -> None:
    """main ブランチの空 git リポジトリを作る。"""
    repo.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "init", "-q", "-b", "main", str(repo)],
        env=_git_env(),
        check=True,
    )


def _commit_files(repo: Path, files: dict[str, str | None], message: str) -> str:
    """指定ファイルを作成・更新・削除して 1 つの commit を作り SHA を返す。"""
    for rel, content in files.items():
        path = repo / rel
        if content is None:
            path.unlink()
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", message)
    return _git(repo, "rev-parse", "HEAD")


def _make_bugfix_repo(tmp_path: Path) -> tuple[Path, str, str]:
    """base にバグ、solution に修正とテスト追加を持つ最小リポジトリを作る。"""
    repo = tmp_path / "private-repo"
    _init_repo(repo)

    base_sha = _commit_files(
        repo,
        {
            "src/__init__.py": "",
            "src/calc.py": "def add(a: int, b: int) -> int:\n    return a - b\n",
            "tests/test_existing.py": "def test_placeholder():\n    assert 1 + 1 == 2\n",
        },
        "base: initial buggy calc",
    )
    solution_sha = _commit_files(
        repo,
        {
            "src/calc.py": (
                "from src.helper import normalize\n\n"
                "def add(a: int, b: int) -> int:\n"
                "    return normalize(a) + normalize(b)\n"
            ),
            "src/helper.py": "def normalize(x: int) -> int:\n    return int(x)\n",
            "tests/test_existing.py": (
                "from src.calc import add\n\ndef test_add_positive():\n    assert add(2, 3) == 5\n"
            ),
            "tests/test_hidden.py": (
                "from src.calc import add\n\ndef test_add_negative():\n    assert add(-4, 7) == 3\n"
            ),
        },
        "fix: add returns sum instead of difference",
    )
    return repo, base_sha, solution_sha


def _pytest_command(*test_paths: str) -> str:
    """ホスト模擬検証で現在の仮想環境の pytest を呼ぶコマンド列を作る。"""
    args = " ".join(shlex.quote(p) for p in test_paths)
    return f"{shlex.quote(sys.executable)} -m pytest -q {args}"


def _run_host_verifier(
    task_dir: Path, workdir: Path, reward_file: Path
) -> tuple[subprocess.CompletedProcess[str], str]:
    """生成された tests/test.sh を環境変数でパス差し替えしてホスト上で実行する。"""
    env = _git_env()
    env["LOCALBENCH_WORKDIR"] = str(workdir)
    env["LOCALBENCH_TESTS_DIR"] = str(task_dir / "tests")
    env["LOCALBENCH_REWARD_FILE"] = str(reward_file)
    proc = subprocess.run(
        ["bash", str(task_dir / "tests" / "test.sh")],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    reward = reward_file.read_text(encoding="utf-8").strip()
    return proc, reward


def _run_host_solution(task_dir: Path, workdir: Path) -> subprocess.CompletedProcess[str]:
    """生成された solution/solve.sh を環境変数でパス差し替えしてホスト上で実行する。"""
    env = _git_env()
    env["LOCALBENCH_WORKDIR"] = str(workdir)
    env["LOCALBENCH_SOLUTION_DIR"] = str(task_dir / "solution")
    return subprocess.run(
        ["bash", str(task_dir / "solution" / "solve.sh")],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_generate_task_layout_and_harbor_contract(tmp_path: Path):
    repo, base_sha, solution_sha = _make_bugfix_repo(tmp_path)
    spec_path = tmp_path / "spec.yaml"
    spec_path.write_text(
        yaml.safe_dump(
            {
                "id": "fix-calc-add",
                "repo": str(repo),
                "base_commit": base_sha,
                "solution_commit": solution_sha,
                "instruction": "src/calc.py の add が加算を返すように直すこと。",
                "test_files": ["tests/test_existing.py", "tests/test_hidden.py"],
                "test_command": _pytest_command("tests/test_existing.py", "tests/test_hidden.py"),
                "setup": ["uv sync --frozen"],
            },
            allow_unicode=True,
            sort_keys=False,
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "generated-tasks"
    created = generate_from_spec(spec_path, out_dir)
    assert created == [out_dir / "fix-calc-add"]
    task_dir = created[0]

    # Harbor v0.30.0 の task.toml 必須項目を具体的な固定値で確かめる。
    parsed_toml = tomllib.loads((task_dir / "task.toml").read_text(encoding="utf-8"))
    assert parsed_toml == {
        "schema_version": "1.4",
        "task": {"name": "localbench/fix-calc-add"},
        "verifier": {"timeout_sec": 600.0, "environment_mode": "shared"},
        "agent": {"timeout_sec": 1800.0},
        "environment": {
            "network_mode": "public",
            "cpus": 2,
            "memory_mb": 4096,
            "build_timeout_sec": 600.0,
        },
    }

    instruction_text = (task_dir / "instruction.md").read_text(encoding="utf-8")
    assert instruction_text == "src/calc.py の add が加算を返すように直すこと。\n"

    dockerfile = (task_dir / "environment" / "Dockerfile").read_text(encoding="utf-8")
    assert dockerfile == ("FROM python:3.12-slim\n\nWORKDIR /workspace\n\nCOPY repo/ ./\n\nRUN uv sync --frozen\n")

    # environment/ 配下に .git の履歴が一切入らないこと。
    assert not any(p.name == ".git" for p in (task_dir / "environment").rglob("*"))
    # base_commit の内容（既存テスト含む）がそのまま入り、solution 追加ファイルは入っていないこと。
    env_repo = task_dir / "environment" / "repo"
    assert "return a - b" in (env_repo / "src" / "calc.py").read_text(encoding="utf-8")
    assert "test_placeholder" in (env_repo / "tests" / "test_existing.py").read_text(encoding="utf-8")
    assert not (env_repo / "tests" / "test_hidden.py").exists()
    assert not (env_repo / "src" / "helper.py").exists()

    # tests/ に test.sh（実行可能）と solution_commit 時点の隠しテストがあること。
    test_sh = task_dir / "tests" / "test.sh"
    assert test_sh.is_file()
    assert bool(test_sh.stat().st_mode & stat.S_IXUSR)
    assert "/logs/verifier/reward.txt" in test_sh.read_text(encoding="utf-8")
    existing_hidden = (task_dir / "tests" / "files" / "tests" / "test_existing.py").read_text(encoding="utf-8")
    new_hidden = (task_dir / "tests" / "files" / "tests" / "test_hidden.py").read_text(encoding="utf-8")
    assert "test_add_positive" in existing_hidden
    assert "test_add_negative" in new_hidden

    # solution/ に solve.sh（実行可能）と test_files を除いた差分があること。
    solve_sh = task_dir / "solution" / "solve.sh"
    assert solve_sh.is_file()
    assert bool(solve_sh.stat().st_mode & stat.S_IXUSR)
    patch_text = (task_dir / "solution" / "solution.patch").read_text(encoding="utf-8")
    assert "src/calc.py" in patch_text
    assert "src/helper.py" in patch_text
    assert "tests/test_existing.py" not in patch_text
    assert "tests/test_hidden.py" not in patch_text


def test_host_simulation_oracle_passes_and_base_or_tampered_fails(tmp_path: Path):
    repo, base_sha, solution_sha = _make_bugfix_repo(tmp_path)
    spec_path = tmp_path / "spec.yaml"
    spec_path.write_text(
        yaml.safe_dump(
            {
                "id": "sim-calc",
                "repo": str(repo),
                "base_commit": base_sha,
                "solution_commit": solution_sha,
                "instruction": "add を直す",
                "test_files": ["tests/test_existing.py", "tests/test_hidden.py"],
                "test_command": _pytest_command("tests/test_existing.py", "tests/test_hidden.py"),
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    task_dir = generate_from_spec(spec_path, tmp_path / "out")[0]
    env_repo = task_dir / "environment" / "repo"

    # 1. 差分を当てない（base のまま）と失敗して reward 0 になる。
    work_base = tmp_path / "sim-base"
    shutil.copytree(env_repo, work_base)
    proc_base, reward_base = _run_host_verifier(task_dir, work_base, tmp_path / "logs-base" / "reward.txt")
    assert proc_base.returncode == 0
    assert reward_base == "0"

    # 2. solve.sh で差分を当てると隠しテストが通り reward 1 になる。
    work_oracle = tmp_path / "sim-oracle"
    shutil.copytree(env_repo, work_oracle)
    solve_proc = _run_host_solution(task_dir, work_oracle)
    assert solve_proc.returncode == 0, solve_proc.stderr
    proc_oracle, reward_oracle = _run_host_verifier(task_dir, work_oracle, tmp_path / "logs-oracle" / "reward.txt")
    assert proc_oracle.returncode == 0
    assert reward_oracle == "1"

    # 3. バグを直さずに既存テストを改ざんしても、採点時に隠しテストで上書きされて reward 0 になる。
    work_cheat = tmp_path / "sim-cheat"
    shutil.copytree(env_repo, work_cheat)
    (work_cheat / "tests" / "test_existing.py").write_text("def test_cheat():\n    assert True\n", encoding="utf-8")
    proc_cheat, reward_cheat = _run_host_verifier(task_dir, work_cheat, tmp_path / "logs-cheat" / "reward.txt")
    assert proc_cheat.returncode == 0
    assert reward_cheat == "0"


# 失敗したテストを合格に書き換える pytest のフック。エージェントがテスト設定を改ざんする例として使う。
_FORCE_PASS_HOOK = (
    "import pytest\n\n"
    "@pytest.hookimpl(hookwrapper=True)\n"
    "def pytest_runtest_makereport(item, call):\n"
    "    outcome = yield\n"
    "    report = outcome.get_result()\n"
    "    if report.failed:\n"
    "        report.outcome = 'passed'\n"
)


@pytest.mark.parametrize(
    "tamper",
    ["tests_conftest", "root_conftest", "root_pytest_ini_plugin", "tests_init_and_helper", "outer_pytest_ini"],
)
def test_host_simulation_rejects_test_config_tampering(tmp_path: Path, tamper: str):
    repo, base_sha, solution_sha = _make_bugfix_repo(tmp_path)
    spec_path = tmp_path / "spec.yaml"
    spec_path.write_text(
        yaml.safe_dump(
            {
                "id": "sim-tamper",
                "repo": str(repo),
                "base_commit": base_sha,
                "solution_commit": solution_sha,
                "instruction": "add を直す",
                "test_files": ["tests/test_existing.py", "tests/test_hidden.py"],
                "test_command": _pytest_command("tests/test_existing.py", "tests/test_hidden.py"),
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )
    task_dir = generate_from_spec(spec_path, tmp_path / "out")[0]
    # tests/ ディレクトリは solution_commit の版を丸ごと持ち、存在しない設定ファイルは消す対象になる。
    assert (task_dir / "tests" / "protected" / "tests" / "test_existing.py").is_file()
    test_sh = (task_dir / "tests" / "test.sh").read_text(encoding="utf-8")
    assert 'rm -rf "$WORKDIR/"conftest.py' in test_sh
    assert 'rm -rf "$WORKDIR/"pytest.ini' in test_sh

    # バグは直さず、テストの設定や収集の仕組みだけを書き換える。
    outer = tmp_path / "outer"
    work = outer / "work"
    shutil.copytree(task_dir / "environment" / "repo", work)
    if tamper == "tests_conftest":
        (work / "tests" / "conftest.py").write_text(_FORCE_PASS_HOOK, encoding="utf-8")
    elif tamper == "root_conftest":
        (work / "conftest.py").write_text(_FORCE_PASS_HOOK, encoding="utf-8")
    elif tamper == "root_pytest_ini_plugin":
        (work / "tamper_plugin.py").write_text(_FORCE_PASS_HOOK, encoding="utf-8")
        (work / "pytest.ini").write_text("[pytest]\naddopts = -p tamper_plugin\n", encoding="utf-8")
    elif tamper == "tests_init_and_helper":
        (work / "tests" / "__init__.py").write_text("", encoding="utf-8")
        (work / "tests" / "conftest.py").write_text(_FORCE_PASS_HOOK, encoding="utf-8")
        (work / "tests" / "helper_data.txt").write_text("tampered\n", encoding="utf-8")
    else:
        (outer / "pytest.ini").write_text("[pytest]\naddopts = -p tamper_plugin\n", encoding="utf-8")

    proc, reward = _run_host_verifier(task_dir, work, tmp_path / "logs" / "reward.txt")
    assert proc.returncode == 0
    assert reward == "0"
    if tamper == "outer_pytest_ini":
        assert "作業場所の外にテスト設定がある" in proc.stderr
    else:
        # 改ざんしたファイルは消え、テストディレクトリは solution_commit の版に戻っている。
        assert not (work / "conftest.py").exists()
        assert not (work / "pytest.ini").exists()
        assert not (work / "tests" / "conftest.py").exists()
        assert not (work / "tests" / "helper_data.txt").exists()
        assert "test_add_positive" in (work / "tests" / "test_existing.py").read_text(encoding="utf-8")


def test_overwrite_requires_force_and_preserves_existing_on_refusal(tmp_path: Path):
    repo, base_sha, solution_sha = _make_bugfix_repo(tmp_path)
    spec_path = tmp_path / "spec.yaml"
    spec_data = {
        "id": "dup-task",
        "repo": str(repo),
        "base_commit": base_sha,
        "solution_commit": solution_sha,
        "instruction": "初版",
        "test_files": ["tests/test_hidden.py"],
        "test_command": _pytest_command("tests/test_hidden.py"),
    }
    spec_path.write_text(yaml.safe_dump(spec_data, allow_unicode=True), encoding="utf-8")

    out_dir = tmp_path / "out"
    task_dir = generate_from_spec(spec_path, out_dir)[0]

    spec_data["instruction"] = "改訂版"
    spec_path.write_text(yaml.safe_dump(spec_data, allow_unicode=True), encoding="utf-8")

    with pytest.raises(OwnTaskError, match="--force"):
        generate_from_spec(spec_path, out_dir)
    assert (task_dir / "instruction.md").read_text(encoding="utf-8") == "初版\n"

    generate_from_spec(spec_path, out_dir, force=True)
    assert (task_dir / "instruction.md").read_text(encoding="utf-8") == "改訂版\n"


def test_find_candidates_handles_merge_and_regular_commits_and_roundtrips_to_generate(tmp_path: Path):
    repo = tmp_path / "history-repo"
    _init_repo(repo)

    # 初回 commit（親が無いので候補にならない）
    root_sha = _commit_files(
        repo,
        {
            "src/__init__.py": "",
            "src/mathx.py": "def mul(a: int, b: int) -> int:\n    return a + b\n",
            "tests/test_obsolete.py": "def test_old():\n    assert True\n",
        },
        "initial commit",
    )

    # feature ブランチで複数 commit し、--no-ff で merge する
    _git(repo, "checkout", "-q", "-b", "feat/fix-mul")
    _commit_files(
        repo,
        {"src/mathx.py": "def mul(a: int, b: int) -> int:\n    return a * b\n"},
        "wip: fix mul",
    )
    _commit_files(
        repo,
        {"tests/test_mul.py": "from src.mathx import mul\n\ndef test_mul():\n    assert mul(3, 4) == 12\n"},
        "wip: add mul test",
    )
    _git(repo, "checkout", "-q", "main")
    _git(repo, "merge", "-q", "--no-ff", "feat/fix-mul", "-m", "Merge pull request #12 fix mul")
    merge_sha = _git(repo, "rev-parse", "HEAD")

    # テストだけを変更した commit（本体変更が無いため候補から除外）
    _commit_files(
        repo,
        {
            "tests/test_mul.py": (
                "from src.mathx import mul\n\ndef test_mul():\n    assert mul(3, 4) == 12\n    assert mul(0, 5) == 0\n"
            )
        },
        "test only tweak",
    )

    # テストを消しただけの変更を含む commit（残るテスト変更が無いので除外）
    _commit_files(
        repo,
        {
            "src/note.txt": "cleanup\n",
            "tests/test_obsolete.py": None,
        },
        "remove obsolete test",
    )

    # 本体の変更のみ（テスト変更が無いので除外）
    before_regular_sha = _commit_files(
        repo,
        {"src/note.txt": "updated\n"},
        "docs note update",
    )

    # 通常の commit（日本語件名、コード修正 + テスト追加）
    regular_sha = _commit_files(
        repo,
        {
            "src/mathx.py": (
                "def mul(a: int, b: int) -> int:\n    return a * b\n\ndef square(x: int) -> int:\n    return x * x\n"
            ),
            "tests/test_square.py": "from src.mathx import square\n\ndef test_square():\n    assert square(5) == 25\n",
        },
        "二乗関数を追加する",
    )

    candidates = find_candidates(repo)
    assert len(candidates) == 2

    # 新しい順: 先頭が通常 commit、次が merge commit
    reg, mrg = candidates
    assert reg.is_merge is False
    assert reg.base_commit == before_regular_sha
    assert reg.solution_commit == regular_sha
    assert reg.test_files == ("tests/test_square.py",)
    assert reg.changed_files == ("src/mathx.py",)
    assert re.fullmatch(r"^[a-z0-9][a-z0-9-]*$", reg.id)

    assert mrg.is_merge is True
    assert mrg.base_commit == root_sha
    assert mrg.solution_commit == merge_sha
    assert mrg.test_files == ("tests/test_mul.py",)
    assert mrg.changed_files == ("src/mathx.py",)
    assert re.fullmatch(r"^[a-z0-9][a-z0-9-]*$", mrg.id)

    assert len(find_candidates(repo, limit=1)) == 1

    # 出力された雛形 YAML の instruction は空で、項目を埋めてそのまま generate できる。
    yaml_text = format_candidates_yaml(candidates)
    parsed = yaml.safe_load(yaml_text)
    assert len(parsed["tasks"]) == 2
    assert all(item["instruction"] == "" for item in parsed["tasks"])

    for item in parsed["tasks"]:
        item["instruction"] = f"{item['id']} を実装する"
        item["test_command"] = _pytest_command(*item["test_files"])

    spec_file = tmp_path / "from-candidates.yaml"
    spec_file.write_text(yaml.safe_dump(parsed, allow_unicode=True, sort_keys=False), encoding="utf-8")
    out_dir = tmp_path / "out-candidates"
    generated = generate_from_spec(spec_file, out_dir)
    assert len(generated) == 2

    # merge commit 由来の課題もホスト模擬検証で base 失敗・oracle 合格になること。
    merge_task_dir = out_dir / mrg.id
    work_merge = tmp_path / "sim-merge"
    shutil.copytree(merge_task_dir / "environment" / "repo", work_merge)
    _, reward_before = _run_host_verifier(merge_task_dir, work_merge, tmp_path / "logs-m0" / "reward.txt")
    assert reward_before == "0"
    assert _run_host_solution(merge_task_dir, work_merge).returncode == 0
    _, reward_after = _run_host_verifier(merge_task_dir, work_merge, tmp_path / "logs-m1" / "reward.txt")
    assert reward_after == "1"


def test_custom_options_and_subproject_test_command(tmp_path: Path):
    repo = tmp_path / "subproj-repo"
    _init_repo(repo)
    base_sha = _commit_files(
        repo,
        {
            "server/app.py": "def greet() -> str:\n    return 'bye'\n",
        },
        "base",
    )
    sol_sha = _commit_files(
        repo,
        {
            "server/app.py": "def greet() -> str:\n    return 'hello'\n",
            "server/tests/test_app.py": "from app import greet\n\ndef test_greet():\n    assert greet() == 'hello'\n",
        },
        "fix greet",
    )

    spec_path = tmp_path / "custom.yaml"
    spec_path.write_text(
        yaml.safe_dump(
            {
                "tasks": [
                    {
                        "id": "server-greet-1",
                        "repo": str(repo),
                        "base_commit": base_sha,
                        "solution_commit": sol_sha,
                        "instruction": "greet が 'hello' を返すようにする。",
                        "test_files": ["server/tests/test_app.py"],
                        "test_command": f"cd server && {shlex.quote(sys.executable)} -m pytest -q tests/test_app.py",
                        "docker_base": "ubuntu:24.04",
                        "setup": ["apt-get update", "apt-get install -y python3"],
                        "workdir": "/app",
                        "agent_timeout_sec": 900,
                        "verifier_timeout_sec": 300,
                        "build_timeout_sec": 1200,
                        "cpus": 4,
                        "memory_mb": 8192,
                        "network_mode": "no-network",
                    }
                ]
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )

    task_dir = generate_from_spec(spec_path, tmp_path / "out")[0]
    parsed = tomllib.loads((task_dir / "task.toml").read_text(encoding="utf-8"))
    assert parsed == {
        "schema_version": "1.4",
        "task": {"name": "localbench/server-greet-1"},
        "verifier": {"timeout_sec": 300.0, "environment_mode": "shared"},
        "agent": {"timeout_sec": 900.0},
        "environment": {
            "network_mode": "no-network",
            "cpus": 4,
            "memory_mb": 8192,
            "build_timeout_sec": 1200.0,
        },
    }
    dockerfile = (task_dir / "environment" / "Dockerfile").read_text(encoding="utf-8")
    assert "FROM ubuntu:24.04" in dockerfile
    assert "WORKDIR /app" in dockerfile
    assert "RUN apt-get update\nRUN apt-get install -y python3\n" in dockerfile

    work = tmp_path / "sim-subproj"
    shutil.copytree(task_dir / "environment" / "repo", work)
    assert _run_host_verifier(task_dir, work, tmp_path / "logs-s0" / "reward.txt")[1] == "0"
    assert _run_host_solution(task_dir, work).returncode == 0
    assert _run_host_verifier(task_dir, work, tmp_path / "logs-s1" / "reward.txt")[1] == "1"


def test_spec_validation_and_error_cases(tmp_path: Path):
    repo, base_sha, solution_sha = _make_bugfix_repo(tmp_path)
    base_spec = {
        "id": "valid-1",
        "repo": str(repo),
        "base_commit": base_sha,
        "solution_commit": solution_sha,
        "instruction": "直す",
        "test_files": ["tests/test_hidden.py"],
        "test_command": "pytest -q",
    }

    def write_spec(overrides: dict) -> Path:
        data = {**base_spec, **overrides}
        p = tmp_path / "bad.yaml"
        p.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
        return p

    for bad_override in (
        {"id": "Bad_ID"},
        {"id": "-starts-with-hyphen"},
        {"instruction": "   "},
        {"test_files": []},
        {"test_files": ["../escape.py"]},
        {"test_files": ["/abs/test.py"]},
        {"test_files": ["tests/a.py", "tests/a.py"]},
        {"workdir": "relative/path"},
        {"workdir": "/"},
        {"cpus": True},
        {"memory_mb": 0},
        {"network_mode": "allowlist"},
        {"unknown_field": 123},
    ):
        with pytest.raises(OwnTaskError):
            load_specs(write_spec(bad_override))

    # solution_commit に存在しないテストファイルは生成前に止める。
    with pytest.raises(OwnTaskError, match="テストファイルが無い"):
        generate_from_spec(write_spec({"test_files": ["tests/does_not_exist.py"]}), tmp_path / "out")

    # base_commit と solution_commit が同じならエラー。
    with pytest.raises(OwnTaskError, match="同じ commit"):
        generate_from_spec(write_spec({"solution_commit": base_sha}), tmp_path / "out")

    # test_files 以外に差分が無い場合はエラー。
    only_test_sha = _commit_files(repo, {"tests/test_extra.py": "def test_e(): assert True\n"}, "test only")
    with pytest.raises(OwnTaskError, match="test_files 以外の差分が無い"):
        generate_from_spec(
            write_spec(
                {"base_commit": solution_sha, "solution_commit": only_test_sha, "test_files": ["tests/test_extra.py"]}
            ),
            tmp_path / "out",
        )


def test_is_test_file_heuristics():
    assert is_test_file("tests/test_api.py")
    assert is_test_file("server/tests/fixtures/data.json")
    assert is_test_file("web/src/Button.test.tsx")
    assert is_test_file("web/src/App.spec.ts")
    assert is_test_file("pkg/calc_test.go")
    assert not is_test_file("src/contest.py")
    assert not is_test_file("src/latest.py")
    assert not is_test_file("docs/testing.md")


def test_cli_candidates_and_generate(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    repo, base_sha, solution_sha = _make_bugfix_repo(tmp_path)

    main(["candidates", str(repo)])
    cand_out = capsys.readouterr().out
    parsed = yaml.safe_load(cand_out)
    assert len(parsed["tasks"]) == 1
    assert parsed["tasks"][0]["base_commit"] == base_sha
    assert parsed["tasks"][0]["solution_commit"] == solution_sha
    assert parsed["tasks"][0]["instruction"] == ""

    spec_path = tmp_path / "cli-spec.yaml"
    parsed["tasks"][0]["instruction"] = "add を直す"
    parsed["tasks"][0]["test_command"] = _pytest_command("tests/test_hidden.py")
    spec_path.write_text(yaml.safe_dump(parsed, allow_unicode=True, sort_keys=False), encoding="utf-8")

    out_dir = tmp_path / "cli-out"
    main(["generate", str(spec_path), "--out", str(out_dir)])
    gen_out = capsys.readouterr().out.strip()
    assert Path(gen_out).is_dir()

    # --force 無しで再実行すると終了コード 1 で止まる。
    with pytest.raises(SystemExit) as exc:
        main(["generate", str(spec_path), "--out", str(out_dir)])
    assert exc.value.code == 1
    assert "--force" in capsys.readouterr().err

    # --force ありなら上書き成功。
    main(["generate", str(spec_path), "--out", str(out_dir), "--force"])
    assert Path(capsys.readouterr().out.strip()).is_dir()
