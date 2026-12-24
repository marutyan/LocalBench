"""ハーネスがローカルの推論サーバにつながり、ファイルを直せるかを確かめる最小の課題。

calc.py の足し算が引き算になっているバグを直させ、test_calc.py が通るかで合否を決める。
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
from pathlib import Path

# ハーネスに渡す指示。どのハーネスでも同じ文を使う
PROMPT = (
    "There is a bug in calc.py in the current directory, so `python3 test_calc.py` fails. "
    "Fix calc.py so that `python3 test_calc.py` prints OK. Do not modify test_calc.py."
)

# 課題の初期状態（足し算が引き算になっている）と、合否を決めるテスト
_CALC = "def add(a, b):\n    return a - b\n"
_TEST = 'from calc import add\n\nassert add(2, 3) == 5\nassert add(-1, 1) == 0\nprint("OK")\n'


def create(workdir: Path) -> str:
    """課題のファイルを作って git の初期 commit をし、テストファイルの sha256 を返す。"""
    workdir.mkdir(parents=True, exist_ok=True)
    (workdir / "calc.py").write_text(_CALC)
    (workdir / "test_calc.py").write_text(_TEST)
    # Codex などは git 管理下の作業場所を前提にするため、初期 commit を作っておく
    for command in (
        ["git", "init", "-q"],
        ["git", "-c", "user.name=localbench", "-c", "user.email=localbench@localhost", "add", "."],
        ["git", "-c", "user.name=localbench", "-c", "user.email=localbench@localhost", "commit", "-qm", "task"],
    ):
        subprocess.run(command, cwd=workdir, check=True, capture_output=True)
    return hashlib.sha256(_TEST.encode()).hexdigest()


def verify(workdir: Path, test_sha256: str) -> tuple[bool, str]:
    """テストファイルが書き換えられておらず、テストが通れば合格とする。理由も返す。"""
    test = workdir / "test_calc.py"
    if not test.exists() or hashlib.sha256(test.read_bytes()).hexdigest() != test_sha256:
        return False, "test_calc.py が変更された"
    # ハーネスが修正前に作った古いバイトコードで誤判定しないよう、キャッシュを消して書かずに実行する
    shutil.rmtree(workdir / "__pycache__", ignore_errors=True)
    result = subprocess.run(["python3", "-B", "test_calc.py"], cwd=workdir, capture_output=True, text=True, timeout=30)
    if result.returncode == 0 and result.stdout.strip() == "OK":
        return True, "テストが通った"
    return False, f"テストが失敗した: {(result.stderr or result.stdout).strip()[-300:]}"
