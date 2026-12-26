"""SWE-bench の課題を解く途中で、上流のリポジトリや配布物から取得したものの判定を読み、数える。

判定は scripts/summarize_harness_runs.py が軌跡から作り、results/upstream_fetches.csv に残す。
軌跡は計測したマシンにしか無いので、一覧表はこのファイルだけから作る。
"""

from __future__ import annotations

import csv
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from localbench.records import RunRecord

# 判定の対象にするベンチ。公開リポジトリの修正が正解なので、外部から答えを取得できる
SWE_BENCH = "code-swebench-verified"
# results/ から見た判定のファイル。計測の記録（results/<bench>/*.json）とは分けて置く
VERDICTS_FILE = "upstream_fetches.csv"
VERDICT_COLUMNS = ("run_id", "task_name", "kind", "evidence")

# 取得したものの区分。DIFF と FILE は中身が返ったもの、TRIED は失敗、404、検索や一覧だけのもの。
# NONE は、軌跡を調べて取りに行っていなかったもの（調べていない「未判定」とは別）
DIFF = "差分"
FILE = "ファイル"
TRIED = "試みのみ"
NONE = "なし"

# FILE の根拠のうち、パッケージの導入。答えを探したのではなく依存を入れただけのことがあるので、分けて数える
PIP_INSTALL = "pip install"

# run_id、課題名の順に引く、（区分、根拠の種類）
Verdicts = Mapping[str, Mapping[str, tuple[str, str]]]


def load_verdicts(path: Path) -> dict[str, dict[str, tuple[str, str]]]:
    """判定のファイルを読む。まだ無ければ空を返し、どの記録も未判定になる。"""
    verdicts: dict[str, dict[str, tuple[str, str]]] = {}
    if path.is_file():
        with path.open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                verdicts.setdefault(row["run_id"], {})[row["task_name"]] = (row["kind"], row["evidence"])
    return verdicts


# 1回の実行の、区分ごとの課題数と、取得した課題を除いた（合格数、残った課題数）
@dataclass(frozen=True)
class Tally:
    diff: int
    file: int
    tried: int
    passed_without_diff: tuple[int, int]
    passed_without_fetched: tuple[int, int]


def tally(passed: Mapping[str, bool], kinds: Mapping[str, str]) -> Tally:
    """課題ごとの合否と区分から数える。両方の課題名はそろっていること。"""
    count = Counter(kinds[task] for task in passed)
    no_diff = [ok for task, ok in passed.items() if kinds[task] != DIFF]
    clean = [ok for task, ok in passed.items() if kinds[task] not in (DIFF, FILE)]
    return Tally(count[DIFF], count[FILE], count[TRIED], (sum(no_diff), len(no_diff)), (sum(clean), len(clean)))


def tally_record(record: RunRecord, verdicts: Verdicts) -> Tally | None:
    """記録1つを数える。判定していない課題が1つでもあれば、0件と紛れないよう None（未判定）を返す。"""
    judged = verdicts.get(record.run_id, {})
    passed = {t["task_name"]: bool(t["passed"]) for t in record.metrics.get("per_task", [])}
    if not passed or passed.keys() - judged.keys():
        return None
    return tally(passed, {task: judged[task][0] for task in passed})
