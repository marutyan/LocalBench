"""Harbor のデータセットから、コードベンチで使う課題を固定の乱数で選ぶ。

課題を一部だけ使うと選び方で結果が変わるので、選び方（シード、除外、件数）をこのスクリプトと
conf/bench/code_*.yaml の注記に残し、誰がいつ実行しても同じ課題になるようにする。

例（emma で実行する。データセットは harbor datasets download で取得済みのディレクトリ）:
  python3 scripts/select_tasks.py ~/.local/share/localbench/harbor/datasets/swe-bench-verified/swe-bench-verified \\
    --seed 20261220 --n 20 --exclude astropy__astropy-8872 ...
"""

from __future__ import annotations

import argparse
import random
import tomllib
from pathlib import Path


def task_names(dataset_dir: Path) -> list[str]:
    """データセットの各課題の task.toml から、Harbor が照合に使う課題名（[task] name）を読み、名前順に返す。"""
    names = []
    for task_toml in sorted(dataset_dir.glob("*/task.toml")):
        with task_toml.open("rb") as f:
            names.append(tomllib.load(f)["task"]["name"])
    return sorted(names)


def select(names: list[str], excluded: set[str], n: int, seed: int) -> list[str]:
    """除外を除いた課題から、シードを固定した乱数で n 件を選び、名前順に返す。"""
    # 除外はディレクトリ名（org/ を除いた部分）でも書けるようにする
    pool = [name for name in names if name not in excluded and name.split("/")[-1] not in excluded]
    missing = excluded - {name.split("/")[-1] for name in names} - set(names)
    if missing:
        raise SystemExit(f"除外に指定した課題がデータセットに無い: {sorted(missing)}")
    if len(pool) < n:
        raise SystemExit(f"候補が {len(pool)} 件しかなく、{n} 件を選べない")
    return sorted(random.Random(seed).sample(pool, n))


def main() -> None:
    """引数を読み、選んだ課題名を conf/bench の task_ids へ貼り付けられる YAML の形で標準出力へ出す。"""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--exclude", nargs="*", default=[])
    args = parser.parse_args()
    names = task_names(args.dataset_dir)
    chosen = select(names, set(args.exclude), args.n, args.seed)
    print(f"# 候補 {len(names)} 件、除外 {len(args.exclude)} 件、シード {args.seed} で {args.n} 件を選んだ")
    for name in chosen:
        print(f"  - {name}")


if __name__ == "__main__":
    main()
