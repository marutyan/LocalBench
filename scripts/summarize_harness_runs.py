"""同じ重みと推論サーバでハーネスだけを替えたコードベンチの記録を集計し、比べる表を Markdown で出す。

合否、時間切れ、時間、ハーネスが数えたトークンは harbor_results の集計をそのまま使い、
キャッシュの効きと実際の速度は、ハーネスの数え方に左右されない推論サーバのログから計算する。

使い方（emma で。--match はジョブのディレクトリ名に含まれる文字列で、複数指定するとすべてを含むものだけを選ぶ）:
  uv run python scripts/summarize_harness_runs.py --match int4-q4k__muse15-int4-b1-gpu1-kvq8-dflash__
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from localbench.codebench.harbor_results import parse_trial_result, summarize_harbor_job

# LocalBench が Harbor に書かせるジョブの置き場所。推論サーバのログはこの下の _logs にある
_JOBS_DIR = Path("~/.local/share/localbench/harbor/jobs").expanduser()

# 推論サーバが1リクエストの終わりに書く行。行頭の時刻は使わず、task 番号でまとめる
_PROMPT = re.compile(r"\| task (\d+) \| prompt eval time =\s+([\d.]+) ms /\s+(\d+) tokens")
_EVAL = re.compile(r"\| task (\d+) \|\s+eval time =\s+([\d.]+) ms /\s+(\d+) tokens")
_DRAFT = re.compile(r"\| task \d+ \| draft acceptance = \S+ \(\s*(\d+) accepted /\s*(\d+) generated\)")
_RELEASE = re.compile(r"\| task (\d+) \| stop processing: n_tokens = (\d+), truncated = (\d+)")

# ツールの結果の本文に各ハーネスが決まった書式で書く終了コード。コマンドの出力と混同しないよう、書式の先頭だけを見る。
# Codex は「Process exited with code 1」か「Exit code: 1」、mini-SWE-agent は {"returncode": 1, ...}
_CODEX_EXIT = re.compile(
    r"\A(?:Chunk ID: .*\n)?Wall time: .*\n(?:Process exited with code|Output:\nExit code:) (-?\d+)"
)
_MINI_EXIT = re.compile(r'\A\{\s*"returncode": (-?\d+)')


# 1回の実行（run_id）の推論サーバのログから数えた合計。時間はミリ秒、トークンは件数
@dataclass
class ServerTotals:
    requests: int = 0
    aborted: int = 0
    prompt_tokens: int = 0
    new_prompt_tokens: int = 0
    prompt_ms: float = 0.0
    output_tokens: int = 0
    output_ms: float = 0.0
    draft_accepted: int = 0
    draft_generated: int = 0
    max_context: int = 0
    truncated: int = 0


def read_server_log(lines: Iterable[str], totals: ServerTotals) -> None:
    """推論サーバのログ1本を読み、totals に足す。"""
    # task 番号ごとの（新しく処理した入力の件数、ミリ秒）と（生成の件数、ミリ秒）
    prompt: dict[str, tuple[int, float]] = {}
    output: dict[str, tuple[int, float]] = {}
    for line in lines:
        if m := _PROMPT.search(line):
            prompt[m[1]] = (int(m[3]), float(m[2]))
        elif m := _EVAL.search(line):
            output[m[1]] = (int(m[3]), float(m[2]))
        elif m := _DRAFT.search(line):
            totals.draft_accepted += int(m[1])
            totals.draft_generated += int(m[2])
        elif m := _RELEASE.search(line):
            n_tokens = int(m[2])
            totals.max_context = max(totals.max_context, n_tokens)
            totals.truncated += int(m[3])
            if m[1] not in prompt or m[1] not in output:
                # 時間切れなどで接続が切れたリクエストは、時間の行が出ないまま終わる
                totals.aborted += 1
                continue
            new, prompt_ms = prompt.pop(m[1])
            generated, output_ms = output.pop(m[1])
            totals.requests += 1
            totals.new_prompt_tokens += new
            totals.prompt_ms += prompt_ms
            totals.output_tokens += generated
            totals.output_ms += output_ms
            # 終了時の n_tokens は入力と生成の合計（最後の1トークンは文脈に入らない）
            totals.prompt_tokens += n_tokens - generated + 1


def count_failed_calls(trajectory: dict[str, Any], harness_id: str) -> int:
    """エラーか 0 以外の終了コードを返したツール呼び出しを、3つのハーネスで近い意味になるように数える。

    localbench.codebench.tool_errors は本文を見ない決まりで、Codex 0.179.0 のコマンドの失敗を 0 件と数え、
    mini-SWE-agent は判定しないので、ここでは決まった書式の終了コードを読む。
    """
    failed = 0
    for step in trajectory["steps"]:
        if step.get("source") != "agent" or not step.get("tool_calls"):
            continue
        for result in (step.get("observation") or {}).get("results") or []:
            content = result.get("content")
            text = content if isinstance(content, str) else ""
            if harness_id == "claude-code":
                failed += (result.get("extra") or {}).get("tool_result_is_error") is True
            elif harness_id == "codex":
                exit_code = _CODEX_EXIT.match(text)
                failed += text.startswith("unsupported call:") or bool(exit_code and exit_code[1] != "0")
            elif harness_id == "mini-swe-agent":
                exit_code = _MINI_EXIT.match(text)
                failed += bool(exit_code and exit_code[1] != "0")
            else:
                raise ValueError(f"失敗の数え方を決めていないハーネス: {harness_id}")
    return failed


# 1つのジョブ（ハーネス × ベンチ）の集計結果
@dataclass
class Run:
    run_id: str
    harness: str
    bench: str
    metrics: dict[str, Any]
    failed_calls: int
    # 課題名ごとの、ハーネスが数えた（入力、出力）トークン
    tokens: dict[str, tuple[int | None, int | None]]
    server: ServerTotals | None


def load_run(job_dir: Path) -> Run:
    """ジョブのディレクトリと、同じ run_id の推論サーバのログを読む。"""
    run_id, _weights, _server, harness, bench = job_dir.name.split("__")
    failed_calls = 0
    tokens: dict[str, tuple[int | None, int | None]] = {}
    for path in sorted(job_dir.glob("*/result.json")):
        trial = parse_trial_result(json.loads(path.read_text(encoding="utf-8")), path.parent.name)
        tokens[trial.task_name] = (trial.input_tokens, trial.output_tokens)
        trajectory = path.parent / "agent" / "trajectory.json"
        if trajectory.is_file():
            failed_calls += count_failed_calls(json.loads(trajectory.read_text(encoding="utf-8")), harness)

    # 1回の実行に複数のハーネスが入ると、ログのどこがどのハーネスの分かを分けられない
    alone = len(list(job_dir.parent.glob(f"{run_id}__*"))) == 1
    # 再開した実行のログは、番号付きの別ファイルに分かれている（runner.server_log_path）
    logs = sorted((job_dir.parent / "_logs").glob(f"{run_id}-llama-server*.log"))
    server = ServerTotals() if alone and logs else None
    if server is not None:
        for log in logs:
            with log.open(encoding="utf-8", errors="replace") as lines:
                read_server_log(lines, server)
    return Run(run_id, harness, bench, summarize_harbor_job(job_dir, harness), failed_calls, tokens, server)


def _ratio(numerator: float, denominator: float, form: str) -> str:
    """割り算の結果を form の書式で返す。分母が 0 なら「不明」。"""
    return format(numerator / denominator, form) if denominator else "不明"


def _table(header: list[str], rows: list[list[str]]) -> str:
    """Markdown の表を作る。"""
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def overview_table(runs: list[Run]) -> str:
    """合否、時間、ハーネスが数えたトークン、ツール呼び出しの表。"""
    rows = []
    for r in runs:
        m = r.metrics
        minutes = m["time_per_task_min"]
        measured = m["total"] - m["time_missing"]
        rows.append(
            [
                r.harness,
                r.run_id,
                f"{m['passed']}/{m['total']}",
                str(m["timeouts"]),
                str(m["errors"]),
                "不明" if minutes is None else f"{minutes:.1f}",
                "不明" if minutes is None else f"{minutes * measured / 60:.2f}",
                *(f"{m[k]['total'] or 0:,}（欠損{m[k]['missing']}）" for k in ("input_tokens", "output_tokens")),
                f"{r.failed_calls}/{m['tool_calls']}（{_ratio(r.failed_calls, m['tool_calls'], '.1%')}）",
                "完了" if m["job_finished"] and m["job_task_limit"] is None else "試走か未完了",
            ]
        )
    header = ["ハーネス", "run_id", "合格", "時間切れ", "ほかの例外", "分/問", "合計時間"]
    return _table([*header, "入力トークン", "出力トークン", "失敗を返したツール", "状態"], rows)


def server_table(runs: list[Run]) -> str:
    """推論サーバのログから計算した、キャッシュの効きと速度の表。"""
    header = ["ハーネス", "リクエスト", "入力の合計", "新しく処理した入力", "キャッシュで済んだ割合", "生成トークン"]
    header += ["生成 tok/s", "入力処理 tok/s", "先読みの採用率", "最大の文脈長"]
    rows = []
    for r in runs:
        s = r.server
        if s is None:
            rows.append([r.harness, *["ログ無しか共有"] * (len(header) - 1)])
            continue
        rows.append(
            [
                r.harness,
                f"{s.requests:,}（中断{s.aborted}）",
                f"{s.prompt_tokens:,}",
                f"{s.new_prompt_tokens:,}",
                _ratio(s.prompt_tokens - s.new_prompt_tokens, s.prompt_tokens, ".1%"),
                f"{s.output_tokens:,}",
                _ratio(s.output_tokens * 1000, s.output_ms, ".1f"),
                _ratio(s.new_prompt_tokens * 1000, s.prompt_ms, ".0f"),
                _ratio(s.draft_accepted, s.draft_generated, ".1%"),
                f"{s.max_context:,}（切り捨て{s.truncated}）",
            ]
        )
    return _table(header, rows)


def _task_cell(run: Run, task: dict[str, Any] | None) -> str:
    """課題ごとの表の1マス。合否（不合格なら例外名も）、時間、入力/出力トークン（千）を書く。"""
    if task is None:
        return "—"
    result = "合格" if task["passed"] else f"不合格 {task['exception_type'] or ''}".strip()
    minutes = "不明" if task["duration_s"] is None else f"{task['duration_s'] / 60:.1f}分"
    counts = run.tokens.get(task["task_name"], (None, None))
    return f"{result} {minutes} " + "/".join("?" if n is None else f"{n / 1000:.0f}k" for n in counts)


def task_table(runs: list[Run]) -> str:
    """課題ごとの結果を、ハーネスを列にして並べた表。"""
    names = sorted({t["task_name"] for r in runs for t in r.metrics["per_task"]})
    # 同じハーネスの実行が複数あるときは、列の見出しに run_id も付けて区別する
    count = Counter(r.harness for r in runs)
    header = [r.harness if count[r.harness] == 1 else f"{r.harness} {r.run_id}" for r in runs]
    by_run = [{t["task_name"]: t for t in r.metrics["per_task"]} for r in runs]
    rows = [
        [name.rsplit("/", 1)[-1], *(_task_cell(r, tasks.get(name)) for r, tasks in zip(runs, by_run, strict=True))]
        for name in names
    ]
    return _table(["課題", *header], rows)


def main() -> None:
    """引数で選んだジョブを、ベンチごとに3つの表へまとめて標準出力へ書く。"""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--match", action="append", required=True, help="ジョブのディレクトリ名に含まれる文字列")
    parser.add_argument("--jobs-dir", type=Path, default=_JOBS_DIR)
    args = parser.parse_args()

    dirs = [d for d in sorted(args.jobs_dir.glob("*__*__*__*__*")) if all(m in d.name for m in args.match)]
    if not dirs:
        parser.error(f"--match に合うジョブが {args.jobs_dir} に無い")
    runs = [load_run(d) for d in dirs]
    for bench in dict.fromkeys(r.bench for r in runs):
        selected = sorted((r for r in runs if r.bench == bench), key=lambda r: (r.harness, r.run_id))
        print(f"## {bench}\n\n{overview_table(selected)}\n\n推論サーバのログから:\n\n{server_table(selected)}\n")
        print(f"課題ごと（合否、時間、ハーネスが数えた入力/出力トークン）:\n\n{task_table(selected)}\n")


if __name__ == "__main__":
    main()
