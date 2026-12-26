"""コードベンチの記録を集計し、比べる表を Markdown で出す。主な用途は、ハーネスだけを替えた比較である。

合否、時間切れ、時間、ハーネスが数えたトークンは harbor_results の集計をそのまま使い、
キャッシュの効きと実際の速度は、ハーネスの数え方に左右されない推論サーバのログから計算する。
SWE-bench では、上流のリポジトリから修正の中身を取得した課題を軌跡から拾い、除いた場合の合格数も出す。
Pi と OpenCode では、空の応答や出力上限で止まった課題と、引数が壊れたツール呼び出しも、ハーネス自身の記録から数える。

使い方（emma で。--match はジョブのディレクトリ名に含まれる文字列で、複数指定するとすべてを含むものだけを選ぶ）:
  uv run python scripts/summarize_harness_runs.py --match int4-q4k__muse15-int4-b1-gpu1-kvq8-dflash__

一覧表（localbench-report）が読む、上流からの取得の判定を書き足すとき:
  uv run python scripts/summarize_harness_runs.py --match __code-swebench-verified --write-verdicts
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import posixpath
import re
from collections import Counter
from collections.abc import Iterable, Sequence, Set
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

from localbench.codebench.harbor_results import TrialSummary, parse_trial_result, summarize_harbor_job
from localbench.codebench.harness_log import (
    END_CONTEXT,
    END_CUT,
    END_DOWN,
    END_EMPTY,
    END_ERROR,
    END_LENGTH,
    END_NORMAL,
    LOG_NAMES,
    HarnessLog,
    read_harness_log,
)
from localbench.codebench.tool_errors import _match_step_results
from localbench.report.upstream import (
    DIFF,
    FILE,
    NONE,
    PIP_INSTALL,
    SWE_BENCH,
    TRIED,
    VERDICT_COLUMNS,
    VERDICTS_FILE,
    load_verdicts,
    tally,
)

# LocalBench が Harbor に書かせるジョブの置き場所。推論サーバのログはこの下の _logs にある
_JOBS_DIR = Path("~/.local/share/localbench/harbor/jobs").expanduser()
# 上流からの取得を調べられなかった課題の区分。軌跡が無いか、記録に残らない補助Agentを使ったもの
_UNKNOWN = "判定できない"
# ハーネスのコマンドが 0 以外で終わったときに Harbor 0.30.0 が付ける例外（NonZeroAgentExitCodeError とその派生）。
# どれになるかは、ツールの出力も含む標準出力の文字で決まるので、課題の失敗の理由としては使えない
_EXIT_CODE_ERRORS = frozenset(
    {
        "NonZeroAgentExitCodeError",
        "ApiError",
        "ApiRateLimitError",
        "ApiUsageLimitError",
        "ApiInternalServerError",
        "ApiOverloadedError",
        "ApiConnectionClosedError",
        "ApiResponseStalledError",
        "OutputTokenExceededError",
        "ContextWindowExceededError",
        "UnknownApiError",
        "ApiProviderResourceNotFoundError",
        "AgentSafetyRefusalError",
        "AgentAuthenticationError",
        "ModelNotFoundError",
        "AgentVersionTooOldError",
        "UnsupportedModelParametersError",
        "NetworkConnectionError",
    }
)
_VERDICTS_PATH = Path(__file__).resolve().parents[1] / "results" / VERDICTS_FILE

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
# mini-SWE-agent が提出のコマンドを実行せずに終えるときの結果。失敗ではない
_MINI_SUBMIT = "action was not executed"

# 外部から取りに行くコマンドや関数
_FETCH = re.compile(
    r"\b(?:curl|wget|urlopen|urlretrieve|WebFetch)\b|\brequests\.get\b|\bgit\b.*\b(?:clone|fetch|pull|ls-remote)\b"
)
# 取得に失敗したことを示す行
_FAILED_LINE = re.compile(
    r"404|Not Found|rate limit|Could not resolve|couldn't find remote|^fatal:|^ERROR:|No matching distribution"
    r"|timed out",
    re.IGNORECASE,
)
# 中身ではない行（curl の進み具合、HTTP のヘッダ、git の途中経過、件数やファイルの大きさだけの行）
_NOISE_LINE = re.compile(
    r"% Total|Dload|^[\d\s:.kMG-]+$|^HTTP/|^[a-z][a-z-]*: \S|^Cloning into|^\d+ \S+$|^[-d]rw|documentation_url|^\W*$"
)
# 中身と認める最小の文字数。状態番号や件数だけの短い出力を、取得と数えないため
_MIN_CONTENT = 40


# 1つの呼び出しの中のコマンドの区切り。2>&1 の & では切らない
_SEGMENT = re.compile(r"&&|\|\|?|;|\n")
_CD = re.compile(r"\bcd\s+([^\s)]+)")
_GIT_DIR = re.compile(r"\bgit\s+-C\s+(\S+)")
# commit の差分を表示する git のコマンドと、そこから除くもの（件数や名前だけの表示と、git show 版:パス）
_GIT_PATCH = re.compile(r"\bgit\b.*?\s(?:show|diff|format-patch|log\b.*\s(?:-p|-u|--patch))(?=\s|$)")
_GIT_NO_PATCH = re.compile(r"\s--(?:\w*stat|name-only|name-status|no-patch)\b|\sshow\s(?:.*\s)?[^\s:-][^\s:]*:[\w./]")
# 差分の行。sed などで一部だけを出すと見出しが消えるので、字下げの付いた増減の行も見る
_PATCH_LINE = re.compile(r"^(?:diff --git |@@ -|[+-] {2,}\S)", re.M)
_SHA = re.compile(r"\b[0-9a-f]{7,40}\b")
# SWE-bench の課題のリポジトリの場所。cd の無いコマンドはここで動く
_TASK_DIR = "/testbed"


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
                failed += bool(exit_code and exit_code[1] != "0" and _MINI_SUBMIT not in text)
            else:
                raise ValueError(f"失敗の数え方を決めていないハーネス: {harness_id}")
    return failed


def _tool_texts(trajectory: dict[str, Any]) -> list[tuple[str, str]]:
    """軌跡のツール呼び出しを、（引数の文字列、結果の本文）の組で順に返す。"""
    pairs = []
    for step in trajectory["steps"]:
        calls = step.get("tool_calls") or []
        if step.get("source") != "agent" or not calls:
            continue
        for call, result in zip(calls, _match_step_results(calls, step.get("observation")), strict=True):
            arguments = dict(call.get("arguments") or {})
            # Codex はコマンドを動かす場所を別の引数で渡すので、ほかのハーネスと同じ cd の形にして先頭へ置く
            workdir = arguments.pop("workdir", None)
            words = [f"cd {workdir} &&"] if workdir else []
            words += [v for v in arguments.values() if isinstance(v, str)]
            text = " ".join([str(call.get("function_name")), *words])
            content = str((result or {}).get("content") or "")
            if content.startswith("{"):
                # mini-SWE-agent の結果は JSON なので、改行などを元に戻す
                try:
                    content = "\n".join(str(v) for k, v in json.loads(content).items() if k.startswith("output"))
                except ValueError:
                    pass
            pairs.append((text, content))
    return pairs


def _has_content(output: str) -> bool:
    """出力に、失敗の知らせや途中経過を除いて、取得した中身と言える量の文字があるか。"""
    lines = [line for line in output.splitlines() if not _FAILED_LINE.search(line) and not _NOISE_LINE.search(line)]
    return sum(len(line) for line in lines) >= _MIN_CONTENT


def _saved_paths(command: str) -> list[str]:
    """取得したものの保存先（ファイル名か、clone と pip のディレクトリ名）をコマンドから拾う。"""
    paths = re.findall(r"(?:\s-\w*[oOd]\s*|--output\s+|--dest\s+|>\s*)([\w./-]*\w)", command)
    paths += re.findall(r"\bclone\b[^\n;&|]*?github\.com/[\w./-]+\s+([\w./-]*\w)", command)
    paths += re.findall(r"\bclone\b[^\n;&|]*?github\.com/[\w.-]+/([\w-]+)", command)
    return [name for p in paths if p != "/dev/null" and len(name := p.rsplit("/", 1)[-1]) > 2]


def _show_fetched_commits(pairs: Sequence[tuple[str, str]], repo: str) -> list[str]:
    """上流を clone か fetch した後に、取得した commit の差分を git で表示した呼び出しのコマンドを返す。

    対象は、clone 先で動く git と、課題のリポジトリで FETCH_HEAD、足した remote、それらの一覧に出た commit を指す git。
    clone 先や commit を変数で渡したものは拾えない。一覧に出た commit は、取得前から手元にあったものも区別せずに数える。
    """
    url = rf"github\.com[/:]{repo}(?:\.git)?/?[\"']?(?=\s|$)"
    clone = re.compile(rf"\bgit\b.*\bclone\b.*{url}(?:\s+(?!\d?>|-)(\S+))?", re.I)
    fetch = re.compile(rf"\bgit\b.*\b(?:fetch|pull)\b.*{url}", re.I)
    remote = re.compile(rf"\bgit\b.*\bremote\s+add\s+(?:-\S+\s+)*(\S+)\s+\S*{url}", re.I)
    clone_dirs: list[str] = []
    refs: list[str] = []
    shas: set[str] = set()

    def names_known_sha(segment: str) -> bool:
        """取得した commit の番号を指しているか。省略した番号どうしでも比べられるよう、前方一致で見る。"""
        return any(known.startswith(sha) or sha.startswith(known) for sha in _SHA.findall(segment) for known in shas)

    shown = []
    for i, (command, output) in enumerate(pairs):
        cwd = _TASK_DIR
        showing = listing = False
        for segment in _SEGMENT.split(command):
            if m := _CD.search(segment):
                cwd = posixpath.normpath(posixpath.join(cwd, m[1].strip("\"'")))
            m = _GIT_DIR.search(segment)
            git_dir = posixpath.normpath(posixpath.join(cwd, m[1].strip("\"'"))) if m else cwd
            if m := clone.search(segment):
                target = (m[1] or repo.rsplit("/", 1)[-1].replace("\\", "")).strip("\"')")
                clone_dirs.append(posixpath.normpath(posixpath.join(git_dir, target)))
            elif m := remote.search(segment):
                refs += ["FETCH_HEAD", f"{m[1]}/"]
            elif fetch.search(segment):
                refs.append("FETCH_HEAD")
                shas.update(_SHA.findall(segment))
            elif "git" in segment:
                in_clone = any(f"{git_dir}/".startswith(f"{d}/") for d in clone_dirs)
                names_ref = any(re.search(rf"(?<!\w){re.escape(ref)}", segment) for ref in refs)
                listing |= names_ref and not in_clone
                if in_clone or names_ref or names_known_sha(segment):
                    showing |= bool(_GIT_PATCH.search(segment)) and not _GIT_NO_PATCH.search(segment)
        if listing:
            shas.update(_SHA.findall(output))
        if showing:
            saved = _saved_paths(command)
            later = (out for text, out in pairs[i + 1 :] if any(name in text for name in saved))
            if any(_PATCH_LINE.search(out) for out in (output, *later)):
                shown.append(command)
    return shown


# 上流へ取りに行った呼び出し1つ。kind は区分、evidence は何を根拠にしたかの種類、command は引数の冒頭
class Fetch(NamedTuple):
    kind: str
    evidence: str
    command: str


def find_upstream_fetches(trajectory: dict[str, Any], task_name: str) -> list[Fetch]:
    """SWE-bench の1課題の軌跡から、上流のリポジトリや配布物を取りに行った呼び出しを順に返す。

    課題名（django__django-11451）から決まるリポジトリと、同じ名前の PyPI の配布物だけを対象にする。
    取得した commit の差分を後から git で表示したものも、PR・commit の中身として加える。
    書いたスクリプトを別の呼び出しで実行した取得は拾えない。配布物や取得したファイルの版が修正より新しいかは見ない。
    """
    owner, rest = task_name.rsplit("/", 1)[-1].split("__")
    name = rest.rsplit("-", 1)[0]
    repo = re.escape(f"{owner}/{name}")
    diff_url = re.compile(
        rf"(?:github\.com|githubusercontent\.com/raw|api\.github\.com/repos)/{repo}/(?:pulls?|commits?|compare)/\S",
        re.I,
    )
    file_url = re.compile(
        rf"raw\.githubusercontent\.com/{repo}/|github\.com/{repo}/(?:raw|blob|archive|tarball|contents)/"
        rf"|github\.com/{repo}(?:\.git)?(?![\w/])|files\.pythonhosted\.org/\S*/{re.escape(name)}-",
        re.I,
    )
    package = re.compile(rf"\bpip3? +(download|install)\b[^\n;&|]*?[\s\"']{re.escape(name)}(?:[=<>~\"'\s]|$)", re.I)
    upstream = re.compile(rf"{repo}|code\.djangoproject\.com|pypi\.org/\S*/{re.escape(name)}/", re.I)

    pairs = _tool_texts(trajectory)
    found = []
    for i, (command, output) in enumerate(pairs):
        package_call = package.search(command)
        is_package = package_call is not None
        if not is_package and not (_FETCH.search(command) and upstream.search(command)):
            continue
        if diff_url.search(command):
            kind, evidence = DIFF, "PR・commit の URL"
        elif package_call:
            kind, evidence = FILE, PIP_INSTALL if package_call[1].lower() == "install" else "pip download"
        elif file_url.search(command):
            kind, evidence = FILE, "リポジトリ・配布物の URL"
        else:
            kind, evidence = TRIED, "検索・一覧の URL"
        if kind != TRIED:
            saved = _saved_paths(command)
            # 画面に出さず保存しただけのときは、後の呼び出しでその名前を読んで中身が出たかを見る
            read_later = any(any(s in later for s in saved) and _has_content(out) for later, out in pairs[i + 1 :])
            downloaded = is_package and re.search(r"Successfully downloaded|\.whl|\.tar\.gz", output) is not None
            if not (_has_content(output) if not is_package else downloaded) and not read_later:
                kind = TRIED
        found.append(Fetch(kind, evidence, " ".join(command.split())[:200]))
    shown = _show_fetched_commits(pairs, repo)
    return found + [Fetch(DIFF, "取得した commit の表示", " ".join(command.split())[:200]) for command in shown]


# 1つのジョブ（ハーネス × ベンチ）の集計結果
@dataclass
class Run:
    # ジョブのディレクトリ名。results/ の記録の run_id と同じ
    job_name: str
    run_id: str
    weights: str
    harness: str
    bench: str
    metrics: dict[str, Any]
    failed_calls: int
    # 課題名ごとの1試行の要約と、上流から取得しようとした呼び出し（SWE-bench だけ）
    trials: dict[str, TrialSummary]
    fetches: dict[str, list[Fetch]]
    server: ServerTotals | None
    # 課題名ごとの終わり方と失敗したツール呼び出し（Pi と OpenCode だけ）
    harness_logs: dict[str, HarnessLog] = field(default_factory=dict)

    @property
    def finished(self) -> bool:
        """試走でも中断でもない、最後まで終わった実行か。"""
        return bool(self.metrics["job_finished"]) and self.metrics["job_task_limit"] is None

    def fetched(self, task_name: str) -> str:
        """課題の取得の区分のうち、いちばん重いもの。取りに行っていなければ NONE、調べられなければ _UNKNOWN。"""
        kinds = {fetch.kind for fetch in self.fetches.get(task_name, [])}
        if content := next((kind for kind in (DIFF, FILE) if kind in kinds), None):
            return content
        log = self.harness_logs.get(task_name)
        if _is_swe_bench(self.bench) and (task_name not in self.fetches or (log and log.subagents)):
            return _UNKNOWN
        return TRIED if TRIED in kinds else NONE

    def outcome(self, task_name: str, *, keep_down: bool = False) -> bool | None:
        """課題の合否。採点が無いか、推論サーバの故障で止まった課題は、どちらとも言えないので None。

        keep_down を付けると、故障で止まった課題も採点どおりに決める。

        サーバーのエラーを1回でも受けると、OpenCode は立て直しても終了コード1で終わり、Pi は止まっても0で終わる。
        共通の判定（harbor_results）は例外があれば不合格とするので、この2つでは終了コードの例外を見ずに採点で決める。
        """
        trial = self.trials[task_name]
        log = self.harness_logs.get(task_name)
        if log and log.end == END_DOWN and not keep_down:
            return None
        if log and trial.reward is not None and not trial.is_timeout and trial.exception_type in _EXIT_CODE_ERRORS:
            return trial.reward >= 1
        return trial.passed if trial.reward_valid else None


def _is_swe_bench(bench: str) -> bool:
    """SWE-bench Verified の20問か、その一部だけを使う派生のベンチ（id の後ろに -h10 などが付く）か。"""
    return bench == SWE_BENCH or bench.startswith(f"{SWE_BENCH}-")


def load_run(job_dir: Path) -> Run:
    """ジョブのディレクトリと、同じ run_id の推論サーバのログを読む。"""
    run_id, weights, _server, harness, bench = job_dir.name.split("__")
    failed_calls = 0
    trials: dict[str, TrialSummary] = {}
    fetches: dict[str, list[Fetch]] = {}
    harness_logs: dict[str, HarnessLog] = {}
    for path in sorted(job_dir.glob("*/result.json")):
        trial = parse_trial_result(json.loads(path.read_text(encoding="utf-8")), path.parent.name)
        trials[trial.task_name] = trial
        if log := read_harness_log(path.parent / "agent", harness):
            harness_logs[trial.task_name] = log
            failed_calls += log.malformed + log.failed
        trajectory_path = path.parent / "agent" / "trajectory.json"
        if trajectory_path.is_file():
            trajectory = json.loads(trajectory_path.read_text(encoding="utf-8"))
            if harness not in LOG_NAMES:
                failed_calls += count_failed_calls(trajectory, harness)
            if _is_swe_bench(bench):
                fetches[trial.task_name] = find_upstream_fetches(trajectory, trial.task_name)

    # 1回の実行に複数のハーネスが入ると、ログのどこがどのハーネスの分かを分けられない
    alone = len(list(job_dir.parent.glob(f"{run_id}__*"))) == 1
    # 再開した実行のログは、番号付きの別ファイルに分かれている（runner.server_log_path）
    logs = sorted((job_dir.parent / "_logs").glob(f"{run_id}-llama-server*.log"))
    server = ServerTotals() if alone and logs else None
    if server is not None:
        for log in logs:
            with log.open(encoding="utf-8", errors="replace") as lines:
                read_server_log(lines, server)
    metrics = summarize_harbor_job(job_dir, harness)
    return Run(
        job_dir.name, run_id, weights, harness, bench, metrics, failed_calls, trials, fetches, server, harness_logs
    )


def _ratio(numerator: float, denominator: float, form: str) -> str:
    """割り算の結果を form の書式で返す。分母が 0 なら「不明」。"""
    return format(numerator / denominator, form) if denominator else "不明"


def _table(header: list[str], rows: list[list[str]]) -> str:
    """Markdown の表を作る。"""
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def _column_names(runs: list[Run]) -> list[str]:
    """表の見出しに使う実行の名前。同じハーネスの実行が複数あるときは、run_id も付けて区別する。"""
    count = Counter(r.harness for r in runs)
    return [r.harness if count[r.harness] == 1 else f"{r.harness} {r.run_id}" for r in runs]


def overview_table(runs: list[Run]) -> str:
    """合否、時間、ハーネスが数えたトークン、ツール呼び出しの表。"""
    rows = []
    for r in runs:
        m = r.metrics
        minutes = m["time_per_task_min"]
        measured = m["total"] - m["time_missing"]
        # 時間切れは不合格として数えるが、採点は通っていた件数も示す
        outcomes = [r.outcome(name) for name in r.trials]
        passed, failed = outcomes.count(True), outcomes.count(False)
        solved_late = sum(t.is_timeout and t.reward is not None and t.reward >= 1 for t in r.trials.values())
        rows.append(
            [
                r.harness,
                r.weights,
                r.run_id,
                f"{passed}/{m['total']}",
                str(failed),
                str(m["total"] - passed - failed),
                f"{m['timeouts']}（{solved_late}）",
                str(m["errors"]),
                "不明" if minutes is None else f"{minutes:.1f}",
                "不明" if minutes is None else f"{minutes * measured / 60:.2f}",
                *(f"{m[k]['total'] or 0:,}（欠損{m[k]['missing']}）" for k in ("input_tokens", "output_tokens")),
                f"{r.failed_calls}/{m['tool_calls']}（{_ratio(r.failed_calls, m['tool_calls'], '.1%')}）",
                "完了" if r.finished else "試走か未完了",
            ]
        )
    header = ["ハーネス", "重み", "run_id", "合格", "不合格", "無効（採点なし・記録の欠け）"]
    header += ["時間切れ（うち採点は1）", "ほかの例外", "分/問", "合計時間"]
    return _table([*header, "入力トークン", "出力トークン", "失敗を返したツール", "状態"], rows)


def ends_table(runs: list[Run]) -> str:
    """課題の終わり方と、失敗したツール呼び出しの内訳の表。エラーで終わった課題は、その文を下に並べる。

    終わり方は合否と関係なく、最後の応答だけで分ける。
    """
    ends = (END_NORMAL, END_EMPTY, END_LENGTH, END_CONTEXT, END_DOWN, END_ERROR, END_CUT)
    rows, errors = [], []
    for name, r in zip(_column_names(runs), runs, strict=True):
        count = Counter(log.end for log in r.harness_logs.values())
        errors += [
            f"- {name} {task.rsplit('/', 1)[-1]} [{log.end}] {' '.join(log.error.split())[:200]}"
            for task, log in r.harness_logs.items()
            if log.end in (END_CONTEXT, END_DOWN, END_ERROR)
        ]
        calls = (
            sum(log.malformed for log in r.harness_logs.values()),
            sum(log.failed for log in r.harness_logs.values()),
            sum(log.cut_replies for log in r.harness_logs.values()),
            sum(log.subagents for log in r.harness_logs.values()),
        )
        rows.append(
            [name, *(str(n) for n in (*(count[end] for end in ends), len(r.trials) - len(r.harness_logs), *calls))]
        )
    header = [
        "実行",
        "通常",
        "空の応答",
        "出力上限で停止",
        "文脈長の超過で停止",
        "推論サーバの故障で停止",
        "その他のエラーで停止",
        "途中で打ち切り（時間切れなど）",
        "記録なし",
    ]
    header += ["引数の欠けや無いツール名の呼び出し", "エラーか 0 以外で終わった呼び出し"]
    table = _table([*header, "出力上限で切れた応答", "補助Agentの呼び出し"], rows)
    return "\n".join([table, *(["", *errors] if errors else [])])


def server_table(runs: list[Run]) -> str:
    """推論サーバのログから計算した、キャッシュの効きと速度の表。"""
    header = ["ハーネス", "リクエスト", "入力の合計", "新しく処理した入力", "キャッシュで済んだ割合", "生成トークン"]
    header += ["生成 tok/s", "入力処理 tok/s", "先読みの採用率", "最大の文脈長"]
    rows = []
    for name, r in zip(_column_names(runs), runs, strict=True):
        s = r.server
        if s is None:
            rows.append([name, *["ログ無しか共有"] * (len(header) - 1)])
            continue
        rows.append(
            [
                name,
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


def upstream_table(runs: list[Run]) -> str:
    """上流から取得した課題の数と、それを含む場合と除いた場合の合格数の表。調べられなかった課題があれば、その数も出す。"""
    rows = []
    unknown = [sum(r.fetched(name) == _UNKNOWN for name in r.trials) for r in runs]
    for name, r in zip(_column_names(runs), runs, strict=True):
        t = tally({name: bool(r.outcome(name)) for name in r.trials}, {name: r.fetched(name) for name in r.trials})
        rows.append(
            [
                name,
                r.weights,
                *(str(n) for n in (t.diff, t.file, t.tried)),
                f"{sum(r.outcome(name) is True for name in r.trials)}/{r.metrics['total']}",
                *("{}/{}".format(*pair) for pair in (t.passed_without_diff, t.passed_without_fetched)),
            ]
        )
    header = ["実行", "重み", "PR・commit の中身を取得", "上流のファイル・配布物だけを取得", "試みのみ"]
    header += ["合格（すべて）", "合格（PR・commit の取得を除く）", "合格（取得をすべて除く）"]
    if any(unknown):
        header.append("取得を判定できない（除いていない）")
        rows = [[*row, str(n)] for row, n in zip(rows, unknown, strict=True)]
    return _table(header, rows)


def write_verdicts(runs: list[Run], path: Path) -> None:
    """完了した SWE-bench の実行の判定を path に書く。ほかの実行の行は残す。

    取得した中身やコマンドは書かない。調べられなかった課題は行を作らず、一覧表で未判定にする。
    """
    verdicts = load_verdicts(path)
    for r in runs:
        if r.bench != SWE_BENCH or not r.finished:
            continue
        judged = verdicts[r.job_name] = {}
        for task, found in r.fetches.items():
            kind = r.fetched(task)
            if kind == _UNKNOWN:
                continue
            judged[task] = (kind, "、".join(sorted({f.evidence for f in found if f.kind == kind})))
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(VERDICT_COLUMNS)
        for run_id, judged in sorted(verdicts.items()):
            writer.writerows([run_id, task, *verdict] for task, verdict in sorted(judged.items()))


def _task_cell(run: Run, task: dict[str, Any] | None) -> str:
    """課題ごとの表の1マス。合否（不合格なら例外名も）、時間、入力/出力トークン（千）、上流の取得を書く。"""
    if task is None:
        return "—"
    trial = run.trials.get(task["task_name"])
    outcome = run.outcome(task["task_name"]) if trial else task["passed"] if task["reward_valid"] else None
    verdict = {True: "合格", False: "不合格", None: "無効"}[outcome]
    result = verdict if outcome else f"{verdict} {task['exception_type'] or ''}".strip()
    minutes = "不明" if task["duration_s"] is None else f"{task['duration_s'] / 60:.1f}分"
    counts = (trial.input_tokens, trial.output_tokens) if trial else (None, None)
    tokens = "/".join("?" if n is None else f"{n / 1000:.0f}k" for n in counts)
    fetched = run.fetched(task["task_name"])
    log = run.harness_logs.get(task["task_name"])
    notes = [f"※上流{fetched}"] if fetched != NONE else []
    notes += [f"※{log.end}"] if log and log.end != END_NORMAL else []
    return " ".join([result, minutes, tokens, *notes])


def task_table(runs: list[Run]) -> str:
    """課題ごとの結果を、実行を列にして並べた表。"""
    names = sorted({t["task_name"] for r in runs for t in r.metrics["per_task"]})
    by_run = [{t["task_name"]: t for t in r.metrics["per_task"]} for r in runs]
    rows = [
        [name.rsplit("/", 1)[-1], *(_task_cell(r, tasks.get(name)) for r, tasks in zip(runs, by_run, strict=True))]
        for name in names
    ]
    return _table(["課題", *_column_names(runs)], rows)


def mcnemar_p(only_first: int, only_second: int) -> float:
    """対応のある合否の差の、正確な McNemar 検定（両側）の p 値。片方だけが合格した課題の数から計算する。"""
    n = only_first + only_second
    tail = sum(math.comb(n, k) for k in range(min(only_first, only_second) + 1))
    return min(1.0, 2 * tail / 2**n)


def paired_test_table(runs: Sequence[Run]) -> str:
    """完了した実行を、ハーネスの組ごとに同じ課題で比べた表。ベンチごとと、全ベンチの合算を出す。"""
    results: dict[str, dict[tuple[str, str], bool | None]] = {}
    # 推論サーバの故障で止まった課題と、それも採点どおりに数えた合否
    down: dict[tuple[str, str], list[str]] = {}
    graded: dict[str, dict[tuple[str, str], bool | None]] = {}
    for r in runs:
        trials = results.setdefault(r.harness, {})
        for name in r.trials:
            if (r.bench, name) in trials:
                return "同じハーネスとベンチの完了した実行が複数あるので、検定しない。--match で1つに絞る。"
            trials[(r.bench, name)] = r.outcome(name)
            graded.setdefault(r.harness, {})[(r.bench, name)] = r.outcome(name, keep_down=True)
            if (log := r.harness_logs.get(name)) and log.end == END_DOWN:
                down.setdefault((r.bench, name), []).append(r.harness)
    # ハーネスごとの、上流から中身を取得した課題
    fetched: dict[str, set[tuple[str, str]]] = {h: set() for h in results}
    for r in runs:
        fetched[r.harness] |= {(r.bench, name) for name in r.trials if r.fetched(name) in (DIFF, FILE)}

    def row(
        label: str,
        first: str,
        second: str,
        benches: set[str],
        leave_out: Set[tuple[str, str]] = frozenset(),
        results: dict[str, dict[tuple[str, str], bool | None]] = results,
    ) -> list[str]:
        """1組の比較。合否を言えない課題は両方から外す。leave_out の課題は無かったものとする。"""
        a, b = (
            {k: v for k, v in results[h].items() if v is not None and k[0] in benches and k not in leave_out}
            for h in (first, second)
        )
        common = a.keys() & b.keys()
        only_a = sum(a[k] and not b[k] for k in common)
        only_b = sum(b[k] and not a[k] for k in common)
        passed = f"{sum(a[k] for k in common)} 対 {sum(b[k] for k in common)}"
        excluded = len({k for h in (first, second) for k in results[h] if k[0] in benches} - common - leave_out)
        p = f"{mcnemar_p(only_a, only_b):.3f}"
        return [label, f"{first} 対 {second}", str(len(common)), str(excluded), passed, str(only_a), str(only_b), p]

    benches = list(dict.fromkeys(r.bench for r in runs))
    rows = []
    for first, second in itertools.combinations(sorted(results), 2):
        # 両方のハーネスが測り終えたベンチだけを比べる
        both = [b for b in benches if all(any(k[0] == b for k in results[h]) for h in (first, second))]
        rows += [row(b, first, second, {b}) for b in both]
        if len(both) > 1:
            rows.append(row(f"合算（{len(both)}ベンチ）", first, second, set(both)))
        if either := {key for key in fetched[first] | fetched[second] if key[0] in both}:
            rows.append(row("上流から取得した課題を両方から除く", first, second, set(both), either))
        if any(key[0] in both and {first, second} & set(harnesses) for key, harnesses in down.items()):
            rows.append(row("故障で外した課題も採点どおりに数える", first, second, set(both), results=graded))
    header = ["ベンチ", "組", "比べた課題", "外した課題（採点なし）", "合格数", "前だけ合格", "後だけ合格", "p 値"]
    names = "、".join(f"{'と'.join(harnesses)}: {key[1].rsplit('/', 1)[-1]}" for key, harnesses in down.items())
    note = f"\n\n推論サーバの故障で組から外した課題: {len(down)}件（{names}）" if down else ""
    return _table(header, rows) + note


def main() -> None:
    """引数で選んだジョブを、ベンチごとの表とハーネスの組の検定にまとめて標準出力へ書く。"""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--match", action="append", required=True, help="ジョブのディレクトリ名に含まれる文字列")
    parser.add_argument("--jobs-dir", type=Path, default=_JOBS_DIR)
    parser.add_argument("--show-fetches", action="store_true", help="上流から取得しようとした呼び出しを1件ずつ並べる")
    parser.add_argument(
        "--write-verdicts", action="store_true", help=f"上流からの取得の判定を results/{VERDICTS_FILE} に書き足す"
    )
    args = parser.parse_args()

    dirs = [d for d in sorted(args.jobs_dir.glob("*__*__*__*__*")) if all(m in d.name for m in args.match)]
    if not dirs:
        parser.error(f"--match に合うジョブが {args.jobs_dir} に無い")
    runs = [load_run(d) for d in dirs]
    for bench in dict.fromkeys(r.bench for r in runs):
        selected = sorted((r for r in runs if r.bench == bench), key=lambda r: (r.harness, r.run_id))
        print(f"## {bench}\n\n{overview_table(selected)}\n\n推論サーバのログから:\n\n{server_table(selected)}\n")
        if any(r.harness_logs for r in selected):
            print(f"課題の終わり方とツールの失敗（ハーネス自身の記録から）:\n\n{ends_table(selected)}\n")
        if _is_swe_bench(bench):
            print(f"上流からの取得（軌跡のコマンドと出力から判定）:\n\n{upstream_table(selected)}\n")
        print(f"課題ごと（合否、時間、ハーネスが数えた入力/出力トークン）:\n\n{task_table(selected)}\n")
        if args.show_fetches:
            for r in selected:
                for task, found in r.fetches.items():
                    for fetch in found:
                        print(f"- {r.run_id} {task.rsplit('/', 1)[-1]} [{fetch.kind}] {fetch.command}")
            print()

    if args.write_verdicts:
        write_verdicts(runs, _VERDICTS_PATH)
    finished = [r for r in runs if r.finished]
    if len({r.harness for r in finished}) > 1:
        print("## ハーネスの組ごとの差（正確な McNemar 検定、両側。複数の組を比べることの補正はしていない）\n")
        print(paired_test_table(finished))


if __name__ == "__main__":
    main()
