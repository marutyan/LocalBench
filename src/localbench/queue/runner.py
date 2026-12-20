"""順番待ち計画の状態確認・dry-run 表示・順次実行・シグナル転送・ログ記録を行う。"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import shlex
import signal
import subprocess
import time
from collections.abc import Callable, Container, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

from localbench.manimbench.runner import HARNESS_ID as MANIM_HARNESS_ID
from localbench.queue.plan import QueueItem, QueuePlan
from localbench.records import RunRecord

log = logging.getLogger(__name__)
_REPO_ROOT = Path(__file__).resolve().parents[3]

# 各項目の実行結果を表す内部状態と表示名
STATUS_DONE = "done"
STATUS_SKIPPED = "skipped"
STATUS_FAILED = "failed"
STATUS_TRIAL = "trial"
STATUS_INTERRUPTED = "interrupted"
STATUS_NOT_RUN = "not_run"

_OUTCOME_LABEL: dict[str, str] = {
    STATUS_DONE: "済み",
    STATUS_SKIPPED: "飛ばした",
    STATUS_FAILED: "失敗",
    STATUS_TRIAL: "試走",
    STATUS_INTERRUPTED: "中断",
    STATUS_NOT_RUN: "未実行",
}

# 子プロセスへ転送して後始末を待つシグナル（既存の各計測コマンドが扱う SIGTERM・SIGHUP と、端末の Ctrl-C の SIGINT）
FORWARDED_SIGNALS: tuple[signal.Signals, ...] = (signal.SIGTERM, signal.SIGHUP, signal.SIGINT)


# テストで偽の子プロセスを差し替えられるよう、runner が使う Popen の最小契約を定義する
class RunningProcess(Protocol):
    def poll(self) -> int | None: ...

    def send_signal(self, sig: int) -> None: ...

    def wait(self) -> int: ...


PopenFactory = Callable[..., RunningProcess]


# 計画の1項目に対する既存の ok 記録の有無。status 表示、dry-run、実行前のスキップ判定に使う
@dataclass(frozen=True)
class ItemStatus:
    item: QueueItem
    done: bool
    matched_run_ids: tuple[str, ...] = ()
    missing_targets: tuple[str, ...] = ()
    partial: bool = False


# 1項目の実行結果（済み・飛ばした・失敗・試走・中断・未実行）と所要時間
@dataclass(frozen=True)
class ItemOutcome:
    item: QueueItem
    status: str
    elapsed_s: float
    returncode: int | None = None
    detail: str | None = None


# 計画全体の実行結果と保存したログファイルの場所
@dataclass(frozen=True)
class QueueRunResult:
    plan: QueuePlan
    outcomes: tuple[ItemOutcome, ...]
    log_path: Path
    interrupted_signal: int | None = None


# シグナルハンドラと実行ループの間で、受信したシグナルと現在稼働中の子プロセスを共有する状態
@dataclass
class _SignalState:
    signal: int | None = None
    active_proc: RunningProcess | None = None
    forwarded: bool = False


def _signal_name(signum: int) -> str:
    """シグナル番号を人間が読める名前（SIGTERM 等）へ変換する。"""
    try:
        return signal.Signals(signum).name
    except ValueError:
        return f"signal {signum}"


def load_bench_records(results_dir: Path, bench_id: str) -> list[RunRecord]:
    """results_dir/<bench_id>/ 以下の記録を作成日時の昇順で返す。ディレクトリが無ければ空を返す。"""
    bench_dir = results_dir / bench_id
    if not bench_dir.is_dir():
        return []
    records = [RunRecord(**json.loads(p.read_text(encoding="utf-8"))) for p in sorted(bench_dir.glob("*.json"))]
    return sorted(records, key=lambda r: r.created_at)


def _snapshot_bench_dir(results_dir: Path, bench_id: str) -> dict[str, bytes]:
    """項目実行前の記録ファイル一覧と中身を控える。--force 実行でも新しい記録の有無を正確に判定するため。"""
    bench_dir = results_dir / bench_id
    if not bench_dir.is_dir():
        return {}
    return {p.name: p.read_bytes() for p in sorted(bench_dir.glob("*.json"))}


def _changed_bench_records(results_dir: Path, bench_id: str, before: dict[str, bytes]) -> list[RunRecord]:
    """実行前に比べて新規作成または内容が更新された記録だけを作成日時の昇順で返す。"""
    after = _snapshot_bench_dir(results_dir, bench_id)
    records = [
        RunRecord(**json.loads(content.decode("utf-8")))
        for name, content in after.items()
        if before.get(name) != content
    ]
    return sorted(records, key=lambda r: r.created_at)


def item_matches_record(
    item: QueueItem,
    record: RunRecord,
    *,
    target: str | None = None,
    allowed_statuses: Container[str] = ("ok",),
) -> bool:
    """記録が計画項目（および code のハーネスや manim の TTS）と同一条件の成功記録かを判定する。"""
    if record.status not in allowed_statuses:
        return False
    if record.weights_id != item.weights_id:
        return False
    if record.server_id != item.server_id:
        return False
    if record.bench_id != item.bench_id:
        return False

    if item.kind in ("speed", "paperapp", "paperbot"):
        return record.harness_id is None
    if item.kind == "code":
        return target is not None and record.harness_id == target
    if item.kind == "manim":
        if target is None or record.harness_id != MANIM_HARNESS_ID:
            return False
        tts_entry = (record.metrics.get("tts") or {}).get(target) or {}
        return tts_entry.get("status") == "ok"
    return False


def _latest_matching_record(
    item: QueueItem,
    records: Sequence[RunRecord],
    *,
    target: str | None = None,
    allowed_statuses: Container[str] = ("ok",),
) -> RunRecord | None:
    """昇順の記録列から条件に一致する最新の記録を返す。無ければ None。"""
    matched: RunRecord | None = None
    for record in records:
        if item_matches_record(item, record, target=target, allowed_statuses=allowed_statuses):
            if matched is None or record.created_at >= matched.created_at:
                matched = record
    return matched


def check_item_status(
    item: QueueItem,
    records: Sequence[RunRecord],
    *,
    allowed_statuses: Container[str] = ("ok",),
) -> ItemStatus:
    """1項目について条件を満たす記録がそろっているかを判定する。"""
    if item.kind in ("speed", "paperapp", "paperbot"):
        matched = _latest_matching_record(item, records, allowed_statuses=allowed_statuses)
        if matched is None:
            return ItemStatus(item=item, done=False)
        return ItemStatus(item=item, done=True, matched_run_ids=(matched.run_id,))

    targets = item.harnesses if item.kind == "code" else item.tts_ids
    matched_ids: list[str] = []
    missing: list[str] = []
    for target in targets:
        matched = _latest_matching_record(item, records, target=target, allowed_statuses=allowed_statuses)
        if matched is None:
            missing.append(target)
        elif matched.run_id not in matched_ids:
            matched_ids.append(matched.run_id)

    done = len(missing) == 0 and len(targets) > 0
    partial = not done and len(matched_ids) > 0
    return ItemStatus(
        item=item,
        done=done,
        matched_run_ids=tuple(matched_ids),
        missing_targets=tuple(missing),
        partial=partial,
    )


def _item_results_dir(item: QueueItem, repo_root: Path, results_dir: Path | None) -> Path:
    """項目が参照する results ディレクトリの絶対パスを返す。"""
    if results_dir is not None:
        return results_dir
    return repo_root / item.results_dir


def check_plan_status(
    plan: QueuePlan,
    *,
    repo_root: Path = _REPO_ROOT,
    results_dir: Path | None = None,
) -> list[ItemStatus]:
    """計画の全項目について、results/<bench>/ の ok 記録の有無を調べる。"""
    cache: dict[tuple[Path, str], list[RunRecord]] = {}
    statuses: list[ItemStatus] = []
    for item in plan.items:
        base_dir = _item_results_dir(item, repo_root, results_dir)
        key = (base_dir, item.bench_id)
        if key not in cache:
            cache[key] = load_bench_records(base_dir, item.bench_id)
        statuses.append(check_item_status(item, cache[key]))
    return statuses


def _target_label(item: QueueItem) -> str:
    """表の「対象（ハーネス / TTS）」欄に表示する文字列を作る。"""
    if item.kind == "code":
        suffix = f" (limit={item.limit})" if item.limit is not None else ""
        return ", ".join(f"`{h}`" for h in item.harnesses) + suffix
    if item.kind == "manim":
        return ", ".join(f"`{t}`" for t in item.tts_ids)
    return "—"


def format_duration(seconds: float) -> str:
    """経過秒数を表で見やすい長さ（例: 12.3s、5m04s、1h02m03s）に整形する。"""
    if seconds < 60:
        return f"{seconds:.1f}s"
    whole = int(round(seconds))
    hours, rem = divmod(whole, 3600)
    minutes, secs = divmod(rem, 60)
    if hours > 0:
        return f"{hours}h{minutes:02d}m{secs:02d}s"
    return f"{minutes}m{secs:02d}s"


def format_status_table(statuses: Sequence[ItemStatus]) -> str:
    """status サブコマンド用の Markdown 表を組み立てる。"""
    lines = [
        "| # | 種類 | ベンチ | 重み | 推論サーバ | 対象（ハーネス / TTS） | 状態 | 最新の ok 記録 |",
        "|---|---|---|---|---|---|---|---|",
    ]
    done_count = 0
    for st in statuses:
        item = st.item
        if st.done:
            state_cell = "済み"
            done_count += 1
        elif st.partial:
            state_cell = f"一部済み（残り: {', '.join(st.missing_targets)}）"
        else:
            state_cell = "未計測"
        run_cell = ", ".join(f"`{rid}`" for rid in st.matched_run_ids) if st.matched_run_ids else "—"
        lines.append(
            f"| {item.index} | {item.kind} | `{item.bench_id}` | `{item.weights_id}` | `{item.server_id}` "
            f"| {_target_label(item)} | {state_cell} | {run_cell} |"
        )
    lines.append("")
    lines.append(f"合計: {len(statuses)} 件（済み: {done_count}、未計測: {len(statuses) - done_count}）")
    return "\n".join(lines)


def format_dry_run(plan: QueuePlan, statuses: Sequence[ItemStatus], *, force: bool = False) -> str:
    """--dry-run 時に各項目で実行またはスキップする予定と、呼ぶコマンド一覧を整形する。"""
    lines = [f"計画: {plan.path}（{len(plan.items)} 件）"]
    if plan.description:
        lines.append(f"説明: {plan.description}")
    lines.append("")

    to_run = 0
    to_skip = 0
    total = len(statuses)
    for st in statuses:
        item = st.item
        if st.done and not force:
            action = f"飛ばす（済み: {', '.join(st.matched_run_ids)}）"
            to_skip += 1
        elif st.done and force:
            action = f"実行（--force、既存: {', '.join(st.matched_run_ids)}）"
            to_run += 1
        elif st.partial:
            action = f"実行（一部済み、残り: {', '.join(st.missing_targets)}）"
            to_run += 1
        else:
            action = "実行（未計測）"
            to_run += 1

        target = f" | {', '.join(item.harnesses or item.tts_ids)}" if (item.harnesses or item.tts_ids) else ""
        title = f" ({item.name})" if item.name else ""
        lines.append(
            f"[{item.index}/{total}] {item.kind}{title} | {item.bench_id} | {item.weights_id} / {item.server_id}"
            f"{target} | {action}"
        )
        lines.append("  " + shlex.join(item.command))

    lines.append("")
    lines.append(f"合計: {total} 件（実行予定: {to_run}、飛ばす: {to_skip}）")
    return "\n".join(lines)


def format_summary_table(outcomes: Sequence[ItemOutcome]) -> str:
    """実行終了時に表示・ログ保存する結果サマリーの Markdown 表を組み立てる。"""
    lines = [
        "| # | 種類 | ベンチ | 重み | 推論サーバ | 対象（ハーネス / TTS） | 結果 | 所要時間 | 詳細 |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    counts: dict[str, int] = {
        STATUS_DONE: 0,
        STATUS_TRIAL: 0,
        STATUS_SKIPPED: 0,
        STATUS_FAILED: 0,
        STATUS_INTERRUPTED: 0,
        STATUS_NOT_RUN: 0,
    }
    total_elapsed = 0.0
    for outcome in outcomes:
        item = outcome.item
        counts[outcome.status] = counts.get(outcome.status, 0) + 1
        total_elapsed += outcome.elapsed_s
        label = _OUTCOME_LABEL.get(outcome.status, outcome.status)
        detail = outcome.detail or "—"
        lines.append(
            f"| {item.index} | {item.kind} | `{item.bench_id}` | `{item.weights_id}` | `{item.server_id}` "
            f"| {_target_label(item)} | {label} | {format_duration(outcome.elapsed_s)} | {detail} |"
        )

    parts = [f"済み: {counts[STATUS_DONE]}", f"飛ばした: {counts[STATUS_SKIPPED]}", f"失敗: {counts[STATUS_FAILED]}"]
    if counts[STATUS_TRIAL]:
        parts.append(f"試走: {counts[STATUS_TRIAL]}")
    if counts[STATUS_INTERRUPTED]:
        parts.append(f"中断: {counts[STATUS_INTERRUPTED]}")
    if counts[STATUS_NOT_RUN]:
        parts.append(f"未実行: {counts[STATUS_NOT_RUN]}")
    lines.append("")
    lines.append(f"合計: {len(outcomes)} 件（{'、'.join(parts)}、合計時間: {format_duration(total_elapsed)}）")
    return "\n".join(lines)


def _unique_log_path(log_dir: Path, stamp: str, stem: str) -> Path:
    """同秒に複数回実行しても既存のログを上書きしないパスを返す。"""
    candidate = log_dir / f"{stamp}__{stem}.log"
    if not candidate.exists():
        return candidate
    suffix = 1
    while True:
        candidate = log_dir / f"{stamp}__{stem}-{suffix}.log"
        if not candidate.exists():
            return candidate
        suffix += 1


def _missing_record_detail(item: QueueItem, post: ItemStatus, changed_records: Sequence[RunRecord]) -> str:
    """終了コード 0 なのに必要な記録が ok にならなかった理由を短くまとめる。"""
    statuses = sorted({r.status for r in changed_records if r.bench_id == item.bench_id})
    status_hint = f"（新規記録の status: {', '.join(statuses)}）" if statuses else "（新規の記録なし）"
    if post.missing_targets:
        return f"記録が ok にならない: {', '.join(post.missing_targets)} {status_hint}"
    return f"記録が ok にならない {status_hint}"


def _failure_detail_with_records(item: QueueItem, returncode: int, changed_records: Sequence[RunRecord]) -> str:
    """非ゼロ終了時の詳細に、新規記録の status があれば添える。"""
    statuses = sorted({r.status for r in changed_records if r.bench_id == item.bench_id})
    if statuses:
        return f"終了コード {returncode}（記録: {', '.join(statuses)}）"
    return f"終了コード {returncode}"


def run_queue(
    plan: QueuePlan,
    *,
    force: bool = False,
    repo_root: Path = _REPO_ROOT,
    results_dir: Path | None = None,
    log_dir: Path | None = None,
    popen_factory: PopenFactory = subprocess.Popen,
    now_fn: Callable[[], datetime] = lambda: datetime.now().astimezone(),
    clock: Callable[[], float] = time.monotonic,
) -> QueueRunResult:
    """計画の各項目を順に子プロセスで実行し、結果を表とログファイルへ残す。

    SIGTERM・SIGHUP を受けたら動いている子プロセスへ同じシグナルを送り、子の後始末が終わるのを待ってから止まる。
    端末の Ctrl-C（SIGINT）も同じように扱い、子へは SIGTERM を送る。2回目以降のシグナルは無視して待ち続ける。
    """
    resolved_log_dir = log_dir if log_dir is not None else repo_root / "outputs" / "queue"
    resolved_log_dir.mkdir(parents=True, exist_ok=True)
    started_at = now_fn()
    log_path = _unique_log_path(resolved_log_dir, started_at.strftime("%Y%m%dT%H%M%S"), plan.path.stem)

    state = _SignalState()

    def _forward_to_active(signum: int) -> None:
        proc = state.active_proc
        if state.forwarded or proc is None or proc.poll() is not None:
            return
        state.forwarded = True
        # 端末の Ctrl-C（SIGINT）は子の `uv run` が計測プロセスへ渡さないことがあるため、子へは SIGTERM として送る。
        # 既存の計測コマンドは SIGTERM を受けると本番サービスを戻してから終わる
        child_signal = signal.SIGTERM if signum == signal.SIGINT else signum
        try:
            proc.send_signal(child_signal)
        except ProcessLookupError:
            pass
        with contextlib.suppress(OSError):
            msg = (
                f"[localbench-queue] シグナル {_signal_name(signum)} を受けたので、子プロセスへ "
                f"{_signal_name(child_signal)} を送り、後始末が終わるのを待ちます\n"
            )
            os.write(2, msg.encode("utf-8"))

    def _handle_signal(signum: int, _frame: object) -> None:
        # シグナルハンドラ内は Python の logging やバッファ付き I/O を避け、再入安全な操作だけを行う
        if state.signal is not None:
            return
        state.signal = signum
        _forward_to_active(signum)

    previous_handlers: dict[signal.Signals, Any] = {}
    for sig in FORWARDED_SIGNALS:
        previous_handlers[sig] = signal.signal(sig, _handle_signal)

    outcomes: list[ItemOutcome] = []
    try:
        with log_path.open("w", encoding="utf-8") as log_file:

            def _write_log(line: str) -> None:
                log_file.write(line + "\n")
                log_file.flush()

            _write_log(f"開始: {started_at.isoformat(timespec='seconds')}")
            _write_log(f"計画: {plan.path}（{len(plan.items)} 件、force={force}）")
            if plan.description:
                _write_log(f"説明: {plan.description}")
            _write_log("")

            for item in plan.items:
                if state.signal is not None:
                    detail = f"シグナル {_signal_name(state.signal)} のため未実行"
                    outcomes.append(ItemOutcome(item=item, status=STATUS_NOT_RUN, elapsed_s=0.0, detail=detail))
                    _write_log(f"[{item.index}/{len(plan.items)}] 未実行: {item.bench_id} ({detail})")
                    continue

                item_res_dir = _item_results_dir(item, repo_root, results_dir)
                existing = load_bench_records(item_res_dir, item.bench_id)
                pre_status = check_item_status(item, existing)

                if pre_status.done and not force:
                    detail = f"既存の ok 記録あり ({', '.join(pre_status.matched_run_ids)})"
                    outcomes.append(ItemOutcome(item=item, status=STATUS_SKIPPED, elapsed_s=0.0, detail=detail))
                    log.info("[%d/%d] 飛ばす: %s (%s)", item.index, len(plan.items), item.bench_id, detail)
                    _write_log(f"[{item.index}/{len(plan.items)}] 飛ばした: {item.bench_id} ({detail})")
                    continue

                before_snapshot = _snapshot_bench_dir(item_res_dir, item.bench_id)
                cmd_str = shlex.join(item.command)
                log.info("[%d/%d] 実行開始: %s", item.index, len(plan.items), cmd_str)
                _write_log(
                    f"[{item.index}/{len(plan.items)}] 開始 ({now_fn().isoformat(timespec='seconds')}): {cmd_str}"
                )

                started = clock()
                proc: RunningProcess | None = None
                launch_error: str | None = None
                # シグナルマスクをブロックしたまま Popen すると子がブロック状態を引き継ぐため、通常マスクで起動する
                try:
                    # 子を別セッションにし、ssh 切断等の SIGHUP が子へ二重配送されるのを防ぐ
                    proc = popen_factory(list(item.command), cwd=repo_root, start_new_session=True)
                    state.active_proc = proc
                except OSError as exc:
                    launch_error = f"起動失敗: {exc}"

                if launch_error is not None:
                    elapsed = clock() - started
                    outcomes.append(
                        ItemOutcome(item=item, status=STATUS_FAILED, elapsed_s=elapsed, detail=launch_error)
                    )
                    log.error("[%d/%d] 失敗: %s (%s)", item.index, len(plan.items), item.bench_id, launch_error)
                    _write_log(f"[{item.index}/{len(plan.items)}] 失敗 ({format_duration(elapsed)}): {launch_error}")
                    continue

                assert proc is not None
                # 起動直後（active_proc 登録前）に届いたシグナルも、ここで確実に1回だけ転送する
                if state.signal is not None:
                    _forward_to_active(state.signal)
                try:
                    returncode = proc.wait()
                finally:
                    state.active_proc = None

                elapsed = clock() - started

                if state.signal is not None:
                    detail = f"シグナル {_signal_name(state.signal)} で中断（終了コード {returncode}）"
                    outcomes.append(
                        ItemOutcome(
                            item=item,
                            status=STATUS_INTERRUPTED,
                            elapsed_s=elapsed,
                            returncode=returncode,
                            detail=detail,
                        )
                    )
                    log.warning("[%d/%d] 中断: %s (%s)", item.index, len(plan.items), item.bench_id, detail)
                    _write_log(f"[{item.index}/{len(plan.items)}] 中断 ({format_duration(elapsed)}): {detail}")
                    continue

                changed_records = _changed_bench_records(item_res_dir, item.bench_id, before_snapshot)
                if returncode != 0:
                    detail = _failure_detail_with_records(item, returncode, changed_records)
                    outcomes.append(
                        ItemOutcome(
                            item=item,
                            status=STATUS_FAILED,
                            elapsed_s=elapsed,
                            returncode=returncode,
                            detail=detail,
                        )
                    )
                    log.error("[%d/%d] 失敗: %s (%s)", item.index, len(plan.items), item.bench_id, detail)
                    _write_log(f"[{item.index}/{len(plan.items)}] 失敗 ({format_duration(elapsed)}): {detail}")
                    continue

                # コードベンチで --limit を付けた試走だけは、localbench-code の仕様どおり trial 記録で完了とみなす
                if item.kind == "code" and item.limit is not None:
                    post = check_item_status(item, changed_records, allowed_statuses=("ok", "trial"))
                    if post.done:
                        detail = f"--limit {item.limit} 試走 ({', '.join(post.matched_run_ids)})"
                        outcomes.append(
                            ItemOutcome(
                                item=item,
                                status=STATUS_TRIAL,
                                elapsed_s=elapsed,
                                returncode=0,
                                detail=detail,
                            )
                        )
                        log.info("[%d/%d] 試走完了: %s (%s)", item.index, len(plan.items), item.bench_id, detail)
                        _write_log(f"[{item.index}/{len(plan.items)}] 試走 ({format_duration(elapsed)}): {detail}")
                    else:
                        detail = _missing_record_detail(item, post, changed_records)
                        outcomes.append(
                            ItemOutcome(
                                item=item,
                                status=STATUS_FAILED,
                                elapsed_s=elapsed,
                                returncode=0,
                                detail=detail,
                            )
                        )
                        log.error("[%d/%d] 失敗: %s (%s)", item.index, len(plan.items), item.bench_id, detail)
                        _write_log(f"[{item.index}/{len(plan.items)}] 失敗 ({format_duration(elapsed)}): {detail}")
                    continue

                post = check_item_status(item, changed_records, allowed_statuses=("ok",))
                if post.done:
                    detail = ", ".join(post.matched_run_ids)
                    outcomes.append(
                        ItemOutcome(
                            item=item,
                            status=STATUS_DONE,
                            elapsed_s=elapsed,
                            returncode=0,
                            detail=detail,
                        )
                    )
                    log.info("[%d/%d] 完了: %s (%s)", item.index, len(plan.items), item.bench_id, detail)
                    _write_log(f"[{item.index}/{len(plan.items)}] 済み ({format_duration(elapsed)}): {detail}")
                else:
                    detail = _missing_record_detail(item, post, changed_records)
                    outcomes.append(
                        ItemOutcome(
                            item=item,
                            status=STATUS_FAILED,
                            elapsed_s=elapsed,
                            returncode=0,
                            detail=detail,
                        )
                    )
                    log.error("[%d/%d] 失敗: %s (%s)", item.index, len(plan.items), item.bench_id, detail)
                    _write_log(f"[{item.index}/{len(plan.items)}] 失敗 ({format_duration(elapsed)}): {detail}")

            _write_log("")
            _write_log(f"終了: {now_fn().isoformat(timespec='seconds')}")
            _write_log("")
            _write_log(format_summary_table(outcomes))
    finally:
        for sig, prev in previous_handlers.items():
            signal.signal(sig, prev)

    return QueueRunResult(
        plan=plan,
        outcomes=tuple(outcomes),
        log_path=log_path,
        interrupted_signal=state.signal,
    )
