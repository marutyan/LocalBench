"""paperapp の正確さ評価セットを計測中の推論サーバへ流し、paperapp 自身の採点規則で「間違え率」を求めるベンチ。

paperapp のリポジトリは読むだけで、生成（scripts/generate_accuracy_outputs.py）と採点（scripts/score_accuracy.py）は
paperapp の server/ の uv 環境のまま呼ぶ。注釈と直訳は計測中の推論サーバが、和訳は本番の PLaMo が作る。
生成結果と採点結果は計測の出力ディレクトリに置き、results/ には集計だけを残す。
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import httpx

from localbench import hostinfo
from localbench.benches.base import clean_env, run_logged

# 採点の対象のうち、計測中の推論サーバが出力するもの。translation は PLaMo の和訳なので推論サーバに依存しない
_LLM_TARGETS = ("literal", "annotation")


def _wait_translation_server(url: str, timeout_s: float) -> None:
    """止めずに残した PLaMo が応答するまで待つ。応答しなければ和訳が欠け、採点が下がって見えるので計測しない。

    直前の計測が本番サービスを戻した直後は、PLaMo がまだモデルを読み込んでいて /health が 503 を返すので、
    すぐには諦めない。
    """
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            if httpx.get(f"{url.rstrip('/')}/health", timeout=10).status_code == 200:
                return
        except httpx.TransportError:
            pass
        if time.monotonic() >= deadline:
            raise RuntimeError(
                f"和訳の PLaMo（{url}）が {timeout_s} 秒待っても応答しない。"
                "paperapp-plamo-translate が動いているか確かめる"
            )
        time.sleep(2)


def _tally(checks: Mapping[str, Any]) -> dict[str, int]:
    """採点結果の合格数と満点だけを取り出し、記録へ残す形にそろえる。"""
    return {"passed": int(checks["passed"]), "total": int(checks["total"])}


def summarize_accuracy(outputs: Mapping[str, Any], report: Mapping[str, Any], elapsed_s: float) -> dict[str, Any]:
    """生成結果（outputs）と採点結果（report）から、RunRecord.metrics に入れる値を作る。

    score は得点 / 満点 × 100（満点は全460項目）。llm_score は推論サーバが出力する直訳と注釈の項目だけの値で、
    PLaMo の和訳の出来に左右されない比較に使う。
    """
    summary = report["summary"]
    points, max_points = int(summary["checks"]["passed"]), int(summary["checks"]["total"])
    cases = outputs["cases"]
    annotations = [c["annotation"] for c in cases if c.get("annotation") is not None]
    by_target = {target: _tally(checks) for target, checks in summary["by_target"].items()}
    llm_points = sum(by_target[t]["passed"] for t in _LLM_TARGETS)
    llm_max = sum(by_target[t]["total"] for t in _LLM_TARGETS)
    # 注釈の1回目の要求にかかった時間ではなく、再試行を含めた推論サーバへの全要求の時間を足す
    llm_seconds = sum(a.get("elapsed_seconds", 0.0) for ann in annotations for a in ann["attempts"])
    return {
        "score": round(100 * points / max_points, 2),
        "points": points,
        "max_points": max_points,
        "error_rate": round(1 - points / max_points, 4),
        "critical_failures": int(summary["checks"]["critical_failures"]),
        # 再試行を使い切っても JSON として読めない、または schema に合わない注釈しか返らなかった文の数
        "json_failures": sum(ann["payload"] is None for ann in annotations),
        # 1文目の要求で通らず、注釈をやり直した回数の合計（JSON の崩れや schema 違反で起きる）
        "annotation_retries": sum(max(len(ann["attempts"]) - 1, 0) for ann in annotations),
        "translation_missing": int(summary["cases"]["translation_missing"]),
        "llm_score": round(100 * llm_points / llm_max, 2) if llm_max else None,
        "by_target": by_target,
        "sentences": len(cases),
        # 1文ずつ順に、和訳（PLaMo）と注釈（推論サーバ）を続けて作った時間
        "s_per_sentence": round(elapsed_s / len(cases), 3) if cases else None,
        "llm_s_per_sentence": round(llm_seconds / len(cases), 3) if cases else None,
        "elapsed_s": round(elapsed_s, 1),
        "failed_checks": [
            {"case_id": case["case_id"], "check_id": c["id"], "target": c["target"], "severity": c["severity"]}
            for case in report["cases"]
            for c in case["checks"]
            if not c["passed"]
        ],
    }


# paperapp の評価セットを計測中の推論サーバへ流して採点する。PLaMo は本番のものを使う。
class PaperappAccuracyBench:
    def __init__(self, bench_cfg: Mapping[str, Any], work_dir: Path) -> None:
        self._cfg = bench_cfg
        self._work_dir = work_dir
        self._repo = Path(bench_cfg["paperapp_dir"])

    def run(self, base_url: str) -> dict[str, Any]:
        """paperapp の生成と採点のスクリプトを順に呼び、正確さと所要時間を metrics の形で返す。"""
        translation = self._cfg["translation"]
        _wait_translation_server(translation["url"], float(translation["ready_timeout_s"]))
        python = str(self._repo / "server/.venv/bin/python")
        eval_set = str(self._repo / self._cfg["eval_set"])
        outputs_path = self._work_dir / "paperapp-accuracy.json"
        report_path = self._work_dir / "paperapp-accuracy-score.json"
        env = clean_env(
            {
                "PYTHONPATH": "server",
                "PAPERAPP_LLM_TIMEOUT": str(self._cfg["llm_timeout_s"]),
            }
        )
        timeout_s = float(self._cfg["timeout_s"])
        started = time.monotonic()
        run_logged(
            [
                python,
                "scripts/generate_accuracy_outputs.py",
                "--eval-set",
                eval_set,
                "--output",
                str(outputs_path),
                "--label",
                self._work_dir.name,
                "--llm-url",
                base_url,
                "--llm-model",
                str(self._cfg["llm_model"]),
                "--translation-url",
                translation["url"],
                "--translation-model",
                translation["model"],
                "--translation-quantization",
                translation["quantization"],
            ],
            cwd=self._repo,
            env=env,
            log_path=self._work_dir / "paperapp-generate.log",
            timeout_s=timeout_s,
        )
        elapsed = time.monotonic() - started
        run_logged(
            [
                python,
                "scripts/score_accuracy.py",
                "score",
                "--eval-set",
                eval_set,
                "--results",
                str(outputs_path),
                "--output",
                str(report_path),
            ],
            cwd=self._repo,
            env=env,
            log_path=self._work_dir / "paperapp-score.log",
            timeout_s=timeout_s,
        )
        report = json.loads(report_path.read_text())
        metrics = summarize_accuracy(json.loads(outputs_path.read_text()), report, elapsed)
        return {
            **metrics,
            "eval_set": report["eval_set"],
            "paperapp_commit": hostinfo.git_commit(self._repo),
            "translation": dict(translation),
        }
