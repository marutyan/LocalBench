"""宣言的な探索定義 YAML から候補を順にプローブ計測し、上位構成を conf/server と results へ昇格する。"""

from __future__ import annotations

import json
import logging
import signal
import subprocess
import traceback
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

from localbench import hostinfo, lock, preflight
from localbench.benches.speed import SpeedBench
from localbench.engines.llamacpp import LlamaCppServer
from localbench.production import ProductionPause

log = logging.getLogger(__name__)

# 高速スクリーニング用の既定プローブ条件（フル条件は昇格後に localbench で計測する）
DEFAULT_PROBE: dict[str, Any] = {
    "input_tokens": [4096],
    "output_tokens": 256,
    "concurrency": [1],
    "repeats": 1,
    "warmup_requests": 1,
    "request_timeout_s": 300,
}


def merge_candidate(base: Mapping[str, Any], candidate: Mapping[str, Any]) -> dict[str, Any]:
    """base 設定へ candidate の差分を適用する。args の値が None のキーは base から削除する。"""
    args = dict(base.get("args") or {})
    for key, value in (candidate.get("args") or {}).items():
        if value is None:
            args.pop(key, None)
        else:
            args[key] = value
    merged = {
        "id": candidate["id"],
        "name": candidate.get("name", candidate["id"]),
        "role": candidate.get("role", base.get("role", "default")),
        "cuda_visible_devices": str(candidate.get("cuda_visible_devices", base.get("cuda_visible_devices", "0"))),
        "vram_budget_mib": dict(candidate.get("vram_budget_mib") or base.get("vram_budget_mib") or {}),
        "args": args,
    }
    if "server_file" in candidate:
        merged["server_file"] = candidate["server_file"]
    return merged


def check_vram_budget(used_mib: Mapping[str, int], budget_mib: Mapping[str, int]) -> tuple[bool, list[str]]:
    """GPU ごとの使用 VRAM が共存予算内に収まるかを返す。予算未指定の GPU は制限しない。"""
    violations = []
    for gpu_idx, limit in budget_mib.items():
        used = used_mib.get(str(gpu_idx))
        if used is not None and used > int(limit):
            violations.append(f"GPU{gpu_idx} {used} MiB > 上限 {int(limit)} MiB")
    return (len(violations) == 0, violations)


def _extract_headline_metrics(metrics: Mapping[str, Any]) -> dict[str, Any]:
    """プローブ計測結果の先頭の成功点から比較用の代表値を取り出す。"""
    for point in metrics.get("points", []):
        if point.get("status") == "ok":
            return {
                "input_tokens": point.get("input_tokens"),
                "concurrency": point.get("concurrency"),
                "prefill_tps": point.get("prefill_tps"),
                "decode_tps": point.get("decode_tps"),
                "ttft_s": point.get("ttft_s"),
                "aggregate_output_tps": point.get("aggregate_output_tps"),
            }
    return {}


def rank_results(results: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """成功かつ VRAM 予算内の候補を decode_tps 降順・prefill_tps 降順で並べる。"""

    def sort_key(item: Mapping[str, Any]) -> tuple[int, int, float, float]:
        """成功、VRAM 予算内、decode の速さ、prefill の速さの順に優先する並べ替えのキー。"""
        ok = 0 if item.get("status") == "ok" else 1
        in_budget = 0 if item.get("vram_ok", False) else 1
        decode = float(item.get("decode_tps") or 0.0)
        prefill = float(item.get("prefill_tps") or 0.0)
        return (ok, in_budget, -decode, -prefill)

    return sorted((dict(r) for r in results), key=sort_key)


def select_promotions(
    ranked: Sequence[Mapping[str, Any]], promote_n: int = 0, per_role: bool = False
) -> list[dict[str, Any]]:
    """昇格対象を選ぶ。成功かつ予算内の候補のみを対象にする。"""
    eligible = [dict(r) for r in ranked if r.get("status") == "ok" and r.get("vram_ok", False)]
    if per_role:
        seen: set[str] = set()
        picked: list[dict[str, Any]] = []
        for item in eligible:
            role = str(item.get("role", "default"))
            if role not in seen:
                seen.add(role)
                picked.append(item)
        return picked
    return eligible[:promote_n] if promote_n > 0 else []


def format_summary_markdown(results: Sequence[Mapping[str, Any]]) -> str:
    """探索結果の比較表を Markdown で返す。"""
    lines = [
        "| # | 候補 ID | 役割 | 状態 | GPU | decode tok/s | prefill tok/s "
        "| TTFT (s) | 読込 (s) | VRAM (MiB) | 予算 | 備考 |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for i, r in enumerate(results, start=1):
        vram = ", ".join(f"G{k}:{v}" for k, v in (r.get("vram_used_mib") or {}).items()) or "—"
        budget = "OK" if r.get("vram_ok") else "超過"
        if r.get("status") != "ok":
            budget = "—"
        note = "; ".join(r.get("vram_violations") or []) or (r.get("error_summary") or "")
        note = note.replace("\n", " ")[:120]
        lines.append(
            f"| {i} | `{r['id']}` | {r.get('role', 'default')} | {r.get('status')} | "
            f"`{r.get('cuda_visible_devices')}` | {r.get('decode_tps') or '—'} | "
            f"{r.get('prefill_tps') or '—'} | {r.get('ttft_s') or '—'} | {r.get('load_s') or '—'} | "
            f"{vram} | {budget} | {note} |"
        )
    return "\n".join(lines)


def render_server_yaml(
    candidate: Mapping[str, Any],
    engine_file: str,
    weights_id: str,
    status: str,
    summary: str,
    decided_on: str,
) -> str:
    """conf/server/<base_model>/<file>.yaml 形式の YAML 文字列を作る。"""
    doc = {
        "defaults": [{"/engine@engine": engine_file}],
        "id": candidate["id"],
        "name": candidate["name"],
        "status": status,
        "for_weights": [weights_id],
        "cuda_visible_devices": str(candidate["cuda_visible_devices"]),
        "args": dict(candidate["args"]),
        "provenance": {
            "decided_on": decided_on,
            "report": None,
            "summary": summary,
        },
    }
    header = f"# localbench-tune により自動生成（role={candidate.get('role', 'default')}）。\n"
    return header + OmegaConf.to_yaml(OmegaConf.create(doc), sort_keys=False)


def _load_spec(spec_path: Path) -> dict[str, Any]:
    """探索定義の YAML を、補間を解決した dict で読む。"""
    return OmegaConf.to_container(OmegaConf.load(spec_path), resolve=True)


def _resolve_weights_and_engine(
    repo_root: Path, spec: Mapping[str, Any], host_name: str
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], str]:
    """ホスト、重み、エンジンの設定を読み、重みのパスと元モデルの設定名を決めて返す。

    計測の Hydra 合成を通さないので、配置規則に沿ったパスをここで組み立てる。
    """
    conf = repo_root / "conf"
    hcfg = OmegaConf.to_container(OmegaConf.load(conf / "host" / f"{host_name}.yaml"), resolve=True)
    wcfg = OmegaConf.to_container(OmegaConf.load(conf / "weights" / f"{spec['weights']}.yaml"), resolve=True)
    # base_model を解決する
    bm_file = None
    for entry in wcfg.get("defaults", []):
        if isinstance(entry, dict) and "/base_model@base_model" in entry:
            bm_file = entry["/base_model@base_model"]
            break
    if not bm_file:
        raise ValueError(f"weights {spec['weights']} に base_model 指定が無い")
    wcfg["base_model_file"] = bm_file
    wcfg["path"] = str(Path(hcfg["models_root"]) / wcfg["id"] / wcfg["files"][0])
    ecfg = OmegaConf.to_container(OmegaConf.load(conf / "engine" / f"{spec['engine']}.yaml"), resolve=True)
    return hcfg, wcfg, ecfg, bm_file


def build_harness_check_command(harness_ids: Sequence[str], weights_name: str, server_ref: str) -> list[str]:
    """localbench-harness check の呼び出しコマンドを組み立てる（1回のサーバ起動でまとめて確かめる）。"""
    return [
        "uv",
        "run",
        "localbench-harness",
        "check",
        *harness_ids,
        "-o",
        f"weights={weights_name}",
        "-o",
        f"server={server_ref}",
    ]


def _candidate_server_rel_stem(candidate: Mapping[str, Any]) -> str:
    """昇格先の conf/server のファイル名（拡張子なし）を返す。探索定義に指定が無ければ候補 ID から作る。"""
    if candidate.get("server_file"):
        return str(candidate["server_file"])
    return candidate["id"].replace("-", "_")


def run_sweep(
    repo_root: Path,
    spec_path: Path,
    host_name: str = "emma",
    promote: int = 0,
    promote_per_role: bool = False,
    harnesses: list[str] | None = None,
    dry_run: bool = False,
    skip_full_bench: bool = False,
) -> Path | None:
    """探索スイープを実行し、集計を outputs/tune/ へ保存する。必要に応じて上位候補を昇格・本計測する。"""
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, preflight.raise_on_signal)

    spec = _load_spec(spec_path)
    hcfg, wcfg, ecfg, bm_file = _resolve_weights_and_engine(repo_root, spec, host_name)
    base = spec.get("base") or {}
    probe_cfg = {**DEFAULT_PROBE, **(spec.get("probe") or {})}
    candidates = [merge_candidate(base, c) for c in spec["candidates"]]

    if dry_run:
        print(f"スイープ対象: weights={wcfg['id']} engine={ecfg['id']} candidates={len(candidates)}")
        for c in candidates:
            print(f"  - {c['id']} (role={c['role']}, gpu={c['cuda_visible_devices']}, budget={c['vram_budget_mib']})")
            print(f"    args={c['args']}")
        return None

    missing = preflight.missing_weights_files(OmegaConf.create(wcfg))
    if missing:
        raise SystemExit("重みのファイルが無い: " + ", ".join(str(p) for p in missing))

    stamp = datetime.now().astimezone().strftime("%Y%m%dT%H%M%S")
    out_dir = repo_root / "outputs" / "tune" / f"{stamp}__{spec_path.stem}"
    out_dir.mkdir(parents=True, exist_ok=True)
    log.info("スイープ開始: %s (%d 候補) -> %s", spec_path.name, len(candidates), out_dir)

    results: list[dict[str, Any]] = []
    with lock.exclusive(hcfg["lock_file"]), ProductionPause(hcfg["production_services"]):
        # GPU 使用中チェックは全体で 1 回行う（個別 GPU は候補ごとに設定）
        all_gpus = sorted({g.strip() for c in candidates for g in c["cuda_visible_devices"].split(",") if g.strip()})
        busy = hostinfo.compute_processes_on(all_gpus)
        if busy:
            raise RuntimeError("計測に使うGPUが使用中: " + "; ".join(busy))
        for cand in candidates:
            log.info("候補プローブ: %s (role=%s, gpu=%s)", cand["id"], cand["role"], cand["cuda_visible_devices"])
            entry: dict[str, Any] = {
                "id": cand["id"],
                "name": cand["name"],
                "role": cand["role"],
                "cuda_visible_devices": cand["cuda_visible_devices"],
                "vram_budget_mib": cand["vram_budget_mib"],
                "args": cand["args"],
                "server_file": _candidate_server_rel_stem(cand),
                "status": "failed",
                "vram_ok": False,
                "vram_violations": [],
            }
            server_cfg = {
                "engine": ecfg,
                "cuda_visible_devices": cand["cuda_visible_devices"],
                "args": cand["args"],
            }
            server = LlamaCppServer(server_cfg, wcfg["path"], out_dir / f"{cand['id']}.log")
            try:
                server.start()
                stats = server.stats()
                used_mib = stats.get("gpu_memory_used_mib_after_load") or {}
                vram_ok, violations = check_vram_budget(used_mib, cand["vram_budget_mib"])
                entry["load_s"] = stats.get("load_s")
                entry["vram_used_mib"] = used_mib
                entry["vram_ok"] = vram_ok
                entry["vram_violations"] = violations
                # 予算超過でも速度値自体は記録しておき、次の探索判断に使えるようにする
                metrics = SpeedBench(probe_cfg, cand["args"]).run(server.base_url)
                entry.update(_extract_headline_metrics(metrics))
                entry["status"] = "ok"
            except Exception as exc:
                entry["error_summary"] = f"{type(exc).__name__}: {exc}"
                entry["traceback"] = traceback.format_exc()[-1500:]
                log.warning("候補 %s が失敗: %s", cand["id"], entry["error_summary"])
            finally:
                server.stop()
                final_stats = server.stats()
                entry["peak_rss_mib"] = final_stats.get("peak_rss_mib")
            results.append(entry)

    ranked = rank_results(results)
    summary_md = format_summary_markdown(ranked)
    (out_dir / "summary.json").write_text(json.dumps(ranked, ensure_ascii=False, indent=2) + "\n")
    (out_dir / "summary.md").write_text(summary_md + "\n")
    log.info("スイープ結果:\n%s", summary_md)

    promoted = select_promotions(ranked, promote_n=promote, per_role=promote_per_role)
    if promoted:
        decided_on = datetime.now().astimezone().strftime("%Y-%m-%d")
        server_dir = repo_root / "conf" / "server" / bm_file
        server_dir.mkdir(parents=True, exist_ok=True)
        for item in promoted:
            stem = item["server_file"]
            yaml_path = server_dir / f"{stem}.yaml"
            summary = (
                f"スイープ {spec_path.stem}（role={item['role']}）で上位選定。"
                f"プローブ実測 decode {item.get('decode_tps')} tok/s / "
                f"prefill {item.get('prefill_tps')} tok/s / "
                f"VRAM {item.get('vram_used_mib')} MiB。"
            )
            yaml_path.write_text(render_server_yaml(item, spec["engine"], wcfg["id"], "candidate", summary, decided_on))
            log.info("昇格設定を保存: %s", yaml_path)
            if not skip_full_bench:
                cmd = [
                    "uv",
                    "run",
                    "localbench",
                    f"weights={spec['weights']}",
                    f"server={bm_file}/{stem}",
                    "bench=speed",
                ]
                log.info("フル速度ベンチ実行: %s", " ".join(cmd))
                subprocess.run(cmd, cwd=repo_root, check=True)
            if harnesses:
                hcmd = build_harness_check_command(harnesses, spec["weights"], f"{bm_file}/{stem}")
                log.info("ハーネス接続確認: %s", " ".join(hcmd))
                subprocess.run(hcmd, cwd=repo_root, check=False)
        subprocess.run(["uv", "run", "localbench-report"], cwd=repo_root, check=True)
    return out_dir
