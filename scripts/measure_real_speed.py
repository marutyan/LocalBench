"""実際のコーディング作業の会話を llama-server へ送り直し、生成と入力の速度を設定ごとに測る。

合成文の `bench=speed` は同じ文を繰り返すため、投機的デコードの効果が実作業より大きく出る。ここでは
mini-SWE-agent の試行記録から会話を取り出し、同じ入力セットを同じ順で送って設定を比べる。
入力セットと生成結果は非公開リポジトリの内容を含むので、`outputs/` に置き commit しない。

emma で実行する（本番サービスは止めない。ほかの計測が終わるのを待ち、使う GPU に他のプロセスがあれば測らない）:
  uv run python scripts/measure_real_speed.py extract --out outputs/speed-real/inputs.json
  uv run python scripts/measure_real_speed.py run --inputs outputs/speed-real/inputs.json \\
    --out outputs/speed-real --label glimmer-n3 --set spec-draft-n-max=3 \\
    weights=muse_glimmer_1_5_30b_int4_q4k server=muse_glimmer_1_5_30b/muse15_int4_b1_gpu1_kvq8_dflash
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import statistics
import time
from pathlib import Path
from typing import Any

import httpx
import yaml
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf

from localbench import hostinfo, lock
from localbench.cli import _raise_on_signal
from localbench.engines import build_server

log = logging.getLogger(__name__)
_REPO_ROOT = Path(__file__).resolve().parents[1]
_JOBS_DIR = Path("~/.local/share/localbench/harbor/jobs").expanduser()

# 取り出す会話（ジョブの実行ID、課題の種類、最初の要求の文脈長の目安）。測るモデル自身の出力に有利に
# ならないよう、Glimmer と Qwen4 以外のモデルの記録だけを使い、3種類の課題を混ぜる
_CONVERSATIONS = [
    ("20261220T130325-a87d2c", "own-tasks", 2_000),
    ("20261223T033500-19a1dd", "terminal-bench", 8_000),
    ("20261223T131307-0a763f", "swebench", 16_000),
    ("20261223T091731-f42250", "own-tasks", 28_000),
    ("20261220T092941-01f60c", "terminal-bench", 42_000),
]
# 1つの会話から続けて送る要求の数。先頭は全文を読み、残りはキャッシュに続く差分だけを読む（実際の使い方と同じ）
_TURNS = 4
# 目安の文脈長からのずれの許容と、最後の要求の文脈長の上限
_LENGTH_TOLERANCE = 0.2
_MAX_CONTEXT = 52_000
# 1要求の生成の上限。長い1件が全体の時間を決めないようにする
_MAX_TOKENS = 1024
# 設定間で生成量が違っても合計時間を比べられるよう、1要求あたりこの長さに換算する（過去の記録の平均に近い値）
_NOMINAL_TOKENS = 500
# mini-SWE-agent が要求へ付ける唯一のツール定義（v3.1.0 の actions_toolcall.py の BASH_TOOL と同じ）
_BASH_TOOL = {
    "type": "function",
    "function": {
        "name": "bash",
        "description": "Execute a bash command",
        "parameters": {
            "type": "object",
            "properties": {"command": {"type": "string", "description": "The bash command to execute"}},
            "required": ["command"],
        },
    },
}
# 記録には実行時の付加情報も入っているので、要求として送られた項目だけを残す
_MESSAGE_KEYS = ("role", "content", "tool_calls", "tool_call_id", "reasoning_content")


def replay_turns(messages: list[dict[str, Any]], target: int) -> list[list[dict[str, Any]]] | None:
    """会話から、文脈長が target 前後で始まる連続した _TURNS 個の要求（messages）を取り出す。無ければ None。"""
    turns = []
    for index, message in enumerate(messages):
        response = (message.get("extra") or {}).get("response")
        if message["role"] == "assistant" and response:
            turns.append((index, response["usage"]["prompt_tokens"]))
    for start in range(len(turns) - _TURNS + 1):
        window = turns[start : start + _TURNS]
        lengths = [length for _, length in window]
        # 文脈長が減る会話は、途中で履歴が要約されていて連続した要求にならない
        if lengths != sorted(lengths) or lengths[-1] > _MAX_CONTEXT:
            continue
        if target <= lengths[0] <= target * (1 + _LENGTH_TOLERANCE):
            return [
                [{k: m[k] for k in _MESSAGE_KEYS if m.get(k) is not None} for m in messages[:index]]
                for index, _ in window
            ]
    return None


def extract(jobs_dir: Path) -> list[dict[str, Any]]:
    """_CONVERSATIONS ごとに、条件に合う試行を名前順で最初の1件だけ選び、送る順の要求の一覧にする。"""
    requests = []
    used_tasks: set[str] = set()
    for run_id, kind, target in _CONVERSATIONS:
        for path in sorted(jobs_dir.glob(f"{run_id}__*/*/agent/mini-swe-agent.trajectory.json")):
            # 同じ課題の会話は冒頭が重なり、前の会話のキャッシュが効いてしまうので使わない
            task = path.parents[1].name.split("__")[0]
            if task in used_tasks:
                continue
            turns = replay_turns(json.loads(path.read_text())["messages"], target)
            if turns:
                used_tasks.add(task)
                break
        else:
            raise SystemExit(f"{run_id} に文脈長 {target} 前後の会話が無い")
        source = f"{run_id}/{path.parents[1].name}"
        for turn, messages in enumerate(turns):
            requests.append({"kind": kind, "source": source, "target": target, "turn": turn, "messages": messages})
    return requests


def send(client: httpx.Client, messages: list[dict[str, Any]], params: dict[str, Any]) -> dict[str, Any]:
    """1つの要求を送り、サーバの timings と応答を返す。"""
    body = {"model": "local", "messages": messages, "tools": [_BASH_TOOL], "max_tokens": _MAX_TOKENS, **params}
    sent = time.monotonic()
    reply = client.post("/v1/chat/completions", json=body).raise_for_status().json()
    wall = time.monotonic() - sent
    choice = reply["choices"][0]
    return {
        "wall_s": round(wall, 3),
        "finish_reason": choice["finish_reason"],
        "timings": reply["timings"],
        "message": choice["message"],
    }


def _ratio(numerator: float, denominator: float) -> float | None:
    return round(numerator / denominator, 4) if denominator else None


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    """要求ごとの timings から、全体と会話（文脈長）ごとの速度、採択率、合計時間を計算する。"""
    timings = [r["timings"] for r in results]
    prompt_s = sum(t["prompt_ms"] for t in timings) / 1000
    decode_s = sum(t["predicted_ms"] for t in timings) / 1000
    prompt_n = sum(t["prompt_n"] for t in timings)
    decode_n = sum(t["predicted_n"] for t in timings)
    cached = [r["timings"] for r in results if r["turn"] > 0]
    by_target = {}
    for target in dict.fromkeys(r["target"] for r in results):
        group = [r["timings"] for r in results if r["target"] == target]
        by_target[target] = {
            "decode_tps": _ratio(sum(t["predicted_n"] for t in group), sum(t["predicted_ms"] for t in group) / 1000),
            "prompt_tps": _ratio(sum(t["prompt_n"] for t in group), sum(t["prompt_ms"] for t in group) / 1000),
            "accept_rate": _ratio(
                sum(t.get("draft_n_accepted", 0) for t in group), sum(t.get("draft_n", 0) for t in group)
            ),
        }
    drafted = sum(t.get("draft_n", 0) for t in timings)
    return {
        "requests": len(results),
        "wall_s": round(sum(r["wall_s"] for r in results), 1),
        # 生成量を1要求 _NOMINAL_TOKENS にそろえた合計時間。設定の比較にはこれを使う
        "nominal_total_s": round(prompt_s + len(results) * _NOMINAL_TOKENS * decode_s / decode_n, 1),
        "prompt_n": prompt_n,
        "prompt_s": round(prompt_s, 1),
        "prompt_tps": _ratio(prompt_n, prompt_s),
        # キャッシュに続く差分だけを読む要求の入力時間（2要求目以降）
        "cached_turn_prompt_s": round(sum(t["prompt_ms"] for t in cached) / 1000, 1),
        "cached_turn_prompt_n": sum(t["prompt_n"] for t in cached),
        "decode_n": decode_n,
        "decode_s": round(decode_s, 1),
        "decode_tps": _ratio(decode_n, decode_s),
        "decode_tps_median": round(statistics.median(t["predicted_per_second"] for t in timings), 2),
        "accept_rate": _ratio(sum(t.get("draft_n_accepted", 0) for t in timings), drafted),
        "by_target": by_target,
    }


def _parse_pairs(pairs: list[str]) -> dict[str, Any]:
    """`キー=値` の並びを辞書にする。値は YAML として読むので、null を渡すとその起動オプションを外せる。"""
    return {key: yaml.safe_load(value) for key, value in (pair.split("=", 1) for pair in pairs)}


def _load_config(overrides: list[str], server_args: dict[str, Any]) -> dict[str, Any]:
    with initialize_config_dir(str(_REPO_ROOT / "conf"), version_base=None):
        cfg = OmegaConf.to_container(compose("config", overrides=overrides), resolve=True)
    cfg["server"]["args"].update(server_args)
    return cfg


def measure(cfg: dict[str, Any], requests: list[dict[str, Any]], params: dict[str, Any], log_path: Path) -> dict:
    """サーバを起動し、入力セットを1回送る。前の回のキャッシュが残らないよう、回ごとに起動し直す。"""
    busy = hostinfo.compute_processes_on(str(cfg["server"]["cuda_visible_devices"]).split(","))
    if busy:
        raise SystemExit("計測に使うGPUが使用中: " + "; ".join(busy))
    server = build_server(cfg["server"], cfg["weights"]["path"], log_path)
    results = []
    load_before = os.getloadavg()[0]
    try:
        server.start()
        with httpx.Client(base_url=server.base_url, timeout=1800) as client:
            defaults = client.get("/props").raise_for_status().json()["default_generation_settings"]["params"]
            # 起動直後の1回目だけ遅いのを除く
            send(client, [{"role": "user", "content": "Reply with the word ready."}], {**params, "max_tokens": 64})
            for request in requests:
                reply = send(client, request["messages"], params)
                results.append({k: request[k] for k in ("kind", "source", "target", "turn")} | reply)
    finally:
        server.stop()
    sampling = {k: defaults.get(k) for k in ("temperature", "top_k", "top_p", "min_p", "samplers")} | params
    return {
        "summary": summarize(results),
        "sampling": sampling,
        "load_average": [load_before, os.getloadavg()[0]],
        "engine_stats": server.stats(),
        "results": results,
    }


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    extract_cmd = commands.add_parser("extract", help="試行記録から入力セットを作る")
    extract_cmd.add_argument("--jobs", type=Path, default=_JOBS_DIR)
    extract_cmd.add_argument("--out", type=Path, required=True)
    run_cmd = commands.add_parser("run", help="入力セットを1つの設定で測る")
    run_cmd.add_argument("--inputs", type=Path, required=True)
    run_cmd.add_argument("--out", type=Path, required=True, help="結果とサーバのログを置くディレクトリ")
    run_cmd.add_argument("--label", required=True)
    run_cmd.add_argument("--repeats", type=int, default=1)
    run_cmd.add_argument("--first-seed", type=int, default=1)
    run_cmd.add_argument("--targets", type=int, nargs="*", help="この文脈長の会話だけを送る")
    run_cmd.add_argument("--set", action="append", default=[], help="llama-server の起動オプションの上書き")
    run_cmd.add_argument("--request", action="append", default=[], help="要求の生成条件の上書き（temperature=0 など）")
    run_cmd.add_argument("overrides", nargs="*", help="weights= や server= などの Hydra の上書き")
    args = parser.parse_args()
    if args.command == "extract":
        requests = extract(args.jobs)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(requests, ensure_ascii=False))
        for r in requests:
            print(r["kind"], r["source"], r["target"], r["turn"], len(r["messages"]))
        return
    requests = [r for r in json.loads(args.inputs.read_text()) if not args.targets or r["target"] in args.targets]
    cfg = _load_config(args.overrides, _parse_pairs(args.set))
    # 途中で止められても finally を通し、起動したサーバを残さない
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, _raise_on_signal)
    for seed in range(args.first_seed, args.first_seed + args.repeats):
        # ラベルに小数点（p0.5 など）が入るので、with_suffix は使わず拡張子を足す
        result_path = args.out / f"{args.label}__seed{seed}.json"
        if result_path.exists():
            raise SystemExit(f"結果が既にある: {result_path}")
        params = {"seed": seed, **_parse_pairs(args.request)}
        with lock.exclusive(cfg["host"]["lock_file"]):
            record = measure(cfg, requests, params, args.out / f"{args.label}__seed{seed}.log")
        condition = {"label": args.label, "seed": seed, "server": cfg["server"], "weights_id": cfg["weights"]["id"]}
        result_path.write_text(json.dumps(condition | record, ensure_ascii=False, indent=1))
        print(args.label, f"seed={seed}", json.dumps(record["summary"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
