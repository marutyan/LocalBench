"""prefill と decode の速度を、入力長と同時実行数ごとに測るベンチ。

測り方は Artificial Analysis にならい、入力長を固定した条件を複数回測って中央値を取る。
値は llama-server が返す timings（サーバ側で測った時間）と、クライアント側で測った
最初のトークンまでの時間を併せて記録する。
"""

from __future__ import annotations

import json
import statistics
import threading
import time
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import partial
from typing import Any

import httpx

# 入力を埋める合成文。内容に意味はなく、毎回同じトークン列になることだけが必要
_FILLER_SENTENCES = [
    "The survey team recorded the river level at the northern station before noon.",
    "Each sample was labeled, sealed, and stored in the cold room for later analysis.",
    "A second measurement confirmed the drift reported by the earlier instrument.",
    "Weather notes mention light rain, moderate wind, and a brief period of fog.",
    "The committee reviewed the budget and approved two additional field trips.",
]


# 1つの計測条件。skip_reason があれば、その条件はサーバの容量を超えるので測らない
@dataclass(frozen=True)
class SpeedPoint:
    input_tokens: int
    concurrency: int
    skip_reason: str | None = None


def plan_points(bench_cfg: Mapping[str, Any], server_args: Mapping[str, Any]) -> list[SpeedPoint]:
    """入力長 × 同時実行数の全条件を並べ、サーバの文脈長と並列数に収まらない条件に理由を付ける。"""
    ctx_size = int(server_args["ctx-size"] if "ctx-size" in server_args else server_args["max-context"])
    parallel = int(server_args.get("parallel", server_args.get("max-running", 1)))
    unified = bool(server_args.get("kv-unified", False))
    output = int(bench_cfg["output_tokens"])
    points = []
    for n_in in bench_cfg["input_tokens"]:
        for conc in bench_cfg["concurrency"]:
            need = n_in + output
            reason = None
            if conc > parallel:
                reason = f"同時実行 {conc} が parallel {parallel} を超える"
            elif unified and conc * need > ctx_size:
                # KV を全スロットで共有するので、同時に流す全リクエストの合計が ctx-size に収まる必要がある
                reason = f"{conc}×{need} トークンが共有KV {ctx_size} を超える"
            elif not unified and need > ctx_size // parallel:
                reason = f"{need} トークンが1スロットの文脈 {ctx_size // parallel} を超える"
            points.append(SpeedPoint(int(n_in), int(conc), reason))
    return points


def _median(values: list[float]) -> float | None:
    """繰り返し計測の代表値として中央値を返す。値が無ければ None。"""
    return round(statistics.median(values), 2) if values else None


# llama-server に対して速度を測る。tokens を直接渡すので、入力長はトークン単位で正確にそろう。
class SpeedBench:
    def __init__(
        self, bench_cfg: Mapping[str, Any], server_args: Mapping[str, Any], engine_kind: str = "llamacpp"
    ) -> None:
        self._cfg = bench_cfg
        self._points = plan_points(bench_cfg, server_args)
        self._timeout = float(bench_cfg["request_timeout_s"])
        self._engine_kind = engine_kind
        self._model_alias = str(server_args.get("alias") or "local")

    def run(self, base_url: str) -> dict[str, Any]:
        """予熱の後に全条件を順に測り、容量を超える条件は理由を付けて飛ばし、metrics の形で返す。"""
        client = httpx.Client(base_url=base_url, timeout=self._timeout, trust_env=False)
        max_input = max(p.input_tokens for p in self._points)
        filler = self._filler_tokens(client, max_input)
        for i in range(int(self._cfg["warmup_requests"])):
            self._request(client, self._prompt(client, filler, f"warmup-{i}", 512))
        results = []
        for point in self._points:
            if point.skip_reason:
                results.append({**point.__dict__, "status": "skipped"})
                continue
            results.append(self._measure(client, filler, point))
        return {"output_tokens": int(self._cfg["output_tokens"]), "points": results}

    def _filler_tokens(self, client: httpx.Client, n_tokens: int) -> list[int]:
        """合成文を推論サーバの tokenizer で変換し、最長の入力に足りる n_tokens 個以上のトークン列を作る。"""
        tokens: list[int] = []
        text = " ".join(_FILLER_SENTENCES)
        chunk = client.post("/tokenize", json={"content": text}).raise_for_status().json()["tokens"]
        while len(tokens) < n_tokens:
            tokens.extend(chunk)
        return tokens

    def _prompt(self, client: httpx.Client, filler: list[int], tag: str, n: int) -> list[int]:
        """ちょうど n トークンの入力を作る。

        先頭にリクエストごとに異なる札（tag）を付け、同じプロンプトの使い回しを防ぐ。
        """
        head = client.post("/tokenize", json={"content": f"Record {tag}. "}).raise_for_status()
        head_tokens = head.json()["tokens"]
        return (head_tokens + filler)[:n]

    def _measure(self, client: httpx.Client, filler: list[int], point: SpeedPoint) -> dict:
        """1つの条件を repeats 回測り、各速度の中央値と全リクエストの値を返す。

        同時実行のリクエストは Barrier で送信の時点をそろえる。
        """
        samples = []
        for rep in range(int(self._cfg["repeats"])):
            prompts = [
                self._prompt(client, filler, f"{point.input_tokens}-{point.concurrency}-{rep}-{k}", point.input_tokens)
                for k in range(point.concurrency)
            ]
            barrier = threading.Barrier(point.concurrency)
            started = time.monotonic()
            with ThreadPoolExecutor(max_workers=point.concurrency) as pool:
                batch = list(pool.map(partial(self._request, client, barrier=barrier), prompts))
            wall = time.monotonic() - started
            total_out = sum(s["predicted_n"] for s in batch)
            samples.append(
                {
                    "requests": batch,
                    "wall_s": round(wall, 3),
                    # 同時に流した全リクエストの出力トークン合計 ÷ 経過時間（prefill の時間を含む）
                    "aggregate_output_tps": round(total_out / wall, 2),
                }
            )
        reqs = [r for s in samples for r in s["requests"]]
        return {
            **point.__dict__,
            "status": "ok",
            "prefill_tps": _median([r["prompt_tps"] for r in reqs]),
            "decode_tps": _median([r["decode_tps"] for r in reqs]),
            "ttft_s": _median([r["ttft_s"] for r in reqs]),
            "aggregate_output_tps": _median([s["aggregate_output_tps"] for s in samples]),
            "samples": samples,
        }

    def _request(
        self, client: httpx.Client, prompt: list[int], barrier: threading.Barrier | None = None
    ) -> dict[str, Any]:
        """1回の生成をストリーミングで行い、サーバが返す速度と、最初のトークンまでの時間を返す。"""
        if self._engine_kind == "basalt":
            return self._request_basalt(client, prompt, barrier=barrier)
        body = {
            "prompt": prompt,
            "n_predict": int(self._cfg["output_tokens"]),
            # 決まった数のトークンを必ず生成させ、条件間で出力長をそろえる
            "ignore_eos": True,
            "cache_prompt": False,
            "temperature": 0,
            "stream": True,
        }
        if barrier is not None:
            barrier.wait()
        sent = time.monotonic()
        ttft = None
        timings: dict[str, Any] | None = None
        with client.stream("POST", "/completion", json=body) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line.startswith("data: "):
                    continue
                chunk = json.loads(line[len("data: ") :])
                if ttft is None and chunk.get("content"):
                    ttft = time.monotonic() - sent
                if chunk.get("stop"):
                    timings = chunk.get("timings")
        if timings is None:
            raise RuntimeError("llama-server の応答に timings が無い")
        return {
            "prompt_n": timings["prompt_n"],
            "prompt_tps": round(timings["prompt_per_second"], 2),
            "predicted_n": timings["predicted_n"],
            "decode_tps": round(timings["predicted_per_second"], 2),
            "ttft_s": round(ttft, 3) if ttft is not None else None,
        }

    def _request_basalt(
        self, client: httpx.Client, prompt: list[int], barrier: threading.Barrier | None = None
    ) -> dict[str, Any]:
        """Basalt 向けに /detokenize と /v1/chat/completions 経由で速度を測る。"""
        text = client.post("/detokenize", json={"tokens": prompt}).raise_for_status().json()["content"]
        # 合成文の続きとして十分な長さを生成させ、思考出力を抑えて純粋な decode 速度を測る
        content = f"{text}\n\nContinue writing detailed technical prose about this topic without stopping."
        body = {
            "model": self._model_alias,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": int(self._cfg["output_tokens"]),
            "temperature": 0,
            "reasoning_effort": "none",
            "stream": True,
        }
        if barrier is not None:
            barrier.wait()
        sent = time.monotonic()
        ttft = None
        timings: dict[str, Any] | None = None
        with client.stream("POST", "/v1/chat/completions", json=body) as response:
            response.raise_for_status()
            for line in response.iter_lines():
                if not line.startswith("data: "):
                    continue
                payload = line[len("data: ") :]
                if payload == "[DONE]":
                    continue
                chunk = json.loads(payload)
                choices = chunk.get("choices") or []
                delta = choices[0].get("delta") or {} if choices else {}
                if ttft is None and (delta.get("content") or delta.get("reasoning_content")):
                    ttft = time.monotonic() - sent
                if chunk.get("timings"):
                    timings = chunk["timings"]
        if timings is None:
            raise RuntimeError("Basalt の応答に timings が無い")
        return {
            "prompt_n": timings["prompt_n"],
            "prompt_tps": round(timings["prompt_per_second"], 2),
            "predicted_n": timings["predicted_n"],
            "decode_tps": round(timings["predicted_per_second"], 2),
            "ttft_s": round(ttft, 3) if ttft is not None else None,
        }
