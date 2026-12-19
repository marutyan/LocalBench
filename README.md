# LocalBench

emma（RTX 5080 16GB + Quadro RTX 8000 48GB、RAM 124GB）で動かすローカルLLMを、
速度・用途（paperapp、paperbot）・コードエージェントの軸で測り、構成ごとに記録する。
最も良い構成を選んで本番へ載せ替えるまでを、このリポジトリのスクリプトで行う。

設計と決定事項は [docs/design.md](docs/design.md) にある。

## 何を「1つの構成」とみなすか

| 軸 | 設定の置き場 | 例 |
|---|---|---|
| 重み（どのファイルか） | `conf/weights/` | 配布元、ファイル、量子化、sha256、タグ（`非検閲` など） |
| 元モデルと公称値 | `conf/base_model/` | パラメータ数、ライセンス、配布元の発表したベンチ値 |
| 推論サーバ設定 | `conf/server/<元モデル>/<手法>.yaml` | モデルごとに調整した起動設定。使うエンジン、GPU、文脈長、KV キャッシュの型、投機的デコード、決めた経緯 |
| 推論エンジン | `conf/engine/` | llama.cpp のビルド、独自エンジン（YASAKANI、PolyStrata など） |
| ベンチ | `conf/bench/` | 速度（今あるもの）、paperapp、paperbot、コード（予定） |

## 使い方（emma で実行する）

```bash
# emma で: 依存を入れる
uv sync

# emma で: 本番と同じ設定の Gemma 4 の速度を測る（計測中は本番サービスを止め、終わったら戻す）
uv run localbench weights=gemma4_26b_a4b_it_mxfp4 server=gemma4_26b_a4b_it/llamacpp_mxfp4_np16 bench=speed

# emma で: 複数の構成をまとめて測る（Hydra の multirun）
uv run localbench -m weights=gemma4_26b_a4b_it_ud_q4_k_xl,gemma4_26b_a4b_it_ud_iq4_xs server=generic/baseline_gpu0

# emma で: コーディングエージェントのハーネスを導入する（版は conf/harness/ で固定）。
# 導入先は ~/.local/share/localbench/harnesses だけで、HOME やキャッシュもその中へ向けるので、
# dotfiles で管理している ~/.claude、~/.codex、~/.gemini、~/.local/bin などには影響しない
uv run localbench-harness install
uv run localbench-harness status

# emma で: 各ハーネスをローカルの推論サーバにつなぎ、最小の課題（calc.py のバグ修正）を解かせて採点する。
# 計測と同じく本番サービスを止め、終わったら戻す。結果は results/harness-smoke/ に残る
uv run localbench-harness check -o server=gemma4_26b_a4b_it/llamacpp_mxfp4_code_np1

# どこでも: results/ から下の一覧表を作り直す
uv run localbench-report
```

結果は `results/<ベンチ>/<実行ID>.json` に、設定の全体・llama.cpp の commit・GPU の情報と一緒に残る。

### 重みの置き場（emma で実行する）

計測は `/mnt/models/<重み ID>/<ファイル>` の重みを使う。無ければ `localbench` は計測を始めずに止まる。
二軍以降の重みは Google Drive（rclone のリモート `gdrive`）の `<重み ID>/<ファイル>` に置く。

```bash
# emma で: 全ての重みについて、ローカルと Drive にあるか、サイズ、sha256 の一致を見る
uv run localbench-models status

# emma で: 既存の場所の重みを /mnt/models へコピーする（元のファイルは残す。分割ファイルは先頭を渡す）
uv run localbench-models import gemma4-26b-a4b-it-mxfp4 ~/PrivateDev/models/gguf/gemma4-opt-20261207/gemma-4-26B-A4B-it-MXFP4.gguf

# emma で: Drive へ送って sha256 を確かめる / Drive から取得して sha256 を照合する
uv run localbench-models push gemma4-26b-a4b-it-ud-iq4_xs
uv run localbench-models pull gemma4-26b-a4b-it-ud-iq4_xs

# emma で: ローカルのコピーを消す。Drive に同じ sha256 のファイルがあるときだけ消す（--yes が無ければ対象を表示するだけ）
uv run localbench-models evict gemma4-26b-a4b-it-ud-iq4_xs --yes
```

元の場所のまま測るときは `weights.path=<先頭ファイルのパス>` で上書きする。

### コードベンチ（Harbor）

コードベンチは隔離した venv の Harbor から課題コンテナを起動し、コンテナ内のハーネスからローカルの `llama-server`（`http://host.docker.internal:<ポート>/v1`）へ接続して動かす。Harbor 標準エージェントのうち2つはそのままローカル接続に使えないため、`src/localbench/codebench/harbor_agents.py` に独自エージェントを置いている（Harbor は LocalBench の依存に入れず、`PYTHONPATH=src` で読み込む）。

- **`AntigravitySdkLocal`**：Harbor 標準の `antigravity-sdk` は Gemini API 専用で `LocalOpenAIAgentConfig` を使わないため、コンテナへ配置した uv script から `LocalOpenAIAgentConfig` で接続する。版は `--ak version=...`（既定 `0.1.24`）で変えられる。
- **`HermesLocal`**：Harbor 標準の `hermes` が書く `config.yaml` に文脈長が無く、Hermes Agent は 64,000 未満のモデルを起動時に拒む（`llama-server` の値を自動で読めない場合がある）。標準の `Hermes` を継承し、`model.context_length`（`--ak context_length=...`、既定 `81920`）を補う。

```bash
# emma で: Harbor の venv から独自エージェントを指定して実行する例
PYTHONPATH=src harbor run -t <課題> \
  -a localbench.codebench.harbor_agents:AntigravitySdkLocal \
  -m openai/local \
  --base-url http://host.docker.internal:<ポート>/v1

PYTHONPATH=src harbor run -t <課題> \
  -a localbench.codebench.harbor_agents:HermesLocal \
  -m openai/local \
  --base-url http://host.docker.internal:<ポート>/v1 \
  --api-format openai_chat_completions \
  --ae OPENAI_API_KEY=sk-local \
  --ak context_length=81920
```

## 一覧表

以下は `uv run localbench-report` が自動で書き換える。手で編集しない。

<!-- localbench:report:start -->
### 総合ランキング

速度の列は入力 4096 トークン・同時実行 1 の中央値。公称の列は量子化前の元モデルについて配布元が発表した値で、ここで測った値ではない。

| # | モデル | 量子化 | サイズ | 置き場 | 推論サーバ | 総合 | code | paperapp | paperbot | prefill tok/s | decode tok/s | 最初のトークン (s) | 公称 LCB v6 | 公称 GPQA◇ | 公称 HLE | 公称 SWE-bench Pro | 公称 MMLU-Pro |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [Gemma 4 26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it)（配布元不明） | MXFP4 | 14.0 GB | ローカル | [llama.cpp MXFP4・16並列・KV q4_0](conf/server/gemma4_26b_a4b_it/llamacpp_mxfp4_np16.yaml)（本番） | — | — | — | — | 8175.7 | 179.4 | 0.53 | 77.1 | 82.3 | 8.7 | — | 82.6 |
| 2 | [Gemma 4 26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it)（配布元不明） | MXFP4 | 14.0 GB | ローカル | [llama.cpp MXFP4・コード向け1並列・文脈80K](conf/server/gemma4_26b_a4b_it/llamacpp_mxfp4_code_np1.yaml)（候補） | — | — | — | — | — | — | — | 77.1 | 82.3 | 8.7 | — | 82.6 |

### コーディングエージェント

ハーネスにローカルの LLM を積み、コードの課題を解かせた成績。1行が「重み × 推論サーバ設定 × ハーネス」。合格率は課題のテストの合否で決める。まだ測っていない構成は空欄。

| 重み | 量子化 | 推論サーバ | ハーネス | SWE-bench Verified 合格率 | Terminal-Bench 合格率 | 自前課題 合格率 | 1課題の時間 (分) | ツール呼び出し失敗率 | decode tok/s |
|---|---|---|---|---|---|---|---|---|---|
| `gemma4-26b-a4b-it-mxfp4` | MXFP4 | [llama.cpp MXFP4・16並列・KV q4_0](conf/server/gemma4_26b_a4b_it/llamacpp_mxfp4_np16.yaml)（本番） | — | — | — | — | — | — | 179.4 |
| `gemma4-26b-a4b-it-mxfp4` | MXFP4 | [llama.cpp MXFP4・コード向け1並列・文脈80K](conf/server/gemma4_26b_a4b_it/llamacpp_mxfp4_code_np1.yaml)（候補） | — | — | — | — | — | — | — |

評価するハーネス:

| ハーネス | 接続する API | ローカルへのつなぎ方 | 状態 | 設定 |
|---|---|---|---|---|
| [Antigravity SDK](https://antigravity.google/docs/sdk/local-models/) | `openai-chat` | LocalOpenAIAgentConfig(base_url=..., model=...) | 接続確認済み | [設定](conf/harness/antigravity_sdk.yaml) |
| [Claude Code](https://docs.anthropic.com/en/docs/claude-code) | `anthropic-messages` | 環境変数 ANTHROPIC_BASE_URL に llama-server の URL（/v1 を付けない）、ANTHROPIC_AUTH_TOKEN に空でない任意の値 | 接続確認済み | [設定](conf/harness/claude_code.yaml) |
| [Codex CLI](https://developers.openai.com/codex) | `openai-responses` | config.toml の [model_providers.<名前>] に base_url を書き、プロファイルで選ぶ（--oss の標準は Ollama と LM Studio だけ） | 接続確認済み | [設定](conf/harness/codex.yaml) |
| [DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness) | `openai-chat` | headless プロファイルに、llm-pi-ai の providers と agent-default-model を上書きするパッチを --patch で重ねる | 接続確認済み | [設定](conf/harness/deepseek_harness.yaml) |
| [Hermes Agent](https://github.com/NousResearch/hermes-agent) | `openai-chat` | HERMES_HOME/config.yaml の model に provider: custom と base_url を書く（文脈 64K 以上が必須） | 接続確認済み | [設定](conf/harness/hermes_agent.yaml) |
| [mini-SWE-agent](https://github.com/SWE-agent/mini-swe-agent) | `openai-chat` | YAML で model.model_kwargs.api_base を指定し、-c mini.yaml -c <その YAML> で重ねる（MSWEA_CONFIGURED=1 が必須） | 接続確認済み | [設定](conf/harness/mini_swe_agent.yaml) |
| [opencode](https://opencode.ai) | `openai-chat` | XDG_CONFIG_HOME/opencode/opencode.json の provider に @ai-sdk/openai-compatible と baseURL を書く（1.19.6 は V1 形式） | 接続確認済み | [設定](conf/harness/opencode.yaml) |
| [pi](https://github.com/earendil-works/pi) | `openai-chat` | PI_CODING_AGENT_DIR/models.json の providers に baseUrl と api: openai-completions を書く | 接続確認済み | [設定](conf/harness/pi.yaml) |

### 推論サーバ設定

モデルごとに調整した推論サーバの起動設定。設定名から conf/server/ の設定ファイルへ飛べる。試して不採用になった手法も、経緯を残すために載せている。

| 推論サーバ設定 | 状態 | エンジン | 対象の重み | 主な起動オプション | 決定日 | 経緯 |
|---|---|---|---|---|---|---|
| [llama.cpp MXFP4・16並列・KV q4_0](conf/server/gemma4_26b_a4b_it/llamacpp_mxfp4_np16.yaml) | 本番 | `llamacpp-20261207` | `gemma4-26b-a4b-it-mxfp4` | `--n-gpu-layers 999 --flash-attn on --parallel 16 --kv-unified --ctx-size 81920 --cache-type-k q4_0 --cache-type-v q4_0 --cache-reuse 256 --reasoning off` | 2026-12-07 | UD-IQ4_XS・8並列・KV q8_0 から移行。paperapp の40件ベンチが 28.1〜29.7秒 → 18.8〜19.9秒（約1.5倍）、accuracy-set-v1 は 447/460（critical 4）。ワーカー側も同時実行16へ変更した。 [報告書](https://github.com/marutyan/paperapp/blob/main/evals/gemma4-opt-20261207/report.md) |
| [llama.cpp UD-IQ4_XS・8並列・KV q4_0・MTP 2トークン](conf/server/gemma4_26b_a4b_it/llamacpp_iq4xs_np8_q4_mtp2.yaml) | 候補 | `llamacpp-20261207` | `gemma4-26b-a4b-it-ud-iq4_xs` | `--n-gpu-layers 999 --flash-attn on --parallel 8 --kv-unified --ctx-size 81920 --cache-type-k q4_0 --cache-type-v q4_0 --cache-reuse 256 --reasoning off --spec-type draft-mtp --model-draft mtp-gemma-4-26B-A4B-it-Q8_0.gguf --spec-draft-n-max 2` | 2026-12-07 | p50 4.77〜5.12秒で最短だが、40件ベンチは 22.3〜22.8秒で本番設定に及ばず次点。accuracy-set-v1 は 447/460（critical 4）。MXFP4 と MTP の組み合わせは VRAM 不足で起動しなかった。 [報告書](https://github.com/marutyan/paperapp/blob/main/evals/gemma4-opt-20261207/report.md) |
| [llama.cpp MXFP4・コード向け1並列・文脈80K](conf/server/gemma4_26b_a4b_it/llamacpp_mxfp4_code_np1.yaml) | 候補 | `llamacpp-20261207` | `gemma4-26b-a4b-it-mxfp4` | `--n-gpu-layers 999 --flash-attn on --parallel 1 --ctx-size 81920 --cache-type-k q4_0 --cache-type-v q4_0 --cache-reuse 256 --alias local` | 2026-12-19 | ハーネスの接続確認のために置いた初期設定。最適化はしていない。 — |
| [llama.cpp UD-IQ4_XS・8並列・KV q8_0（旧本番）](conf/server/gemma4_26b_a4b_it/llamacpp_iq4xs_np8_q8.yaml) | 旧本番 | `llamacpp-20261207` | `gemma4-26b-a4b-it-ud-iq4_xs` | `--n-gpu-layers 999 --flash-attn on --parallel 8 --kv-unified --ctx-size 98304 --cache-type-k q8_0 --cache-type-v q8_0 --reasoning off` | 2026-11-14 | 2026-12-07 の報告書の newbin-base。40件ベンチ 28.1秒、accuracy-set-v1 は 445/460 相当（critical 4）。 [報告書](https://github.com/marutyan/paperapp/blob/main/evals/gemma4-opt-20261207/report.md) |
| [PolyStrata UD-IQ4_XS・MTP・KV int8](conf/server/gemma4_26b_a4b_it/polystrata_iq4xs.yaml) | 不採用 | `polystrata` | `gemma4-26b-a4b-it-ud-iq4_xs` | `--config strata-gemma4-iq4xs.json --kv int8 --batch 8` | 2026-12-07 | 単発は 70.8秒・142.9 tok/s・38/40 成功（文法制約が無く JSON が崩れる）。同時実行4では rms_norm: invalid argument でクラッシュを繰り返し完走できなかった。 [報告書](https://github.com/marutyan/paperapp/blob/main/evals/gemma4-opt-20261207/report.md) |
| [基準（5080 1枚、高速化なし）](conf/server/generic/baseline_gpu0.yaml) | 基準 | `llamacpp-20261207` | どれでも | `--n-gpu-layers 999 --flash-attn on --ctx-size 36864 --parallel 4 --kv-unified` | 2026-12-19 | LocalBench で比較の基準として置いた設定。 — |
| [2枚に層を分割（5080 + RTX 8000）](conf/server/generic/two_gpu_layer_split.yaml) | 基準 | `llamacpp-master` | どれでも | `--n-gpu-layers 999 --flash-attn on --ctx-size 36864 --parallel 4 --kv-unified --split-mode layer --tensor-split 16,48` | 2026-12-19 | 未計測。48GB の RTX 8000 を足して大きいモデルを GPU に載せる構成の基準。 — |
| [llama.cpp MoE 42層を CPU・8並列](conf/server/qwen38_flash_next/llamacpp_ncmoe42_np8.yaml) | 旧本番 | `llamacpp-next` | `qwen38-flash-next-ud-iq4_xs` | `--n-gpu-layers 99 --n-cpu-moe 42 --fit off --ctx-size 8192 --parallel 8 --batch-size 2048 --ubatch-size 2048 --flash-attn on` | 2026-09-04 | 生成はメモリ帯域が律速で約 24 tok/s。同時実行 1→4 本で 1.49 倍、スレッド増は逆効果。文脈を 8192 に削って空いた VRAM へ MoE 層を移し +5%。 [報告書](https://github.com/marutyan/paperapp/blob/main/CONTEXT.md) |
| [YASAKANI compact-12gb・先読み(DFlash2)あり](conf/server/qwen4_35b_a3b/yasakani_compact_12gb.yaml) | 不採用 | `yasakani-v0.7.0` | `qwen4-35b-a3b-yasakani-compact-12gb` | `--max-ctx 65536 --draft on --ple-mode q4_pinned` | 2026-12-07 | 制約なしの単発生成は 422.0 tok/s と速いが、json_schema 制約時は Python 側の文法マスク計算で CPU 97.9% となり 実効 76.6 tok/s。並列は 1 固定で、40件ベンチは 381.1秒（約13倍遅い）。accuracy-set-v1 は 429/460（critical 11）。16GB 向けの balanced-16gb-v2 は RTX 5080 で OOM。 emma:/home/emma/PrivateDev/paperapp/evals/yasakani-20261207/report.md（未 commit） |

### 重みの一覧

| 重み ID | 元モデル | 配布元 | 量子化 | サイズ | 置き場 | タグ | sha256 |
|---|---|---|---|---|---|---|---|
| `gemma4-26b-a4b-it-mxfp4` | Gemma 4 26B-A4B-it | 不明 | MXFP4 | 14.0 GB | ローカル | — | `cdd9779e9d9d` |
| `gemma4-26b-a4b-it-ud-iq4_xs` | Gemma 4 26B-A4B-it | [unsloth/gemma-4-26B-A4B-it-GGUF](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF) | UD-IQ4_XS | 13.6 GB | ローカル | — | `babd1e389d38` |
| `gemma4-26b-a4b-it-ud-q4_k_xl` | Gemma 4 26B-A4B-it | [unsloth/gemma-4-26B-A4B-it-GGUF](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF) | UD-Q4_K_XL | 17.0 GB | ローカル | — | `ef728c8e0c33` |
| `qwen38-flash-next-ud-iq4_xs` | Qwen3.8-Flash-Next | [unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) | UD-IQ4_XS | 93.6 GB | ローカル | — | 未確認 |
| `qwen4-35b-a3b-yasakani-compact-12gb` | Qwen4-35B-A3B | [yasakani-dev/Qwen4-35B-A3B-YASAKANI](https://huggingface.co/yasakani-dev/Qwen4-35B-A3B-YASAKANI) | YASAKANI 12GB v2 | 11.6 GB | ローカル | — | 未確認 |

### 公称ベンチ（元モデル）

| モデル | 総/活性パラメータ | 文脈長 | ライセンス | livecodebench_v6 | gpqa_diamond | hle | mmlu_pro | aime_2026 | tau2 | codeforces_elo | swe_bench_pro | swe_bench_multilingual | deepswe_1_1 | ifbench | toolathlon_verified | 出典 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Gemma 4 26B-A4B-it | 25.2B / 3.8B | 256K | apache-2.0 | 77.1 | 82.3 | 8.7 | 82.6 | 88.3 | 68.2 | 1718 | — | — | — | — | — | [カード](https://huggingface.co/google/gemma-4-26B-A4B-it) (2026-12-19) |
| Qwen3.8-Flash-Next | 125B / 6B | 256K | qwen-community-1.0 | 91.9 | 91.7 | 35.9 | — | — | — | — | 62.5 | 81.0 | 58.7 | 81.3 | 73.5 | [カード](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (2026-12-19) |
| Qwen4-35B-A3B | 35B / 3B | 1024K | apache-2.0 | — | — | — | — | — | — | — | — | — | — | — | — | [カード](https://huggingface.co/Qwen/Qwen4-35B-A3B) (2026-12-19) |

- Gemma 4 26B-A4B-it の hle: HLE no tools の値
- Qwen3.8-Flash-Next の hle: GPT-4o で採点。ツールの有無はカードに記載なし
- Qwen3.8-Flash-Next の swe_bench_pro: Claude Code ハーネス
- Qwen3.8-Flash-Next の swe_bench_multilingual: mini-SWE-agent ハーネス
- Qwen3.8-Flash-Next の deepswe_1_1: Claude Code と mini-SWE-agent の高い方
- Qwen4-35B-A3B の scores: ベンチ値はカードに画像（score.png）でしか載っていないため未転記

<details><summary>速度の詳細</summary>

**`gemma4-26b-a4b-it-mxfp4` / `gemma4-llamacpp-mxfp4-np16`**（2026-12-19T22:57:57+09:00）

| 入力トークン | 同時実行 | prefill tok/s | decode tok/s | 最初のトークン (s) | 合計出力 tok/s |
|---|---|---|---|---|---|
| 512 | 1 | 7020.6 | 187.7 | 0.09 | 176.7 |
| 512 | 4 | 1921.3 | 122.6 | 0.33 | 426.1 |
| 4096 | 1 | 8175.7 | 179.4 | 0.53 | 131.4 |
| 4096 | 4 | 3617.9 | 90.8 | 1.87 | 214.8 |
| 16384 | 1 | 7653.6 | 153.2 | 2.19 | 66.4 |
| 16384 | 4 | 4553.1 | 38.7 | 6.93 | 73.3 |
| 32768 | 1 | 6551.8 | 132.9 | 5.11 | 36.4 |
| 32768 | 4 | 測定外: 4×33024 トークンが共有KV 81920 を超える | | | |

</details>

<details><summary>構成の詳細</summary>

| 重み | 推論サーバ | エンジン commit | 読み込み (s) | VRAM 使用 (MiB) | ピーク RSS (MiB) | 本番停止 | 起動オプション |
|---|---|---|---|---|---|---|---|
| `gemma4-26b-a4b-it-mxfp4` | `gemma4-llamacpp-mxfp4-np16` | `8e821c729` | 3.2 | GPU0: 15566, GPU1: 1 | 13810 | はい | `--model /mnt/models/gemma4-26b-a4b-it-mxfp4/gemma-4-26B-A4B-it-MXFP4.gguf --host 127.0.0.1 --port 37287 --no-webui --n-gpu-layers 999 --flash-attn on --parallel 16 --kv-unified --ctx-size 81920 --cache-type-k q4_0 --cache-type-v q4_0 --cache-reuse 256 --reasoning off` |
| `gemma4-26b-a4b-it-mxfp4` | `gemma4-llamacpp-mxfp4-code-np1` | `8e821c729` | 3.2 | GPU0: 14700, GPU1: 1 | 13810 | はい | `--model /mnt/models/gemma4-26b-a4b-it-mxfp4/gemma-4-26B-A4B-it-MXFP4.gguf --host 127.0.0.1 --port 34169 --no-webui --n-gpu-layers 999 --flash-attn on --parallel 1 --ctx-size 81920 --cache-type-k q4_0 --cache-type-v q4_0 --cache-reuse 256 --alias local` |

</details>
<!-- localbench:report:end -->
