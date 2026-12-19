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
| 推論エンジン | `conf/engine/` | llama.cpp のビルド |
| 高速化の設定 | `conf/accel/` | GPU の選び方、文脈長、KV キャッシュの型、MoE の CPU 退避 |
| ベンチ | `conf/bench/` | 速度（今あるもの）、paperapp、paperbot、コード（予定） |

## 使い方（emma で実行する）

```bash
# emma で: 依存を入れる
uv sync

# emma で: 本番と同じ設定の Gemma 4 の速度を測る（計測中は本番サービスを止め、終わったら戻す）
uv run localbench weights=gemma4_26b_a4b_it_mxfp4 accel=gemma4_production bench=speed

# emma で: 複数の構成をまとめて測る（Hydra の multirun）
uv run localbench -m weights=gemma4_26b_a4b_it_ud_q4_k_xl,gemma4_26b_a4b_it_ud_iq4_xs accel=baseline_gpu0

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

## 一覧表

以下は `uv run localbench-report` が自動で書き換える。手で編集しない。

<!-- localbench:report:start -->
### 総合ランキング

速度の列は入力 4096 トークン・同時実行 1 の中央値。公称の列は量子化前の元モデルについて配布元が発表した値で、ここで測った値ではない。

まだ計測していない。

### 重みの一覧

| 重み ID | 元モデル | 配布元 | 量子化 | サイズ | 置き場 | タグ | sha256 |
|---|---|---|---|---|---|---|---|
| `gemma4-26b-a4b-it-mxfp4` | Gemma 4 26B-A4B-it | 不明 | MXFP4 | 14.0 GB | ローカル | — | `cdd9779e9d9d` |
| `gemma4-26b-a4b-it-ud-iq4_xs` | Gemma 4 26B-A4B-it | [unsloth/gemma-4-26B-A4B-it-GGUF](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF) | UD-IQ4_XS | 13.6 GB | ローカル | — | `babd1e389d38` |
| `gemma4-26b-a4b-it-ud-q4_k_xl` | Gemma 4 26B-A4B-it | [unsloth/gemma-4-26B-A4B-it-GGUF](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF) | UD-Q4_K_XL | 17.0 GB | ローカル | — | `ef728c8e0c33` |
| `qwen38-flash-next-ud-iq4_xs` | Qwen3.8-Flash-Next | [unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) | UD-IQ4_XS | 93.6 GB | ローカル | — | 未確認 |

### 公称ベンチ（元モデル）

| モデル | 総/活性パラメータ | 文脈長 | ライセンス | livecodebench_v6 | gpqa_diamond | hle | mmlu_pro | aime_2026 | tau2 | codeforces_elo | swe_bench_pro | swe_bench_multilingual | deepswe_1_1 | ifbench | toolathlon_verified | 出典 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Gemma 4 26B-A4B-it | 25.2B / 3.8B | 256K | apache-2.0 | 77.1 | 82.3 | 8.7 | 82.6 | 88.3 | 68.2 | 1718 | — | — | — | — | — | [カード](https://huggingface.co/google/gemma-4-26B-A4B-it) (2026-12-19) |
| Qwen3.8-Flash-Next | 125B / 6B | 256K | qwen-community-1.0 | 91.9 | 91.7 | 35.9 | — | — | — | — | 62.5 | 81.0 | 58.7 | 81.3 | 73.5 | [カード](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (2026-12-19) |

- Gemma 4 26B-A4B-it の hle: HLE no tools の値
- Qwen3.8-Flash-Next の hle: GPT-4o で採点。ツールの有無はカードに記載なし
- Qwen3.8-Flash-Next の swe_bench_pro: Claude Code ハーネス
- Qwen3.8-Flash-Next の swe_bench_multilingual: mini-SWE-agent ハーネス
- Qwen3.8-Flash-Next の deepswe_1_1: Claude Code と mini-SWE-agent の高い方

<details><summary>速度の詳細</summary>

まだ計測していない。

</details>

<details><summary>構成の詳細</summary>

まだ計測していない。

</details>
<!-- localbench:report:end -->
