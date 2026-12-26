# LocalBench

emma（RTX 5080 16GB + Quadro RTX 8000 48GB、RAM 124GB）で動かすローカル LLM を、コーディングエージェントとしての成績、生成速度、用途別ベンチマークで評価し記録する。速度・paperapp・paperbot・コードベンチと順番待ち実行（`localbench-queue`）を実装済みで、本番起動設定の自動差し替えは未実装、ManimBench は評価条件の見直しのため計測を保留している。

## 結果

<!-- localbench:report:start -->
最終更新: 2026-12-26

<p>
<img src="docs/figures/coding.svg" alt="コーディングの合格率" width="49%" align="top">
<img src="docs/figures/speed.svg" alt="生成速度" width="49%" align="top">
</p>

<img src="docs/figures/coding_vs_speed.svg" alt="コーディングと生成速度" width="100%" align="top">

| # | モデル | 量子化 | コーディング | SWE-bench Verified | 取得を除く合格 (取得数) | Terminal-Bench | 自前課題 | 生成速度 (tok/s) | サイズ (GB) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | [Muse Glimmer 1.5 非検閲 (Q6_K)](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF) | Q6_K | **85%** | 17/20 | 12/15 (5+0) | 14/20 | 20/20 | 245 | 23 |
| 2 | [Muse Glimmer 1.5 (INT4)](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) | INT4-Q4_K | **82%** | 17/20 | 16/19 (1+0) | 12/20 | 20/20 | 265 | 16 |
| 3 | [Qwen4-35B 非検閲](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF) | UD-Q4_K_XL | **80%** | 19/20 | 8/8 (7+5) | 10/20 | 19/20 | 159 | 36 |
| 4 | [Qwen3.8-Flash-Next 非検閲](https://huggingface.co/SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF) | GSQ-RCO-IQ3_S | **78%** | 19/20 | 2/3 (14+3) | 10/20 | 18/20 | 91 | 84 |
| 5 | [Swift-Qwen4 非検閲](https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF) | GSQ-RCO-IQ3_S | **77%** | 16/20 | 11/15 (1+4) | 11/20 | 19/20 | 157 | 28 |
| 6 | [SelfForge-35B](https://huggingface.co/joshuaswarren/SelfForge-35B) | Q4_K_M | **65%** | 13/20 | 10/16 (3+1) | 7/20 | 19/20 | 166 | 36 |
| 7 | [DeepSeek-V4.1-Flash 非検閲](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF) | GSQ-RCO-IQ2_XXS-Engram-Q3_K | **50%** | 18/20 | 9/10 (10+0) | 4/20 | 8/20 | 32 | 223 |
| 8 | Gemma 4 26B-A4B (MXFP4) | MXFP4 | **48%** | 10/20 | 10/17 (0+3) | 4/20 | 15/20 | 179 | 14 |
| 9 | [Cascade-3 30B](https://huggingface.co/Jpluethe/Nemotron-Labs-Cascade-3-30B-A3B-GGUF) | Q4_K_M | **47%** | 12/20 | 12/20 (0+0) | 6/20 | 10/20 | 166 | 24 |
| 10 | [Muse Glimmer 1.5 (Basalt STQ-3.50bpw)](https://huggingface.co/florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt) | STQ-3.50bpw-Attn4.00 | — | — | — | — | 19/20 | 288 | 16 |
| 11 | [Muse Glimmer 1.5 (Basalt STQ-3.00bpw)](https://huggingface.co/florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt) | STQ-3.00bpw-Attn3.50 | — | — | — | — | — | 255 | 15 |
| 12 | [Mistral 5 Nano 非検閲](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF) | MXFP4_MOE | — | — | — | — | — | 67 | 53 |
| 13 | [GLM-5.3-Flash 非検閲](https://huggingface.co/huihui-ai/Huihui-GLM-5.3-Flash-abliterated-GGUF) | UD-IQ2_XXS | — | — | — | — | — | 28 | 102 |
| 14 | [Mistral 5 Flash 422B 非検閲](https://huggingface.co/Xylolabs/NemoChonk-Flash-422B-A24B-Preview-Uncensored-GGUF) | IQ2_XXS | — | — | — | — | — | 20 | 120 |

- コーディング: SWE-bench Verified、Terminal-Bench、自前課題の各20問を mini-SWE-agent で解かせた合格率の平均。3種とも測ったモデルだけに出す。
- 取得を除く合格: SWE-bench Verified を解く途中で、元のリポジトリや配布物を外部から取得した課題を除いた合格数と、残った課題の数。かっこ内は取得した課題の数で、「PR・commit の中身」+「ファイル・配布物だけ」の順。「未判定」は調べていない記録で、0件とは違う。
  - 課題の環境から外部へ通信できるために起きた。解答に使ったかは判定しておらず、依存の導入（`pip install`）による取得も含む。通信を制限した測り直しはまだしていない。
  - 残る課題がモデルごとに違うので、除いた後の率をモデル間で比べない。順位とコーディングの合格率は、除く前の値で決めている。
- 生成速度: 入力 4,096 トークン・同時実行 1 の中央値。モデルごとに最も速い推論サーバ設定の値。
- 全ての構成の数値、速度の詳細、推論サーバ設定は [docs/results.md](docs/results.md) にある。
<!-- localbench:report:end -->

## 主な機能

- 速度・paperapp・paperbot の自動計測（`localbench`）と順番待ち実行（`localbench-queue`）
- Harbor と8つのコーディングエージェントハーネスによるコードベンチ実行・取り込み（`localbench-harness`、`localbench-code`、`localbench-harbor-import`、`localbench-own-tasks`）
- 重みのローカル／Google Drive 管理（`localbench-models`）と推論サーバ設定の探索（`localbench-tune`）
- `results/` と `conf/` からの図表・一覧ページの自動生成（`localbench-report`）

## 仕組み

![LocalBenchの構成図](docs/architecture.png)

モデルとベンチの組を1つずつ順に計測する（速度は、同じモデルでも推論サーバの設定を変えて複数回測る）。格子は緑が計測済み、太枠が計測中、白が未計測を表す。色とJSONの値、散布図の点はどれも例で、実際の成績は[結果](#結果)にある。

右はコードの課題を計測する流れである。普段動かしている本番の LLM サービスを止めてから推論サーバを立て、Harbor が用意するコンテナの中で解かせ、テストの合否だけで採点し、終わると本番を戻す。速度の計測はコンテナを使わず、推論サーバへ直接問い合わせる。

結果は1回につき1つの JSON に残り、`localbench-report` が正式な記録だけから表と図を作り直す。

## セットアップ

Python 3.12 以上と `uv` を使う。以下のコマンドは、開発と検証のものも含めて、リポジトリのルートで実行する。GPU を使う計測は emma で行い、レポート生成とテストは手元の PC でも動かせる。

```bash
uv sync
# emma でも手元の PC でも: results/ と conf/ から README の図表と docs/results.md を作り直す
uv run localbench-report
```

計測や重み管理の詳しいコマンドは [docs/usage.md](docs/usage.md) にまとめている。

## 開発と検証

```bash
uv run pytest -q
uv run ruff check .
```

## フォルダ構成

- `conf/`: 重み・元モデル・推論サーバ・エンジン・ベンチ・ハーネス・キューの設定 YAML
- `src/localbench/`: 計測、ハーネス管理、コードベンチ、順番待ち、レポート生成の実装
- `results/`: 計測結果の JSON 記録
- `docs/`: 設計書、使い方、計測結果の詳細、図（`docs/figures/`）
- `scripts/`: llama.cpp ビルド、課題選定、チューニング自動化スクリプト
- `tests/`: 自動テスト

## 詳しい文書

- [計測結果の詳細](docs/results.md): 全ての構成の数値、速度の詳細、推論サーバ設定、重み、ハーネスの一覧
- [使い方](docs/usage.md): 計測、順番待ち、重みの出し入れ、コードベンチ、自前課題の実行手順
- [設計と決定事項](docs/design.md): 何をどう測るか、評価の条件と、その理由
- [コード向け推論サーバ設定](docs/code-servers.md): 1並列・文脈 80K 設定の設計と VRAM 見積もり
