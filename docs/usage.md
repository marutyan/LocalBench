# 使い方

LocalBench の各コマンドの使い方。各コマンドを実行する場所（emma か、どこでもよいか）をコメントに書いている。

## 基本の使い方

```bash
# emma で: 依存を入れる
uv sync

# emma で: 本番と同じ設定の Gemma 4 の速度を測る（計測中は本番サービスを止め、終わったら戻す）
uv run localbench weights=gemma4_26b_a4b_it_mxfp4 server=gemma4_26b_a4b_it/llamacpp_mxfp4_np16 bench=speed

# emma で: paperapp の正確さ評価セット（46文・460項目）を流し、間違え率を測る。
# 和訳を担う PLaMo（paperapp-plamo-translate、GPU1）は止めずに使うので、GPU1 を使う推論サーバ設定では測れない
uv run localbench weights=gemma4_26b_a4b_it_mxfp4 server=gemma4_26b_a4b_it/llamacpp_mxfp4_np16 bench=paperapp_accuracy

# emma で: paperbot の記事生成を固定の論文20本で流し、Slack へ投稿できる形の出力がそろった割合を測る（Slack へは送らない）
uv run localbench weights=gemma4_26b_a4b_it_mxfp4 server=gemma4_26b_a4b_it/llamacpp_mxfp4_np16 bench=paperbot_dryrun

# emma で: 複数の構成をまとめて測る（Hydra の multirun）
uv run localbench -m weights=gemma4_26b_a4b_it_ud_q4_k_xl,gemma4_26b_a4b_it_ud_iq4_xs server=generic/baseline_gpu0

# emma で: SWE-bench を測ったら、上流から取得した課題の判定を results/upstream_fetches.csv に書き足す（しないと「未判定」と出る）
uv run python scripts/summarize_harness_runs.py --match __code-swebench-verified --write-verdicts

# どこでも: results/ から上の一覧表を作り直す
uv run localbench-report
```


## 順番待ちの自動実行（localbench-queue）

計画 YAML（`conf/queue/*.yaml`）に並べた計測（`speed` / `paperapp` / `paperbot` / `code` / `manim`）を上から順に自動で実行する。すでに `results/<bench>/` に `status: ok` の記録がある項目は飛ばし、失敗した項目があっても記録を残して次へ進む。排他ロックと本番サービスの停止・復帰は既存の計測コマンドが行い、`SIGTERM` / `SIGHUP` / Ctrl-C を受けたら稼働中の子プロセスへ転送して後始末が終わるまで待つ。実行ログと結果表は `outputs/queue/` に残る。

```bash
# どこでも: 計画の各項目に ok の記録があるかを表で確認する（何も実行しない）
uv run localbench-queue status conf/queue/gemma4_coding.yaml

# どこでも: 実行・スキップする予定とコマンドを事前に確認する（何も実行しない）
uv run localbench-queue run conf/queue/gemma4_coding.yaml --dry-run

# emma で: 計画を上から順に実行する（ok 記録がある項目は飛ばす）
uv run localbench-queue run conf/queue/gemma4_coding.yaml

# emma で: すでに ok 記録がある項目も含めて取り直す
uv run localbench-queue run conf/queue/speed_all.yaml --force
```


## 構成の考え方

1回の計測は「重み × 推論サーバ設定 × ベンチ」で決まる。結果は `results/<ベンチ>/<実行ID>.json` に、設定の全体・llama.cpp の commit・GPU の情報と一緒に残る。

| 軸 | 設定の置き場 | 例 |
|---|---|---|
| 重み（どのファイルか） | `conf/weights/` | 配布元、ファイル、量子化、sha256、タグ（`非検閲` など） |
| 元モデルと公称値 | `conf/base_model/` | パラメータ数、ライセンス、配布元の発表したベンチ値 |
| 推論サーバ設定 | `conf/server/<元モデル>/<手法>.yaml` | モデルごとに調整した起動設定。使うエンジン、GPU、文脈長、KV キャッシュの型、投機的デコード、決めた経緯 |
| 推論エンジン | `conf/engine/` | llama.cpp のビルド、独自エンジン（YASAKANI、PolyStrata など） |
| ベンチ | `conf/bench/` | 速度、paperapp、paperbot、コード |


## 重みの置き場・管理（localbench-models）

計測は `/mnt/models/<重み ID>/<ファイル>` の重みを使う。無ければ `localbench` は計測を始めずに止まる。
二軍以降の重みは Google Drive（rclone のリモート `gdrive`）の `<重み ID>/<ファイル>` に置く。元の場所のまま測るときは `weights.path=<先頭ファイルのパス>` で上書きする。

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


## モデルの取得とチューニング自動化

```bash
# emma で: 最新 llama.cpp を RTX 5080 (sm_120) / RTX 8000 (sm_75) 両対応でビルドし conf/engine/ を生成する
bash scripts/build-llamacpp.sh 20261219

# emma で: 探索定義 YAML の候補を順にプローブ計測し、VRAM 予算内の上位構成を conf/server/ と results/ へ昇格する
uv run localbench-tune sweep conf/tune/<model>.yaml --promote-per-role --harness claude-code --harness codex

# emma で: 取得 → スイープ → 昇格計測 → 一覧表更新を1コマンドで流す
bash scripts/tune-model.sh conf/tune/<model>.yaml --harness claude-code --harness codex
```


## コードベンチ（Harbor）の実行・再開・結果取り込み・独自エージェント

ハーネスと Harbor は `~/.local/share/localbench/harnesses` に隔離して導入する（HOME やキャッシュもその中へ向けるため、`~/.claude`・`~/.codex`・`~/.gemini`・`~/.local/bin` には影響しない）。版は `conf/harness/` と `conf/tool/` で固定している。

```bash
# emma で: コーディングエージェントのハーネスと Harbor を導入・確認する
uv run localbench-harness install
uv run localbench-harness install harbor
uv run localbench-harness status

# emma で: 各ハーネスをローカルの推論サーバにつなぎ、最小の課題（calc.py のバグ修正）を解かせて採点する。
# 計測と同じく本番サービスを止め、終わったら戻す。結果は results/harness-smoke/ に残る
uv run localbench-harness check -o server=gemma4_26b_a4b_it/llamacpp_mxfp4_code_np1

# どこでも: Harbor で実行するコマンドと環境変数を事前に確かめる（本番サービスは止めない）
uv run localbench-code run claude-code -o bench=code_swebench_verified \
  -o server=gemma4_26b_a4b_it/llamacpp_mxfp4_code_np1 --limit 1 --dry-run

# emma で: Harbor でコードベンチを実行する（本番サービスを止め、172.17.0.1:18181 で推論サーバを立て、終わったら戻す）。
# 先に task_ids が固定したデータセットの課題名と一致するかを確かめ、一致しなければ始めない。
# 各ジョブの結果は results/<ベンチ>/ へ自動で取り込まれる。--limit を付けた実行は試走（status: trial）、
# Harbor の異常終了や予定した課題との不一致は未完了（status: incomplete）として残り、表には出ない
uv run localbench-code run claude-code codex -o bench=code_swebench_verified \
  -o server=gemma4_26b_a4b_it/llamacpp_mxfp4_code_np1

# emma で: 中断した実行を同じジョブディレクトリから続ける（実行 ID はジョブ名の先頭、例: 20261220T010203-a1b2c3）
uv run localbench-code run claude-code -o bench=code_swebench_verified \
  -o server=gemma4_26b_a4b_it/llamacpp_mxfp4_code_np1 --resume <実行ID>

# どこでも（ジョブディレクトリがあるマシンで）: Harbor のジョブ結果を results/<ベンチ>/ の記録へ変換する
uv run localbench-harbor-import /path/to/jobs/<ジョブ名> \
  --weights gemma4-26b-a4b-it-mxfp4 \
  --server gemma4-llamacpp-mxfp4-code-np1 \
  --bench code-swebench-verified \
  --harness claude-code
```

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


## 自前課題の生成（localbench-own-tasks）

自分のリポジトリ（paperapp、paperbot など）で過去に merge した変更から、Harbor（v0.30.0）形式の評価課題を作る。対象リポジトリは private なので、課題の仕様 YAML も生成した課題ディレクトリも、このリポジトリには置かずリポジトリ外へ出力する。

```bash
# どこでも: テストを変更した過去の変更（merge commit・通常 commit の両方）から仕様 YAML の雛形を出す
uv run localbench-own-tasks candidates ~/PrivateDev/paperapp --limit 20 > /tmp/own-tasks.yaml

# 雛形の instruction と test_command（必要に応じて docker_base・setup）を記入したあと、
# リポジトリ外の出力先へ Harbor 形式の課題ディレクトリを生成する（上書きは --force）
uv run localbench-own-tasks generate /tmp/own-tasks.yaml --out ~/.local/share/localbench/own-tasks
```


## ツール呼び出し失敗率の定義

試行ごとの軌跡（`agent/trajectory.json`、ATIF 形式）から集計し、コーディングエージェントの表の「ツール呼び出し失敗率」に出す。出力本文からの推測は行わない。根拠の詳細は [設計](design.md) にある。

- **分母（`tool_calls`）**：`source == "agent"` のステップにある `tool_calls` の総数。
- **分子（`tool_errors`）**：そのうち対応する結果があり、ハーネスの軌跡変換処理が失敗の印を書いた件数。
- **結果の欠け（`tool_results_missing`）**：対応する結果が無い呼び出し。分子には入れず別に数える。
- **軌跡の欠損（`tool_trajectory_missing`）**：`agent/trajectory.json` が無い試行は数えず、件数を残す。
- **表の表示**：判定可能で呼び出しが1件以上あれば `x.x%`、判定不可のハーネス（`tool_error_rule == "unsupported"`）は「判定不可」、未計測または呼び出し0件は「—」を出す。
- **比較の範囲（注意）**：失敗の意味はハーネスごとに違う。Claude Code・Codex・pi はシェルのコマンドが0以外で終わった場合（修正前のテストの失敗など、普段の作業でも起こるもの）も失敗と記録し、opencode・DeepSeek Harness はツール自体の実行エラーだけを記録する。そのためこの値はハーネス間の比較には使わず、同じハーネスの中でモデルや推論サーバ設定を比べるときだけ使う（2026-12-20）。

| ハーネス ID | 判定 | 判定に使う軌跡の欄（Harbor v0.30.0 / 独自エージェント） |
|---|---|---|
| `claude-code` | 可 | 結果の `extra.tool_result_is_error`、呼び出しの `extra.tool_use_is_error`・`extra.status`、孤立結果ステップの `extra.tool_result_is_error`・`extra.status`（`claude_code.py`） |
| `codex` | 可 | ステップの `extra.tool_call_details.<call_id>.status`・`metadata.exit_code`、単一呼び出しステップの `extra.status`・`extra.tool_metadata.exit_code`（`codex.py`）。プレーンテキスト出力で `metadata` も失敗 `status` も付かない場合は検出対象外 |
| `deepseek-harness` | 可 | 結果の `extra.status`（`error` / `failed`）と `extra.error`（`deepseek_harness.py`） |
| `opencode` | 可 | 結果の `extra.error`（`opencode.py`） |
| `pi` | 可 | 結果の `extra.is_error`（`pi.py`） |
| `antigravity-sdk` | 不可 | `AntigravitySdkLocal`（`harbor_agents.py`）の軌跡に失敗の印が無い |
| `hermes-agent` | 不可 | `HermesLocal` が継承する `hermes.py` の軌跡変換に失敗の印が無い |
| `mini-swe-agent` | 不可 | `mini_swe_agent.py` の軌跡変換に失敗の印が無い |

