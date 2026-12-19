# LocalBench 設計

2026-12-19 に決めた内容をまとめる。実装と食い違ったら、この文書を直してから実装を変える。

## 目的

emma で動かすローカルLLMを、次の3つの用途で比べ、最も良い構成を本番へ載せる。

1. **paperapp**：論文の文ごとの注釈と翻訳
2. **paperbot**：論文の選別と Slack への投稿
3. **コードエージェント**：Claude や Codex が計画を立て、ローカルLLMを積んだハーネスが実装する「実行部隊」

評価は毎回シェルとスクリプトで自動で行い、AI や人が手で採点する運用にしない。

## 計測環境（emma）

| 項目 | 内容 |
|---|---|
| GPU0 | RTX 5080 16GB（sm_120） |
| GPU1 | Quadro RTX 8000 48GB（sm_75）。計測に使ってよい |
| RAM | 124GB。CPU へ退避した重みはここに載る |
| SSD | nvme0 = WD Blue SN580（OS）、nvme1 = WD Blue SN5100（`/mnt/models`、一軍の重み）。どちらも PCIe Gen4 x4 |

- SSD の速さが効くのは主に重みの読み込み時間である。生成速度が SSD の速さで決まるのは、重みが RAM に収まらない場合だけである。
- 一軍の重みは `/mnt/models` に置き、二軍以降は Google Drive（rclone のリモート `gdrive`、`root_folder_id` は共有フォルダ）に置く。
- 重みの置き場は `localbench-models` で管理する（下の「重みの置き場」）。
- 計測中は本番サービス（`conf/host/emma.yaml` の `production_services`）を止め、終わったら止めた逆順で必ず戻す。計測に使う GPU に他の計算プロセスが残っていれば計測しない。

## 重みの置き場

- 配置規則は、ローカルが `<host.models_root>/<weights.id>/<files の各ファイル>`、Drive が `<host.gdrive_remote>:<weights.id>/<files の各ファイル>`。計測に渡す `weights.path` は `conf/config.yaml` の補間でこの規則から導き、各重みのファイルには書かない（`conf/weights/*.yaml` は README の表生成で host 無しに単独で読まれるため）。
- `localbench-models` のサブコマンドは `status`、`pull`、`push`、`import`、`evict`。設定は計測と同じく Hydra で `conf/` から合成し、`--host` で host を選ぶ（既定 emma）。
- sha256 は `conf/weights/` の `sha256` と照合する。分割ファイルでは先頭ファイルの値とみなし、null なら「未確認」と表示する。取得とコピーは `.partial` に書き、照合が済んでから本来の名前へ変える。
- `push` は送信後に `rclone hashsum sha256` で Drive 側の値を取り、ローカルと一致するか確かめる。`evict` は Drive 側に同じ sha256 のファイルを確かめられたときだけ消す。
- `import` は既存の場所（本番サービスが使っているパス）からコピーするだけで、元のファイルは消さない。
- `location`（README の「置き場」の列）は今のところ手で書く。

## 構成の軸

1回の計測は「重み × 推論サーバ設定 × ベンチ」で決まり、それぞれを Hydra の設定グループに置く。

- **重み**は「どのファイルか」で識別する。配布元、ファイル名、量子化、サイズ、sha256 を持ち、非検閲かどうかはタグの1つとして扱う。
- **公称値**は元モデル（`conf/base_model/`）に置く。量子化前のモデルについて配布元が発表した値であり、ここで測った値とは列を分けて表示する。値ごとに出典の URL と確認日を残す。
- **推論サーバ設定**（`conf/server/<元モデル>/<手法>.yaml`）はモデルごとに調整した起動設定で、使うエンジン、GPU、起動オプション（llama-server の長い名前）、対象の重み、状態（本番・候補・旧本番・不採用・基準）、決めた経緯（日付、報告書、要約）を持つ。手法が2つあれば2つの設定になり、一覧表にも2行出る。試して不採用になった手法も経緯とともに残す。
- **エンジン**（`conf/engine/`）は llama.cpp のビルドごとに分ける（ビルドによって対応する GPU が違う）。独自の推論エンジン（YASAKANI、PolyStrata など）も同じ形で置く。LocalBench から起動できるのは今は llama.cpp だけで、他は記録のみ。
- 推論サーバの最適化は後で別の担当（Antigravity）が行う。2026-12-19 時点の設定は、paperapp の `evals/gemma4-opt-20261207/report.md` などの過去の記録から起こした。

## ベンチ

| ベンチ | 状態 | 測るもの |
|---|---|---|
| 速度 | 実装済み | 入力長（512 / 4k / 16k / 32k）× 同時実行数（1 / 4）ごとの prefill と decode の tok/s、最初のトークンまでの時間、合計出力 tok/s。各条件3回の中央値。読み込み時間、VRAM、ピーク RSS |
| paperapp | 予定 | paperapp の固定入力に対する「間違え率」：JSON 形式の不正、数式・引用・用語の欠落、生成の失敗。1文あたりの時間。元の文に沿っているかと読みやすさは自動では判定できないので、当面は採点しない |
| paperbot | 予定 | `--no-post` で実際の流れを最後まで動かし、投稿できる形の出力が全件そろった割合 |
| コード | 予定 | 仕様の明確な実装課題をハーネスに渡し、テストの合否で採点する。課題は自分のリポジトリで過去に merge した変更と、公開ベンチの一部から作る |

速度は実測値だけを示し、「実用かどうか」の線引きはしない。

### コードベンチ（コーディングエージェント）

今後はコーディングエージェントとしての活用を主な用途にする（2026-12-19 決定）。実行基盤には Harbor（`conf/tool/harbor.yaml` で v0.30.0 に固定）を使い、`localbench-code` で Docker コンテナ上の課題を順に回す。

- 課題は3種類：SWE-bench Verified の一部（`conf/bench/code_swebench_verified.yaml`、`harbor_dataset` に sha256 で固定）、Terminal-Bench 2.0 の一部（`conf/bench/code_terminal_bench.yaml`、`harbor_dataset` に sha256 で固定）、自前課題（`conf/bench/code_own_tasks.yaml`、`harbor_path` に `~/.local/share/localbench/own-tasks` を指定）。`task_ids` が null で `--limit` も無い場合は、全問を誤って実行しないよう実行を拒む。
- 課題の時間制限は課題ごとの既定値を使い、各ベンチ設定の `agent_timeout_multiplier`（既定 `1.0`）で倍率を変えられるようにする。同時実行数は `-n 1` で1課題ずつ進める。
- paperapp は private なので、自前課題の中身はこのリポジトリに置かず、emma 上の `harbor_path` に作って Harbor へ渡す。
- **Harbor の導入と隔離**：Harbor は LocalBench の依存に入れず、`localbench-harness install` でハーネスと同じく `<harness_root>/harbor/<版>` の専用仮想環境へ入れる（`~/.local/bin` へ書く `uv tool install` は使わない）。実行時は `HOME` と `XDG_*` を `host.harbor_home`（`~/.local/share/localbench/harbor/home`）へ向け、`HARBOR_TELEMETRY=off` を必ず付け、本物のホームの dotfiles や `~/.local/bin` を参照させない。Docker のイメージ認証だけ `DOCKER_CONFIG=/home/emma/.docker` で元の場所を使い、ジョブ出力は `harbor_home` の外の `host.harbor_jobs_dir`（`~/.local/share/localbench/harbor/jobs`）へ書く。
- **推論サーバの待ち受けとコンテナからの接続**：既存の `conf/server/` は `127.0.0.1`・自動ポートのままにし、`localbench-code` の中だけで設定の写しを作って `host.docker_bridge_host`（`172.17.0.1`）と `host.code_server_port`（`18181`）へ上書きする。tailscale 側へ開くため `0.0.0.0` では待ち受けない。Harbor には `conf/harbor/hostgw.yaml` を `--extra-docker-compose` で必ず渡し、コンテナ内からは `http://host.docker.internal:18181` へ接続する。emma の ufw で Docker の bridge から `172.17.0.1:18181` への受信を許可する必要がある見込みで、その ufw 設定は利用者が行う。
- **ハーネスごとの Harbor 設定**：`conf/harbor/agents/<ハーネス>.yaml` に1つずつ置く。6つは Harbor の組み込みエージェントを使い、Hermes Agent と Antigravity SDK は `localbench.codebench.harbor_agents` の独自クラスを import path で指定する（Harbor から import できるよう `PYTHONPATH` に LocalBench の `src` を足す）。文脈長は推論サーバ設定から `context_window` で計算して渡す。
- **実行と結果取り込み**：ロック → 本番サービス停止 → `llama-server` 起動 → ハーネスごとに `harbor run` と取り込み関数呼び出し → `llama-server` 停止 → 本番サービス復帰、の順に進める（SIGTERM・SIGHUP でも復帰を通す）。`--dry-run` は本番を止めずにコマンドと環境変数を表示する。
- 記録する値：課題ごとの合否（合格率）、1課題の時間、ツール呼び出しの失敗率、使ったトークン数。計測結果には使ったハーネスを `harness_id` として残す。
- README の「コーディングエージェント」の表は1行が「重み × 推論サーバ設定 × ハーネス」。まだ測っていない構成は空欄で出す。主表の「code」は、全コードベンチがそろったハーネスのうち合格率の平均が最も高いものの値とする。
- コードエージェントは1本の会話で数万トークンの文脈を使うので、paperapp 向けに調整した推論サーバ設定（16並列で文脈を分け合う）とは別に、コード向けの設定（並列を減らし文脈を広く取る）が要る見込みである。

### コードベンチのハーネス

opencode、pi、DeepSeek Harness、mini-SWE-agent、Hermes Agent、Claude Code（ローカル接続）、Codex（ローカル接続）、Antigravity SDK（ローカル接続）の8つ。版は `conf/harness/*.yaml` で固定する。

- **dotfiles に影響を出さないこと**を必須の条件とする。Claude Code、Codex、Antigravity の普段の設定は dotfiles（chezmoi）で管理している。
  - 導入は `localbench-harness install` で行い、導入先は `~/.local/share/localbench/harnesses/<id>/<版>` だけとする。npm の `-g` は使わない。
  - 導入中と実行中の `HOME`、`XDG_*`、npm と uv のキャッシュは `harnesses/_home` へ向け、本物のホームの設定ファイルを読み書きさせない。npm のハーネスは LocalBench 専用の Node.js（`harnesses/_runtimes`、公式配布を sha256 照合して置く）で動かす。
  - 2026-12-19 の導入では、前後で chezmoi の管理ファイル288件の sha256、`~/.local/bin` の中身、`chezmoi status` が変わらないことを確かめた。
- **接続確認**（`localbench-harness check`）：ハーネスごとに実行ごとの一時ホームと作業ディレクトリ（`harnesses/_runs/<実行ID>/<ハーネス>`）を作り、そこへ接続設定を書いて、calc.py のバグを直す最小の課題を解かせる。テストファイルが書き換えられておらず、テストが通れば合格とする。2026-12-19 に Gemma 4 MXFP4（コード向け1並列の設定）で8つ全てが合格した。
- emma（Ubuntu 24.04）では AppArmor が非特権の名前空間を制限しているため、Codex の OS サンドボックスは全コマンドを拒否する。Codex は `danger-full-access` で動かし、隔離は一時ホームと一時作業ディレクトリで行う。本番の計測（SWE-bench など）は Docker の中で動かす予定。
- 計測とハーネスの接続確認は、ロック（`~/.local/share/localbench/run.lock`）で1つずつ順に実行する。複数の担当（人、Claude、Antigravity）が emma で同時に計測しても、GPU と本番サービスの停止が重ならない。

- Claude Code は `ANTHROPIC_BASE_URL` で llama-server の Anthropic Messages API（`/v1/messages`）へ向ける。
- Codex は `config.toml` の `[model_providers.<名前>]` に llama-server を登録する。Codex は Responses API（`/v1/responses`）を使う。
- Antigravity は公式 CLI にローカル接続の設定が無いので、公式 SDK の `LocalOpenAIAgentConfig` で測る。
- emma の llama.cpp ビルドのソースには3つのエンドポイントがある（2026-12-19 確認）。各ハーネスで実際に通るかは、最初の計測で確かめる。

## 一覧表（README）

Artificial Analysis の一覧表にならい、`uv run localbench-report` が `results/` と `conf/` から作る。

- **総合ランキング**：1行が1構成。総合（コード・paperapp・paperbot の重み付き平均。すべてそろった構成だけ）の降順、総合が無いものは decode の速い順に並べる。速度の代表値は入力 4096 トークン・同時実行 1。公称値の列も並べる。
- **重みの一覧**：計測前のものも含めた全ての重み。
- **公称ベンチ**：元モデルごとの公称値と出典。
- **速度の詳細**、**構成の詳細**：折りたたんで表示する。

重みと列は `conf/report.yaml` で変える。

## 本番への載せ替え

LocalBench から本番の起動設定を差し替えられるようにする。差し替える前の設定を保存し、1つのコマンドで元に戻せる形にする（未実装）。

## 進め方

1. 骨組み、速度ベンチ、README の一覧表（この PR）
2. 重みの置き場（`/mnt/models` と Google Drive の出し入れ）
3. paperapp と paperbot のベンチ
4. コードベンチとハーネス
5. 本番への載せ替え

## 未確定・要確認

- 本番の Gemma 4 MXFP4 の配布元（主要な配布元のどれとも sha256 が一致しない）
- 手元の Qwen3.8-Flash-Next UD-IQ4_XS が、配布元の現在のファイルと同じか（分割数が違う）
- 各ハーネスがローカル接続で実際に動くか
