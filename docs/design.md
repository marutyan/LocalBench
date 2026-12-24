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
- 計測中は本番サービス（`conf/host/emma.yaml` の `production_services`）を止め、終わったら止めた逆順で必ず戻す。ベンチの設定の `keep_services` に挙げたサービスだけは止めない（paperapp ベンチの PLaMo）。計測に使う GPU に他の計算プロセスが残っていれば計測しない。

## 重みの置き場

- 配置規則は、ローカルが `<host.models_root>/<weights.id>/<files の各ファイル>`、Drive が `<host.gdrive_remote>:<weights.id>/<files の各ファイル>`。計測に渡す `weights.path` は `conf/config.yaml` の補間でこの規則から導き、各重みのファイルには書かない（`conf/weights/*.yaml` は README の表生成で host 無しに単独で読まれるため）。
- `localbench-models` のサブコマンドは `status`、`pull`、`push`、`import`、`evict`。設定は計測と同じく Hydra で `conf/` から合成し、`--host` で host を選ぶ（既定 emma）。
- sha256 は `conf/weights/` の `sha256` と照合する。分割ファイルでは先頭ファイルの値とみなし、null なら「未確認」と表示する。取得とコピーは `.partial` に書き、照合が済んでから本来の名前へ変える。
- `push` は送信後に `rclone hashsum sha256` で Drive 側の値を取り、ローカルと一致するか確かめる。`evict` は Drive 側に同じ sha256 のファイルを確かめられたときだけ消す。
- `import` は既存の場所（本番サービスが使っているパス）からコピーするだけで、元のファイルは消さない。
- `location`（docs/results.md の「置き場」の列）は今のところ手で書く。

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
| paperapp | 実装済み | paperapp の正確さ評価セット accuracy-set-v1 に対する「間違え率」：数式・引用・用語の欠落などの規則による採点、JSON 形式の不正、生成の失敗。1文あたりの時間。元の文に沿っているかと読みやすさは自動では判定できないので、当面は採点しない |
| paperbot | 実装済み | 固定の論文20本で記事を生成し、Slack へ投稿できる形の出力がそろった割合（Slack へは送らない） |
| コード | 予定 | 仕様の明確な実装課題をハーネスに渡し、テストの合否で採点する。課題は自分のリポジトリで過去に merge した変更と、公開ベンチの一部から作る |

速度は実測値だけを示し、「実用かどうか」の線引きはしない。

### paperapp ベンチ（`bench=paperapp_accuracy`）

- 入力は paperapp の `evals/accuracy-set-v1/cases.json`（自作の匿名の英文46文、460項目）。生成は paperapp の `scripts/generate_accuracy_outputs.py`、採点は `scripts/score_accuracy.py score` を、paperapp の `server/.venv` の Python でそのまま呼ぶ。本番と同じ関数で、1文ずつ順に和訳と注釈を作る。
- 注釈と直訳は計測中の推論サーバが、和訳は本番の PLaMo（`paperapp-plamo-translate`、:8081、GPU1）が作る。PLaMo を止めないよう、ベンチの設定の `keep_services` に挙げたサービスは `ProductionPause` が止めない。止めずに残すサービスの GPU は `conf/host/emma.yaml` の `production_service_gpus` に書き、推論サーバ設定の GPU と重なる場合は本番を止める前に失敗させる。計測の直前に PLaMo の `/health` が 200 を返すまで待つ（直前の計測が本番を戻した直後は読み込み中で 503 を返すため。上限は `translation.ready_timeout_s`）。
- 記録する値：`score`（得点 / 満点 × 100）、`points`、`max_points`、`error_rate`（1 − 得点 / 満点）、`critical_failures`、`json_failures`（再試行を使い切っても注釈が JSON や schema に合わなかった文の数）、`annotation_retries`、`translation_missing`、`s_per_sentence`（和訳と注釈を合わせた1文あたりの時間）、`llm_s_per_sentence`（推論サーバへの要求だけの時間）、`by_target`、落ちた項目の ID の一覧。生成結果と採点結果の全体は計測の出力ディレクトリ（`outputs/`）に残り、results/ には文や出力の本文を入れない。
- **限界**：460項目のうち288項目は PLaMo の和訳の採点で、推論サーバの設定では変わらない。推論サーバ同士の差は残りの172項目（直訳と注釈）に出るので、その部分だけの値を `llm_score` として併せて記録する。主表の「paperapp」の列と総合には `llm_score` を使う（2026-12-20 決定。`conf/report.yaml` の `score_keys`）。
- 2026-12-20 に本番と同じ設定（MXFP4・16並列）で 447/460（critical 4、`llm_score` 93.0）を得た。paperapp の 2026-12-07 の報告書の同じ設定の値（447/460、critical 4）と一致する。

### paperbot ベンチ（`bench=paperbot_dryrun`）

- paperbot の `--no-post` は LLM を呼ばない固定の出力（`NullProvider`）を使うので（`paperbot/main.py`）、モデルの比較には使えない。代わりに、paperbot に commit 済みの固定の論文20本（`evals/fixtures/issue-0019-paper-eval.json`）と評価スクリプト（`scripts/run_issue19_model_eval.py`）の `run()` を使い、本番と同じ `generate_for`（4回までの再生成を含む）で記事を作る。
- 生成できた記事から本番と同じ関数で Slack の block（見出しと詳細のスレッド形式、Webhook 形式）を組み立てられたものを「投稿できる形」とし、`score` はその割合 × 100 とする。ほかに schema に合った数、1回目で合った数、生成の要求回数、失敗の種類、1本あたりの時間を記録する。
- 投稿させないための仕組み：paperbot の commit 済みの木（`ref`、既定 `HEAD`）を一時ディレクトリへ書き出して動かすので、作業中の変更、`state/posted.sqlite`、`.env` を使わない。書き出した場所から親へ `.env` が無いことを確かめる（paperbot は python-dotenv で親へさかのぼって `.env` を読むため）。子プロセスへは PATH などの最小限の環境変数と LLM の接続先だけを渡す。駆動部（`paperbot_driver.py`）は `paperbot.slack_post`、`paperbot.state`、`paperbot.main` の import を拒む。
- 接続方式は本番の daily-papers ワークフローの既定と同じ `llamacpp_server`（`/tokenize` で入力長を数え、`chat_template_kwargs` で思考を止める）。評価スクリプトの `--backend` は `llama_cpp` と `freetoken` しか受け付けず、`llama_cpp` は llama-server に無い `/extras/tokenize/count` を呼ぶので、スクリプトの `run()` を駆動部から直接呼ぶ。
- **再現性の限界**：入力は固定で、論文の収集、PDF、Semantic Scholar などの外部の論文 API は使わない（固定の論文は PDF の URL、arXiv ID、DOI を持たないため）。そのため日によって入力は変わらない。一方、paperbot の生成は temperature 0.2 で seed を送らないので、同じ構成でも結果は回ごとに揺れうる。本番の流れのうち、論文の収集と選別、関連研究の実在確認（`relwork_verify`）、Slack への送信は測っていない。
- この測り方は 2026-12-20 に利用者の承認を得た。
- 2026-12-20 に本番と同じ設定（MXFP4・16並列）で 20/20（全件1回目で schema に合格、1本あたり 1.56 秒）を得た。

### コードベンチ（コーディングエージェント）

今後はコーディングエージェントとしての活用を主な用途にする（2026-12-19 決定）。実行基盤には Harbor（`conf/tool/harbor.yaml` で v0.30.0 に固定）を使い、`localbench-code` で Docker コンテナ上の課題を順に回す。

- 課題は3種類：SWE-bench Verified の一部（20問）、Terminal-Bench の一部（20問）、自前課題（paperapp・paperbot で過去に merge した変更から20問）。設定は `conf/bench/code_*.yaml`。
- paperapp は private なので、自前課題の中身（仕様 YAML と生成した課題ディレクトリ）はこのリポジトリに置かず、実行環境のリポジトリ外ディレクトリへ作る。
- 自前課題の探索と生成は `localbench-own-tasks`（`src/localbench/codebench/own_tasks.py`）で行う。`candidates <repo>` で first-parent 上のテスト変更を含む commit（merge commit と通常 commit の両方）から仕様 YAML の雛形を出し、`generate <spec.yaml> --out <dir> [--force]` で Harbor v0.30.0 形式の課題ディレクトリ（`task.toml`、`instruction.md`、`.git` 履歴を除いた `environment/`、隠しテストと採点スクリプトの `tests/`、oracle 確認用の `solution/`）を書き出す。
- **自前課題の選び方**：main に merge 済みの変更のうち、テストを足すか変えていて、そのテストが Docker の中でネットワーク・GPU・秘密情報なしに決定的に通り、変更の目的を課題文で説明できるものを選ぶ。採点時に `pyproject.toml` を正解の版へ戻し、依存も入れ直さないので、依存の宣言（`pyproject.toml`、`uv.lock`）を変える必要がある変更は選ばない。課題文は英語で、PR や Issue の要求を正解のコードを明かさずに書く。ID は中身を表さない `own-paperapp-NN`・`own-paperbot-NN`（merge した順の通し番号）とする。
- **採点での改ざん対策**：採点は Harbor の `environment_mode = "shared"` で、エージェントが変更した作業場所のまま隠しテストを動かす。テストの設定や収集の仕組みを書き換えて合格するのを防ぐため、`tests/test.sh` はテストの実行前に次を solution_commit の版へ戻す。
  - 各テストファイルの最も外側のテストディレクトリ（`tests/`、`server/tests/` など）の全体。中の `conftest.py`、`__init__.py`、テストが読む補助ファイルを含み、エージェントが足したファイルは消える。
  - リポジトリ直下からテストファイルまでの各階層の `conftest.py`、`pytest.ini`、`.pytest.ini`、`tox.ini`、`setup.cfg`、`pyproject.toml`。solution_commit に無いものは消す。
  - 作業場所より上の階層にこれらのファイルがあれば、その時点で不合格にする。
  - 自前課題の `test_command` は、隠しテストのファイルを明示して pytest を呼び、失敗または skip が1件でもあるか、合格が0件なら不合格にする（必要な module が無いとファイルごと skip するテストがあるため）。
- **残る危険**：テストディレクトリの外にあり、正解の変更にも含まれる入力（paperbot の `config/*.yaml` など）は戻せないので、エージェントがテストに合わせて書き換えうる。仮想環境（`.venv`）の中の pytest 本体やプラグイン、`sitecustomize.py` の書き換えも防げない。pytest 以外のテストの仕組みは対象にしていない。
- **確認の結果**（2026-12-20、emma）：20問（paperapp 10、paperbot 10）のすべてで、ネットワーク無しのコンテナで何もしなければ reward 0、正解の差分を当てれば 1 になり、Harbor の `-a oracle` で 1、`-a nop` で 0 になった。テスト設定だけを書き換える改ざん（テストディレクトリへの `conftest.py` の追加と、`pytest.ini` で失敗を合格に変える plugin を読ませる変更）を新しい採点で6問に加え、すべて 0 になった。同じ改ざんは、対策前の採点で作った同じ変更の課題4問ではすべて 1 になった。
- 課題は3種類：SWE-bench Verified の一部（`conf/bench/code_swebench_verified.yaml`、`harbor_dataset` に sha256 で固定）、Terminal-Bench 2.0 の一部（`conf/bench/code_terminal_bench.yaml`、`harbor_dataset` に sha256 で固定）、自前課題（`conf/bench/code_own_tasks.yaml`、`harbor_path` に `~/.local/share/localbench/own-tasks` を指定）。`task_ids` が null で `--limit` も無い場合は、全問を誤って実行しないよう実行を拒む。
- SWE-bench Verified の除外7問のうち `scikit-learn__scikit-learn-14710` は、Harbor の adapter の README（`adapters/swebench/README.md`）に、Harbor のクラウド環境（Daytona）で時間切れになったという観測に基づく事前除外である。同じ README には、ローカルの Docker では 390.49 秒で成功した記録もある。emma では確かめていないが、2026-12-20 に合意した選び方を保つため除外したままにする。残り6問は正解のパッチでも失敗すると記録された課題である。
- **モデル選びの方針**（2026-12-24 決定）：課題を解く能力を優先し、生成速度の低さだけを理由に候補から外さない。生成速度は推論サーバの調整で上がる見込みがあるため。どこまで上がるかはモデルごとに測って確かめる。
  - 合格率は時間切れを不合格に数えるので、生成の遅いモデルでは能力だけの値にならない。能力を見るときは `timeouts` の件数と、時間切れでも採点が 1 だった件数（`per_task` の `reward`）を合わせて読む。例：DeepSeek-V4.1-Flash の Terminal-Bench は合格 4/20 だが、時間切れが 13 問あり、そのうち 3 問は採点が 1 だった。
  - 上の3種のベンチの合格率の定義と時間制限は変えていない。
  - 能力を見極めるため、Terminal-Bench の同じ20問を制限時間3倍で測る別のベンチ（`conf/bench/code_terminal_bench_t3.yaml`）を足す。まず Muse Glimmer 1.5 非検閲 Q6_K、Qwen3.8-Flash-Next、DeepSeek-V4.1-Flash の3モデルで試す（`conf/queue/terminal_bench_t3.yaml`）。結果は同じ条件で測ったモデルの間だけで比べ、一覧表と合格率の平均には入れない。
- 課題の時間制限は課題ごとの既定値を使い、各ベンチ設定の `agent_timeout_multiplier`（既定 `1.0`）で倍率を変えられるようにする。同時実行数は `-n 1` で1課題ずつ進める。
- paperapp は private なので、自前課題の中身はこのリポジトリに置かず、emma 上の `harbor_path` に作って Harbor へ渡す。
- **Harbor の導入と隔離**：Harbor は LocalBench の依存に入れず、`localbench-harness install` でハーネスと同じく `<harness_root>/harbor/<版>` の専用仮想環境へ入れる（`~/.local/bin` へ書く `uv tool install` は使わない）。実行時は `HOME` と `XDG_*` を `host.harbor_home`（`~/.local/share/localbench/harbor/home`）へ向け、`HARBOR_TELEMETRY=off` を必ず付け、本物のホームの dotfiles や `~/.local/bin` を参照させない。Docker のイメージ認証だけ `DOCKER_CONFIG=/home/emma/.docker` で元の場所を使い、ジョブ出力は `harbor_home` の外の `host.harbor_jobs_dir`（`~/.local/share/localbench/harbor/jobs`）へ書く。
- **課題コンテナの通信条件**：課題コンテナの network は Harbor の既定の `public` のまま使う。ハーネスの導入（npm・pip・install.sh の取得）と SWE-bench の採点（依存の導入）に外部への通信が要るため。emma のホスト側で課題コンテナから届く待ち受けは ssh の22番と計測用ポート（`host.code_server_port`）だけで、tailscale 側の待ち受けはインターフェースに結び付いていて届かないことを 2026-12-20 に確かめた。残る危険は、エージェントが外部へ通信できること（公開課題の解答の検索や、課題の中身の外部送信）である。
- **推論サーバの待ち受けとコンテナからの接続**：既存の `conf/server/` は `127.0.0.1`・自動ポートのままにし、`localbench-code` の中だけで設定の写しを作って `host.docker_bridge_host`（`172.17.0.1`）と `host.code_server_port`（`18181`）へ上書きする。tailscale 側へ開くため `0.0.0.0` では待ち受けない。Harbor には `conf/harbor/hostgw.yaml` を `--extra-docker-compose` で必ず渡し、コンテナ内からは `http://host.docker.internal:18181` へ接続する。2026-12-20 に emma で、Docker の既定のネットワークと独自のネットワークの両方のコンテナから `host.docker.internal`（host-gateway）経由で 172.17.0.1 の待ち受けへ届くことを確かめた。ufw の設定変更は要らない。
- **ハーネスごとの Harbor 設定**：`conf/harbor/agents/<ハーネス>.yaml` に1つずつ置く。6つは Harbor の組み込みエージェントを使い、Hermes Agent と Antigravity SDK は `localbench.codebench.harbor_agents` の独自クラスを import path で指定する（Harbor から import できるよう `PYTHONPATH` に LocalBench の `src` を足す）。`kwargs`（`--ak`）と `env`（`--ae`）の `{context_window}` と `{max_output}` は、推論サーバ設定から `context_window` で計算した文脈長と、出力上限 8192 に置き換える。
- **ハーネスの条件をそろえる範囲**（2026-12-20）：Harbor v0.30.0 のソースと各ハーネスの導入済みの版で存在を確かめた設定項目だけを使い、文脈長と出力上限 8192 をそろえる。そろえられない項目は、ハーネスの既定の動作を評価に含めるものとして扱う。温度はどのハーネスにも指定せず、各ハーネスの既定に任せる。利用統計や更新確認など、課題に不要な外部通信を止める設定があるハーネスでは、それも渡す。

| ハーネス | 文脈長 | 出力上限 8192 | 止めている不要な通信 |
|---|---|---|---|
| Claude Code | `CLAUDE_CODE_MAX_CONTEXT_TOKENS`（認識しないモデル ID `local` に効く） | `CLAUDE_CODE_MAX_OUTPUT_TOKENS` | `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1`（Harbor も設定） |
| Codex | `config.model_context_window` | **そろえられない**（0.179.0 に設定項目が無い） | `analytics.enabled=false`、`check_for_update_on_startup=false` |
| opencode | `opencode_config` の `limit.context` | `limit.output` | `OPENCODE_DISABLE_AUTOUPDATE=1` |
| pi | `context_window` | `max_output_tokens` | `PI_SKIP_VERSION_CHECK=1`（`PI_OFFLINE` は fd・ripgrep の取得も止めるので使わない） |
| DeepSeek Harness | `context_window` | `max_tokens` | `DSH_TELEMETRY_DISABLED=1`（Harbor も OpenTelemetry の plugin を止める） |
| mini-SWE-agent | `config.model.context_window` | `max_tokens` | `LITELLM_LOCAL_MODEL_COST_MAP=True`（費用表の取得） |
| Hermes Agent | `context_length`（独自クラスが `config.yaml` に書く） | `HERMES_MAX_TOKENS` | 該当する設定なし |
| Antigravity SDK | **そろえられない**（独自クラスが `LocalOpenAIAgentConfig` に渡していない） | **そろえられない** | 未確認 |

- **Hermes Agent の版**：Harbor の Hermes は `install.sh` に `--branch <version>` を渡して git から導入する（`hermes.py:287-300`）。PyPI の 0.19.0 に当たる tag `v2026.7.20`（commit `3ef6bbd201263d354fd83ec55b3c306ded2eb72a`、tag の注記は "Hermes Agent v0.19.0 (2026.7.20)"、その commit の `pyproject.toml` の version は 0.19.0）を `version` に指定する。`install.sh` 自体は Harbor が `main` から取得するので固定されていない。
- **課題名の照合**：本計測の前に、`harbor_dataset` を `harbor datasets download --export` で `host.harbor_datasets_dir/<名前>@sha256-<digest>/` へ取得し（取得済みなら使い回す）、各課題の `task.toml` の `[task] name` とベンチ設定の `task_ids` が `n_tasks` 件すべて1対1で一致することを確かめる。一致しなければ本番サービスを止める前に終える。Harbor は `-i` の一部が一致しなくても残りだけを実行するため。digest をディレクトリ名に含め、別の版の取得物と取り違えないようにする。自前課題（`harbor_path`）は対象外。
- **実行と結果取り込み**：課題名の照合 → ロック → 本番サービス停止 → `llama-server` 起動 → ハーネスごとに `harbor run` と取り込み関数呼び出し → `llama-server` 停止 → 本番サービス復帰、の順に進める（SIGTERM・SIGHUP でも復帰を通す）。`--dry-run` は本番を止めずにコマンドと環境変数を表示する。
- **ジョブ名**：`<実行ID>__<重み ID>__<推論サーバ設定 ID>__<ハーネス ID>__<ベンチ ID>`。実行 ID は秒までの日時と6桁の16進乱数で、同じ秒に投入した別の構成とも重ならない。Harbor は同名のジョブディレクトリがあると完了済みの試行を再利用するので、同名のディレクトリがあれば `--resume <実行ID>` を付けない限り失敗させる。取り込んだ記録の `run_id` にはジョブ名を使う。
- **正式な結果の条件**：取り込んだ記録の `status` は次のとおりで、README の表は `ok` だけを使う。個々の試行の例外・時間切れは `ok` のまま分母に残す（不合格として数える）。手動取り込み（`localbench-harbor-import`）も同じ判定を行い、試走かどうかはジョブの `config.json` の `datasets[].n_tasks`（`-l`）から読む。
  - `trial`：`--limit` を付けた試走。
  - `incomplete`：`harbor run` が0以外で終わった、ジョブ直下の `result.json` に `finished_at` が無い、ベンチ設定に `task_ids` が無い、または実際の試行の課題名がベンチ設定の `task_ids` と一致しない（重複、欠け、予定外、件数が `n_tasks` と違う）。理由は記録の `error` に残す。
- **自動取り込みの記録に残す実行条件**：`production_paused`（実際に本番を止めたか）、`base_model_id`、`config`（Hydra で解決した設定の全体に、`job_dir` と Harbor の `config.json` を加えたもの）、`environment`（`engine_commit`、`localbench_commit`、`harbor_version`、`dataset_ref`、`trial`、`limit`、`started_at`）。
- 記録する値：課題ごとの合否（合格率）、1課題の時間、ツール呼び出しの失敗率、使ったトークン数。計測結果には使ったハーネスを `harness_id` として残す。
- docs/results.md の「コーディングエージェント」の表は1行が「重み × 推論サーバ設定 × ハーネス」。まだ測っていない構成は空欄で出す。主表の「code」と総合には、事前に決めた基準のハーネス（mini-SWE-agent。`conf/report.yaml` の `code_reference_harness`）の、3つのコードベンチの合格率の平均を使う。最良のハーネスの値は、試したハーネスが多い構成ほど高く出やすい（選択の偏り）ので、全ハーネス平均（8つすべてがそろった構成だけ）と並べて、名前とそろった数を添えた別の列に出す（2026-12-20 決定。独立レビューの指摘による）。
- コードエージェントは1本の会話で数万トークンの文脈を使うので、paperapp 向けに調整した推論サーバ設定（16並列で文脈を分け合う）とは別に、コード向けの設定（並列を減らし文脈を広く取る）が要る見込みである。
- **Harbor の結果取り込み（`localbench-harbor-import`）**：コードベンチは Harbor（v0.30.0）で実行し、出力されたジョブディレクトリ（`config.json`、`result.json`、`lock.json`、各試行の `result.json`）を `localbench-harbor-import` で `results/<bench_id>/<run_id>.json` へ変換する。LocalBench 側は Harbor 本体に依存せず、JSON を直接読む。
  - **合格率（`pass_rate`）**：分母はジョブで指定した課題数（`result.json` の `n_total_trials` を優先）。無効（`reward_valid=False` や未完了試行）、例外あり、時間切れの試行はすべて分母に含めて不合格とし、`invalid`、`errors`（時間切れ以外の例外）、`timeouts`（`AgentTimeoutError` などの時間切れ例外）の件数を別に残す。Harbor 本体の平均は `reward_valid=False` を分母からも除くため、ここが Harbor の標準集計と異なる。
  - **所要時間（`time_per_task_min`）**：試行ごとの `agent_execution` の終了 − 開始の平均（分）。時刻が無い試行は平均から除き、除いた件数を `time_missing` に残す。docs/results.md の表の「1課題の時間」は、ベンチごとの値を実測件数（`total − time_missing`）で重み付けして平均する。
  - **トークン数（`input_tokens`、`output_tokens`、`cache_tokens`）**：各試行の `agent_result` から合計（`total`）、値がある試行あたりの平均（`per_task`）、欠損件数（`missing`）を残す。
  - **ツール呼び出し失敗率（`tool_error_rate`）**：各試行の `agent/trajectory.json`（ATIF 形式）から、ハーネスごとの明示的な印だけを使って集計する（実装は `src/localbench/codebench/tool_errors.py`）。出力本文から「エラーらしい」と推測する判定は行わない。
  - **比較の範囲（注意）**：失敗の意味はハーネスごとに違う。Claude Code・Codex・pi はシェルのコマンドが0以外で終わった場合（修正前のテストの失敗など、普段の作業でも起こるもの）も失敗と記録し、opencode・DeepSeek Harness はツール自体の実行エラーだけを記録する。そのためこの値はハーネス間の比較には使わず、同じハーネスの中でモデルや推論サーバ設定を比べるときだけ使う（2026-12-20）。
    - 分母（`tool_calls`）は `source == "agent"` ステップの `tool_calls` 総数、分子（`tool_errors`）はそのうち対応する結果があり失敗の印を持つ件数とする。対応する結果が無い呼び出しは分子に入れず `tool_results_missing` に数え、軌跡ファイルが無い試行は数えず `tool_trajectory_missing` に件数を残す。試行ごとの `per_task` にも `tool_calls` と `tool_errors` を残す。
    - `tool_error_rule` には適用した規則名（判定不可のハーネスは `"unsupported"`）を記録する。`tool_error_rate` は判定可能かつ `tool_calls > 0` のとき `tool_errors / tool_calls`、それ以外（判定不可または呼び出し0件）は `null` とする。判定不可のハーネスでは `tool_errors` も `null` にし、README の表では `tool_error_rule == "unsupported"` のときだけ「判定不可」、それ以外の `null` は「—」と出して未計測と区別する。

| ハーネス ID | 判定 | 根拠（Harbor v0.30.0 / 独自エージェント） |
|---|---|---|
| `claude-code` | 可 | `claude_code.py:972-988, 1021-1072, 1864-1878, 1944-1952, 1991-2001`（結果の `extra.tool_result_is_error`、呼び出しの `extra.tool_use_is_error`・`extra.status`、孤立結果ステップの `extra.tool_result_is_error`・`extra.status`） |
| `codex` | 可 | `codex.py:936-944, 1245-1256, 1317-1334, 1785, 1825, 1835, 1857`（ステップの `extra.tool_call_details.<call_id>.status`・`metadata.exit_code`、単一呼び出しステップの `extra.status`・`extra.tool_metadata.exit_code`）。プレーンテキスト出力で `metadata` や失敗 `status` が付かない場合は検出対象外 |
| `deepseek-harness` | 可 | `deepseek_harness.py:1157-1187`（結果の `extra.status` と `extra.error`） |
| `opencode` | 可 | `opencode.py:662, 676-688`（結果の `extra.error`） |
| `pi` | 可 | `pi.py:1072-1081`（結果の `extra.is_error`） |
| `antigravity-sdk` | 不可 | `src/localbench/codebench/harbor_agents.py:267-290`（`AntigravitySdkLocal` は `tool_calls` と `observation.results` に失敗の印を書かない） |
| `hermes-agent` | 不可 | `src/localbench/codebench/harbor_agents.py:569-608`・`hermes.py:484-521`（`HermesLocal` が継承する変換処理は失敗の印を書かない） |
| `mini-swe-agent` | 不可 | `mini_swe_agent.py:143, 211-215, 253-259, 400-412`（失敗の印を書かない） |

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
- 本番のコードベンチは Harbor を使い、課題の Docker コンテナ内から `http://host.docker.internal:<ポート>/v1` の `llama-server` へ接続する。Harbor は LocalBench の依存に入れず隔離した venv で動かし、`PYTHONPATH=src` を通して `src/localbench/codebench/harbor_agents.py` の独自エージェントを読み込む。
  - `-a localbench.codebench.harbor_agents:AntigravitySdkLocal`：Harbor 標準の `antigravity-sdk` は Gemini API 専用で `LocalOpenAIAgentConfig` を使わないため、`BaseInstalledAgent` を継承して uv script を `/installed-agent/run_agent.py` へ配置し、OpenAI chat completions でローカル接続する（版は `--ak version=...`、既定 `0.1.24`）。
  - `-a localbench.codebench.harbor_agents:HermesLocal`：Harbor 標準の `hermes` は `config.yaml` に文脈長を書かず、Hermes Agent は 64,000 未満のモデルを起動時に拒否する（`llama-server` の報告値を自動で読めない場合がある）。標準の `Hermes` を継承し、`config.yaml` の `model.context_length`（`--ak context_length=...`、既定 `81920`）を足す。

### ManimBench（解説動画、`localbench-manim`）

1つのローカル LLM に、解説動画を作る手順（構成案、台本、事実確認、Manim の場面のコード、試し描き、見た目の確認）を指示役から最後まで同じモデルで行わせ、できた台本と場面のコードから動画を作る。モデルの性能と合わせて、音声合成（TTS）モデルも比べる。

2026-12-23 から計測を保留し、記録も公開していない。7モデルを流して動画ができたのは1モデルだけで、ほかは次の理由で止まった。課題の Skill の手順と評価の条件を見直してから測り直す。

- Skill は論文のページや写真の画像を見る手順を含むが、どのモデルの推論サーバにも画像の入力部（mmproj）が無く、画像を読んだ時点で推論サーバが 500 エラーを返す。止まるかどうかは Claude Code の再試行の具合で変わる。
- 文脈 81,920 トークンのうち出力の上限 16,384 を除いた枠で、論文を一度に長く読むと枠を超え、Claude Code の自動要約も失敗する。

ユーザーが決めたこと:

- 題材は Vision Transformer（ViT、arXiv 2010.11929）だけで、全モデルで同じにする。
- LLM、音声合成、描画、結合はすべて emma で行う。
- ハーネスは、補助Agentを起動できるもの1つとし、Claude Code（版は `conf/harness/claude_code.yaml`）を使う。
- 動画のファイル名は `<重みID>_<TTS ID>.mp4` にし、Google Drive の指定のフォルダへ置く。フォルダ ID は公開しないので、emma の非公開ファイル（`~/.local/share/localbench/manimbench/drive.json`）から読む。
- 所要時間と使ったトークン数などを記録する。
- TTS は5つ（Irodori-TTS v4.1-Small、v5-Small、v5-Small の4ステップ蒸留版、Sarashina2.2-TTS、Fish Audio S2 Pro）を `conf/tts/` に用意し、同じ文を同じ参照音声（irodori-v3-clear）で読ませた見本を利用者が聞き比べて、Irodori-TTS v5-Small を選んだ。TTS の比較はこの1回で足りるので、各 LLM の動画はこの1つで作る。

既定値（ベンチを統括する担当が決め、`conf/bench/manim_vit.yaml` に置く）:

- 一次資料は手元に置いた ViT の論文 PDF とページの画像だけにする。Claude Code の WebSearch と WebFetch は外し、プロンプトでも Web を使わないよう指示する。Bash からの通信は止めないため、`curl`、`wget`、`http://`、`https://` を含む Bash 呼び出しの数を記録の `network_commands` に残す（README の表には載せない）。
- 構成案はユーザーの承認を待たず、指示役のモデルが自分で決めて `outline.md` に残す。
- 実画像は、ライセンスを確かめた写真を課題一式に1〜2枚だけ用意して渡す。
- LLM の工程は、見た目の確認（試し描きと一覧画像の確認）までとする。音声合成、1080p・30fps の仕上げの描画、結合、品質確認、Drive への保存は実行役が行う。同じ台本と場面のコードを TTS ごとに描き直すので、TTS だけを比べられる。
- LLM の工程の時間の上限は 8 時間とし、超えたら止めて incomplete として記録する。時間切れの成果物からは動画を作らない（`--skip-llm` で明示すれば作れる）。
- LLM の1回の応答の出力上限は、ベンチ設定の `max_output_tokens`（既定 16384。設定に無ければコードベンチと同じ 8192）から `CLAUDE_CODE_MAX_OUTPUT_TOKENS` で渡す。台本の `cues.json` を1回で書き切れるようにするため。
- モデルが画像を読めない場合は、読めなかったことを報告に書いて先へ進める（失敗にしない）。

課題一式（Skill を作り替えたもの、プロンプト、一次資料、Manim と TTS の環境）は emma の非公開の置き場（`~/.local/share/localbench/manimbench/`）に置き、このリポジトリには置き場のパスと `bundle.json` の sha256 だけを書く。

1回の実行の流れ:

1. 排他ロックを取り、本番サービスを止め、llama-server を 127.0.0.1 の空いたポートで `--metrics` を付けて起動する。
2. 置き場の `runs/<実行ID>/` に作業場所を作る。Skill を一時ホームの `.claude/skills/` へ写し、一次資料を `video/materials/` へ読み取り専用で写す。
3. Claude Code を `-p`、stream-json、権限の確認なしで、`video/` を作業ディレクトリにして動かす。権限の確認を省くので、Docker コンテナ（`sandbox_image`、既定 ubuntu:24.04）の中で動かす。ホストの `/usr` と `/etc` を読み取り専用で重ね、ホームは空の tmpfs で隠し、書き込めるのは作業場所 `runs/<実行ID>/` だけにする。書き込めるのは一時ホームと `video/` だけで、実行役のログ（`logs/`）は見せず、モデルに見せる `bin/`（uv へのリンク）は読み取り専用にする。課題一式の `env/` と Python、Claude Code と Node、uv は読み取り専用で見せ、`drive.json`、課題一式の `tts/`、本物の `~/.claude` などは見せない。ホストの工程の PATH にはコンテナが触れる場所を入れず、`bash` と uv は絶対パスで呼ぶ。時間切れや中断のときは、コンテナを `docker kill` で止めて残っていないことを `docker ps` で確かめ（確かめられなければ実行を failed にする）、ホスト側のプロセスグループも SIGTERM の猶予の後に SIGKILL で止める。
   Claude Code が終わるたびに実行役が `video/` を調べ、プロンプトが求める成果物（台本、全場面のコード、全場面の試し描き、`REPORT.md`）のどれかが無ければ、同じ会話を `--resume` で引き継ぎ、足りないものだけを並べて続きを促す（2026-12-21 から。Gemma 4 が次の工程を宣言しただけで返答を終えた件を受けて、利用者の判断で全モデルに入れた）。促す回数の上限（`llm_max_continuations`、20回）と時間の上限は全モデルで同じで、時間は最初の回と続きの回を合わせて数える。続きを促すのは、モデルが自分で返答を終えた（終了コード 0）のに成果物が足りない場合だけで、claude や Docker の異常終了と時間切れではそこで終える。止まった時点とそのとき足りなかった成果物は `llm.stops` に、促した回数は `llm.continuations` に、終えた理由は `llm.end_reason` に残す。促す文には実行役が調べた足りないもの（構文を読めない場面のファイル名、台本の形の誤りを含む）だけを並べ、これも評価の条件に含める。続きの回のログは `logs/claude-contNN.jsonl` に分ける。この仕組みが入る前に途中で止まった実行は、`--continue-run <実行ID>` で同じ作業場所と会話を引き継いで続きを促し、別の記録として保存する（前の記録は残し、新しい記録の `llm_continued_from_run_id` に前の実行ID、`llm.stops` の先頭に前の実行が止まった時点を入れる）。時間と回数の上限は前の実行の分と合わせて数え、トークンと時間を足すので、エンジンの commit、Claude Code の版、課題一式の版、推論サーバ設定、LLM の工程に効くベンチ設定のどれかが前の実行と違えば続けない。同じ実行を二重に続けないよう、本番を止める前と計測のロックを取った後に、作業場所で最後に動いた回のログが指定した記録のものかを確かめる。
4. llama-server を止め、成果物を実行役が自分で検査する（モデルの申告は使わない）: 台本の検査と読み上げ文の検査の終了コード、見積もりの長さ、場面と cue の数、全場面に場面のファイルがあるか、試し描きのある場面の数（場面のクラスごとに、空でない `480p15/<クラス名>.mp4` があるか）。
5. TTS ごとに `video/` を写し、音声合成、仕上げの描画、結合と品質確認を行う。モデルが一時ホームの Skill を書き換えても結果が変わらないよう、検査と描画と結合には課題一式の側のスクリプトを使う。仕上げの描画はモデルが書いた場面のコードを実行するので、ネットワークを切った Docker コンテナの中で行う。写しからシンボリックリンク（モデルが置いたリンクはホストでは別の場所を指しうる）と、前の結合の成果物（`build/`）、仕上げの描画（1080p30）を消してから始め（消せなければその TTS を失敗にする）、描画コンテナの HOME は LLM の一時ホームと分け、描画と結合がどちらも成功し、`qa.json` と `final.mp4` ができた場合だけ動画ができたと扱う。品質確認に不合格（結合の終了コード 1）の動画は、不合格と記録したうえで残し、Drive へも送る。
6. 本番サービスを戻し、できた動画を Drive へ送って md5 を照合する。rclone の remote か非公開ファイルが無いときは送らず、動画を emma に残して理由を記録する。Drive のファイル名は推論サーバ設定を含まないので、ManimBench では重みごとに推論サーバ設定を1つに決める。同じ重みと TTS の動画を別の推論サーバ設定の実行が送り済みなら、上書きせずに理由を記録する。LLM の工程が完走しなかった（成果物が足りない）実行の動画は、同じ重み・推論サーバ設定・TTS の完成版（status ok）が送り済みなら上書きしない。README の表では、そうした動画を「完成」の欄に △ で出す。送り済みの確認から記録の保存までは、計測のロックとは別のロック（`manimbench-drive.lock`）で直列にする。README の表の動画の欄には、送った行にだけファイル名を出す。
7. 記録を `results/manimbench/` に保存する。

記録には、重み、推論サーバ設定、Claude Code の版、課題一式の版、LLM 工程の経過時間、llama-server が数えた入力トークン数（キャッシュから再利用した分を除く）と生成トークン数、Claude Code の報告する使用量とターン数、ツール呼び出しの数と補助Agentを起動した数、検査の結果、TTS ごとの合成・描画・結合の時間、動画の長さ、品質確認の合否、Drive への転送の結果を残す。LLM の工程の完走（`llm.completed`）は、時間切れでも異常終了でもなく、プロンプトが求める成果物がすべてそろったこととする。status は、LLM の工程が完走して動画が1本以上できれば ok、それ以外（時間切れ、異常終了、続きを促す上限まで成果物がそろわなかった、動画が0本）は incomplete、実行役の失敗は failed とする。続きを促す上限まで成果物がそろわなかった場合も、描ける場面があれば動画を作る。TTS を後から足すときは `--skip-llm <実行ID>` で前の実行の `video/` から TTS 以降だけを行い、LLM の工程の値と条件（推論サーバ設定、Claude Code の版、課題一式の版など）は前の記録から写す。本番を止めたかどうかと計測したホストも LLM の工程の値を引き継ぎ、今回の TTS の工程の条件は `environment.tts_stage` と `config.tts_stage` に分けて残す。台本の形が崩れていても検査は止めず、`cues_json_error` に理由を残し、経過時間やトークン数を失わない。

## 順番待ちの自動実行（`localbench-queue`）

複数の計測（コードベンチ3種 → ManimBench や、候補設定の速度計測など）を無人で順に流す仕組み。計画は `conf/queue/*.yaml` に書き、`localbench-queue run <計画ファイル> [--dry-run] [--force]` と `localbench-queue status <計画ファイル>` で扱う。

- **計画ファイルの形**：最上位に `items`（必須・1件以上）、任意の `description` と `defaults` を置く。各項目には種類 `kind`（`speed` / `paperapp` / `paperbot` / `code` / `manim`）と、既存コマンドへ渡す値（`weights`、`server`、`bench`、`host`、`overrides`、`code` 用の `harness` / `harnesses` / `limit`、`manim` 用の `tts`）を書く。読み込み時に Hydra で全項目の設定を解決し、知らない種類・必須値の欠落・`bench.kind` の不一致・`for_weights` 違反・未登録のハーネスや TTS を実行前に拒む。
- **実行の委譲**：各項目は既存のコマンドを子プロセスとして呼ぶ（`speed` / `paperapp` / `paperbot` は `uv run localbench ...`、`code` は `uv run localbench-code run ...`、`manim` は `uv run localbench-manim run ...`）。排他ロック、本番サービスの停止と復帰は既存コマンドに任せ、既存コマンドの中身は変えない。
- **済み判定（同じとみなす記録の条件）**：`results/<bench_id>/*.json` の `RunRecord` を読み、次の値がすべて一致する `status == "ok"` の記録がある項目を「済み」として飛ばす（`--force` を付けたときは飛ばさない）。`weights_id`、`server_id`、`bench_id` は計画の Hydra 上書きを解決した `id` で照合する。
  - `speed` / `paperapp` / `paperbot`：`weights_id`、`server_id`、`bench_id` が一致し、`harness_id is None`。
  - `code`：`weights_id`、`server_id`、`bench_id` が一致し、項目に書いたすべての `harness_id` について `record.harness_id == harness_id` の `ok` 記録があること。
  - `manim`：`weights_id`、`server_id`、`bench_id` が一致し、`record.harness_id == "claude-code"` かつ、指定したすべての TTS（省略時はベンチ設定の `tts_ids`）について `record.metrics["tts"][tts_id]["status"] == "ok"` の記録があること（`--skip-llm` で別記録に分かれていても TTS ごとにそろえば済みとする）。
  - `engine_commit`、`localbench_commit`、`production_paused`、`overrides` の細目は同一判定に使わない。同じ構成を新しいエンジンや別条件で取り直すときは `--force` を付ける。
- **失敗時の継続とログ**：終了コードが 0 でない項目、または終了コード 0 でも実行前と比べて新たに条件を満たす `ok` 記録が作られない項目は「失敗」として記録し、次の項目へ進む（`code` に `limit` を付けた試走だけは、`localbench-code` の仕様に合わせて新規の `trial` 記録で「試走」完了とするが、`status` の済み判定には含めない）。最後に項目ごとの結果（済み・飛ばした・失敗・試走・中断・未実行）と所要時間を表で表示し、`outputs/queue/<日時>__<計画名>.log` にも残す。失敗が1件でもあれば終了コード 1 で終わる。
- **中断時のシグナル転送**：子プロセスは別セッション（`start_new_session=True`）で起動する。`SIGTERM` または `SIGHUP` を受けたら同じシグナルを稼働中の子プロセスへ1回だけ転送し（端末の Ctrl-C の `SIGINT` は、子の `uv run` が計測プロセスへ渡さないことがあるため `SIGTERM` として送る）、子が後始末（`llama-server` の停止と本番サービスの復帰など）を終えるのを待ってから残りの項目を未実行のまま止め、結果表とログを残して `128 + シグナル番号` で終了する。

## 一覧表（README と docs/results.md）

`uv run localbench-report` が `results/` と `conf/` から、次の3つを作る。

- **README**：要点だけを載せる。Artificial Analysis にならった図3枚（コーディングの合格率、生成速度、その2つの散布図。`docs/figures/*.svg`）と、1行が1つの重みの表。
  - コーディングは、基準のハーネスでコードベンチ3種をすべて測った推論サーバ設定の、合格率の平均。3種がそろわないモデルは空欄にし、図にも載せない。
  - 生成速度は、入力 4096 トークン・同時実行 1 の中央値で、重みごとに最も速い推論サーバ設定の値。散布図の速度だけは、コーディングを測った設定の値を使う。
  - 図は描画の依存を増やさないよう SVG を直接書く。GitHub では画像として表示され操作できないので、値は図の中に文字で書く。
- **docs/results.md**：全ての構成の表と一覧。重みごとの最良構成の要約、コーディングエージェント（1行が「重み × 推論サーバ設定 × ハーネス」）、解説動画（ManimBench）、総合ランキング（公称値つき）、推論サーバ設定、重み、公称ベンチ、ハーネス、速度と構成の詳細。
- **SWE-bench Verified の上流からの取得**：課題の環境から外部へ通信できるので、解く途中で元のリポジトリの PR・commit や配布物を取得した課題がある。順位と合格率は変えず、取得した課題の数と、除いた合格数を並べて出す。
  - 判定は `scripts/summarize_harness_runs.py --write-verdicts` が軌跡から作り、`results/upstream_fetches.csv` に、実行、課題名、区分、根拠の種類だけを残す。軌跡は計測したマシンにしか無いので、一覧表はこのファイルを読む。
  - 判定が無い課題を1つでも含む記録は、0件と区別して「未判定」と出す。
- 重みの表示名は `conf/weights/*.yaml` の `name`、列は `conf/report.yaml` で変える。

## 本番への載せ替え

LocalBench から本番の起動設定を差し替えられるようにする。差し替える前の設定を保存し、1つのコマンドで元に戻せる形にする（未実装）。

## 進め方

1. 骨組み、速度ベンチ、README の一覧表（この PR）
2. 重みの置き場（`/mnt/models` と Google Drive の出し入れ）
3. paperapp と paperbot のベンチ（2026-12-19 実装）
4. コードベンチとハーネス
5. 本番への載せ替え

## 未確定・要確認

- 本番の Gemma 4 MXFP4 の配布元（主要な配布元のどれとも sha256 が一致しない）
- 手元の Qwen3.8-Flash-Next UD-IQ4_XS が、配布元の現在のファイルと同じか（分割数が違う）
- 各ハーネスがローカル接続で実際に動くか
