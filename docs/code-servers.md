# コード向け推論サーバ設定（1並列・文脈 80K）

コードベンチ（Harbor 上での SWE-bench Verified・Terminal-Bench・自前課題）および ManimBench で、各モデルを「コーディングエージェントの頭脳」として比較するための推論サーバ設定（`conf/server/<元モデル>/<名前>_code_np1.yaml`）をまとめる。

## 方針

- **対象**：`conf/weights/` のうち、ローカル（emma の `/mnt/models`）にあり、`results/speed/` と `results/harness-smoke/` で `llama-server` の起動と1つ以上のハーネスでの接続確認に合格している重み。既存の `conf/server/gemma4_26b_a4b_it/llamacpp_mxfp4_code_np1.yaml` はそのまま残し、他の対象9モデルのコード向けの設定を決めた（計10モデル）。30B〜35B の6モデルは、2GPU 構成の元設定（`*_b2_*`）がすでに1並列・文脈 81,920 で、コード向けの条件を満たすため、同じ値の写しは作らずに元設定をそのまま使う（同じ値の設定が別の ID で2つあると、結果の表に同じ中身の行が並ぶため）。新しく作ったのは、並列と文脈を変えた3モデル分だけである。
- **元設定と変更点**：各モデルで記録上最も 4k decode が速く、接続確認も通った設定を元にした。`parallel: 1`、`ctx-size: 81920`、`alias: local`、`cache-reuse: 256` をそろえ、`--kv-unified` など並列用の指定は外した。
- **文脈長を 81,920 にそろえた理由**：既存の Gemma 4 コード設定（GPU0 14,700 / 16,303 MiB）および大型 MoE 3モデル（GPU0 14,656〜15,166 / 16,303 MiB）が 81,920 トークンを上限目安としており、`docs/design.md` の「ハーネスの文脈長をそろえる」方針に合わせて全モデルを 81,920（80K）で統一した。30B〜35B クラスの6モデルは GPU1 に 30,000 MiB 以上の余裕があるため、長文脈の圧縮が頻発する場合は 131,072（128K）へ広げる余地がある。
- **検証状態**：新規作成した3件はすべて `status: candidate`、`provenance.decided_on: 2026-12-20` である。このうち `qwen38fn_iq3s_code_np1` は SWE-bench Verified（mini-SWE-agent）で実機実行済み（19/20 合格、速度計測と接続確認は未記録）。残り2件（`ds1214_iq2xxs_code_np1`、`glm53_flash_iq2xxs_code_np1`）は **GPU での実機起動と接続確認が未実施**であり、Hydra による読み込みと `llama-server` 起動コマンドの組み立てのみ dry-run で確認済み。

## 設定一覧

元設定の 4k decode（tok/s）降順に並べる。emma の GPU 上限は GPU0（RTX 5080）= 16,303 MiB、GPU1（Quadro RTX 8000）= 49,152 MiB、RAM = 124 GiB（約 126,976 MiB）。計測時は本番サービスを停止するため 2 GPU を専有できる。

### コード向けに使う設定（9モデル。新規3件のうち1件は SWE-bench Verified 計測済み、2件は未検証）

| モデル（重み ID） | 作成した設定 | 元にした設定（コード向けに使う設定。4k decode / 接続確認） | 変えた値 | 見積もった VRAM (MiB) | 注意 |
|---|---|---|---|---|---|
| Muse Glimmer 1.5 30B INT4-Q4_K (`muse-glimmer-1.5-30b-int4-q4k`) | 作らない（右の元設定をそのまま使う） | [`muse15_int4_b2_kvq4_dflash.yaml`](../conf/server/muse_glimmer_1_5_30b/muse15_int4_b2_kvq4_dflash.yaml)（265.5 tok/s / CC ○・CX ○） | `args` 変更なし（元設定で `parallel=1`・`ctx-size=81920`・`alias=local`・`cache-reuse=256`・`kv-unified` なしを満たす） | G0: 7,364 / G1: 11,672（計 19,036） | KV は `q4_0` 維持。VRAM 余裕が大きいため、長文脈精度が気になる場合は `q8_0`（約 +470 MiB）や文脈 128K も可能。DFlash2（1.88 GB）は同ディレクトリ前提。 |
| Muse Glimmer 1.5 30B 非検閲 Q6_K (`muse-glimmer-1.5-30b-uncensored-q6k`) | 作らない（右の元設定をそのまま使う） | [`muse15_q6k_b2_kvq8_dflash.yaml`](../conf/server/muse_glimmer_1_5_30b/muse15_q6k_b2_kvq8_dflash.yaml)（245.4 tok/s / CC ○・CX ○） | `args` 変更なし（同上） | G0: 9,852 / G1: 15,984（計 25,836） | DFlash2 ドラフタは `muse-glimmer-1.5-30b-int4-q4k/` 配下のファイルを共有参照する。 |
| SelfForge-35B gen4 Q4_K_M (`selfforge-35b-gen4-q4km`) | 作らない（右の元設定をそのまま使う） | [`selfforge_35b_b2_kvq8_mtp2.yaml`](../conf/server/qwen4_35b_a3b/selfforge_35b_b2_kvq8_mtp2.yaml)（166.2 tok/s / CC ○・CX ○） | `args` 変更なし（同上） | G0: 9,076 / G1: 16,026（計 25,102） | MTP ドラフタは `qwen4-35b-a3b-abliterated-ud-q4k-xl/mtp-Qwen4-35B-A3B-Q8_0.gguf` を参照する。 |
| Cascade-3 30B-A3B Q4_K_M (`nemotron-cascade-3-30b-a3b-q4km`) | 作らない（右の元設定をそのまま使う） | [`cascade3_30b_b2_kvq8.yaml`](../conf/server/nemotron_cascade_3_30b_a3b/cascade3_30b_b2_kvq8.yaml)（166.1 tok/s / CC ○・CX ○） | `args` 変更なし（同上） | G0: 8,912 / G1: 15,948（計 24,860） | 投機デコードなし。32k decode は 137.0 tok/s と 4k から約 18% 低下。 |
| Qwen4-35B-A3B 非検閲 UD-Q4_K_XL (`qwen4-35b-a3b-abliterated-ud-q4k-xl`) | 作らない（右の元設定をそのまま使う） | [`qwen4_q4kxl_b2_kvq8_mtp2.yaml`](../conf/server/qwen4_35b_a3b/qwen4_q4kxl_b2_kvq8_mtp2.yaml)（159.1 tok/s / CC ○・CX ○） | `args` 変更なし（同上） | G0: 9,382 / G1: 18,326（計 27,708） | DFlash2 は長文脈で失速する記録があるため元設定と同じ MTP(n=2) を維持。 |
| Swift-Qwen4-35B-A3B 非検閲 IQ3_S (`swift-qwen4-35b-a3b-heretic-iq3s`) | 作らない（右の元設定をそのまま使う） | [`swift_qwen4_iq3s_b2_kvq8_mtp2.yaml`](../conf/server/qwen4_35b_a3b/swift_qwen4_iq3s_b2_kvq8_mtp2.yaml)（157.4 tok/s / CC ○・CX ○） | `args` 変更なし（同上） | G0: 6,488 / G1: 12,796（計 19,284） | MTP ドラフタは `qwen4-35b-a3b-abliterated-ud-q4k-xl/` 配下を参照。VRAM 余裕が最も大きい部類。 |
| Qwen3.8-Flash-Next 非検閲 IQ3_S (`qwen38-flash-next-gsq-rco-abliterated-iq3s`) | [`qwen38fn_iq3s_code_np1.yaml`](../conf/server/qwen38_flash_next/qwen38fn_iq3s_code_np1.yaml) | [`qwen38fn_iq3s_u_nc10_c6g_ts2044.yaml`](../conf/server/qwen38_flash_next/qwen38fn_iq3s_u_nc10_c6g_ts2044.yaml)（91.4 tok/s / **CC ×・CX ○**） | `parallel: 4 → 1`、`kv-unified` 削除 | G0: 14,545〜14,656 / G1: 42,223〜42,468（計 56,768〜57,124） | **元設定の接続確認は Codex のみ合格（13.9s）、Claude Code は不合格（181.6s）**。Claude Code を使うベンチや ManimBench では1並列化後の再確認が必須。 |
| DeepSeek-V4.1-Flash-1214 非検閲 IQ2_XXS (`deepseek-v4.1-flash-1214-uncensored-gsq-rco-iq2-xxs`) | [`ds1214_iq2xxs_code_np1.yaml`](../conf/server/deepseek_v4_1_flash_1214/ds1214_iq2xxs_code_np1.yaml) | [`ds1214_iq2xxs_unified_moefit_np4.yaml`](../conf/server/deepseek_v4_1_flash_1214/ds1214_iq2xxs_unified_moefit_np4.yaml)（32.4 tok/s / CC ○・CX ○） | `parallel: 4 → 1`、`kv-unified` 削除 | G0: ≤ 14,772 / G1: ≤ 34,792（計 ≤ 49,564） | 接続確認時のピーク RSS が **116,282 MiB（約 113.6 GiB / RAM 124 GiB）** に達しており、長時間実行時のスワップや OOM に注意。32k 入力の TTFT は 114.9 秒と重い。 |
| GLM-5.3-Flash 非検閲 UD-IQ2_XXS (`glm-5.3-flash-abliterated-ud-iq2-xxs`) | [`glm53_flash_iq2xxs_code_np1.yaml`](../conf/server/glm_5_3_flash/glm53_flash_iq2xxs_code_np1.yaml) | [`glm53_flash_iq2xxs_unified_moefit_np4.yaml`](../conf/server/glm_5_3_flash/glm53_flash_iq2xxs_unified_moefit_np4.yaml)（27.7 tok/s / CC ○・CX ○） | `parallel: 4 → 1`、`kv-unified` 削除 | G0: ≤ 15,166 / G1: ≤ 35,638（計 ≤ 50,804） | GPU0 余裕が 1,137 MiB（15,166 / 16,303 MiB）と最もタイト。実機起動時に逼迫する場合は `tensor-split: "15,45"` や KV `q4_0` へ調整する。32k TTFT は 188.1 秒、速度計測時ピーク RSS 104,727 MiB（約 102.3 GiB）。 |

### 参考：既存のコード向け設定（1件・検証済み）

| モデル（重み ID） | 設定 | 4k decode / 接続確認 | 実測 VRAM (MiB) | 備考 |
|---|---|---|---|---|
| Gemma 4 26B-A4B-it MXFP4 (`gemma4-26b-a4b-it-mxfp4`) | [`llamacpp_mxfp4_code_np1.yaml`](../conf/server/gemma4_26b_a4b_it/llamacpp_mxfp4_code_np1.yaml) | 166.8 tok/s / 8ハーネス全合格 | G0: 14,700 / G1: 1（計 14,701） | 既存設定のため変更なし（GPU0 単体、KV `q4_0`、文脈 81,920）。 |

## VRAM 見積もりの根拠

- **6つの 30B〜35B モデル（`b2` 由来）**：元設定がすでに `parallel: 1`・`ctx-size: 81920`・`--kv-unified` なしであり、起動オプションを変更していないため、`ΔKV = 0 MiB`・`Δスロット = 0 MiB` として元設定の実測 VRAM と同値を見積もった。そのため、これら6モデルは新しい設定を作らず、元設定（`role=coding_b2`）をそのままコード向けに使う。
- **3つの大型 MoE モデル（`unified` 由来）**：`llama-server` では `--kv-unified --parallel 4 --ctx-size 81920` の場合、全4スロットで合計 81,920 トークンの共有 KV プールを1つ確保する（`src/localbench/benches/speed.py`・`src/localbench/harness/check.py`）。そのため、`--parallel 1` へ減らして `--kv-unified` を外し `--ctx-size 81920` を維持すると、KV キャッシュのトークン総量は 81,920 → 81,920 で変わらず（`ΔKV = 0 MiB`）、スロット状態と計算グラフの消費だけが減少する。
  - 同リポジトリの `results/speed/` にある同一重み・同一 KV 量子化（`q8_0`）・同一 `ctx-size: 81920` の5組（`muse15-q6k`、`qwen4-q4kxl`、`selfforge-35b`、`swift-qwen4-iq3s`、`cascade3-30b`）を比較すると、`parallel 4 + kv-unified` → `parallel 1` で合計 VRAM は **−156〜−356 MiB** 減少している（Gemma 4 MXFP4 の `parallel 16 + kv-unified` → `parallel 1` では −866 MiB）。
  - `qwen38fn_iq3s_code_np1` は `n-cpu-moe: 10`・`moe-cache-mib: 6144` を固定しているため、実測値（G0 14,656 / G1 42,468 MiB）から上記 −156〜−356 MiB（`tensor-split: 20,44` 比で G0 −49〜−111 / G1 −107〜−245 MiB）の減少を見込む。
  - `ds1214_iq2xxs_code_np1` と `glm53_flash_iq2xxs_code_np1` は `--moe-cache-fit` を使用しており、スロット削減で空いた VRAM を MoE キャッシュへ自動再配分する可能性があるため、上限は元設定の実測 VRAM と同等（`≤ 実測値`）とした。

## 設定を作らなかったモデル（8件）

`conf/weights/` にある全18重みのうち、コード向けの設定を決めた10件を除く残り8件は、以下の理由で今回は設定を作成しなかった。

| 重み ID | 状態・理由 |
|---|---|
| `nemochonk-nano-95b-a7b-uncensored-mxfp4-moe` | 起動・速度計測済み（67.3 tok/s、VRAM G0 13,540 / G1 38,932 MiB）だが、**接続確認が全ハーネス不合格（CC × / CX ×）**。Codex は内蔵 Jinja テンプレートの非対応ロールで `invalid_request_error`、Claude Code はツール呼び出しを本文 JSON 出力して編集未完了（チャットテンプレート修正後に再検討）。 |
| `nemochonk-flash-422b-a24b-uncensored-iq2-xxs` | 起動・速度計測済み（20.2 tok/s、VRAM G0 14,786 / G1 35,200 MiB）だが、**接続確認が全ハーネス不合格（CC × / CX ×）**。Claude Code・Codex とも 600 秒上限で時間切れ（接続確認時ピーク RSS 114,253 MiB、約 111.6 GiB）。 |
| `devstral-2-123b-ud-iq3-xxs` | **不採用**（`status: rejected`）。123B dense の帯域律速（プローブ 6.92 tok/s）かつ KV `q8_0` は VRAM 超過。 |
| `qwen4-35b-a3b-yasakani-compact-12gb` | **不採用**（`status: rejected`）。YASAKANI 専用形式（`.yskn`）のため `llama-server` 非対応。 |
| `gemma4-26b-a4b-it-ud-iq4_xs` | `results/speed/`・`results/harness-smoke/` の記録なし（過去の paperapp 報告書からの転記のみ）。 |
| `gemma4-26b-a4b-it-ud-q4_k_xl` | 推論サーバ設定・起動・接続確認の記録なし。 |
| `qwen38-flash-next-ud-iq4_xs` | 旧本番（`llamacpp-next`・文脈 8192）の記録のみで `results/` の起動・接続確認なし。sha256 未確認。 |
| `qwen4-35b-a3b-fable5-coding-q4km` | `conf/tune/` 定義のみで未計測。推論サーバ設定・接続確認の記録なし。 |

## Glimmer のツール引数で末尾の1文字が欠ける問題（2026-12-25）

Muse Glimmer 1.5 は、文字列の引数が `)` か `:` で終わるとき、その最後の1文字を書かずに引数を閉じることがある。JSON としては正しいので形式の検査では見つからず、編集で起きると構文エラーになることがある。

- **条件**：エンジンは `llamacpp_20261224`、設定は [`muse15_int4_b1_gpu1_kvq8_dflash_prob.yaml`](../conf/server/muse_glimmer_1_5_30b/muse15_int4_b1_gpu1_kvq8_dflash_prob.yaml)、温度1.0、effort は medium。課題と判定は `scripts/check_tool_calls.py` を使った。

| 比べたもの | 要求 | 欠けた要求 | 採用候補の設定との差（Fisher 両側） |
|---|---|---:|---|
| INT4（採用候補の設定） | ツール呼び出し600件 | 24 | — |
| INT4・投機的デコードなし | 同じ600件 | 21 | p=0.76 |
| INT4（採用候補の設定） | `)` で終わる編集80件 | 13 | — |
| INT4・KV キャッシュ f16 | 同じ80件 | 12 | p=1.00 |
| Q8_0（unsloth の変換） | 同じ80件 | 3 | p=0.015 |

- **分かったこと**：欠けた文字は、サーバが解析する前の出力にもなかった。80件で、モデルの確率から見込んだ欠けた引数の数（INT4 13.6、KV f16 13.0、Q8_0 4.0）は、実際の数（14、12、3）に近い。サーバの解析や投機的デコードではなく、モデルが閉じタグを選んで欠けている。
- **限界**：80件は欠けやすい形だけを集めたので、普段の作業で起きる割合ではない。Q8_0 は変換元が INT4 と違うので、量子化だけの差とは言えない。文法を外した条件は、確率との一致から直る見込みが低いと判断して流していない。代わりに Q8_0 と KV f16 を比べることは、INT4 の80件の結果を見た後に決めた。
- **元の記録**：emma の `outputs/toolargs/` の `stage1/`、`tail1/`、`tail2/`（Git には入れていない）。

## 実機確認の手順（参考）

手元の PC または emma で、Hydra 合成と起動コマンド組み立てを確認する（GPU 不使用）：

```bash
# どこでも: 例として DeepSeek-V4.1-Flash-1214 のコードベンチ dry-run を確認する
uv run localbench-code run claude-code \
  -o bench=code_swebench_verified \
  -o weights=deepseek_v4_1_flash_1214_uncensored_gsq_rco_iq2_xxs \
  -o server=deepseek_v4_1_flash_1214/ds1214_iq2xxs_code_np1 \
  --limit 1 --dry-run
```

emma で実機の起動・VRAM・接続確認を行う（本番サービスを自動停止・復帰する）：

```bash
# emma で: 最小課題の接続確認と実測 VRAM を記録する
uv run localbench-harness check claude-code codex \
  -o weights=deepseek_v4_1_flash_1214_uncensored_gsq_rco_iq2_xxs \
  -o server=deepseek_v4_1_flash_1214/ds1214_iq2xxs_code_np1
```

## Muse Glimmer 1.5 STQ-3.00bpw と Basalt v0.11.0（128K）

[重み](../conf/weights/muse_glimmer_1_5_30b_basalt_stq300.yaml)と[サーバ設定](../conf/server/muse_glimmer_1_5_30b/muse15_basalt_stq300_gpu0_128k.yaml)を次の Hydra 指定で選ぶ。emma の現配置では `weights.path` の上書きが必要になる。

```text
weights=muse_glimmer_1_5_30b_basalt_stq300
server=muse_glimmer_1_5_30b/muse15_basalt_stq300_gpu0_128k
weights.path=/home/emma/PrivateDev/models/basalt-muse15/Muse-Glimmer-1.5-30B-STQ-3.00bpw-Attn3.50.basalt
```

- [Basalt のビルド](../conf/engine/basalt_v0_11_0.yaml)は Blackwell（`sm_120`）専用。`LD_LIBRARY_PATH=/home/emma/PrivateDev/cuda-13.0/lib64` が必須で、起動時にエンジン設定から渡す。
- RTX 5080（GPU0）単体で文脈長 131,072、KV は int8、投機デコードは `spec=16`、画像処理は `vision=dynamic`。VRAM を 300 MiB 予約し、推論予算を 20,000 トークン、別名を `local` に設定する。
- LocalOps の実測（2026-12-26）では VRAM 使用量は 13,714 MiB、入力処理は 2,642〜2,729 tok/s。生成速度は動画で 235.9 tok/s（acc 32.6%）、コードの貪欲デコードで 219.8 tok/s（acc 27.9%）。上記の 80K・4k decode とは測定条件が異なる。

## Muse Glimmer 1.5 と Basalt main（9b548604ea、128K）

[main のエンジン設定](../conf/engine/basalt_main_20261226.yaml)は `--python` で v0.11.0 の仮想環境を指定する。文脈長と並列数の判定では `ctx-size` と `parallel` を優先し、各キーがなければ `max-context` と `max-running` を使う。並列数の指定がなければ 1 とする。

emma では上の例の `server` を以下の設定に切り替える。3.50bpw では `weights=muse_glimmer_1_5_30b_basalt_stq350` と `weights.path=/home/emma/PrivateDev/models/basalt-muse15/Muse-Glimmer-1.5-30B-STQ-3.50bpw-Attn4.00.basalt` も指定する。

LocalOps での実測（2026-12-26、RTX 5080 単体）。速度の単位は tok/s。

| サーバ設定 | 条件 | VRAM（MiB） | 入力処理 | 生成 | acc |
|---|---|---:|---:|---:|---:|
| [3.00bpw](../conf/server/muse_glimmer_1_5_30b/muse15_basalt_main_stq300_gpu0_128k.yaml) | video_prob | 14,020 | 4,315.4 | 255.2 | 31.5% |
| 3.00bpw | coding_greedy | 14,020 | 4,421.2 | 240.8 | 27.8% |
| [3.50bpw](../conf/server/muse_glimmer_1_5_30b/muse15_basalt_stq350_gpu0_128k_auto.yaml) | kv-resident=auto、KLD 0.0353 | 14,780 | 4,301〜4,417 | 195.8〜219.5 | 不明 |

3.00bpw の `basalt-bench struct` は 1,006.1 tok/s。`coding_ttl_lru` は 7/7、`vision_color` と `tool_multi` も合格した。LocalOps の v0.11.0 比の集計では入力処理が 58%、生成が 5.6〜41.8% 向上し、最大文脈長は 194K から 273K に伸びた。

別条件の `--max-running 2` では 2 並列合計 253.40 tok/s（+35.3%）。`token_embd` をホストに配置した場合は文脈長 194,560 で VRAM 13,298 MiB、速度低下は 1% 以内だった。
- `speed` ベンチで `engine.kind: basalt` を使う場合は、`POST /detokenize` と `POST /v1/chat/completions`（`reasoning_effort="none"`）経由で計測する（`llama.cpp` の `/completion`・`ignore_eos: true` とはチャットテンプレート分と停止条件に差がある）。

## DeepSeek-V4.1-Flash-1214 の Maya-S・他エンジン知見と emma 上限（参考・LocalBench 未計測）

LocalOps での調査・実機計測（2026-12-26）の知見を参考情報として残す。`Maya-S` および Project Maya / Strata での LocalBench 計測は実施していない（`results/` の数値には含めない）。

### LocalOps 実測の要点（`emma_current`: RTX 5080 + Quadro RTX 8000, RAM 124 GiB）

| 構成 | ctx | `prefill_4k` (tok/s) | `coding` tg | `tool` / `py_ast` tg | VRAM G0 / G1 (MiB) | ピーク RSS / 最小空き RAM |
| --- | ---: | ---: | ---: | --- | --- | --- |
| **Project Maya v1.2.42 × `Maya-S`**（`IQ2_XXS` / `Q8_0` dense / `Q6_K` Engram, `dspark-xs2`） | 64K | 323.68 | **27.99** | **44.76 / 45.25** | 15,368 / 47,896 | 96,063 MiB / 23.91 GiB |
| Project Maya v1.2.42 × `Maya-S`（128K 起動＋4K 入力検証） | 128K | 323.59 | 27.30 | 34.93 / 43.23 | 15,362 / 47,890 | 97,606 MiB / 23.62 GiB |
| Project Maya v1.2.42 × 旧 `GSQ-RCO`（`Q3_K` Engram） | 64K | 339.37 | 25.20 | 27.92 / 27.65 | 15,352 / 47,890 | 91,501 MiB / 29.17 GiB |
| Strata v0.2.44 × 旧 `GSQ-RCO`（split, DSpark off） | 8K | 184.27 | 24.33 | 23.76 / 28.25 | 15,258 / 47,822 | 81,354 MiB / 35.5 GiB |
| `llama.cpp` opt × 旧 `GSQ-RCO`（`cpu-share=1.00`, no draft） | 80K | **398.51** | 15.23 | — | 14,730 / 34,212 | 110,716 MiB / 116.5 GiB |

- **`Maya-S` の 3 階層配置**: 計 314.9 GB のうち、計算本体（約 154 GB）は VRAM 64 GB + DRAM 90〜95 GB に全量常駐し、NVMe SSD 上の `Q6_K` Engram（161.28 GB）のみトークンごとにハッシュで数行ずつ遅延読込する。KLD 0.112、対 API 5 テスト平均 98.5% kept。
- **旧 `GSQ-RCO` 比で高速化した要因**: ドラフタ `dspark-xs2.bin`（4.13 GB）が旧 DSpark（8.37 GB）の半サイズになり、GPU0（RTX 5080）の trunk expert 常駐枠が ~456 から 748 へ拡大した。
- **PCIe 帯域差**: Maya 起動プローブで CUDA0（RTX 5080）= 42.7〜48.6 GB/s、CUDA1（Quadro RTX 8000）= 3.2 GB/s と大差があるため、GPU1 はストリーミングを抑止して常駐領域として使う構成になる。

### コミュニティ最速水準と emma の現実的上限

| 環境帯 | 代表構成（公式リーダーボード / 公開ベンチ） | Prefill (tok/s) | Decode (tok/s) |
| --- | --- | ---: | ---: |
| マルチ GPU（4並列） | 4× RTX 4090 24GB + 2× Xeon 8380（Maya-S 1214, Engram RAM） | 6,168〜6,845 (128K–362K) | 130〜211（コード） |
| サーバー級（4並列） | 2× H100 80GB + Xeon 8488C（Maya-M, `--tp 2`） | 3,852 (8K) | 179.2 |
| 単体ハイエンド（1並列） | 1× RTX PRO 6000 Blackwell 96GB（Maya-S 1214, DSpark） | 5,053 (80K) | 100.7（短文）/ 88.4 (80K) |
| Blackwell 単体系 | Basalt `STQ-1.750bpw-v2`（122.1 GiB resident） | 1,768 (16K) | 45〜47（文章）/ 104（JSON） |
| コンシューマ近傍 | RTX 5090 + 2× RTX 8000 / 2× RTX 3090 + DDR5 2ch | 467〜712 (8K) | 33.3〜45.7 |

- **emma の現実的天井（推測）**: DDR5 2ch 帯域・GPU1 PCIe 3.2 GB/s・合計 64 GB VRAM の制約から、未検証の `data/expert-profile-ds4.bin`（ホット Expert 優先配置）や `--prefill-chunk` 調整を入れても、通常 Decode **35〜45 tok/s**・長文 Prefill **500〜1,000+ tok/s** 程度が上限の見込み。
- **運用判断（LocalBench 非計測理由）**: 2 GPU + DRAM 約 96 GiB を占有する割に速度が日常開発のメイン用途には見合わないため、追加チューニングと LocalBench 計測は見送り、主軸は **Muse Glimmer 1.5（Basalt STQ）** とする。
