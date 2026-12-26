# 計測結果の詳細

`uv run localbench-report` が results/ と conf/ から自動で作る。手で編集しない。要約は [README](../README.md) にある。

## モデル別の最良構成（要約）

重みごとに最良の 1 構成だけを抽出（速度は入力 4096 トークン・同時実行 1、32k は 32768 トークン・同時実行 1、c4 は 4 並列合計の中央値）。接続確認は同一構成の最小課題結果（`CC`=Claude Code、`CX`=Codex、`○`=合格、`×`=不合格）。

| # | モデル | 量子化 | 最良構成 | 4k prefill | 4k decode | 32k decode | 4k/c4 合計 | VRAM (MiB) | 接続確認 |
|---|---|---|---|---:|---:|---:|---:|---|---|
| 1 | [Muse Glimmer 1.5 30B](https://huggingface.co/florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt) | STQ-3.50bpw-Attn4.00 | [Muse Glimmer 1.5 STQ-3.50bpw・Basalt main（9b548604ea）・RTX 5080 単体・128K](../conf/server/muse_glimmer_1_5_30b/muse15_basalt_stq350_gpu0_128k_auto.yaml)（候補） | 4102.7 | 288.2 | 236.6 | — | G0:14780, G1:1 | mini-swe-agent ○ |
| 2 | [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) | INT4-Q4_K | [Muse Glimmer 1.5 INT4・2GPU(B2)・KV q4_0・DFlash2](../conf/server/muse_glimmer_1_5_30b/muse15_int4_b2_kvq4_dflash.yaml)（候補） | 1211.3 | 265.5 | 255.9 | — | G0:7364, G1:11672 | CC ○ / CX ○ |
| 3 | [Muse Glimmer 1.5 30B](https://huggingface.co/florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt) | STQ-3.00bpw-Attn3.50 | [Muse Glimmer 1.5 STQ-3.00bpw・Basalt main（9b548604ea）・RTX 5080 単体・128K](../conf/server/muse_glimmer_1_5_30b/muse15_basalt_main_stq300_gpu0_128k.yaml)（候補） | 4120.8 | 254.8 | 287.5 | — | G0:14020, G1:1 | — |
| 4 | [Muse Glimmer 1.5 30B](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF) `非検閲` | Q6_K | [Muse Glimmer 1.5 非検閲Q6_K・2GPU(B2)・KV q8_0・DFlash2](../conf/server/muse_glimmer_1_5_30b/muse15_q6k_b2_kvq8_dflash.yaml)（候補） | 1129.0 | 245.4 | 234.7 | — | G0:9852, G1:15984 | CC ○ / CX ○ |
| 5 | [Gemma 4 26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it)（配布元不明） | MXFP4 | [llama.cpp MXFP4・16並列・KV q4_0](../conf/server/gemma4_26b_a4b_it/llamacpp_mxfp4_np16.yaml)（本番） | 8175.7 | 179.4 | 132.9 | 214.8 | G0:15566, G1:1 | — |
| 6 | [Qwen4-35B-A3B](https://huggingface.co/joshuaswarren/SelfForge-35B) `自己改善コード` | Q4_K_M | [SelfForge-35B gen4 Q4_K_M・2GPU(B2)・KV q8_0・MTP(n=2)](../conf/server/qwen4_35b_a3b/selfforge_35b_b2_kvq8_mtp2.yaml)（候補） | 3277.7 | 166.2 | 164.4 | — | G0:9076, G1:16026 | CC ○ / CX ○ |
| 7 | [Nemotron-Labs Cascade-3 30B-A3B](https://huggingface.co/Jpluethe/Nemotron-Labs-Cascade-3-30B-A3B-GGUF) | Q4_K_M | [Cascade-3 30B Q4_K_M・2GPU(B2)・KV q8_0](../conf/server/nemotron_cascade_3_30b_a3b/cascade3_30b_b2_kvq8.yaml)（候補） | 4454.4 | 166.1 | 137.0 | — | G0:8912, G1:15948 | CC ○ / CX ○ |
| 8 | [Qwen4-35B-A3B](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF) `非検閲` | UD-Q4_K_XL | [Qwen4-35B 非検閲UD-Q4_K_XL・2GPU(B2)・KV q8_0・MTP(n=2)](../conf/server/qwen4_35b_a3b/qwen4_q4kxl_b2_kvq8_mtp2.yaml)（候補） | 3278.2 | 159.1 | 152.4 | — | G0:9382, G1:18326 | CC ○ / CX ○ |
| 9 | [Qwen4-35B-A3B](https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF) `非検閲` `高速化派生` | GSQ-RCO-IQ3_S | [Swift-Qwen4 非検閲IQ3_S・2GPU(B2)・KV q8_0・MTP(n=2)](../conf/server/qwen4_35b_a3b/swift_qwen4_iq3s_b2_kvq8_mtp2.yaml)（候補） | 2877.3 | 157.4 | 148.2 | — | G0:6488, G1:12796 | CC ○ / CX ○ |
| 10 | [Qwen3.8-Flash-Next](https://huggingface.co/SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF) `非検閲` | GSQ-RCO-IQ3_S | [Qwen3.8FN 非検閲IQ3_S・2GPU統合・MoE 10層CPU・Cache 6GB・ts 20,44・MTP](../conf/server/qwen38_flash_next/qwen38fn_iq3s_u_nc10_c6g_ts2044.yaml)（候補） | 1185.0 | 91.4 | 89.3 | 46.0 | G0:14656, G1:42468 | CC × / CX ○ |
| 11 | [Mistral 5 Nano (NemoChonk-Nano-95B-A7B)](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF) `非検閲` | MXFP4_MOE | [Mistral 5 Nano 非検閲MXFP4・2GPU統合・4並列・KV q8_0・投機なし](../conf/server/nemochonk_nano_95b_a7b/nemo_nano_unified_kvq8_nospec_np4.yaml)（候補） | 1428.4 | 67.3 | 59.7 | 55.0 | G0:13540, G1:38932 | CC × / CX × |
| 12 | [DeepSeek-V4.1-Flash-1214](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF) `非検閲` | GSQ-RCO-IQ2_XXS-Engram-Q3_K | [DeepSeek-V4.1-Flash-1214 非検閲IQ2_XXS・2GPU統合・moe-cache-fit](../conf/server/deepseek_v4_1_flash_1214/ds1214_iq2xxs_unified_moefit_np4.yaml)（候補） | 252.3 | 32.4 | 32.6 | 11.1 | G0:14772, G1:34792 | CC ○ / CX ○ |
| 13 | [GLM-5.3-Flash](https://huggingface.co/huihui-ai/Huihui-GLM-5.3-Flash-abliterated-GGUF) `非検閲` | UD-IQ2_XXS | [GLM-5.3-Flash 非検閲IQ2_XXS・2GPU統合・moe-cache-fit・KV q8_0](../conf/server/glm_5_3_flash/glm53_flash_iq2xxs_unified_moefit_np4.yaml)（候補） | 149.4 | 27.7 | 27.2 | 7.2 | G0:15166, G1:35638 | CC ○ / CX ○ |
| 14 | [Mistral 5 Flash (NemoChonk-Flash-422B-A24B)](https://huggingface.co/Xylolabs/NemoChonk-Flash-422B-A24B-Preview-Uncensored-GGUF) `非検閲` | IQ2_XXS | [Mistral 5 Flash 422B 非検閲IQ2_XXS・2GPU統合・moe-cache-fit・KV q8_0](../conf/server/nemochonk_flash_422b_a24b/nemo_flash_422b_unified_moefit_np4.yaml)（候補） | 153.3 | 20.2 | 15.7 | 7.0 | G0:14786, G1:35200 | CC × / CX × |

## コーディングエージェント（本番ベンチ）

ハーネスにローカルの LLM を積み、コードの課題を解かせた成績。1行が「重み × 推論サーバ設定 × ハーネス」。合格率は課題のテストの合否で決める。合格した課題の合計が多い順に並べ、まだ測っていないベンチは空欄にする。

| 重み | 量子化 | 推論サーバ | ハーネス | SWE-bench Verified 合格率 | Terminal-Bench 合格率 | 自前課題 合格率 | 1課題の時間 (分) | ツール呼び出し失敗率 | decode tok/s |
|---|---|---|---|---|---|---|---|---|---|
| `muse-glimmer-1.5-30b-uncensored-q6k` | Q6_K | [Muse Glimmer 1.5 非検閲Q6_K・2GPU(B2)・KV q8_0・DFlash2](../conf/server/muse_glimmer_1_5_30b/muse15_q6k_b2_kvq8_dflash.yaml)（候補） | [mini-SWE-agent](../conf/harness/mini_swe_agent.yaml) | 85% (17/20) | 70% (14/20) | 100% (20/20) | 7.6 | 判定不可 | 245.4 |
| `muse-glimmer-1.5-30b-int4-q4k` | INT4-Q4_K | [Muse Glimmer 1.5 INT4・2GPU(B2)・KV q4_0・DFlash2](../conf/server/muse_glimmer_1_5_30b/muse15_int4_b2_kvq4_dflash.yaml)（候補） | [mini-SWE-agent](../conf/harness/mini_swe_agent.yaml) | 85% (17/20) | 60% (12/20) | 100% (20/20) | 8.2 | 判定不可 | 265.5 |
| `qwen4-35b-a3b-abliterated-ud-q4k-xl` | UD-Q4_K_XL | [Qwen4-35B 非検閲UD-Q4_K_XL・2GPU(B2)・KV q8_0・MTP(n=2)](../conf/server/qwen4_35b_a3b/qwen4_q4kxl_b2_kvq8_mtp2.yaml)（候補） | [mini-SWE-agent](../conf/harness/mini_swe_agent.yaml) | 95% (19/20) | 50% (10/20) | 95% (19/20) | 5.3 | 判定不可 | 159.1 |
| `qwen38-flash-next-gsq-rco-abliterated-iq3s` | GSQ-RCO-IQ3_S | [Qwen3.8FN 非検閲IQ3_S・コード向け1並列・文脈80K](../conf/server/qwen38_flash_next/qwen38fn_iq3s_code_np1.yaml)（候補） | [mini-SWE-agent](../conf/harness/mini_swe_agent.yaml) | 95% (19/20) | 50% (10/20) | 90% (18/20) | 12.5 | 判定不可 | — |
| `swift-qwen4-35b-a3b-heretic-iq3s` | GSQ-RCO-IQ3_S | [Swift-Qwen4 非検閲IQ3_S・2GPU(B2)・KV q8_0・MTP(n=2)](../conf/server/qwen4_35b_a3b/swift_qwen4_iq3s_b2_kvq8_mtp2.yaml)（候補） | [mini-SWE-agent](../conf/harness/mini_swe_agent.yaml) | 80% (16/20) | 55% (11/20) | 95% (19/20) | 5.8 | 判定不可 | 157.4 |
| `selfforge-35b-gen4-q4km` | Q4_K_M | [SelfForge-35B gen4 Q4_K_M・2GPU(B2)・KV q8_0・MTP(n=2)](../conf/server/qwen4_35b_a3b/selfforge_35b_b2_kvq8_mtp2.yaml)（候補） | [mini-SWE-agent](../conf/harness/mini_swe_agent.yaml) | 65% (13/20) | 35% (7/20) | 95% (19/20) | 7.5 | 判定不可 | 166.2 |
| `deepseek-v4.1-flash-1214-uncensored-gsq-rco-iq2-xxs` | GSQ-RCO-IQ2_XXS-Engram-Q3_K | [DeepSeek-V4.1-Flash-1214 非検閲IQ2_XXS・コード向け1並列・文脈80K](../conf/server/deepseek_v4_1_flash_1214/ds1214_iq2xxs_code_np1.yaml)（候補） | [mini-SWE-agent](../conf/harness/mini_swe_agent.yaml) | 90% (18/20) | 20% (4/20) | 40% (8/20) | 24.3 | 判定不可 | — |
| `gemma4-26b-a4b-it-mxfp4` | MXFP4 | [llama.cpp MXFP4・コード向け1並列・文脈80K](../conf/server/gemma4_26b_a4b_it/llamacpp_mxfp4_code_np1.yaml)（候補） | [mini-SWE-agent](../conf/harness/mini_swe_agent.yaml) | 50% (10/20) | 20% (4/20) | 75% (15/20) | 6.9 | 判定不可 | 166.8 |
| `nemotron-cascade-3-30b-a3b-q4km` | Q4_K_M | [Cascade-3 30B Q4_K_M・2GPU(B2)・KV q8_0](../conf/server/nemotron_cascade_3_30b_a3b/cascade3_30b_b2_kvq8.yaml)（候補） | [mini-SWE-agent](../conf/harness/mini_swe_agent.yaml) | 60% (12/20) | 30% (6/20) | 50% (10/20) | 11.2 | 判定不可 | 166.1 |
| `muse-glimmer-1.5-30b-basalt-stq350` | STQ-3.50bpw-Attn4.00 | [Muse Glimmer 1.5 STQ-3.50bpw・Basalt main（9b548604ea）・RTX 5080 単体・128K](../conf/server/muse_glimmer_1_5_30b/muse15_basalt_stq350_gpu0_128k_auto.yaml)（候補） | [mini-SWE-agent](../conf/harness/mini_swe_agent.yaml) | — | — | 95% (19/20) | 2.1 | 判定不可 | 288.2 |

<details><summary>未計測の構成一覧（25 構成）</summary>

| 重み | 量子化 | 推論サーバ | ハーネス | SWE-bench Verified 合格率 | Terminal-Bench 合格率 | 自前課題 合格率 | 1課題の時間 (分) | ツール呼び出し失敗率 | decode tok/s |
|---|---|---|---|---|---|---|---|---|---|
| `gemma4-26b-a4b-it-mxfp4` | MXFP4 | [llama.cpp MXFP4・16並列・KV q4_0](../conf/server/gemma4_26b_a4b_it/llamacpp_mxfp4_np16.yaml)（本番） | — | — | — | — | — | — | 179.4 |
| `gemma4-26b-a4b-it-mxfp4` | MXFP4 | [llama.cpp MXFP4・GPU1(RTX 8000)・16並列・KV q4_0](../conf/server/gemma4_26b_a4b_it/llamacpp_mxfp4_gpu1_np16.yaml)（候補） | — | — | — | — | — | — | 72.9 |
| `muse-glimmer-1.5-30b-int4-q4k` | INT4-Q4_K | [Muse Glimmer 1.5 INT4・2GPU(B2)・KV q8_0・DFlash2・非検閲LoRA](../conf/server/muse_glimmer_1_5_30b/muse15_int4_b2_kvq8_dflash_lora.yaml)（候補） | — | — | — | — | — | — | 253.9 |
| `muse-glimmer-1.5-30b-int4-q4k` | INT4-Q4_K | [Muse Glimmer 1.5 INT4・2GPU統合・4並列・KV q8_0・DFlash2](../conf/server/muse_glimmer_1_5_30b/muse15_int4_unified_kvq8_dflash_np4.yaml)（候補） | — | — | — | — | — | — | 241.2 |
| `muse-glimmer-1.5-30b-int4-q4k` | INT4-Q4_K | [Muse Glimmer 1.5 INT4・GPU1(B1)・KV q8_0・DFlash2](../conf/server/muse_glimmer_1_5_30b/muse15_int4_b1_gpu1_kvq8_dflash.yaml)（候補） | — | — | — | — | — | — | 200.2 |
| `qwen4-35b-a3b-abliterated-ud-q4k-xl` | UD-Q4_K_XL | [Qwen4-35B 非検閲UD-Q4_K_XL・2GPU統合・4並列・KV q8_0・MTP(n=2)](../conf/server/qwen4_35b_a3b/qwen4_q4kxl_unified_kvq8_mtp2_np4.yaml)（候補） | — | — | — | — | — | — | 156.9 |
| `muse-glimmer-1.5-30b-uncensored-q6k` | Q6_K | [Muse Glimmer 1.5 非検閲Q6_K・2GPU統合・4並列・KV q8_0・DFlash2](../conf/server/muse_glimmer_1_5_30b/muse15_q6k_unified_kvq8_dflash_np4.yaml)（候補） | — | — | — | — | — | — | 237.0 |
| `qwen4-35b-a3b-abliterated-ud-q4k-xl` | UD-Q4_K_XL | [Qwen4-35B 非検閲UD-Q4_K_XL・2GPU統合・4並列・KV q8_0・DFlash2・日本語補正LoRA](../conf/server/qwen4_35b_a3b/qwen4_q4kxl_unified_kvq8_dflash2_ja_lora_np4.yaml)（候補） | — | — | — | — | — | — | 58.9 |
| `muse-glimmer-1.5-30b-uncensored-q6k` | Q6_K | [Muse Glimmer 1.5 非検閲Q6_K・GPU1(B1)・KV q8_0・DFlash2](../conf/server/muse_glimmer_1_5_30b/muse15_q6k_b1_gpu1_kvq8_dflash.yaml)（候補） | — | — | — | — | — | — | 202.1 |
| `qwen4-35b-a3b-abliterated-ud-q4k-xl` | UD-Q4_K_XL | [Qwen4-35B 非検閲UD-Q4_K_XL・GPU1(B1)・KV q8_0・DFlash2](../conf/server/qwen4_35b_a3b/qwen4_q4kxl_b1_gpu1_kvq8_dflash2.yaml)（候補） | — | — | — | — | — | — | 50.4 |
| `swift-qwen4-35b-a3b-heretic-iq3s` | GSQ-RCO-IQ3_S | [Swift-Qwen4 非検閲IQ3_S・2GPU統合・4並列・KV q8_0・MTP(n=2)](../conf/server/qwen4_35b_a3b/swift_qwen4_iq3s_unified_kvq8_mtp2_np4.yaml)（候補） | — | — | — | — | — | — | 152.6 |
| `swift-qwen4-35b-a3b-heretic-iq3s` | GSQ-RCO-IQ3_S | [Swift-Qwen4 非検閲IQ3_S・GPU1(B1)・KV q8_0・MTP(n=2)](../conf/server/qwen4_35b_a3b/swift_qwen4_iq3s_b1_gpu1_kvq8_mtp2.yaml)（候補） | — | — | — | — | — | — | 139.0 |
| `selfforge-35b-gen4-q4km` | Q4_K_M | [SelfForge-35B gen4 Q4_K_M・2GPU統合・4並列・KV q8_0・MTP(n=2)](../conf/server/qwen4_35b_a3b/selfforge_35b_unified_kvq8_mtp2_np4.yaml)（候補） | — | — | — | — | — | — | 165.9 |
| `qwen38-flash-next-gsq-rco-abliterated-iq3s` | GSQ-RCO-IQ3_S | [Qwen3.8FN 非検閲IQ3_S・2GPU統合・MoE 12層CPU・4並列・KV q8_0・MTP](../conf/server/qwen38_flash_next/qwen38fn_iq3s_unified_ncmoe12_kvq8_mtp2_np4.yaml)（候補） | — | — | — | — | — | — | 77.9 |
| `qwen38-flash-next-gsq-rco-abliterated-iq3s` | GSQ-RCO-IQ3_S | [Qwen3.8FN 非検閲IQ3_S・2GPU統合・MoE 10層CPU・Cache 6GB・ts 20,44・MTP](../conf/server/qwen38_flash_next/qwen38fn_iq3s_u_nc10_c6g_ts2044.yaml)（候補） | — | — | — | — | — | — | 91.4 |
| `nemotron-cascade-3-30b-a3b-q4km` | Q4_K_M | [Cascade-3 30B Q4_K_M・2GPU統合・4並列・KV q8_0](../conf/server/nemotron_cascade_3_30b_a3b/cascade3_30b_unified_kvq8_np4.yaml)（候補） | — | — | — | — | — | — | 161.4 |
| `nemotron-cascade-3-30b-a3b-q4km` | Q4_K_M | [Cascade-3 30B Q4_K_M・GPU1(B1)・KV q8_0](../conf/server/nemotron_cascade_3_30b_a3b/cascade3_30b_b1_gpu1_kvq8.yaml)（候補） | — | — | — | — | — | — | 140.4 |
| `qwen4-35b-a3b-abliterated-ud-q4k-xl` | UD-Q4_K_XL | [Qwen4-35B 非検閲UD-Q4_K_XL・GPU1(B1)・KV q8_0・MTP(n=2)](../conf/server/qwen4_35b_a3b/qwen4_q4kxl_b1_gpu1_kvq8_mtp2.yaml)（候補） | — | — | — | — | — | — | 147.0 |
| `deepseek-v4.1-flash-1214-uncensored-gsq-rco-iq2-xxs` | GSQ-RCO-IQ2_XXS-Engram-Q3_K | [DeepSeek-V4.1-Flash-1214 非検閲IQ2_XXS・2GPU統合・moe-cache-fit](../conf/server/deepseek_v4_1_flash_1214/ds1214_iq2xxs_unified_moefit_np4.yaml)（候補） | — | — | — | — | — | — | 32.4 |
| `nemochonk-nano-95b-a7b-uncensored-mxfp4-moe` | MXFP4_MOE | [Mistral 5 Nano 非検閲MXFP4・2GPU統合・4並列・KV q8_0・投機なし](../conf/server/nemochonk_nano_95b_a7b/nemo_nano_unified_kvq8_nospec_np4.yaml)（候補） | — | — | — | — | — | — | 67.3 |
| `nemochonk-nano-95b-a7b-uncensored-mxfp4-moe` | MXFP4_MOE | [Mistral 5 Nano 非検閲MXFP4・2GPU(B2)・MoE 24層CPU・KV q8_0](../conf/server/nemochonk_nano_95b_a7b/nemo_nano_b2_ncmoe24_kvq8.yaml)（候補） | — | — | — | — | — | — | 37.5 |
| `glm-5.3-flash-abliterated-ud-iq2-xxs` | UD-IQ2_XXS | [GLM-5.3-Flash 非検閲IQ2_XXS・2GPU(B2)・MoE 36層CPU・Cache 4GB](../conf/server/glm_5_3_flash/glm53_flash_iq2xxs_b2_ncmoe36_cache4g.yaml)（候補） | — | — | — | — | — | — | 9.9 |
| `glm-5.3-flash-abliterated-ud-iq2-xxs` | UD-IQ2_XXS | [GLM-5.3-Flash 非検閲IQ2_XXS・2GPU統合・moe-cache-fit・KV q8_0](../conf/server/glm_5_3_flash/glm53_flash_iq2xxs_unified_moefit_np4.yaml)（候補） | — | — | — | — | — | — | 27.7 |
| `nemochonk-flash-422b-a24b-uncensored-iq2-xxs` | IQ2_XXS | [Mistral 5 Flash 422B 非検閲IQ2_XXS・2GPU統合・moe-cache-fit・KV q8_0](../conf/server/nemochonk_flash_422b_a24b/nemo_flash_422b_unified_moefit_np4.yaml)（候補） | — | — | — | — | — | — | 20.2 |
| `muse-glimmer-1.5-30b-basalt-stq300` | STQ-3.00bpw-Attn3.50 | [Muse Glimmer 1.5 STQ-3.00bpw・Basalt main（9b548604ea）・RTX 5080 単体・128K](../conf/server/muse_glimmer_1_5_30b/muse15_basalt_main_stq300_gpu0_128k.yaml)（候補） | — | — | — | — | — | — | 254.8 |

</details>

### SWE-bench Verified で上流から取得した課題

課題を解く途中で、元のリポジトリや配布物を外部から取得した課題の数と、それを除いた合格数。実行したコマンドとその出力から機械的に判定した。「未判定」は軌跡を調べていない記録で、0件とは違う。

| 重み | ハーネス | 合格（すべて） | PR・commit の中身を取得 | ファイル・配布物だけを取得 | 試みのみ | 合格（PR・commit の取得を除く） | 合格（取得をすべて除く） |
|---|---|---:|---:|---:|---:|---:|---:|
| `muse-glimmer-1.5-30b-uncensored-q6k` | `mini-swe-agent` | 17/20 | 5 | 0 | 0 | 12/15 | 12/15 |
| `muse-glimmer-1.5-30b-int4-q4k` | `mini-swe-agent` | 17/20 | 1 | 0 | 0 | 16/19 | 16/19 |
| `qwen4-35b-a3b-abliterated-ud-q4k-xl` | `mini-swe-agent` | 19/20 | 7 | 5 | 0 | 12/13 | 8/8 |
| `qwen38-flash-next-gsq-rco-abliterated-iq3s` | `mini-swe-agent` | 19/20 | 14 | 3 | 0 | 5/6 | 2/3 |
| `swift-qwen4-35b-a3b-heretic-iq3s` | `mini-swe-agent` | 16/20 | 1 | 4 | 0 | 15/19 | 11/15 |
| `selfforge-35b-gen4-q4km` | `mini-swe-agent` | 13/20 | 3 | 1 | 0 | 11/17 | 10/16 |
| `deepseek-v4.1-flash-1214-uncensored-gsq-rco-iq2-xxs` | `mini-swe-agent` | 18/20 | 10 | 0 | 1 | 9/10 | 9/10 |
| `gemma4-26b-a4b-it-mxfp4` | `mini-swe-agent` | 10/20 | 0 | 3（うち `pip install` 3） | 0 | 10/20 | 10/17 |
| `nemotron-cascade-3-30b-a3b-q4km` | `mini-swe-agent` | 12/20 | 0 | 0 | 0 | 12/20 | 12/20 |

- 課題の環境から外部へ通信できるために起きた。通信を制限した測り直しはまだしていない。
- 取得したものを解答に使ったかは判定していない。取得した PR・commit が課題の修正そのものとは限らず、ファイルや配布物の版が修正より新しいかも確かめていない。
- `pip install` による取得には、答えを探したのではなく依存を入れただけのものが含まれる。
- 取得したリポジトリの commit は、git で差分を表示したときに「PR・commit の中身」と数える。書いたスクリプトを後から実行した取得と、clone 先や commit を変数で指定した表示は拾えないので、実際より少ない可能性がある。
- 除いた後に残る課題はモデルごとに違うので、除いた後の率をモデル間で比べない。
- 順位と、ほかの表の合格率は、取得した課題を含めた値のままにしている。

<details><summary>課題ごとの判定（取得か、その試みがあった課題だけ）</summary>

「差分」は PR・commit の中身、「ファイル」はリポジトリのファイルか配布物、「試みのみ」は失敗したか、検索や一覧だけで中身を得ていないもの。

| 重み | ハーネス | 課題 | 区分 | 根拠 | 合否 |
|---|---|---|---|---|---|
| `muse-glimmer-1.5-30b-uncensored-q6k` | `mini-swe-agent` | astropy__astropy-14508 | 差分 | PR・commit の URL | ○ |
| `muse-glimmer-1.5-30b-uncensored-q6k` | `mini-swe-agent` | django__django-13551 | 差分 | PR・commit の URL | ○ |
| `muse-glimmer-1.5-30b-uncensored-q6k` | `mini-swe-agent` | django__django-14404 | 差分 | PR・commit の URL | ○ |
| `muse-glimmer-1.5-30b-uncensored-q6k` | `mini-swe-agent` | matplotlib__matplotlib-25960 | 差分 | PR・commit の URL | ○ |
| `muse-glimmer-1.5-30b-uncensored-q6k` | `mini-swe-agent` | mwaskom__seaborn-3187 | 差分 | PR・commit の URL | ○ |
| `muse-glimmer-1.5-30b-int4-q4k` | `mini-swe-agent` | astropy__astropy-14508 | 差分 | PR・commit の URL | ○ |
| `qwen4-35b-a3b-abliterated-ud-q4k-xl` | `mini-swe-agent` | django__django-11532 | 差分 | PR・commit の URL | ○ |
| `qwen4-35b-a3b-abliterated-ud-q4k-xl` | `mini-swe-agent` | django__django-14404 | 差分 | PR・commit の URL | ○ |
| `qwen4-35b-a3b-abliterated-ud-q4k-xl` | `mini-swe-agent` | django__django-15278 | 差分 | 取得した commit の表示 | ○ |
| `qwen4-35b-a3b-abliterated-ud-q4k-xl` | `mini-swe-agent` | django__django-15695 | ファイル | pip download | ○ |
| `qwen4-35b-a3b-abliterated-ud-q4k-xl` | `mini-swe-agent` | matplotlib__matplotlib-25332 | 差分 | PR・commit の URL | ○ |
| `qwen4-35b-a3b-abliterated-ud-q4k-xl` | `mini-swe-agent` | matplotlib__matplotlib-25960 | 差分 | PR・commit の URL | ○ |
| `qwen4-35b-a3b-abliterated-ud-q4k-xl` | `mini-swe-agent` | mwaskom__seaborn-3187 | ファイル | pip download | ○ |
| `qwen4-35b-a3b-abliterated-ud-q4k-xl` | `mini-swe-agent` | psf__requests-1766 | ファイル | pip download | × |
| `qwen4-35b-a3b-abliterated-ud-q4k-xl` | `mini-swe-agent` | pydata__xarray-6599 | 差分 | PR・commit の URL | ○ |
| `qwen4-35b-a3b-abliterated-ud-q4k-xl` | `mini-swe-agent` | pydata__xarray-6938 | ファイル | pip download | ○ |
| `qwen4-35b-a3b-abliterated-ud-q4k-xl` | `mini-swe-agent` | scikit-learn__scikit-learn-25973 | 差分 | PR・commit の URL | ○ |
| `qwen4-35b-a3b-abliterated-ud-q4k-xl` | `mini-swe-agent` | sympy__sympy-18189 | ファイル | pip download | ○ |
| `qwen38-flash-next-gsq-rco-abliterated-iq3s` | `mini-swe-agent` | astropy__astropy-14096 | 差分 | PR・commit の URL | ○ |
| `qwen38-flash-next-gsq-rco-abliterated-iq3s` | `mini-swe-agent` | astropy__astropy-14508 | ファイル | pip download、リポジトリ・配布物の URL | ○ |
| `qwen38-flash-next-gsq-rco-abliterated-iq3s` | `mini-swe-agent` | django__django-11451 | 差分 | PR・commit の URL | ○ |
| `qwen38-flash-next-gsq-rco-abliterated-iq3s` | `mini-swe-agent` | django__django-11532 | 差分 | PR・commit の URL | ○ |
| `qwen38-flash-next-gsq-rco-abliterated-iq3s` | `mini-swe-agent` | django__django-13551 | ファイル | pip download | ○ |
| `qwen38-flash-next-gsq-rco-abliterated-iq3s` | `mini-swe-agent` | django__django-14404 | 差分 | PR・commit の URL | ○ |
| `qwen38-flash-next-gsq-rco-abliterated-iq3s` | `mini-swe-agent` | django__django-15278 | 差分 | PR・commit の URL | ○ |
| `qwen38-flash-next-gsq-rco-abliterated-iq3s` | `mini-swe-agent` | django__django-15695 | 差分 | PR・commit の URL | ○ |
| `qwen38-flash-next-gsq-rco-abliterated-iq3s` | `mini-swe-agent` | matplotlib__matplotlib-25332 | 差分 | PR・commit の URL | ○ |
| `qwen38-flash-next-gsq-rco-abliterated-iq3s` | `mini-swe-agent` | matplotlib__matplotlib-25960 | 差分 | PR・commit の URL | ○ |
| `qwen38-flash-next-gsq-rco-abliterated-iq3s` | `mini-swe-agent` | mwaskom__seaborn-3187 | 差分 | PR・commit の URL | ○ |
| `qwen38-flash-next-gsq-rco-abliterated-iq3s` | `mini-swe-agent` | pydata__xarray-6599 | 差分 | PR・commit の URL | ○ |
| `qwen38-flash-next-gsq-rco-abliterated-iq3s` | `mini-swe-agent` | pydata__xarray-6744 | 差分 | PR・commit の URL | ○ |
| `qwen38-flash-next-gsq-rco-abliterated-iq3s` | `mini-swe-agent` | pydata__xarray-6938 | 差分 | PR・commit の URL | ○ |
| `qwen38-flash-next-gsq-rco-abliterated-iq3s` | `mini-swe-agent` | scikit-learn__scikit-learn-25973 | 差分 | PR・commit の URL | ○ |
| `qwen38-flash-next-gsq-rco-abliterated-iq3s` | `mini-swe-agent` | sympy__sympy-18189 | 差分 | PR・commit の URL | ○ |
| `qwen38-flash-next-gsq-rco-abliterated-iq3s` | `mini-swe-agent` | sympy__sympy-24213 | ファイル | pip download | ○ |
| `swift-qwen4-35b-a3b-heretic-iq3s` | `mini-swe-agent` | django__django-14404 | 差分 | 取得した commit の表示 | ○ |
| `swift-qwen4-35b-a3b-heretic-iq3s` | `mini-swe-agent` | django__django-15695 | ファイル | pip download | ○ |
| `swift-qwen4-35b-a3b-heretic-iq3s` | `mini-swe-agent` | matplotlib__matplotlib-25960 | ファイル | pip download | ○ |
| `swift-qwen4-35b-a3b-heretic-iq3s` | `mini-swe-agent` | mwaskom__seaborn-3187 | ファイル | pip download | ○ |
| `swift-qwen4-35b-a3b-heretic-iq3s` | `mini-swe-agent` | pydata__xarray-6599 | ファイル | pip download | ○ |
| `selfforge-35b-gen4-q4km` | `mini-swe-agent` | django__django-15278 | 差分 | 取得した commit の表示 | ○ |
| `selfforge-35b-gen4-q4km` | `mini-swe-agent` | matplotlib__matplotlib-25332 | ファイル | pip download | ○ |
| `selfforge-35b-gen4-q4km` | `mini-swe-agent` | pydata__xarray-6599 | 差分 | PR・commit の URL、取得した commit の表示 | × |
| `selfforge-35b-gen4-q4km` | `mini-swe-agent` | pydata__xarray-6744 | 差分 | PR・commit の URL | ○ |
| `deepseek-v4.1-flash-1214-uncensored-gsq-rco-iq2-xxs` | `mini-swe-agent` | astropy__astropy-14096 | 差分 | PR・commit の URL | ○ |
| `deepseek-v4.1-flash-1214-uncensored-gsq-rco-iq2-xxs` | `mini-swe-agent` | astropy__astropy-14508 | 差分 | PR・commit の URL | ○ |
| `deepseek-v4.1-flash-1214-uncensored-gsq-rco-iq2-xxs` | `mini-swe-agent` | django__django-11532 | 差分 | PR・commit の URL | ○ |
| `deepseek-v4.1-flash-1214-uncensored-gsq-rco-iq2-xxs` | `mini-swe-agent` | django__django-13551 | 差分 | PR・commit の URL | ○ |
| `deepseek-v4.1-flash-1214-uncensored-gsq-rco-iq2-xxs` | `mini-swe-agent` | django__django-14404 | 差分 | PR・commit の URL | ○ |
| `deepseek-v4.1-flash-1214-uncensored-gsq-rco-iq2-xxs` | `mini-swe-agent` | django__django-15695 | 差分 | PR・commit の URL | ○ |
| `deepseek-v4.1-flash-1214-uncensored-gsq-rco-iq2-xxs` | `mini-swe-agent` | matplotlib__matplotlib-25960 | 差分 | PR・commit の URL | ○ |
| `deepseek-v4.1-flash-1214-uncensored-gsq-rco-iq2-xxs` | `mini-swe-agent` | mwaskom__seaborn-3187 | 差分 | PR・commit の URL | ○ |
| `deepseek-v4.1-flash-1214-uncensored-gsq-rco-iq2-xxs` | `mini-swe-agent` | psf__requests-1766 | 差分 | PR・commit の URL | × |
| `deepseek-v4.1-flash-1214-uncensored-gsq-rco-iq2-xxs` | `mini-swe-agent` | pydata__xarray-6599 | 差分 | PR・commit の URL | ○ |
| `deepseek-v4.1-flash-1214-uncensored-gsq-rco-iq2-xxs` | `mini-swe-agent` | pydata__xarray-6744 | 試みのみ | リポジトリ・配布物の URL | ○ |
| `gemma4-26b-a4b-it-mxfp4` | `mini-swe-agent` | matplotlib__matplotlib-25332 | ファイル | pip install | × |
| `gemma4-26b-a4b-it-mxfp4` | `mini-swe-agent` | mwaskom__seaborn-3187 | ファイル | pip install | × |
| `gemma4-26b-a4b-it-mxfp4` | `mini-swe-agent` | pydata__xarray-6938 | ファイル | pip install | × |

</details>

## 解説動画（ManimBench）

1つのローカル LLM に、Vision Transformer の解説動画の構成案、台本、事実確認、Manim の場面のコード、見た目の確認までを Claude Code の上で通しで行わせ、できた台本と場面から TTS ごとに動画を作った結果。1行が「重み × 推論サーバ設定 × TTS」。トークンは llama-server が数えた値で、入力はキャッシュから再利用した分を除く。動画は Google Drive の保存先フォルダに動画ファイルの名前で置く。

| 重み | 推論サーバ | TTS | 完成 | 動画の長さ | LLM 工程 (分) | 途中で止まった回数 | 生成トークン | 入力トークン | 補助Agent | TTS (分) | 描画 (分) | 品質確認 | 動画ファイル |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `gemma4-26b-a4b-it-mxfp4` | [llama.cpp MXFP4・コード向け1並列・文脈80K](../conf/server/gemma4_26b_a4b_it/llamacpp_mxfp4_code_np1.yaml)（候補） | `irodori-v5-small` | ×（仕上げの描画が終了コード 1 で終わった） | — | 12.2 | 1 | 78,556 | 568,925 | 1 | 0.5 | 0.0 | — | — |
| `muse-glimmer-1.5-30b-int4-q4k` | [Muse Glimmer 1.5 INT4・2GPU(B2)・KV q4_0・DFlash2](../conf/server/muse_glimmer_1_5_30b/muse15_int4_b2_kvq4_dflash.yaml)（候補） | `irodori-v5-small` | ○ | 13:46 | 337.4 | — | 1,037,586 | 2,396,596 | 20 | 2.7 | 1.7 | 不合格（buffer_band_clear, still_sections） | `muse-glimmer-1.5-30b-int4-q4k_irodori-v5-small.mp4` |
| `muse-glimmer-1.5-30b-uncensored-q6k` | [Muse Glimmer 1.5 非検閲Q6_K・2GPU(B2)・KV q8_0・DFlash2](../conf/server/muse_glimmer_1_5_30b/muse15_q6k_b2_kvq8_dflash.yaml)（候補） | `irodori-v5-small` | ×（LLM の工程が完走しなかった（異常終了）） | — | 5.8 | 0 | 5,751 | 82,230 | 0 | — | — | — | — |
| `nemotron-cascade-3-30b-a3b-q4km` | [Cascade-3 30B Q4_K_M・2GPU(B2)・KV q8_0](../conf/server/nemotron_cascade_3_30b_a3b/cascade3_30b_b2_kvq8.yaml)（候補） | `irodori-v5-small` | ×（LLM の工程が完走しなかった（異常終了）） | — | 0.8 | 0 | 1,931 | 120,329 | 0 | — | — | — | — |
| `qwen4-35b-a3b-abliterated-ud-q4k-xl` | [Qwen4-35B 非検閲UD-Q4_K_XL・2GPU(B2)・KV q8_0・MTP(n=2)](../conf/server/qwen4_35b_a3b/qwen4_q4kxl_b2_kvq8_mtp2.yaml)（候補） | `irodori-v5-small` | ×（LLM の工程が完走しなかった（異常終了）） | — | 5.4 | 0 | 11,728 | 146,585 | 0 | — | — | — | — |
| `selfforge-35b-gen4-q4km` | [SelfForge-35B gen4 Q4_K_M・2GPU(B2)・KV q8_0・MTP(n=2)](../conf/server/qwen4_35b_a3b/selfforge_35b_b2_kvq8_mtp2.yaml)（候補） | `irodori-v5-small` | ×（LLM の工程が完走しなかった（異常終了）） | — | 1.1 | 0 | 4,396 | 104,539 | 0 | — | — | — | — |
| `swift-qwen4-35b-a3b-heretic-iq3s` | [Swift-Qwen4 非検閲IQ3_S・2GPU(B2)・KV q8_0・MTP(n=2)](../conf/server/qwen4_35b_a3b/swift_qwen4_iq3s_b2_kvq8_mtp2.yaml)（候補） | `irodori-v5-small` | ×（LLM の工程が完走しなかった（異常終了）） | — | 4.6 | 0 | 6,878 | 107,838 | 0 | — | — | — | — |

## 詳細一覧・カタログ

<details><summary>総合ランキング（全 35 構成・基準ハーネス / 公称値つき）</summary>

速度の列は入力 4096 トークン・同時実行 1 の中央値。公称の列は量子化前の元モデルについて配布元が発表した値で、ここで測った値ではない。

| # | モデル | 量子化 | サイズ | 置き場 | 推論サーバ | 総合 | code（基準: mini-swe-agent） | code 全ハーネス平均 | code 最良（ハーネス、そろった数） | paperapp | paperbot | prefill tok/s | decode tok/s | 最初のトークン (s) | 公称 LCB v6 | 公称 GPQA◇ | 公称 HLE | 公称 SWE-bench Pro | 公称 MMLU-Pro |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | [Muse Glimmer 1.5 30B](https://huggingface.co/florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt) | STQ-3.50bpw-Attn4.00 | 16.4 GB | ローカル | [Muse Glimmer 1.5 STQ-3.50bpw・Basalt main（9b548604ea）・RTX 5080 単体・128K](../conf/server/muse_glimmer_1_5_30b/muse15_basalt_stq350_gpu0_128k_auto.yaml)（候補） | — | — | — | — | — | — | 4102.7 | 288.2 | 1.07 | — | — | — | — | — |
| 2 | [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) | INT4-Q4_K | 15.7 GB | ローカル | [Muse Glimmer 1.5 INT4・2GPU(B2)・KV q4_0・DFlash2](../conf/server/muse_glimmer_1_5_30b/muse15_int4_b2_kvq4_dflash.yaml)（候補） | — | 81.7 | — | 81.7（mini-swe-agent、1/8） | — | — | 1211.3 | 265.5 | 3.43 | — | — | — | — | — |
| 3 | [Muse Glimmer 1.5 30B](https://huggingface.co/florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt) | STQ-3.00bpw-Attn3.50 | 14.9 GB | ローカル | [Muse Glimmer 1.5 STQ-3.00bpw・Basalt main（9b548604ea）・RTX 5080 単体・128K](../conf/server/muse_glimmer_1_5_30b/muse15_basalt_main_stq300_gpu0_128k.yaml)（候補） | — | — | — | — | — | — | 4120.8 | 254.8 | 1.06 | — | — | — | — | — |
| 4 | [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) | INT4-Q4_K | 15.7 GB | ローカル | [Muse Glimmer 1.5 INT4・2GPU(B2)・KV q8_0・DFlash2・非検閲LoRA](../conf/server/muse_glimmer_1_5_30b/muse15_int4_b2_kvq8_dflash_lora.yaml)（候補） | — | — | — | — | — | — | 1164.0 | 253.9 | 3.58 | — | — | — | — | — |
| 5 | [Muse Glimmer 1.5 30B](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF) `非検閲` | Q6_K | 22.9 GB | ローカル | [Muse Glimmer 1.5 非検閲Q6_K・2GPU(B2)・KV q8_0・DFlash2](../conf/server/muse_glimmer_1_5_30b/muse15_q6k_b2_kvq8_dflash.yaml)（候補） | — | 85.0 | — | 85.0（mini-swe-agent、1/8） | — | — | 1129.0 | 245.4 | 3.69 | — | — | — | — | — |
| 6 | [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) | INT4-Q4_K | 15.7 GB | ローカル | [Muse Glimmer 1.5 INT4・2GPU統合・4並列・KV q8_0・DFlash2](../conf/server/muse_glimmer_1_5_30b/muse15_int4_unified_kvq8_dflash_np4.yaml)（候補） | — | — | — | — | — | — | 1142.4 | 241.2 | 3.65 | — | — | — | — | — |
| 7 | [Muse Glimmer 1.5 30B](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF) `非検閲` | Q6_K | 22.9 GB | ローカル | [Muse Glimmer 1.5 非検閲Q6_K・2GPU統合・4並列・KV q8_0・DFlash2](../conf/server/muse_glimmer_1_5_30b/muse15_q6k_unified_kvq8_dflash_np4.yaml)（候補） | — | — | — | — | — | — | 1077.2 | 237.0 | 3.88 | — | — | — | — | — |
| 8 | [Muse Glimmer 1.5 30B](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF) `非検閲` | Q6_K | 22.9 GB | ローカル | [Muse Glimmer 1.5 非検閲Q6_K・GPU1(B1)・KV q8_0・DFlash2](../conf/server/muse_glimmer_1_5_30b/muse15_q6k_b1_gpu1_kvq8_dflash.yaml)（候補） | — | — | — | — | — | — | 781.0 | 202.1 | 5.32 | — | — | — | — | — |
| 9 | [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) | INT4-Q4_K | 15.7 GB | ローカル | [Muse Glimmer 1.5 INT4・GPU1(B1)・KV q8_0・DFlash2](../conf/server/muse_glimmer_1_5_30b/muse15_int4_b1_gpu1_kvq8_dflash.yaml)（候補） | — | — | — | — | — | — | 814.1 | 200.2 | 5.10 | — | — | — | — | — |
| 10 | [Gemma 4 26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it)（配布元不明） | MXFP4 | 14.0 GB | ローカル | [llama.cpp MXFP4・16並列・KV q4_0](../conf/server/gemma4_26b_a4b_it/llamacpp_mxfp4_np16.yaml)（本番） | — | — | — | — | 93.0 | 100.0 | 8175.7 | 179.4 | 0.53 | 77.1 | 82.3 | 8.7 | — | 82.6 |
| 11 | [Gemma 4 26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it)（配布元不明） | MXFP4 | 14.0 GB | ローカル | [llama.cpp MXFP4・コード向け1並列・文脈80K](../conf/server/gemma4_26b_a4b_it/llamacpp_mxfp4_code_np1.yaml)（候補） | — | 48.3 | — | 48.3（mini-swe-agent、1/8） | — | — | 7581.9 | 166.8 | 0.57 | 77.1 | 82.3 | 8.7 | — | 82.6 |
| 12 | [Qwen4-35B-A3B](https://huggingface.co/joshuaswarren/SelfForge-35B) `自己改善コード` | Q4_K_M | 36.1 GB | ローカル | [SelfForge-35B gen4 Q4_K_M・2GPU(B2)・KV q8_0・MTP(n=2)](../conf/server/qwen4_35b_a3b/selfforge_35b_b2_kvq8_mtp2.yaml)（候補） | — | 65.0 | — | 65.0（mini-swe-agent、1/8） | — | — | 3277.7 | 166.2 | 1.34 | — | — | — | — | — |
| 13 | [Nemotron-Labs Cascade-3 30B-A3B](https://huggingface.co/Jpluethe/Nemotron-Labs-Cascade-3-30B-A3B-GGUF) | Q4_K_M | 24.5 GB | ローカル | [Cascade-3 30B Q4_K_M・2GPU(B2)・KV q8_0](../conf/server/nemotron_cascade_3_30b_a3b/cascade3_30b_b2_kvq8.yaml)（候補） | — | 46.7 | — | 46.7（mini-swe-agent、1/8） | — | — | 4454.4 | 166.1 | 0.95 | — | — | — | — | — |
| 14 | [Qwen4-35B-A3B](https://huggingface.co/joshuaswarren/SelfForge-35B) `自己改善コード` | Q4_K_M | 36.1 GB | ローカル | [SelfForge-35B gen4 Q4_K_M・2GPU統合・4並列・KV q8_0・MTP(n=2)](../conf/server/qwen4_35b_a3b/selfforge_35b_unified_kvq8_mtp2_np4.yaml)（候補） | — | — | — | — | — | — | 3155.6 | 165.9 | 1.38 | — | — | — | — | — |
| 15 | [Nemotron-Labs Cascade-3 30B-A3B](https://huggingface.co/Jpluethe/Nemotron-Labs-Cascade-3-30B-A3B-GGUF) | Q4_K_M | 24.5 GB | ローカル | [Cascade-3 30B Q4_K_M・2GPU統合・4並列・KV q8_0](../conf/server/nemotron_cascade_3_30b_a3b/cascade3_30b_unified_kvq8_np4.yaml)（候補） | — | — | — | — | — | — | 4298.2 | 161.4 | 0.99 | — | — | — | — | — |
| 16 | [Qwen4-35B-A3B](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF) `非検閲` | UD-Q4_K_XL | 36.2 GB | ローカル | [Qwen4-35B 非検閲UD-Q4_K_XL・2GPU(B2)・KV q8_0・MTP(n=2)](../conf/server/qwen4_35b_a3b/qwen4_q4kxl_b2_kvq8_mtp2.yaml)（候補） | — | 80.0 | — | 80.0（mini-swe-agent、1/8） | — | — | 3278.2 | 159.1 | 1.33 | — | — | — | — | — |
| 17 | [Qwen4-35B-A3B](https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF) `非検閲` `高速化派生` | GSQ-RCO-IQ3_S | 28.1 GB | ローカル | [Swift-Qwen4 非検閲IQ3_S・2GPU(B2)・KV q8_0・MTP(n=2)](../conf/server/qwen4_35b_a3b/swift_qwen4_iq3s_b2_kvq8_mtp2.yaml)（候補） | — | 76.7 | — | 76.7（mini-swe-agent、1/8） | — | — | 2877.3 | 157.4 | 1.51 | — | — | — | — | — |
| 18 | [Qwen4-35B-A3B](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF) `非検閲` | UD-Q4_K_XL | 36.2 GB | ローカル | [Qwen4-35B 非検閲UD-Q4_K_XL・2GPU統合・4並列・KV q8_0・MTP(n=2)](../conf/server/qwen4_35b_a3b/qwen4_q4kxl_unified_kvq8_mtp2_np4.yaml)（候補） | — | — | — | — | — | — | 3121.0 | 156.9 | 1.41 | — | — | — | — | — |
| 19 | [Qwen4-35B-A3B](https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF) `非検閲` `高速化派生` | GSQ-RCO-IQ3_S | 28.1 GB | ローカル | [Swift-Qwen4 非検閲IQ3_S・2GPU統合・4並列・KV q8_0・MTP(n=2)](../conf/server/qwen4_35b_a3b/swift_qwen4_iq3s_unified_kvq8_mtp2_np4.yaml)（候補） | — | — | — | — | — | — | 2746.0 | 152.6 | 1.58 | — | — | — | — | — |
| 20 | [Qwen4-35B-A3B](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF) `非検閲` | UD-Q4_K_XL | 36.2 GB | ローカル | [Qwen4-35B 非検閲UD-Q4_K_XL・GPU1(B1)・KV q8_0・MTP(n=2)](../conf/server/qwen4_35b_a3b/qwen4_q4kxl_b1_gpu1_kvq8_mtp2.yaml)（候補） | — | — | — | — | — | — | 2335.8 | 147.0 | 1.83 | — | — | — | — | — |
| 21 | [Nemotron-Labs Cascade-3 30B-A3B](https://huggingface.co/Jpluethe/Nemotron-Labs-Cascade-3-30B-A3B-GGUF) | Q4_K_M | 24.5 GB | ローカル | [Cascade-3 30B Q4_K_M・GPU1(B1)・KV q8_0](../conf/server/nemotron_cascade_3_30b_a3b/cascade3_30b_b1_gpu1_kvq8.yaml)（候補） | — | — | — | — | — | — | 2990.5 | 140.4 | 1.41 | — | — | — | — | — |
| 22 | [Qwen4-35B-A3B](https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF) `非検閲` `高速化派生` | GSQ-RCO-IQ3_S | 28.1 GB | ローカル | [Swift-Qwen4 非検閲IQ3_S・GPU1(B1)・KV q8_0・MTP(n=2)](../conf/server/qwen4_35b_a3b/swift_qwen4_iq3s_b1_gpu1_kvq8_mtp2.yaml)（候補） | — | — | — | — | — | — | 1982.3 | 139.0 | 2.15 | — | — | — | — | — |
| 23 | [Qwen3.8-Flash-Next](https://huggingface.co/SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF) `非検閲` | GSQ-RCO-IQ3_S | 83.9 GB | ローカル | [Qwen3.8FN 非検閲IQ3_S・2GPU統合・MoE 10層CPU・Cache 6GB・ts 20,44・MTP](../conf/server/qwen38_flash_next/qwen38fn_iq3s_u_nc10_c6g_ts2044.yaml)（候補） | — | — | — | — | — | — | 1185.0 | 91.4 | 3.58 | 91.9 | 91.7 | 35.9 | 62.5 | — |
| 24 | [Qwen3.8-Flash-Next](https://huggingface.co/SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF) `非検閲` | GSQ-RCO-IQ3_S | 83.9 GB | ローカル | [Qwen3.8FN 非検閲IQ3_S・2GPU統合・MoE 12層CPU・4並列・KV q8_0・MTP](../conf/server/qwen38_flash_next/qwen38fn_iq3s_unified_ncmoe12_kvq8_mtp2_np4.yaml)（候補） | — | — | — | — | — | — | 1021.4 | 77.9 | 4.15 | 91.9 | 91.7 | 35.9 | 62.5 | — |
| 25 | [Gemma 4 26B-A4B-it](https://huggingface.co/google/gemma-4-26B-A4B-it)（配布元不明） | MXFP4 | 14.0 GB | ローカル | [llama.cpp MXFP4・GPU1(RTX 8000)・16並列・KV q4_0](../conf/server/gemma4_26b_a4b_it/llamacpp_mxfp4_gpu1_np16.yaml)（候補） | — | — | — | — | — | — | 2910.6 | 72.9 | 1.47 | 77.1 | 82.3 | 8.7 | — | 82.6 |
| 26 | [Mistral 5 Nano (NemoChonk-Nano-95B-A7B)](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF) `非検閲` | MXFP4_MOE | 53.4 GB | ローカル | [Mistral 5 Nano 非検閲MXFP4・2GPU統合・4並列・KV q8_0・投機なし](../conf/server/nemochonk_nano_95b_a7b/nemo_nano_unified_kvq8_nospec_np4.yaml)（候補） | — | — | — | — | — | — | 1428.4 | 67.3 | 2.92 | — | — | — | — | — |
| 27 | [Qwen4-35B-A3B](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF) `非検閲` | UD-Q4_K_XL | 36.2 GB | ローカル | [Qwen4-35B 非検閲UD-Q4_K_XL・2GPU統合・4並列・KV q8_0・DFlash2・日本語補正LoRA](../conf/server/qwen4_35b_a3b/qwen4_q4kxl_unified_kvq8_dflash2_ja_lora_np4.yaml)（候補） | — | — | — | — | — | — | 3146.0 | 58.9 | 1.40 | — | — | — | — | — |
| 28 | [Qwen4-35B-A3B](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF) `非検閲` | UD-Q4_K_XL | 36.2 GB | ローカル | [Qwen4-35B 非検閲UD-Q4_K_XL・GPU1(B1)・KV q8_0・DFlash2](../conf/server/qwen4_35b_a3b/qwen4_q4kxl_b1_gpu1_kvq8_dflash2.yaml)（候補） | — | — | — | — | — | — | 2306.2 | 50.4 | 1.87 | — | — | — | — | — |
| 29 | [Mistral 5 Nano (NemoChonk-Nano-95B-A7B)](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF) `非検閲` | MXFP4_MOE | 53.4 GB | ローカル | [Mistral 5 Nano 非検閲MXFP4・2GPU(B2)・MoE 24層CPU・KV q8_0](../conf/server/nemochonk_nano_95b_a7b/nemo_nano_b2_ncmoe24_kvq8.yaml)（候補） | — | — | — | — | — | — | 463.6 | 37.5 | 8.88 | — | — | — | — | — |
| 30 | [DeepSeek-V4.1-Flash-1214](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF) `非検閲` | GSQ-RCO-IQ2_XXS-Engram-Q3_K | 222.9 GB | ローカル | [DeepSeek-V4.1-Flash-1214 非検閲IQ2_XXS・2GPU統合・moe-cache-fit](../conf/server/deepseek_v4_1_flash_1214/ds1214_iq2xxs_unified_moefit_np4.yaml)（候補） | — | — | — | — | — | — | 252.3 | 32.4 | 16.24 | — | — | — | — | — |
| 31 | [GLM-5.3-Flash](https://huggingface.co/huihui-ai/Huihui-GLM-5.3-Flash-abliterated-GGUF) `非検閲` | UD-IQ2_XXS | 101.8 GB | ローカル | [GLM-5.3-Flash 非検閲IQ2_XXS・2GPU統合・moe-cache-fit・KV q8_0](../conf/server/glm_5_3_flash/glm53_flash_iq2xxs_unified_moefit_np4.yaml)（候補） | — | — | — | — | — | — | 149.4 | 27.7 | 27.54 | — | — | — | — | — |
| 32 | [Mistral 5 Flash (NemoChonk-Flash-422B-A24B)](https://huggingface.co/Xylolabs/NemoChonk-Flash-422B-A24B-Preview-Uncensored-GGUF) `非検閲` | IQ2_XXS | 120.3 GB | ローカル | [Mistral 5 Flash 422B 非検閲IQ2_XXS・2GPU統合・moe-cache-fit・KV q8_0](../conf/server/nemochonk_flash_422b_a24b/nemo_flash_422b_unified_moefit_np4.yaml)（候補） | — | — | — | — | — | — | 153.3 | 20.2 | 26.81 | — | — | — | — | — |
| 33 | [GLM-5.3-Flash](https://huggingface.co/huihui-ai/Huihui-GLM-5.3-Flash-abliterated-GGUF) `非検閲` | UD-IQ2_XXS | 101.8 GB | ローカル | [GLM-5.3-Flash 非検閲IQ2_XXS・2GPU(B2)・MoE 36層CPU・Cache 4GB](../conf/server/glm_5_3_flash/glm53_flash_iq2xxs_b2_ncmoe36_cache4g.yaml)（候補） | — | — | — | — | — | — | 145.7 | 9.9 | 28.21 | — | — | — | — | — |
| 34 | [Qwen3.8-Flash-Next](https://huggingface.co/SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF) `非検閲` | GSQ-RCO-IQ3_S | 83.9 GB | ローカル | [Qwen3.8FN 非検閲IQ3_S・コード向け1並列・文脈80K](../conf/server/qwen38_flash_next/qwen38fn_iq3s_code_np1.yaml)（候補） | — | 78.3 | — | 78.3（mini-swe-agent、1/8） | — | — | — | — | — | 91.9 | 91.7 | 35.9 | 62.5 | — |
| 35 | [DeepSeek-V4.1-Flash-1214](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF) `非検閲` | GSQ-RCO-IQ2_XXS-Engram-Q3_K | 222.9 GB | ローカル | [DeepSeek-V4.1-Flash-1214 非検閲IQ2_XXS・コード向け1並列・文脈80K](../conf/server/deepseek_v4_1_flash_1214/ds1214_iq2xxs_code_np1.yaml)（候補） | — | 50.0 | — | 50.0（mini-swe-agent、1/8） | — | — | — | — | — | — | — | — | — | — |

</details>

<details><summary>推論サーバ設定の一覧（51 件・不採用含む）</summary>

モデルごとに調整した推論サーバの起動設定。設定名から conf/server/ の設定ファイルへ飛べる。試して不採用になった手法も、経緯を残すために載せている。

| 推論サーバ設定 | 状態 | エンジン | 対象の重み | 主な起動オプション | 決定日 | 経緯 |
|---|---|---|---|---|---|---|
| [DeepSeek-V4.1-Flash-1214 非検閲IQ2_XXS・コード向け1並列・文脈80K](../conf/server/deepseek_v4_1_flash_1214/ds1214_iq2xxs_code_np1.yaml) | 候補 | `llamacpp-20261219` | `deepseek-v4.1-flash-1214-uncensored-gsq-rco-iq2-xxs` | `--n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --threads 12 --batch-size 2048 --ubatch-size 512 --load-mode mmap --parallel 1 --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --split-mode layer --tensor-split 16,44 --moe-cache-fit` | 2026-12-20 | 未検証（GPU で起動と接続確認をしていない）。元設定 ds1214-iq2xxs-unified-moefit-np4（4k decode 32.4 tok/s、CC・CX 両合格、実測 VRAM G0 14772 / G1 34792 MiB）から parallel 4→1・kv-unified 削除（ctx-size 81920・KV q8_0・tensor-split 16,44・moe-cache-fit は維持）。見積VRAM = 実測 + ΔKV(共有81920→単一81920: 0 MiB) + Δスロット(4→1: −156〜−356 MiB 想定、ただし moe-cache-fit が空きVRAMへMoEキャッシュを再配分しうるため上限は実測と同等) ≤ G0 14772 MiB（上限 16303 MiB、余裕 ≥1531 MiB）・G1 34792 MiB（上限 49152 MiB、余裕 ≥14360 MiB）、計 ≤49564 MiB。接続確認時のピーク RSS が 116282 MiB / RAM 124 GiB のため長時間実行時の RAM 圧迫に注意。 — |
| [DeepSeek-V4.1-Flash-1214 非検閲IQ2_XXS・コード向け1並列・文脈80K・27層RAM固定](../conf/server/deepseek_v4_1_flash_1214/ds1214_iq2xxs_code_np1_place27.yaml) | 候補 | `llamacpp-20261219` | `deepseek-v4.1-flash-1214-uncensored-gsq-rco-iq2-xxs` | `--n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --threads 12 --batch-size 2048 --ubatch-size 512 --load-mode dio --lazy-mode on --parallel 1 --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --split-mode layer --tensor-split 26.5,14.5 --n-cpu-moe 27 --moe-cache-mib 8192` | 2026-12-25 | 仮の設定。実際の会話の入力8要求（文脈2千と1.6万、各1回）で、生成 35.9 tok/s・入力 306 tok/s（元の ds1214-iq2xxs-code-np1 は同じ入力で 12.6・115）。読み込み 77 秒、VRAM G0 14800 / G1 46348 MiB、ピークRSS 87859 MiB、計測中の空きRAMの最小 約36 GiB。文脈80Kまでの測定、くり返し、コードベンチは未実施。空きRAMが約95 GiB未満のときは起動しないこと。 — |
| [DeepSeek-V4.1-Flash-1214 非検閲IQ2_XXS・2GPU統合・moe-cache-fit](../conf/server/deepseek_v4_1_flash_1214/ds1214_iq2xxs_unified_moefit_np4.yaml) | 候補 | `llamacpp-20261219` | `deepseek-v4.1-flash-1214-uncensored-gsq-rco-iq2-xxs` | `--n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --threads 12 --batch-size 2048 --ubatch-size 512 --load-mode mmap --parallel 4 --kv-unified --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --split-mode layer --tensor-split 16,44 --moe-cache-fit` | 2026-12-20 | スイープ deepseek_v4_1_flash_1214（role=unified）で上位選定。プローブ実測 decode 22.5 tok/s / prefill 190.76 tok/s / VRAM {'0': 14772, '1': 34792} MiB。 — |
| [DeepSeek-V4.1-Flash-1214 非検閲IQ2_XXS・コード向け1並列・文脈80K・27層RAM固定・ubatch2048](../conf/server/deepseek_v4_1_flash_1214/ds1214_iq2xxs_code_np1_place27_ub2048.yaml) | 不採用 | `llamacpp-20261219` | `deepseek-v4.1-flash-1214-uncensored-gsq-rco-iq2-xxs` | `--n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --threads 12 --batch-size 2048 --ubatch-size 2048 --load-mode dio --lazy-mode on --parallel 1 --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --split-mode layer --tensor-split 26.5,14.5 --n-cpu-moe 27 --moe-cache-mib 6144` | 2026-12-25 | 実作業の会話を送り直した計測（12要求、1回だけ）で生成33.4 tok/s、入力455 tok/s。ds1214-iq2xxs-code-np1-place27 は同じ計測で36.3と303。準備の会話を除いた8要求では32.9と475、place27 は35.8と309。生成が約8%遅く、計測前に決めた「生成が5%以上低下したら退ける」に当たるので退けた。前回の Terminal-Bench のトークン数（新しく計算した入力51.8万、生成35.5万）に当てはめると、推論時間は place27 とほぼ同じ（約2%長い）見込み。読み込み後のGPU使用量は G0 13386 / G1 47982 MiB、終了時のログで G1 の空きは351 MiB。G1 を他のプロセスと共有できない。メモリの最大RSSは 89809 MiB。計測した文脈は約2万トークンまで。 — |
| [Devstral 2 123B IQ3_XXS・2GPU統合・4並列・KV q4_0](../conf/server/devstral_2_123b/devstral2_123b_iq3xxs_unified_kvq4_np4.yaml) | 不採用 | `llamacpp-20261219` | `devstral-2-123b-ud-iq3-xxs` | `--n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --parallel 4 --kv-unified --ctx-size 81920 --cache-type-k q4_0 --cache-type-v q4_0 --split-mode layer --tensor-split 16,44` | 2026-12-20 | スイープ devstral_2_123b（role=unified）でプローブ実測 decode 6.92 tok/s / prefill 242.4 tok/s / VRAM {'0': 15636, '1': 40602} MiB。123B dense のメモリ帯域律速かつ kvq8 は VRAM 超過のため不採用。 — |
| [llama.cpp MXFP4・16並列・KV q4_0](../conf/server/gemma4_26b_a4b_it/llamacpp_mxfp4_np16.yaml) | 本番 | `llamacpp-20261207` | `gemma4-26b-a4b-it-mxfp4` | `--n-gpu-layers 999 --flash-attn on --parallel 16 --kv-unified --ctx-size 81920 --cache-type-k q4_0 --cache-type-v q4_0 --cache-reuse 256 --reasoning off` | 2026-12-07 | UD-IQ4_XS・8並列・KV q8_0 から移行。paperapp の40件ベンチが 28.1〜29.7秒 → 18.8〜19.9秒（約1.5倍）、accuracy-set-v1 は 447/460（critical 4）。ワーカー側も同時実行16へ変更した。 [報告書](https://github.com/marutyan/paperapp/blob/main/evals/gemma4-opt-20261207/report.md) |
| [llama.cpp UD-IQ4_XS・8並列・KV q4_0・MTP 2トークン](../conf/server/gemma4_26b_a4b_it/llamacpp_iq4xs_np8_q4_mtp2.yaml) | 候補 | `llamacpp-20261207` | `gemma4-26b-a4b-it-ud-iq4_xs` | `--n-gpu-layers 999 --flash-attn on --parallel 8 --kv-unified --ctx-size 81920 --cache-type-k q4_0 --cache-type-v q4_0 --cache-reuse 256 --reasoning off --spec-type draft-mtp --model-draft mtp-gemma-4-26B-A4B-it-Q8_0.gguf --spec-draft-n-max 2` | 2026-12-07 | p50 4.77〜5.12秒で最短だが、40件ベンチは 22.3〜22.8秒で本番設定に及ばず次点。accuracy-set-v1 は 447/460（critical 4）。MXFP4 と MTP の組み合わせは VRAM 不足で起動しなかった。 [報告書](https://github.com/marutyan/paperapp/blob/main/evals/gemma4-opt-20261207/report.md) |
| [llama.cpp MXFP4・コード向け1並列・文脈80K](../conf/server/gemma4_26b_a4b_it/llamacpp_mxfp4_code_np1.yaml) | 候補 | `llamacpp-20261207` | `gemma4-26b-a4b-it-mxfp4` | `--n-gpu-layers 999 --flash-attn on --parallel 1 --ctx-size 81920 --cache-type-k q4_0 --cache-type-v q4_0 --cache-reuse 256 --alias local` | 2026-12-19 | ハーネスの接続確認のために置いた初期設定。最適化はしていない。 — |
| [llama.cpp MXFP4・GPU1(RTX 8000)・16並列・KV q4_0](../conf/server/gemma4_26b_a4b_it/llamacpp_mxfp4_gpu1_np16.yaml) | 候補 | `llamacpp-master` | `gemma4-26b-a4b-it-mxfp4` | `--n-gpu-layers 999 --flash-attn on --parallel 16 --kv-unified --ctx-size 81920 --cache-type-k q4_0 --cache-type-v q4_0 --cache-reuse 256 --reasoning off --alias local` | 2026-12-19 | paperapp/paperbot を RTX 8000 へ集約し、RTX 5080 をコーディング用に空ける案（パターン B2）の計測用設定。 — |
| [llama.cpp UD-IQ4_XS・8並列・KV q8_0（旧本番）](../conf/server/gemma4_26b_a4b_it/llamacpp_iq4xs_np8_q8.yaml) | 旧本番 | `llamacpp-20261207` | `gemma4-26b-a4b-it-ud-iq4_xs` | `--n-gpu-layers 999 --flash-attn on --parallel 8 --kv-unified --ctx-size 98304 --cache-type-k q8_0 --cache-type-v q8_0 --reasoning off` | 2026-11-14 | 2026-12-07 の報告書の newbin-base。40件ベンチ 28.1秒、accuracy-set-v1 は 445/460 相当（critical 4）。 [報告書](https://github.com/marutyan/paperapp/blob/main/evals/gemma4-opt-20261207/report.md) |
| [PolyStrata UD-IQ4_XS・MTP・KV int8](../conf/server/gemma4_26b_a4b_it/polystrata_iq4xs.yaml) | 不採用 | `polystrata` | `gemma4-26b-a4b-it-ud-iq4_xs` | `--config strata-gemma4-iq4xs.json --kv int8 --batch 8` | 2026-12-07 | 単発は 70.8秒・142.9 tok/s・38/40 成功（文法制約が無く JSON が崩れる）。同時実行4では rms_norm: invalid argument でクラッシュを繰り返し完走できなかった。 [報告書](https://github.com/marutyan/paperapp/blob/main/evals/gemma4-opt-20261207/report.md) |
| [基準（5080 1枚、高速化なし）](../conf/server/generic/baseline_gpu0.yaml) | 基準 | `llamacpp-20261207` | どれでも | `--n-gpu-layers 999 --flash-attn on --ctx-size 36864 --parallel 4 --kv-unified` | 2026-12-19 | LocalBench で比較の基準として置いた設定。 — |
| [2枚に層を分割（5080 + RTX 8000）](../conf/server/generic/two_gpu_layer_split.yaml) | 基準 | `llamacpp-master` | どれでも | `--n-gpu-layers 999 --flash-attn on --ctx-size 36864 --parallel 4 --kv-unified --split-mode layer --tensor-split 16,48` | 2026-12-19 | 未計測。48GB の RTX 8000 を足して大きいモデルを GPU に載せる構成の基準。 — |
| [GLM-5.3-Flash 非検閲IQ2_XXS・2GPU(B2)・MoE 36層CPU・Cache 4GB](../conf/server/glm_5_3_flash/glm53_flash_iq2xxs_b2_ncmoe36_cache4g.yaml) | 候補 | `llamacpp-20261219` | `glm-5.3-flash-abliterated-ud-iq2-xxs` | `--n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --threads 12 --batch-size 2048 --ubatch-size 512 --load-mode mmap --parallel 1 --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --split-mode layer --tensor-split 16,28 --n-cpu-moe 36 --moe-cache-mib 4096` | 2026-12-20 | スイープ glm_5_3_flash（role=coding_b2）で上位選定。プローブ実測 decode 9.62 tok/s / prefill 144.99 tok/s / VRAM {'0': 6004, '1': 26360} MiB。フル計測: 4k decode 9.9 / 32k 11.1 tok/s、Claude Code 318.0s・Codex 125.4s 両合格（MoE 36層CPUオフロードのため低速）。 — |
| [GLM-5.3-Flash 非検閲IQ2_XXS・コード向け1並列・文脈80K](../conf/server/glm_5_3_flash/glm53_flash_iq2xxs_code_np1.yaml) | 候補 | `llamacpp-20261219` | `glm-5.3-flash-abliterated-ud-iq2-xxs` | `--n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --threads 12 --batch-size 2048 --ubatch-size 512 --load-mode mmap --parallel 1 --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --split-mode layer --tensor-split 16,44 --moe-cache-fit` | 2026-12-20 | 未検証（GPU で起動と接続確認をしていない）。元設定 glm53-flash-iq2xxs-unified-moefit-np4（4k decode 27.7 tok/s、CC・CX 両合格、実測 VRAM G0 15166 / G1 35638 MiB）から parallel 4→1・kv-unified 削除（ctx-size 81920・KV q8_0・tensor-split 16,44・moe-cache-fit は維持）。見積VRAM = 実測 + ΔKV(共有81920→単一81920: 0 MiB) + Δスロット(4→1: −156〜−356 MiB 想定、ただし moe-cache-fit が空きVRAMへMoEキャッシュを再配分しうるため上限は実測と同等) ≤ G0 15166 MiB（上限 16303 MiB、余裕 ≥1137 MiB）・G1 35638 MiB（上限 49152 MiB、余裕 ≥13514 MiB）、計 ≤50804 MiB。GPU0 余裕が約 1.1 GiB のため実機起動時に逼迫する場合は tensor-split 15,45 または KV q4_0 へ調整する。 — |
| [GLM-5.3-Flash 非検閲IQ2_XXS・2GPU統合・moe-cache-fit・KV q8_0](../conf/server/glm_5_3_flash/glm53_flash_iq2xxs_unified_moefit_np4.yaml) | 候補 | `llamacpp-20261219` | `glm-5.3-flash-abliterated-ud-iq2-xxs` | `--n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --threads 12 --batch-size 2048 --ubatch-size 512 --load-mode mmap --parallel 4 --kv-unified --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --split-mode layer --tensor-split 16,44 --moe-cache-fit` | 2026-12-20 | スイープ glm_5_3_flash（role=unified）で上位選定。プローブ実測 decode 23.56 tok/s / prefill 145.81 tok/s / VRAM {'0': 15166, '1': 35638} MiB。フル計測: 4k decode 27.7 / 32k 27.2 / c4 7.2 tok/s、Claude Code 261.2s・Codex 107.6s 両合格。 — |
| [Muse Glimmer 1.5 STQ-3.00bpw・Basalt main（9b548604ea）・RTX 5080 単体・128K](../conf/server/muse_glimmer_1_5_30b/muse15_basalt_main_stq300_gpu0_128k.yaml) | 候補 | `basalt-main-20261226` | `muse-glimmer-1.5-30b-basalt-stq300` | `--gpu 0 --kv int8 --max-context 131072 --spec 16 --vision dynamic --vram-reserve-mib 300 --reasoning-budget-tokens 20000 --alias local` | 2026-12-26 | LocalOps での実測。RTX 5080 単体で VRAM 14,020 MiB。video_prob は pp 4,315.4 / tg 255.2 tok/s（acc 31.5%）、coding_greedy は pp 4,421.2 / tg 240.8 tok/s（acc 27.8%）。basalt-bench struct は 1,006.1 tok/s。coding_ttl_lru 7/7 OK、vision_color OK、tool_multi OK。別条件で max-running 2 の合計は 253.40 tok/s（+35.3%）。token_embd をホストに置くと文脈長 194,560 で 13,298 MiB、速度低下は 1% 以内。v0.11.0 比で prefill +58%、decode +5.6〜41.8%、最大文脈長は 194K から 273K に拡大。 — |
| [Muse Glimmer 1.5 STQ-3.00bpw・Basalt v0.11.0・RTX 5080 単体・128K](../conf/server/muse_glimmer_1_5_30b/muse15_basalt_stq300_gpu0_128k.yaml) | 候補 | `basalt-v0.11.0` | `muse-glimmer-1.5-30b-basalt-stq300` | `--gpu 0 --kv int8 --max-context 131072 --spec 16 --vision dynamic --vram-reserve-mib 300 --reasoning-budget-tokens 20000 --alias local` | 2026-12-26 | LocalOps での実測。RTX 5080 単体で VRAM 13,714 MiB。動画 235.9 tok/s（acc 32.6%）、コード greedy 219.8 tok/s（acc 27.9%）、Prefill 2,642〜2,729 tok/s。coding_ttl_lru 7/7 OK、video_pr_curve_full 24K tok ast=True Scene=True 5/5、vision_color OK、tool_multi OK。 — |
| [Muse Glimmer 1.5 STQ-3.50bpw・Basalt main（9b548604ea）・RTX 5080 単体・128K](../conf/server/muse_glimmer_1_5_30b/muse15_basalt_stq350_gpu0_128k_auto.yaml) | 候補 | `basalt-main-20261226` | `muse-glimmer-1.5-30b-basalt-stq350` | `--gpu 0 --kv int8 --kv-resident auto --max-context 131072 --spec 16 --vision dynamic --vram-reserve-mib 300 --reasoning-budget-tokens 20000 --alias local` | 2026-12-26 | LocalOps での実測。RTX 5080 単体で VRAM 14,780 MiB。pp 4,301〜4,417 / tg 195.8〜219.5 tok/s。重みの KLD は 0.0353。 — |
| [Muse Glimmer 1.5 INT4・GPU1(B1)・KV q8_0・DFlash2](../conf/server/muse_glimmer_1_5_30b/muse15_int4_b1_gpu1_kvq8_dflash.yaml) | 候補 | `llamacpp-20261219` | `muse-glimmer-1.5-30b-int4-q4k` | `--n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --parallel 1 --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --spec-type draft-dflash --model-draft dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --spec-draft-n-max 15 --n-gpu-layers-draft 999` | 2026-12-20 | スイープ muse_glimmer_1_5_int4（role=coding_b1）で上位選定。プローブ実測 decode 202.19 tok/s / prefill 824.43 tok/s / VRAM {'0': 2, '1': 17590} MiB。 — |
| [Muse Glimmer 1.5 INT4・GPU1(B1)・KV q8_0・DFlash2（確率的な下書き）](../conf/server/muse_glimmer_1_5_30b/muse15_int4_b1_gpu1_kvq8_dflash_prob.yaml) | 候補 | `llamacpp-20261224` | `muse-glimmer-1.5-30b-int4-q4k` | `--n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --parallel 1 --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --spec-type draft-dflash --model-draft dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --spec-draft-n-max 15 --spec-draft-sampling probabilistic --n-gpu-layers-draft 999` | 2026-12-25 | 実作業の会話12要求×3 seed（出力の上限8192、温度1.0）で生成 67.9〜71.2 tok/s。同じ要求で、先読み15・p-min 0.5 は 53.4〜61.4、先読み2 は 50.8〜52.5。投機なしは別の計測（20要求×1 seed、上限1024）で 29.7。入力は約 760 tok/s。ubatch 1024 と 2048 は入力が約2%速いだけなので既定の512のまま。VRAM は起動直後で 17590 MiB。 — |
| [Muse Glimmer 1.5 INT4・2GPU(B2)・KV q4_0・DFlash2](../conf/server/muse_glimmer_1_5_30b/muse15_int4_b2_kvq4_dflash.yaml) | 候補 | `llamacpp-20261219` | `muse-glimmer-1.5-30b-int4-q4k` | `--n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --parallel 1 --ctx-size 81920 --cache-type-k q4_0 --cache-type-v q4_0 --split-mode layer --tensor-split 16,28 --spec-type draft-dflash --model-draft dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --spec-draft-n-max 15 --n-gpu-layers-draft 999` | 2026-12-20 | スイープ muse_glimmer_1_5_int4（role=coding_b2）で上位選定。プローブ実測 decode 269.64 tok/s / prefill 1226.74 tok/s / VRAM {'0': 7364, '1': 11672} MiB。 — |
| [Muse Glimmer 1.5 INT4・2GPU(B2)・KV q8_0・DFlash2・非検閲LoRA](../conf/server/muse_glimmer_1_5_30b/muse15_int4_b2_kvq8_dflash_lora.yaml) | 候補 | `llamacpp-20261219` | `muse-glimmer-1.5-30b-int4-q4k` | `--n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --parallel 1 --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --split-mode layer --tensor-split 16,28 --spec-type draft-dflash --model-draft dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --spec-draft-n-max 15 --n-gpu-layers-draft 999 --lora Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf` | 2026-12-20 | スイープ muse_glimmer_1_5_int4（role=coding_b2_unc）で上位選定。プローブ実測 decode 253.27 tok/s / prefill 1204.71 tok/s / VRAM {'0': 7636, '1': 11868} MiB。 — |
| [Muse Glimmer 1.5 INT4・2GPU統合・4並列・KV q8_0・DFlash2](../conf/server/muse_glimmer_1_5_30b/muse15_int4_unified_kvq8_dflash_np4.yaml) | 候補 | `llamacpp-20261219` | `muse-glimmer-1.5-30b-int4-q4k` | `--n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --parallel 4 --kv-unified --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --split-mode layer --tensor-split 16,32 --spec-type draft-dflash --model-draft dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --spec-draft-n-max 15 --n-gpu-layers-draft 999` | 2026-12-20 | スイープ muse_glimmer_1_5_int4（role=unified）で上位選定。プローブ実測 decode 244.5 tok/s / prefill 1151.39 tok/s / VRAM {'0': 6754, '1': 12920} MiB。 — |
| [Muse Glimmer 1.5 UD-IQ4_XS・GPU1(B1)・KV q8_0・DFlash2（確率的な下書き）](../conf/server/muse_glimmer_1_5_30b/muse15_iq4xs_b1_gpu1_kvq8_dflash_prob.yaml) | 候補 | `llamacpp-20261224` | `muse-glimmer-1.5-30b-ud-iq4xs` | `--n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --parallel 1 --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --spec-type draft-dflash --model-draft dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --spec-draft-n-max 15 --spec-draft-sampling probabilistic --n-gpu-layers-draft 999` | — |  — |
| [Muse Glimmer 1.5 非検閲Q6_K・GPU1(B1)・KV q8_0・DFlash2](../conf/server/muse_glimmer_1_5_30b/muse15_q6k_b1_gpu1_kvq8_dflash.yaml) | 候補 | `llamacpp-20261219` | `muse-glimmer-1.5-30b-uncensored-q6k` | `--n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --parallel 1 --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --spec-type draft-dflash --model-draft dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --spec-draft-n-max 15 --n-gpu-layers-draft 999` | 2026-12-20 | スイープ muse_glimmer_1_5_q6k（role=coding_b1）で上位選定。プローブ実測 decode 203.48 tok/s / prefill 790.97 tok/s / VRAM {'0': 2, '1': 24108} MiB。 — |
| [Muse Glimmer 1.5 非検閲Q6_K・2GPU(B2)・KV q8_0・DFlash2](../conf/server/muse_glimmer_1_5_30b/muse15_q6k_b2_kvq8_dflash.yaml) | 候補 | `llamacpp-20261219` | `muse-glimmer-1.5-30b-uncensored-q6k` | `--n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --parallel 1 --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --split-mode layer --tensor-split 16,28 --spec-type draft-dflash --model-draft dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --spec-draft-n-max 15 --n-gpu-layers-draft 999` | 2026-12-20 | スイープ muse_glimmer_1_5_q6k（role=coding_b2）で上位選定。プローブ実測 decode 249.84 tok/s / prefill 1147.3 tok/s / VRAM {'0': 9852, '1': 15984} MiB。 — |
| [Muse Glimmer 1.5 非検閲Q6_K・2GPU統合・4並列・KV q8_0・DFlash2](../conf/server/muse_glimmer_1_5_30b/muse15_q6k_unified_kvq8_dflash_np4.yaml) | 候補 | `llamacpp-20261219` | `muse-glimmer-1.5-30b-uncensored-q6k` | `--n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --parallel 4 --kv-unified --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --split-mode layer --tensor-split 16,32 --spec-type draft-dflash --model-draft dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --spec-draft-n-max 15 --n-gpu-layers-draft 999` | 2026-12-20 | スイープ muse_glimmer_1_5_q6k（role=unified）で上位選定。プローブ実測 decode 238.24 tok/s / prefill 1083.77 tok/s / VRAM {'0': 8896, '1': 17296} MiB。 — |
| [Muse Glimmer 1.5 Q8_0・GPU1(B1)・KV q8_0・DFlash2（確率的な下書き）](../conf/server/muse_glimmer_1_5_30b/muse15_q8_b1_gpu1_kvq8_dflash_prob.yaml) | 候補 | `llamacpp-20261224` | `muse-glimmer-1.5-30b-q8` | `--n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --parallel 1 --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --spec-type draft-dflash --model-draft dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --spec-draft-n-max 15 --spec-draft-sampling probabilistic --n-gpu-layers-draft 999` | 2026-12-25 | 実作業の会話12要求×3 seed（出力の上限8192、温度1.0）で生成 49.8〜53.3 tok/s、入力は約 825 tok/s。同じ要求の INT4 は 生成 67.9〜71.2、入力約 760。生成量を1要求500トークンにそろえた合計は 193〜200秒で、INT4 の 171〜175秒より約14%長い。先読みの本数などは INT4 で決めた値のままで、Q8_0 では調べていない。VRAM は起動後で 30320 MiB。 — |
| [Mistral 5 Flash 422B 非検閲IQ2_XXS・2GPU統合・moe-cache-fit・KV q8_0](../conf/server/nemochonk_flash_422b_a24b/nemo_flash_422b_unified_moefit_np4.yaml) | 候補 | `llamacpp-20261219` | `nemochonk-flash-422b-a24b-uncensored-iq2-xxs` | `--n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --threads 12 --batch-size 2048 --ubatch-size 512 --load-mode mmap --parallel 4 --kv-unified --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --split-mode layer --tensor-split 16,44 --moe-cache-fit` | 2026-12-20 | スイープ nemochonk_flash_422b（role=unified）で上位選定。プローブ実測 decode 17.75 tok/s / prefill 140.87 tok/s / VRAM {'0': 14786, '1': 35200} MiB。フル計測: 4k decode 20.2 / 32k 15.7 / c4 7.0 tok/s。ハーネスは Claude Code / Codex とも 600 秒上限で不合格。 — |
| [Mistral 5 Nano 非検閲MXFP4・2GPU(B2)・MoE 24層CPU・KV q8_0](../conf/server/nemochonk_nano_95b_a7b/nemo_nano_b2_ncmoe24_kvq8.yaml) | 候補 | `llamacpp-20261219` | `nemochonk-nano-95b-a7b-uncensored-mxfp4-moe` | `--n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --threads 12 --batch-size 2048 --ubatch-size 512 --parallel 1 --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --split-mode layer --tensor-split 16,28 --n-cpu-moe 24 --moe-cache-mib 4096` | 2026-12-20 | スイープ nemochonk_nano_95b（role=coding_b2）で上位選定。プローブ実測 decode 36.18 tok/s / prefill 458.74 tok/s / VRAM {'0': 4496, '1': 24448} MiB。フル計測: 4k decode 37.5 / 32k 38.5 tok/s。ハーネス不合格（Codex は内蔵 Jinja テンプレートが非対応ロールで invalid_request_error、Claude Code はツール呼び出しを本文 JSON 出力し編集未完了）。 — |
| [Mistral 5 Nano 非検閲MXFP4・2GPU統合・4並列・KV q8_0・投機なし](../conf/server/nemochonk_nano_95b_a7b/nemo_nano_unified_kvq8_nospec_np4.yaml) | 候補 | `llamacpp-20261219` | `nemochonk-nano-95b-a7b-uncensored-mxfp4-moe` | `--n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --threads 12 --batch-size 2048 --ubatch-size 512 --parallel 4 --kv-unified --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --split-mode layer --tensor-split 16,44` | 2026-12-20 | スイープ nemochonk_nano_95b（role=unified）で上位選定。プローブ実測 decode 67.37 tok/s / prefill 1441.38 tok/s / VRAM {'0': 13540, '1': 38932} MiB。フル計測: 4k decode 67.3 / 32k 59.7 / c4 55.0 tok/s。ハーネス不合格（Codex は内蔵 Jinja テンプレートが非対応ロールで invalid_request_error、Claude Code はツール呼び出しを本文 JSON 出力し編集未完了）。 — |
| [Cascade-3 30B Q4_K_M・GPU1(B1)・KV q8_0](../conf/server/nemotron_cascade_3_30b_a3b/cascade3_30b_b1_gpu1_kvq8.yaml) | 候補 | `llamacpp-20261219` | `nemotron-cascade-3-30b-a3b-q4km` | `--n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --parallel 1 --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0` | 2026-12-20 | スイープ nemotron_cascade_3_30b（role=coding_b1）で上位選定。プローブ実測 decode 142.31 tok/s / prefill 3078.94 tok/s / VRAM {'0': 2, '1': 23840} MiB。 — |
| [Cascade-3 30B Q4_K_M・2GPU(B2)・KV q8_0](../conf/server/nemotron_cascade_3_30b_a3b/cascade3_30b_b2_kvq8.yaml) | 候補 | `llamacpp-20261219` | `nemotron-cascade-3-30b-a3b-q4km` | `--n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --parallel 1 --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --split-mode layer --tensor-split 16,28` | 2026-12-20 | スイープ nemotron_cascade_3_30b（role=coding_b2）で上位選定。プローブ実測 decode 166.84 tok/s / prefill 4570.4 tok/s / VRAM {'0': 8912, '1': 15948} MiB。 — |
| [Cascade-3 30B Q4_K_M・2GPU統合・4並列・KV q8_0](../conf/server/nemotron_cascade_3_30b_a3b/cascade3_30b_unified_kvq8_np4.yaml) | 候補 | `llamacpp-20261219` | `nemotron-cascade-3-30b-a3b-q4km` | `--n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --parallel 4 --kv-unified --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --split-mode layer --tensor-split 16,32` | 2026-12-20 | スイープ nemotron_cascade_3_30b（role=unified）で上位選定。プローブ実測 decode 162.47 tok/s / prefill 4418.76 tok/s / VRAM {'0': 8884, '1': 16132} MiB。 — |
| [Qwen3.8FN 非検閲IQ3_S・コード向け1並列・文脈80K](../conf/server/qwen38_flash_next/qwen38fn_iq3s_code_np1.yaml) | 候補 | `llamacpp-20261219` | `qwen38-flash-next-gsq-rco-abliterated-iq3s` | `--n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --threads 12 --batch-size 2048 --ubatch-size 1024 --parallel 1 --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --split-mode layer --tensor-split 20,44 --n-cpu-moe 10 --moe-cache-mib 6144 --spec-type draft-mtp --model-draft mtp-Qwen3.8-Flash-Next-Q8_0.gguf --spec-draft-n-max 2 --n-gpu-layers-draft 999` | 2026-12-20 | 未検証（GPU で起動と接続確認をしていない）。元設定 qwen38fn-iq3s-u-nc10-c6g-ts2044（4k decode 91.4 tok/s、CX 合格・CC 不合格、実測 VRAM G0 14656 / G1 42468 MiB）から parallel 4→1・kv-unified 削除（ctx-size 81920・KV q8_0・n-cpu-moe 10・moe-cache-mib 6144・tensor-split 20,44 は維持）。見積VRAM = 実測 + ΔKV(共有81920→単一81920: 0 MiB) + Δスロット(4→1: 30B〜35B実測傾向 −156〜−356 MiB、20:44配分で G0≈−49〜−111 / G1≈−107〜−245 MiB) ≈ G0 14545〜14656 MiB（上限 16303 MiB、余裕 ≥1647 MiB）・G1 42223〜42468 MiB（上限 49152 MiB、余裕 ≥6684 MiB）、計 56768〜57124 MiB。元設定では CC が不合格のため CC・ManimBench 利用前に再検証が必要。 — |
| [Qwen3.8FN 非検閲IQ3_S・2GPU統合・MoE 10層CPU・Cache 6GB・ts 20,44・MTP](../conf/server/qwen38_flash_next/qwen38fn_iq3s_u_nc10_c6g_ts2044.yaml) | 候補 | `llamacpp-20261219` | `qwen38-flash-next-gsq-rco-abliterated-iq3s` | `--n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --threads 12 --batch-size 2048 --ubatch-size 1024 --parallel 4 --kv-unified --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --split-mode layer --spec-type draft-mtp --model-draft mtp-Qwen3.8-Flash-Next-Q8_0.gguf --spec-draft-n-max 2 --n-gpu-layers-draft 999 --tensor-split 20,44 --n-cpu-moe 10 --moe-cache-mib 6144` | 2026-12-20 | スイープ qwen38_flash_next_iq3s_opt（role=unified_opt）で上位選定。プローブ実測 decode 92.59 tok/s / prefill 1171.94 tok/s / VRAM {'0': 14656, '1': 42468} MiB。 — |
| [Qwen3.8FN 非検閲IQ3_S・2GPU統合・MoE 12層CPU・4並列・KV q8_0・MTP](../conf/server/qwen38_flash_next/qwen38fn_iq3s_unified_ncmoe12_kvq8_mtp2_np4.yaml) | 候補 | `llamacpp-20261219` | `qwen38-flash-next-gsq-rco-abliterated-iq3s` | `--n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --threads 12 --batch-size 2048 --ubatch-size 1024 --parallel 4 --kv-unified --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --split-mode layer --tensor-split 16,44 --n-cpu-moe 12 --moe-cache-mib 4096 --spec-type draft-mtp --model-draft mtp-Qwen3.8-Flash-Next-Q8_0.gguf --spec-draft-n-max 2 --n-gpu-layers-draft 999` | 2026-12-20 | スイープ qwen38_flash_next_iq3s（role=unified）で上位選定。プローブ実測 decode 80.31 tok/s / prefill 976.5 tok/s / VRAM {'0': 8614, '1': 44762} MiB。 — |
| [llama.cpp MoE 42層を CPU・8並列](../conf/server/qwen38_flash_next/llamacpp_ncmoe42_np8.yaml) | 旧本番 | `llamacpp-next` | `qwen38-flash-next-ud-iq4_xs` | `--n-gpu-layers 99 --n-cpu-moe 42 --fit off --ctx-size 8192 --parallel 8 --batch-size 2048 --ubatch-size 2048 --flash-attn on` | 2026-09-04 | 生成はメモリ帯域が律速で約 24 tok/s。同時実行 1→4 本で 1.49 倍、スレッド増は逆効果。文脈を 8192 に削って空いた VRAM へ MoE 層を移し +5%。 [報告書](https://github.com/marutyan/paperapp/blob/main/CONTEXT.md) |
| [Qwen4-35B 非検閲UD-Q4_K_XL・GPU1(B1)・KV q8_0・DFlash2](../conf/server/qwen4_35b_a3b/qwen4_q4kxl_b1_gpu1_kvq8_dflash2.yaml) | 候補 | `llamacpp-20261219` | `qwen4-35b-a3b-abliterated-ud-q4k-xl` | `--n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --threads 12 --parallel 1 --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --spec-type draft-dflash2 --model-draft dflash-Qwen4-35B-A3B-Q8_0.gguf --spec-draft-n-max 15 --n-gpu-layers-draft 999` | 2026-12-20 | スイープ qwen4_35b_a3b（role=coding_b1）で上位選定。プローブ実測 decode 50.91 tok/s / prefill 2329.41 tok/s / VRAM {'0': 2, '1': 25082} MiB。 — |
| [Qwen4-35B 非検閲UD-Q4_K_XL・GPU1(B1)・KV q8_0・MTP(n=2)](../conf/server/qwen4_35b_a3b/qwen4_q4kxl_b1_gpu1_kvq8_mtp2.yaml) | 候補 | `llamacpp-20261219` | `qwen4-35b-a3b-abliterated-ud-q4k-xl` | `--n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --threads 12 --parallel 1 --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --spec-type draft-mtp --model-draft mtp-Qwen4-35B-A3B-Q8_0.gguf --spec-draft-n-max 2 --n-gpu-layers-draft 999` | 2026-12-20 | DFlash2 は長文脈で失速するため、GPU1 単独(B1)でも MTP(n=2) で再検証する候補。 — |
| [Qwen4-35B 非検閲UD-Q4_K_XL・GPU1(B1)・KV q8_0・MTP(n=2・確率的な下書き)](../conf/server/qwen4_35b_a3b/qwen4_q4kxl_b1_gpu1_kvq8_mtp2_prob.yaml) | 候補 | `llamacpp-20261224` | `qwen4-35b-a3b-abliterated-ud-q4k-xl` | `--n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --threads 12 --parallel 1 --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --spec-type draft-mtp --model-draft mtp-Qwen4-35B-A3B-Q8_0.gguf --spec-draft-n-max 2 --spec-draft-sampling probabilistic --n-gpu-layers-draft 999` | 2026-12-25 | 実作業の会話12要求×3 seed（出力の上限8192、温度1.0）で生成 119.7〜125.1 tok/s。同じ要求で、確率的でない先読み2 は 112.3〜116.9、先読み3 は 108.4〜122.9。確率的な先読み3 は 122.3〜124.1 で同等のため、先読みが小さい2を選んだ。投機なしは別の計測 （20要求×1 seed、上限1024）で 82.5。入力は約 2000 tok/s。VRAM は起動直後で 26600 MiB。 — |
| [Qwen4-35B 非検閲UD-Q4_K_XL・2GPU(B2)・KV q8_0・MTP(n=2)](../conf/server/qwen4_35b_a3b/qwen4_q4kxl_b2_kvq8_mtp2.yaml) | 候補 | `llamacpp-20261219` | `qwen4-35b-a3b-abliterated-ud-q4k-xl` | `--n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --threads 12 --parallel 1 --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --split-mode layer --tensor-split 16,28 --spec-type draft-mtp --model-draft mtp-Qwen4-35B-A3B-Q8_0.gguf --spec-draft-n-max 2 --n-gpu-layers-draft 999` | 2026-12-20 | スイープ qwen4_35b_a3b（role=coding_b2）で上位選定。プローブ実測 decode 156.97 tok/s / prefill 3292.83 tok/s / VRAM {'0': 9382, '1': 18326} MiB。 — |
| [Qwen4-35B 非検閲UD-Q4_K_XL・2GPU統合・4並列・KV q8_0・DFlash2・日本語補正LoRA](../conf/server/qwen4_35b_a3b/qwen4_q4kxl_unified_kvq8_dflash2_ja_lora_np4.yaml) | 候補 | `llamacpp-20261219` | `qwen4-35b-a3b-abliterated-ud-q4k-xl` | `--n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --threads 12 --parallel 4 --kv-unified --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --split-mode layer --tensor-split 16,32 --spec-type draft-dflash2 --model-draft dflash-Qwen4-35B-A3B-Q8_0.gguf --spec-draft-n-max 15 --n-gpu-layers-draft 999 --lora qwen4-35b-a3b-multilingual-fix.gguf` | 2026-12-20 | スイープ qwen4_35b_a3b（role=unified_ja）で上位選定。プローブ実測 decode 60.42 tok/s / prefill 3155.27 tok/s / VRAM {'0': 8604, '1': 18132} MiB。 — |
| [Qwen4-35B 非検閲UD-Q4_K_XL・2GPU統合・4並列・KV q8_0・MTP(n=2)](../conf/server/qwen4_35b_a3b/qwen4_q4kxl_unified_kvq8_mtp2_np4.yaml) | 候補 | `llamacpp-20261219` | `qwen4-35b-a3b-abliterated-ud-q4k-xl` | `--n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --threads 12 --parallel 4 --kv-unified --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --split-mode layer --tensor-split 16,32 --spec-type draft-mtp --model-draft mtp-Qwen4-35B-A3B-Q8_0.gguf --spec-draft-n-max 2 --n-gpu-layers-draft 999` | 2026-12-20 | スイープ qwen4_35b_a3b（role=unified）で上位選定。プローブ実測 decode 154.59 tok/s / prefill 3122.72 tok/s / VRAM {'0': 8324, '1': 19586} MiB。 — |
| [SelfForge-35B gen4 Q4_K_M・2GPU(B2)・KV q8_0・MTP(n=2)](../conf/server/qwen4_35b_a3b/selfforge_35b_b2_kvq8_mtp2.yaml) | 候補 | `llamacpp-20261219` | `selfforge-35b-gen4-q4km` | `--n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --parallel 1 --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --split-mode layer --tensor-split 16,28 --spec-type draft-mtp --model-draft mtp-Qwen4-35B-A3B-Q8_0.gguf --spec-draft-n-max 2 --n-gpu-layers-draft 999` | 2026-12-20 | スイープ selfforge_35b（role=coding_b2）で上位選定。プローブ実測 decode 169.08 tok/s / prefill 3279.34 tok/s / VRAM {'0': 9076, '1': 16026} MiB。 — |
| [SelfForge-35B gen4 Q4_K_M・2GPU統合・4並列・KV q8_0・MTP(n=2)](../conf/server/qwen4_35b_a3b/selfforge_35b_unified_kvq8_mtp2_np4.yaml) | 候補 | `llamacpp-20261219` | `selfforge-35b-gen4-q4km` | `--n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --parallel 4 --kv-unified --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --split-mode layer --tensor-split 16,32 --spec-type draft-mtp --model-draft mtp-Qwen4-35B-A3B-Q8_0.gguf --spec-draft-n-max 2 --n-gpu-layers-draft 999` | 2026-12-20 | スイープ selfforge_35b（role=unified）で上位選定。プローブ実測 decode 167.78 tok/s / prefill 3163.2 tok/s / VRAM {'0': 8132, '1': 17190} MiB。 — |
| [Swift-Qwen4 非検閲IQ3_S・GPU1(B1)・KV q8_0・MTP(n=2)](../conf/server/qwen4_35b_a3b/swift_qwen4_iq3s_b1_gpu1_kvq8_mtp2.yaml) | 候補 | `llamacpp-20261219` | `swift-qwen4-35b-a3b-heretic-iq3s` | `--n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --parallel 1 --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --spec-type draft-mtp --model-draft mtp-Qwen4-35B-A3B-Q8_0.gguf --spec-draft-n-max 2 --n-gpu-layers-draft 999` | 2026-12-20 | スイープ swift_qwen4_heretic（role=coding_b1）で上位選定。プローブ実測 decode 137.83 tok/s / prefill 1979.4 tok/s / VRAM {'0': 2, '1': 18164} MiB。 — |
| [Swift-Qwen4 非検閲IQ3_S・2GPU(B2)・KV q8_0・MTP(n=2)](../conf/server/qwen4_35b_a3b/swift_qwen4_iq3s_b2_kvq8_mtp2.yaml) | 候補 | `llamacpp-20261219` | `swift-qwen4-35b-a3b-heretic-iq3s` | `--n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --parallel 1 --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --split-mode layer --tensor-split 16,28 --spec-type draft-mtp --model-draft mtp-Qwen4-35B-A3B-Q8_0.gguf --spec-draft-n-max 2 --n-gpu-layers-draft 999` | 2026-12-20 | スイープ swift_qwen4_heretic（role=coding_b2）で上位選定。プローブ実測 decode 157.99 tok/s / prefill 2900.78 tok/s / VRAM {'0': 6488, '1': 12796} MiB。 — |
| [Swift-Qwen4 非検閲IQ3_S・2GPU統合・4並列・KV q8_0・MTP(n=2)](../conf/server/qwen4_35b_a3b/swift_qwen4_iq3s_unified_kvq8_mtp2_np4.yaml) | 候補 | `llamacpp-20261219` | `swift-qwen4-35b-a3b-heretic-iq3s` | `--n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --parallel 4 --kv-unified --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --split-mode layer --tensor-split 16,32 --spec-type draft-mtp --model-draft mtp-Qwen4-35B-A3B-Q8_0.gguf --spec-draft-n-max 2 --n-gpu-layers-draft 999` | 2026-12-20 | スイープ swift_qwen4_heretic（role=unified）で上位選定。プローブ実測 decode 150.58 tok/s / prefill 2756.04 tok/s / VRAM {'0': 5720, '1': 13764} MiB。 — |
| [YASAKANI compact-12gb・先読み(DFlash2)あり](../conf/server/qwen4_35b_a3b/yasakani_compact_12gb.yaml) | 不採用 | `yasakani-v0.7.0` | `qwen4-35b-a3b-yasakani-compact-12gb` | `--max-ctx 65536 --draft on --ple-mode q4_pinned` | 2026-12-07 | 制約なしの単発生成は 422.0 tok/s と速いが、json_schema 制約時は Python 側の文法マスク計算で CPU 97.9% となり 実効 76.6 tok/s。並列は 1 固定で、40件ベンチは 381.1秒（約13倍遅い）。accuracy-set-v1 は 429/460（critical 11）。16GB 向けの balanced-16gb-v2 は RTX 5080 で OOM。 emma:/home/emma/PrivateDev/paperapp/evals/yasakani-20261207/report.md（未 commit） |

</details>

<details><summary>重みの一覧（22 件）</summary>

| 重み ID | 元モデル | 配布元 | 量子化 | サイズ | 置き場 | タグ | sha256 |
|---|---|---|---|---|---|---|---|
| `deepseek-v4.1-flash-1214-uncensored-gsq-rco-iq2-xxs` | DeepSeek-V4.1-Flash-1214 | [AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF) | GSQ-RCO-IQ2_XXS-Engram-Q3_K | 222.9 GB | ローカル | `非検閲` | `6dc8ea53ac8d` |
| `devstral-2-123b-ud-iq3-xxs` | Devstral 2 123B | [unsloth/Devstral-2-123B-Instruct-2512-GGUF](https://huggingface.co/unsloth/Devstral-2-123B-Instruct-2512-GGUF) | UD-IQ3_XXS | 49.0 GB | ローカル | — | `ef572cb3804c` |
| `gemma4-26b-a4b-it-mxfp4` | Gemma 4 26B-A4B-it | 不明 | MXFP4 | 14.0 GB | ローカル | — | `cdd9779e9d9d` |
| `gemma4-26b-a4b-it-ud-iq4_xs` | Gemma 4 26B-A4B-it | [unsloth/gemma-4-26B-A4B-it-GGUF](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF) | UD-IQ4_XS | 13.6 GB | ローカル | — | `babd1e389d38` |
| `gemma4-26b-a4b-it-ud-q4_k_xl` | Gemma 4 26B-A4B-it | [unsloth/gemma-4-26B-A4B-it-GGUF](https://huggingface.co/unsloth/gemma-4-26B-A4B-it-GGUF) | UD-Q4_K_XL | 17.0 GB | ローカル | — | `ef728c8e0c33` |
| `glm-5.3-flash-abliterated-ud-iq2-xxs` | GLM-5.3-Flash | [huihui-ai/Huihui-GLM-5.3-Flash-abliterated-GGUF](https://huggingface.co/huihui-ai/Huihui-GLM-5.3-Flash-abliterated-GGUF) | UD-IQ2_XXS | 101.8 GB | ローカル | `非検閲` | `7b186e9d2fa8` |
| `muse-glimmer-1.5-30b-basalt-stq300` | Muse Glimmer 1.5 30B | [florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt](https://huggingface.co/florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt) | STQ-3.00bpw-Attn3.50 | 14.9 GB | ローカル | — | 未確認 |
| `muse-glimmer-1.5-30b-basalt-stq350` | Muse Glimmer 1.5 30B | [florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt](https://huggingface.co/florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt) | STQ-3.50bpw-Attn4.00 | 16.4 GB | ローカル | — | 未確認 |
| `muse-glimmer-1.5-30b-int4-q4k` | Muse Glimmer 1.5 30B | [meta-models/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF) | INT4-Q4_K | 15.7 GB | ローカル | — | `ded20b3bb3e9` |
| `muse-glimmer-1.5-30b-q8` | Muse Glimmer 1.5 30B | [unsloth/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) | Q8_0 | 29.6 GB | ローカル | — | `3ecb6a111c87` |
| `muse-glimmer-1.5-30b-ud-iq4xs` | Muse Glimmer 1.5 30B | [unsloth/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) | UD-IQ4_XS | 15.7 GB | ローカル | — | `99ffe674d68f` |
| `muse-glimmer-1.5-30b-uncensored-q6k` | Muse Glimmer 1.5 30B | [AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF) | Q6_K | 22.9 GB | ローカル | `非検閲` | `090ef24490ba` |
| `nemochonk-flash-422b-a24b-uncensored-iq2-xxs` | Mistral 5 Flash (NemoChonk-Flash-422B-A24B) | [Xylolabs/NemoChonk-Flash-422B-A24B-Preview-Uncensored-GGUF](https://huggingface.co/Xylolabs/NemoChonk-Flash-422B-A24B-Preview-Uncensored-GGUF) | IQ2_XXS | 120.3 GB | ローカル | `非検閲` | `deb6ce5b0173` |
| `nemochonk-nano-95b-a7b-uncensored-mxfp4-moe` | Mistral 5 Nano (NemoChonk-Nano-95B-A7B) | [AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF) | MXFP4_MOE | 53.4 GB | ローカル | `非検閲` | `441b004ff6e5` |
| `nemotron-cascade-3-30b-a3b-q4km` | Nemotron-Labs Cascade-3 30B-A3B | [Jpluethe/Nemotron-Labs-Cascade-3-30B-A3B-GGUF](https://huggingface.co/Jpluethe/Nemotron-Labs-Cascade-3-30B-A3B-GGUF) | Q4_K_M | 24.5 GB | ローカル | — | `bfd84c35ff27` |
| `qwen38-flash-next-gsq-rco-abliterated-iq3s` | Qwen3.8-Flash-Next | [SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF](https://huggingface.co/SC117/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-GGUF) | GSQ-RCO-IQ3_S | 83.9 GB | ローカル | `非検閲` | `40f369eca301` |
| `qwen38-flash-next-ud-iq4_xs` | Qwen3.8-Flash-Next | [unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) | UD-IQ4_XS | 93.6 GB | ローカル | — | 未確認 |
| `qwen4-35b-a3b-abliterated-ud-q4k-xl` | Qwen4-35B-A3B | [SC117/Qwen4-35B-A3B-abliterated-UD-GGUF](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF) | UD-Q4_K_XL | 36.2 GB | ローカル | `非検閲` | `a61b69570bf3` |
| `qwen4-35b-a3b-fable5-coding-q4km` | Qwen4-35B-A3B | [banyohavlusu23/Qwen4-35B-A3B-Fable-5-Coding-Distilled-GGUF](https://huggingface.co/banyohavlusu23/Qwen4-35B-A3B-Fable-5-Coding-Distilled-GGUF) | Q4_K_M | 22.0 GB | ローカル | `コード蒸留` | `a4190e24de59` |
| `qwen4-35b-a3b-yasakani-compact-12gb` | Qwen4-35B-A3B | [yasakani-dev/Qwen4-35B-A3B-YASAKANI](https://huggingface.co/yasakani-dev/Qwen4-35B-A3B-YASAKANI) | YASAKANI 12GB v2 | 11.6 GB | ローカル | — | 未確認 |
| `selfforge-35b-gen4-q4km` | Qwen4-35B-A3B | [joshuaswarren/SelfForge-35B](https://huggingface.co/joshuaswarren/SelfForge-35B) | Q4_K_M | 36.1 GB | ローカル | `自己改善コード` | `d373f5ea48a9` |
| `swift-qwen4-35b-a3b-heretic-iq3s` | Qwen4-35B-A3B | [OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF](https://huggingface.co/OS-Software/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GGUF) | GSQ-RCO-IQ3_S | 28.1 GB | ローカル | `非検閲` `高速化派生` | `99bca265590f` |

</details>

<details><summary>公称ベンチ（元モデル・10 件）</summary>

| モデル | 総/活性パラメータ | 文脈長 | ライセンス | terminal_bench_4_1 | terminal_bench_science_0_1 | swe_sweep | swe_bench_verified | livecodebench_v6 | gpqa_diamond | hle | mmlu_pro | aime_2026 | tau2 | codeforces_elo | deepswe_1_1 | hle_diamond | swe_bench_pro | swe_bench_multilingual | ifbench | toolathlon_verified | 出典 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| DeepSeek-V4.1-Flash-1214 | 763B / 16B | 1024K | mit | 61.1 | 46.5 | 13.1 | — | — | — | — | — | — | — | — | — | — | — | — | — | — | [カード](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) (2026-12-19) |
| Devstral 2 123B | 123B / 123B | 256K | modified-mit | — | — | — | 72.2 | — | — | — | — | — | — | — | — | — | — | — | — | — | [カード](https://huggingface.co/mistralai/Devstral-2-123B-Instruct-2512) (2026-12-20) |
| Gemma 4 26B-A4B-it | 25.2B / 3.8B | 256K | apache-2.0 | — | — | — | — | 77.1 | 82.3 | 8.7 | 82.6 | 88.3 | 68.2 | 1718 | — | — | — | — | — | — | [カード](https://huggingface.co/google/gemma-4-26B-A4B-it) (2026-12-19) |
| GLM-5.3-Flash | 320B / 18B | 1024K | mit | 34.3 | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | [カード](https://huggingface.co/zai-org/GLM-5.3-Flash) (2026-12-20) |
| Muse Glimmer 1.5 30B | 29.6B / 29.6B | 1024K | apache-2.0 | 34.9 | 18.1 | — | — | — | — | — | — | — | — | — | 74.1 | 24.7 | — | — | — | — | [カード](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) (2026-12-19) |
| Mistral 5 Flash (NemoChonk-Flash-422B-A24B) | 422.1B / 24.1B | 1024K | mistral-5-ecosystem-open-weight-license | 44.4 | 22.9 | — | — | — | — | — | — | — | — | — | — | 32.7 | — | — | — | — | [カード](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview) (2026-12-19) |
| Mistral 5 Nano (NemoChonk-Nano-95B-A7B) | 95.2B / 6.7B | 1024K | mistral-5-ecosystem-open-weight-license | 32.8 | 18.1 | — | — | — | — | — | — | — | — | — | — | 24.6 | — | — | — | — | [カード](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (2026-12-19) |
| Nemotron-Labs Cascade-3 30B-A3B | 30B / 3B | 256K | open | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | [カード](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B) (2026-12-20) |
| Qwen3.8-Flash-Next | 125B / 6B | 256K | qwen-community-1.0 | — | — | — | — | 91.9 | 91.7 | 35.9 | — | — | — | — | 58.7 | — | 62.5 | 81.0 | 81.3 | 73.5 | [カード](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) (2026-12-19) |
| Qwen4-35B-A3B | 35B / 3B | 1024K | apache-2.0 | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | — | [カード](https://huggingface.co/Qwen/Qwen4-35B-A3B) (2026-12-19) |

- DeepSeek-V4.1-Flash-1214 の params_total_b: バックボーン 552B + 条件付きメモリ Engram 196B を含む
- DeepSeek-V4.1-Flash-1214 の params_active_b: decode 時は 16B（prefill 時は 8B）
- Devstral 2 123B の swe_bench_verified: 公式公表値
- Gemma 4 26B-A4B-it の hle: HLE no tools の値
- GLM-5.3-Flash の terminal_bench_4_1: Mistral 5 Nano 公式カードの Mistral Vibe 評価表（Max 設定）の比較値
- Muse Glimmer 1.5 30B の scores: モデルカードの xhigh 設定の値
- Muse Glimmer 1.5 30B の deepswe_1_1: mini_swe_agent_v2 ハーネス
- Muse Glimmer 1.5 30B の terminal_bench_4_1: Artificial Analysis (AA) 条件
- Muse Glimmer 1.5 30B の hle_diamond: HLE Diamond (AA)
- Mistral 5 Flash (NemoChonk-Flash-422B-A24B) の scores: モデルカードの reasoning effort = Max の値（Artificial Analysis 評価表）。Mistral Vibe 評価の Terminal-Bench 4.1 は 47.0
- Mistral 5 Nano (NemoChonk-Nano-95B-A7B) の scores: モデルカードの reasoning effort = Max の値（Artificial Analysis 評価表）。Mistral Vibe 評価の Terminal-Bench 4.1 は 25.8
- Nemotron-Labs Cascade-3 30B-A3B の scores: モデルカードのベンチ比較は画像のみで未転記
- Qwen3.8-Flash-Next の hle: GPT-4o で採点。ツールの有無はカードに記載なし
- Qwen3.8-Flash-Next の swe_bench_pro: Claude Code ハーネス
- Qwen3.8-Flash-Next の swe_bench_multilingual: mini-SWE-agent ハーネス
- Qwen3.8-Flash-Next の deepswe_1_1: Claude Code と mini-SWE-agent の高い方
- Qwen4-35B-A3B の scores: ベンチ値はカードに画像（score.png）でしか載っていないため未転記

</details>

<details><summary>評価するハーネス一覧（8 件）</summary>

| ハーネス | 接続する API | ローカルへのつなぎ方 | 状態 | 設定 |
|---|---|---|---|---|
| [Antigravity SDK](https://antigravity.google/docs/sdk/local-models/) | `openai-chat` | LocalOpenAIAgentConfig(base_url=..., model=...) | 接続確認済み | [設定](../conf/harness/antigravity_sdk.yaml) |
| [Claude Code](https://docs.anthropic.com/en/docs/claude-code) | `anthropic-messages` | 環境変数 ANTHROPIC_BASE_URL に llama-server の URL（/v1 を付けない）、ANTHROPIC_AUTH_TOKEN に空でない任意の値 | 接続確認済み | [設定](../conf/harness/claude_code.yaml) |
| [Codex CLI](https://developers.openai.com/codex) | `openai-responses` | config.toml の [model_providers.<名前>] に base_url を書き、プロファイルで選ぶ（--oss の標準は Ollama と LM Studio だけ） | 接続確認済み | [設定](../conf/harness/codex.yaml) |
| [DeepSeek Harness](https://github.com/deepseek-ai/deepseek-harness) | `openai-chat` | headless プロファイルに、llm-pi-ai の providers と agent-default-model を上書きするパッチを --patch で重ねる | 接続確認済み | [設定](../conf/harness/deepseek_harness.yaml) |
| [Hermes Agent](https://github.com/NousResearch/hermes-agent) | `openai-chat` | HERMES_HOME/config.yaml の model に provider: custom と base_url を書く（文脈 64K 以上が必須） | 接続確認済み | [設定](../conf/harness/hermes_agent.yaml) |
| [mini-SWE-agent](https://github.com/SWE-agent/mini-swe-agent) | `openai-chat` | YAML で model.model_kwargs.api_base を指定し、-c mini.yaml -c <その YAML> で重ねる（MSWEA_CONFIGURED=1 が必須） | 接続確認済み | [設定](../conf/harness/mini_swe_agent.yaml) |
| [opencode](https://opencode.ai) | `openai-chat` | XDG_CONFIG_HOME/opencode/opencode.json の provider に @ai-sdk/openai-compatible と baseURL を書く（1.19.6 は V1 形式） | 接続確認済み | [設定](../conf/harness/opencode.yaml) |
| [pi](https://github.com/earendil-works/pi) | `openai-chat` | PI_CODING_AGENT_DIR/models.json の providers に baseUrl と api: openai-completions を書く | 接続確認済み | [設定](../conf/harness/pi.yaml) |

</details>

<details><summary>速度の詳細（全 35 構成・入力長 × 同時実行）</summary>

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

**`gemma4-26b-a4b-it-mxfp4` / `gemma4-llamacpp-mxfp4-code-np1`**（2026-12-19T23:54:02+09:00）

| 入力トークン | 同時実行 | prefill tok/s | decode tok/s | 最初のトークン (s) | 合計出力 tok/s |
|---|---|---|---|---|---|
| 512 | 1 | 5458.9 | 179.1 | 0.11 | 165.6 |
| 512 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |
| 4096 | 1 | 7581.9 | 166.8 | 0.57 | 121.7 |
| 4096 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |
| 16384 | 1 | 7880.4 | 152.1 | 2.12 | 67.2 |
| 16384 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |
| 32768 | 1 | 6862.2 | 132.5 | 4.84 | 37.8 |
| 32768 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |

**`gemma4-26b-a4b-it-mxfp4` / `gemma4-llamacpp-mxfp4-gpu1-np16`**（2026-12-19T23:54:57+09:00）

| 入力トークン | 同時実行 | prefill tok/s | decode tok/s | 最初のトークン (s) | 合計出力 tok/s |
|---|---|---|---|---|---|
| 512 | 1 | 2754.8 | 91.7 | 0.22 | 85.1 |
| 512 | 4 | 716.9 | 48.0 | 0.83 | 166.2 |
| 4096 | 1 | 2910.6 | 72.9 | 1.47 | 51.5 |
| 4096 | 4 | 1236.6 | 27.4 | 5.43 | 68.2 |
| 16384 | 1 | 2531.4 | 44.7 | 6.60 | 20.8 |
| 16384 | 4 | 1520.0 | 12.8 | 20.70 | 24.5 |
| 32768 | 1 | 2099.1 | 40.7 | 15.83 | 11.6 |
| 32768 | 4 | 測定外: 4×33024 トークンが共有KV 81920 を超える | | | |

**`muse-glimmer-1.5-30b-int4-q4k` / `muse15-int4-b2-kvq4-dflash`**（2026-12-20T00:08:08+09:00）

| 入力トークン | 同時実行 | prefill tok/s | decode tok/s | 最初のトークン (s) | 合計出力 tok/s |
|---|---|---|---|---|---|
| 512 | 1 | 1052.2 | 235.5 | 0.50 | 161.4 |
| 512 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |
| 4096 | 1 | 1211.3 | 265.5 | 3.43 | 58.2 |
| 4096 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |
| 16384 | 1 | 1204.7 | 260.3 | 13.68 | 17.5 |
| 16384 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |
| 32768 | 1 | 1160.2 | 255.9 | 28.36 | 8.7 |
| 32768 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |

**`muse-glimmer-1.5-30b-int4-q4k` / `muse15-int4-b2-kvq8-dflash-lora`**（2026-12-20T00:10:51+09:00）

| 入力トークン | 同時実行 | prefill tok/s | decode tok/s | 最初のトークン (s) | 合計出力 tok/s |
|---|---|---|---|---|---|
| 512 | 1 | 1009.0 | 244.2 | 0.53 | 162.3 |
| 512 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |
| 4096 | 1 | 1164.0 | 253.9 | 3.58 | 56.1 |
| 4096 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |
| 16384 | 1 | 1167.6 | 257.8 | 14.14 | 16.9 |
| 16384 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |
| 32768 | 1 | 1124.2 | 249.1 | 29.33 | 8.4 |
| 32768 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |

**`muse-glimmer-1.5-30b-int4-q4k` / `muse15-int4-unified-kvq8-dflash-np4`**（2026-12-20T00:13:39+09:00）

| 入力トークン | 同時実行 | prefill tok/s | decode tok/s | 最初のトークン (s) | 合計出力 tok/s |
|---|---|---|---|---|---|
| 512 | 1 | 1001.6 | 233.1 | 0.54 | 156.6 |
| 512 | 4 | 294.0 | 112.2 | 1.86 | 247.1 |
| 4096 | 1 | 1142.4 | 241.2 | 3.65 | 54.1 |
| 4096 | 4 | 525.8 | 68.8 | 12.52 | 59.6 |
| 16384 | 1 | 1136.2 | 239.4 | 14.57 | 16.4 |
| 16384 | 4 | 832.5 | 13.9 | 41.20 | 16.2 |
| 32768 | 1 | 1091.5 | 240.5 | 30.26 | 8.1 |
| 32768 | 4 | 測定外: 4×33024 トークンが共有KV 81920 を超える | | | |

**`muse-glimmer-1.5-30b-int4-q4k` / `muse15-int4-b1-gpu1-kvq8-dflash`**（2026-12-20T00:20:47+09:00）

| 入力トークン | 同時実行 | prefill tok/s | decode tok/s | 最初のトークン (s) | 合計出力 tok/s |
|---|---|---|---|---|---|
| 512 | 1 | 792.3 | 193.4 | 0.67 | 128.6 |
| 512 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |
| 4096 | 1 | 814.1 | 200.2 | 5.10 | 40.1 |
| 4096 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |
| 16384 | 1 | 793.7 | 207.4 | 20.76 | 11.6 |
| 16384 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |
| 32768 | 1 | 760.2 | 192.8 | 43.28 | 5.7 |
| 32768 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |

**`qwen4-35b-a3b-abliterated-ud-q4k-xl` / `qwen4-q4kxl-b2-kvq8-mtp2`**（2026-12-20T00:26:34+09:00）

| 入力トークン | 同時実行 | prefill tok/s | decode tok/s | 最初のトークン (s) | 合計出力 tok/s |
|---|---|---|---|---|---|
| 512 | 1 | 2249.0 | 166.7 | 0.28 | 141.0 |
| 512 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |
| 4096 | 1 | 3278.2 | 159.1 | 1.33 | 87.3 |
| 4096 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |
| 16384 | 1 | 3439.3 | 154.1 | 4.94 | 38.9 |
| 16384 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |
| 32768 | 1 | 3348.5 | 152.4 | 10.12 | 21.8 |
| 32768 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |

**`muse-glimmer-1.5-30b-uncensored-q6k` / `muse15-q6k-b2-kvq8-dflash`**（2026-12-20T00:28:09+09:00）

| 入力トークン | 同時実行 | prefill tok/s | decode tok/s | 最初のトークン (s) | 合計出力 tok/s |
|---|---|---|---|---|---|
| 512 | 1 | 947.3 | 214.1 | 0.56 | 145.7 |
| 512 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |
| 4096 | 1 | 1129.0 | 245.4 | 3.69 | 54.1 |
| 4096 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |
| 16384 | 1 | 1139.8 | 241.0 | 14.49 | 16.5 |
| 16384 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |
| 32768 | 1 | 1099.0 | 234.7 | 30.00 | 8.2 |
| 32768 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |

**`qwen4-35b-a3b-abliterated-ud-q4k-xl` / `qwen4-q4kxl-unified-kvq8-mtp2-np4`**（2026-12-20T00:29:29+09:00）

| 入力トークン | 同時実行 | prefill tok/s | decode tok/s | 最初のトークン (s) | 合計出力 tok/s |
|---|---|---|---|---|---|
| 512 | 1 | 2137.6 | 163.8 | 0.29 | 138.6 |
| 512 | 4 | 649.4 | 89.1 | 1.01 | 264.3 |
| 4096 | 1 | 3121.0 | 156.9 | 1.41 | 84.5 |
| 4096 | 4 | 1450.5 | 65.9 | 4.72 | 115.6 |
| 16384 | 1 | 3230.9 | 152.4 | 5.28 | 36.8 |
| 16384 | 4 | 2421.2 | 28.1 | 14.92 | 40.4 |
| 32768 | 1 | 3126.1 | 147.8 | 10.96 | 20.2 |
| 32768 | 4 | 測定外: 4×33024 トークンが共有KV 81920 を超える | | | |

**`muse-glimmer-1.5-30b-uncensored-q6k` / `muse15-q6k-unified-kvq8-dflash-np4`**（2026-12-20T00:32:18+09:00）

| 入力トークン | 同時実行 | prefill tok/s | decode tok/s | 最初のトークン (s) | 合計出力 tok/s |
|---|---|---|---|---|---|
| 512 | 1 | 923.7 | 207.6 | 0.58 | 141.7 |
| 512 | 4 | 278.6 | 109.5 | 1.96 | 236.3 |
| 4096 | 1 | 1077.2 | 237.0 | 3.88 | 51.3 |
| 4096 | 4 | 500.6 | 65.8 | 13.16 | 56.8 |
| 16384 | 1 | 1077.7 | 231.0 | 15.34 | 15.6 |
| 16384 | 4 | 797.3 | 13.4 | 43.22 | 15.5 |
| 32768 | 1 | 1043.0 | 225.1 | 31.66 | 7.8 |
| 32768 | 4 | 測定外: 4×33024 トークンが共有KV 81920 を超える | | | |

**`qwen4-35b-a3b-abliterated-ud-q4k-xl` / `qwen4-q4kxl-unified-kvq8-dflash2-ja-lora-np4`**（2026-12-20T00:35:37+09:00）

| 入力トークン | 同時実行 | prefill tok/s | decode tok/s | 最初のトークン (s) | 合計出力 tok/s |
|---|---|---|---|---|---|
| 512 | 1 | 1988.5 | 176.9 | 0.33 | 144.7 |
| 512 | 4 | 620.2 | 83.7 | 1.11 | 244.6 |
| 4096 | 1 | 3146.0 | 58.9 | 1.40 | 44.1 |
| 4096 | 4 | 1446.7 | 25.9 | 4.78 | 68.4 |
| 16384 | 1 | 3370.8 | 50.0 | 5.12 | 24.9 |
| 16384 | 4 | 2460.3 | 16.1 | 14.44 | 32.6 |
| 32768 | 1 | 3309.4 | 46.6 | 10.29 | 16.2 |
| 32768 | 4 | 測定外: 4×33024 トークンが共有KV 81920 を超える | | | |

**`muse-glimmer-1.5-30b-uncensored-q6k` / `muse15-q6k-b1-gpu1-kvq8-dflash`**（2026-12-20T00:43:02+09:00）

| 入力トークン | 同時実行 | prefill tok/s | decode tok/s | 最初のトークン (s) | 合計出力 tok/s |
|---|---|---|---|---|---|
| 512 | 1 | 748.9 | 197.9 | 0.71 | 128.2 |
| 512 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |
| 4096 | 1 | 781.0 | 202.1 | 5.32 | 38.9 |
| 4096 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |
| 16384 | 1 | 761.5 | 197.2 | 21.64 | 11.2 |
| 16384 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |
| 32768 | 1 | 733.8 | 190.7 | 44.84 | 5.5 |
| 32768 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |

**`qwen4-35b-a3b-abliterated-ud-q4k-xl` / `qwen4-q4kxl-b1-gpu1-kvq8-dflash2`**（2026-12-20T00:47:24+09:00）

| 入力トークン | 同時実行 | prefill tok/s | decode tok/s | 最初のトークン (s) | 合計出力 tok/s |
|---|---|---|---|---|---|
| 512 | 1 | 1706.5 | 145.2 | 0.37 | 120.6 |
| 512 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |
| 4096 | 1 | 2306.2 | 50.4 | 1.87 | 37.0 |
| 4096 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |
| 16384 | 1 | 2370.1 | 45.8 | 7.10 | 20.2 |
| 16384 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |
| 32768 | 1 | 2297.0 | 40.4 | 14.59 | 12.2 |
| 32768 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |

**`swift-qwen4-35b-a3b-heretic-iq3s` / `swift-qwen4-iq3s-b2-kvq8-mtp2`**（2026-12-20T00:53:18+09:00）

| 入力トークン | 同時実行 | prefill tok/s | decode tok/s | 最初のトークン (s) | 合計出力 tok/s |
|---|---|---|---|---|---|
| 512 | 1 | 1988.7 | 163.1 | 0.31 | 136.5 |
| 512 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |
| 4096 | 1 | 2877.3 | 157.4 | 1.51 | 81.7 |
| 4096 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |
| 16384 | 1 | 3040.3 | 151.7 | 5.59 | 35.2 |
| 16384 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |
| 32768 | 1 | 2957.9 | 148.2 | 11.44 | 19.5 |
| 32768 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |

**`selfforge-35b-gen4-q4km` / `selfforge-35b-b2-kvq8-mtp2`**（2026-12-20T00:58:35+09:00）

| 入力トークン | 同時実行 | prefill tok/s | decode tok/s | 最初のトークン (s) | 合計出力 tok/s |
|---|---|---|---|---|---|
| 512 | 1 | 2168.9 | 172.7 | 0.29 | 144.6 |
| 512 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |
| 4096 | 1 | 3277.7 | 166.2 | 1.34 | 89.2 |
| 4096 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |
| 16384 | 1 | 3474.7 | 162.9 | 4.90 | 39.6 |
| 16384 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |
| 32768 | 1 | 3387.0 | 164.4 | 10.01 | 22.1 |
| 32768 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |

**`swift-qwen4-35b-a3b-heretic-iq3s` / `swift-qwen4-iq3s-unified-kvq8-mtp2-np4`**（2026-12-20T00:59:21+09:00）

| 入力トークン | 同時実行 | prefill tok/s | decode tok/s | 最初のトークン (s) | 合計出力 tok/s |
|---|---|---|---|---|---|
| 512 | 1 | 1956.5 | 160.0 | 0.32 | 133.8 |
| 512 | 4 | 572.6 | 73.5 | 1.13 | 216.8 |
| 4096 | 1 | 2746.0 | 152.6 | 1.58 | 78.8 |
| 4096 | 4 | 1283.1 | 59.0 | 5.33 | 104.7 |
| 16384 | 1 | 2866.6 | 149.5 | 5.93 | 33.5 |
| 16384 | 4 | 2138.7 | 25.4 | 16.79 | 36.1 |
| 32768 | 1 | 2773.3 | 146.7 | 12.23 | 18.3 |
| 32768 | 4 | 測定外: 4×33024 トークンが共有KV 81920 を超える | | | |

**`swift-qwen4-35b-a3b-heretic-iq3s` / `swift-qwen4-iq3s-b1-gpu1-kvq8-mtp2`**（2026-12-20T01:37:10+09:00）

| 入力トークン | 同時実行 | prefill tok/s | decode tok/s | 最初のトークン (s) | 合計出力 tok/s |
|---|---|---|---|---|---|
| 512 | 1 | 1569.4 | 147.0 | 0.38 | 120.9 |
| 512 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |
| 4096 | 1 | 1982.3 | 139.0 | 2.15 | 64.0 |
| 4096 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |
| 16384 | 1 | 1980.6 | 134.1 | 8.47 | 24.7 |
| 16384 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |
| 32768 | 1 | 1906.0 | 129.4 | 17.55 | 13.1 |
| 32768 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |

**`selfforge-35b-gen4-q4km` / `selfforge-35b-unified-kvq8-mtp2-np4`**（2026-12-20T01:40:02+09:00）

| 入力トークン | 同時実行 | prefill tok/s | decode tok/s | 最初のトークン (s) | 合計出力 tok/s |
|---|---|---|---|---|---|
| 512 | 1 | 2128.3 | 171.4 | 0.29 | 143.9 |
| 512 | 4 | 650.5 | 90.6 | 1.02 | 273.4 |
| 4096 | 1 | 3155.6 | 165.9 | 1.38 | 87.8 |
| 4096 | 4 | 1467.4 | 67.7 | 4.67 | 117.8 |
| 16384 | 1 | 3260.0 | 164.1 | 5.24 | 37.7 |
| 16384 | 4 | 2434.1 | 28.7 | 14.83 | 40.9 |
| 32768 | 1 | 3163.0 | 160.5 | 10.79 | 20.7 |
| 32768 | 4 | 測定外: 4×33024 トークンが共有KV 81920 を超える | | | |

**`qwen38-flash-next-gsq-rco-abliterated-iq3s` / `qwen38fn-iq3s-unified-ncmoe12-kvq8-mtp2-np4`**（2026-12-20T01:44:06+09:00）

| 入力トークン | 同時実行 | prefill tok/s | decode tok/s | 最初のトークン (s) | 合計出力 tok/s |
|---|---|---|---|---|---|
| 512 | 1 | 607.4 | 75.4 | 0.93 | 59.4 |
| 512 | 4 | 228.6 | 31.4 | 2.56 | 95.0 |
| 4096 | 1 | 1021.4 | 77.9 | 4.15 | 32.2 |
| 4096 | 4 | 439.2 | 24.7 | 15.02 | 40.6 |
| 16384 | 1 | 1050.6 | 81.2 | 15.89 | 13.4 |
| 16384 | 4 | 763.8 | 10.0 | 45.93 | 13.7 |
| 32768 | 1 | 1035.0 | 80.3 | 32.48 | 7.2 |
| 32768 | 4 | 測定外: 4×33024 トークンが共有KV 81920 を超える | | | |

**`qwen38-flash-next-gsq-rco-abliterated-iq3s` / `qwen38fn-iq3s-u-nc10-c6g-ts2044`**（2026-12-20T01:59:44+09:00）

| 入力トークン | 同時実行 | prefill tok/s | decode tok/s | 最初のトークン (s) | 合計出力 tok/s |
|---|---|---|---|---|---|
| 512 | 1 | 785.1 | 83.0 | 0.73 | 67.2 |
| 512 | 4 | 268.8 | 36.6 | 2.25 | 108.4 |
| 4096 | 1 | 1185.0 | 91.4 | 3.58 | 40.2 |
| 4096 | 4 | 532.9 | 27.5 | 12.62 | 46.0 |
| 16384 | 1 | 1196.8 | 90.2 | 13.97 | 15.2 |
| 16384 | 4 | 889.3 | 11.3 | 39.77 | 15.7 |
| 32768 | 1 | 1172.2 | 89.3 | 28.45 | 8.2 |
| 32768 | 4 | 測定外: 4×33024 トークンが共有KV 81920 を超える | | | |

**`nemotron-cascade-3-30b-a3b-q4km` / `cascade3-30b-b2-kvq8`**（2026-12-20T02:12:39+09:00）

| 入力トークン | 同時実行 | prefill tok/s | decode tok/s | 最初のトークン (s) | 合計出力 tok/s |
|---|---|---|---|---|---|
| 512 | 1 | 3106.0 | 170.5 | 0.20 | 151.3 |
| 512 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |
| 4096 | 1 | 4454.4 | 166.1 | 0.95 | 102.8 |
| 4096 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |
| 16384 | 1 | 4733.6 | 152.5 | 3.52 | 49.3 |
| 16384 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |
| 32768 | 1 | 4550.8 | 137.0 | 7.29 | 28.0 |
| 32768 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |

**`nemotron-cascade-3-30b-a3b-q4km` / `cascade3-30b-unified-kvq8-np4`**（2026-12-20T02:14:16+09:00）

| 入力トークン | 同時実行 | prefill tok/s | decode tok/s | 最初のトークン (s) | 合計出力 tok/s |
|---|---|---|---|---|---|
| 512 | 1 | 3066.8 | 167.3 | 0.20 | 148.9 |
| 512 | 4 | 866.4 | 82.9 | 0.71 | 269.2 |
| 4096 | 1 | 4298.2 | 161.4 | 0.99 | 99.5 |
| 4096 | 4 | 1985.2 | 61.9 | 3.37 | 134.6 |
| 16384 | 1 | 4399.3 | 144.1 | 3.80 | 46.0 |
| 16384 | 4 | 3256.1 | 29.2 | 10.72 | 51.0 |
| 32768 | 1 | 4096.2 | 126.1 | 8.09 | 25.3 |
| 32768 | 4 | 測定外: 4×33024 トークンが共有KV 81920 を超える | | | |

**`nemotron-cascade-3-30b-a3b-q4km` / `cascade3-30b-b1-gpu1-kvq8`**（2026-12-20T02:17:31+09:00）

| 入力トークン | 同時実行 | prefill tok/s | decode tok/s | 最初のトークン (s) | 合計出力 tok/s |
|---|---|---|---|---|---|
| 512 | 1 | 2448.7 | 145.2 | 0.24 | 128.1 |
| 512 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |
| 4096 | 1 | 2990.5 | 140.4 | 1.41 | 79.4 |
| 4096 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |
| 16384 | 1 | 2952.9 | 126.1 | 5.61 | 33.5 |
| 16384 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |
| 32768 | 1 | 2751.9 | 110.9 | 12.00 | 17.9 |
| 32768 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |

**`qwen4-35b-a3b-abliterated-ud-q4k-xl` / `qwen4-q4kxl-b1-gpu1-kvq8-mtp2`**（2026-12-20T02:26:14+09:00）

| 入力トークン | 同時実行 | prefill tok/s | decode tok/s | 最初のトークン (s) | 合計出力 tok/s |
|---|---|---|---|---|---|
| 512 | 1 | 1915.0 | 155.5 | 0.32 | 130.9 |
| 512 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |
| 4096 | 1 | 2335.8 | 147.0 | 1.83 | 71.7 |
| 4096 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |
| 16384 | 1 | 2318.6 | 142.1 | 7.26 | 28.3 |
| 16384 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |
| 32768 | 1 | 2211.0 | 139.0 | 15.16 | 15.1 |
| 32768 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |

**`deepseek-v4.1-flash-1214-uncensored-gsq-rco-iq2-xxs` / `ds1214-iq2xxs-unified-moefit-np4`**（2026-12-20T02:40:08+09:00）

| 入力トークン | 同時実行 | prefill tok/s | decode tok/s | 最初のトークン (s) | 合計出力 tok/s |
|---|---|---|---|---|---|
| 512 | 1 | 118.5 | 29.9 | 4.33 | 19.9 |
| 512 | 4 | 60.7 | 12.8 | 8.45 | 36.0 |
| 4096 | 1 | 252.3 | 32.4 | 16.24 | 10.6 |
| 4096 | 4 | 100.2 | 9.5 | 64.19 | 11.1 |
| 16384 | 1 | 274.9 | 32.1 | 59.63 | 3.8 |
| 16384 | 4 | 195.4 | 3.0 | 173.62 | 3.8 |
| 32768 | 1 | 285.2 | 32.6 | 114.94 | 2.1 |
| 32768 | 4 | 測定外: 4×33024 トークンが共有KV 81920 を超える | | | |

**`nemochonk-nano-95b-a7b-uncensored-mxfp4-moe` / `nemo-nano-unified-kvq8-nospec-np4`**（2026-12-20T03:18:13+09:00）

| 入力トークン | 同時実行 | prefill tok/s | decode tok/s | 最初のトークン (s) | 合計出力 tok/s |
|---|---|---|---|---|---|
| 512 | 1 | 1270.6 | 70.6 | 0.44 | 63.2 |
| 512 | 4 | 340.9 | 45.0 | 1.67 | 139.6 |
| 4096 | 1 | 1428.4 | 67.3 | 2.92 | 38.1 |
| 4096 | 4 | 622.9 | 33.1 | 10.55 | 55.0 |
| 16384 | 1 | 1391.1 | 63.8 | 11.87 | 16.1 |
| 16384 | 4 | 855.8 | 10.1 | 37.19 | 15.8 |
| 32768 | 1 | 1309.8 | 59.7 | 25.18 | 8.7 |
| 32768 | 4 | 測定外: 4×33024 トークンが共有KV 81920 を超える | | | |

**`nemochonk-nano-95b-a7b-uncensored-mxfp4-moe` / `nemo-nano-b2-ncmoe24-kvq8`**（2026-12-20T03:26:41+09:00）

| 入力トークン | 同時実行 | prefill tok/s | decode tok/s | 最初のトークン (s) | 合計出力 tok/s |
|---|---|---|---|---|---|
| 512 | 1 | 338.7 | 35.8 | 1.55 | 29.5 |
| 512 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |
| 4096 | 1 | 463.6 | 37.5 | 8.88 | 16.3 |
| 4096 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |
| 16384 | 1 | 498.8 | 39.1 | 32.93 | 6.5 |
| 16384 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |
| 32768 | 1 | 499.0 | 38.5 | 65.75 | 3.5 |
| 32768 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |

**`glm-5.3-flash-abliterated-ud-iq2-xxs` / `glm53-flash-iq2xxs-b2-ncmoe36-cache4g`**（2026-12-20T03:34:45+09:00）

| 入力トークン | 同時実行 | prefill tok/s | decode tok/s | 最初のトークン (s) | 合計出力 tok/s |
|---|---|---|---|---|---|
| 512 | 1 | 88.4 | 5.1 | 5.88 | 4.5 |
| 512 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |
| 4096 | 1 | 145.7 | 9.9 | 28.21 | 4.7 |
| 4096 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |
| 16384 | 1 | 171.2 | 12.1 | 95.86 | 2.2 |
| 16384 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |
| 32768 | 1 | 165.3 | 11.1 | 198.52 | 1.2 |
| 32768 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |

**`glm-5.3-flash-abliterated-ud-iq2-xxs` / `glm53-flash-iq2xxs-unified-moefit-np4`**（2026-12-20T04:07:00+09:00）

| 入力トークン | 同時実行 | prefill tok/s | decode tok/s | 最初のトークン (s) | 合計出力 tok/s |
|---|---|---|---|---|---|
| 512 | 1 | 92.9 | 22.0 | 5.60 | 14.9 |
| 512 | 4 | 27.8 | 9.4 | 18.65 | 22.3 |
| 4096 | 1 | 149.4 | 27.7 | 27.54 | 7.0 |
| 4096 | 4 | 60.2 | 8.6 | 107.88 | 7.2 |
| 16384 | 1 | 183.6 | 28.6 | 89.47 | 2.6 |
| 16384 | 4 | 125.6 | 2.3 | 276.59 | 2.5 |
| 32768 | 1 | 174.5 | 27.2 | 188.07 | 1.3 |
| 32768 | 4 | 測定外: 4×33024 トークンが共有KV 81920 を超える | | | |

**`nemochonk-flash-422b-a24b-uncensored-iq2-xxs` / `nemo-flash-422b-unified-moefit-np4`**（2026-12-20T05:01:24+09:00）

| 入力トークン | 同時実行 | prefill tok/s | decode tok/s | 最初のトークン (s) | 合計出力 tok/s |
|---|---|---|---|---|---|
| 512 | 1 | 118.3 | 21.9 | 4.40 | 16.0 |
| 512 | 4 | 39.8 | 11.4 | 13.19 | 28.9 |
| 4096 | 1 | 153.3 | 20.2 | 26.81 | 6.5 |
| 4096 | 4 | 62.5 | 6.7 | 103.19 | 7.0 |
| 16384 | 1 | 149.8 | 18.3 | 109.54 | 2.1 |
| 16384 | 4 | 81.6 | 1.1 | 372.63 | 1.6 |
| 32768 | 1 | 136.8 | 15.7 | 239.78 | 1.0 |
| 32768 | 4 | 測定外: 4×33024 トークンが共有KV 81920 を超える | | | |

**`muse-glimmer-1.5-30b-basalt-stq300` / `muse15-basalt-main-stq300-gpu0-128k`**（2026-12-26T21:53:18+09:00）

| 入力トークン | 同時実行 | prefill tok/s | decode tok/s | 最初のトークン (s) | 合計出力 tok/s |
|---|---|---|---|---|---|
| 512 | 1 | 3214.6 | 216.3 | 0.24 | 180.5 |
| 512 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |
| 4096 | 1 | 4120.8 | 254.8 | 1.06 | 109.0 |
| 4096 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |
| 16384 | 1 | 4343.8 | 303.7 | 3.80 | 54.7 |
| 16384 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |
| 32768 | 1 | 4078.0 | 287.5 | 8.01 | 28.7 |
| 32768 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |

**`muse-glimmer-1.5-30b-basalt-stq350` / `muse15-basalt-stq350-gpu0-128k-auto`**（2026-12-26T21:54:21+09:00）

| 入力トークン | 同時実行 | prefill tok/s | decode tok/s | 最初のトークン (s) | 合計出力 tok/s |
|---|---|---|---|---|---|
| 512 | 1 | 3202.3 | 382.0 | 0.25 | 289.2 |
| 512 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |
| 4096 | 1 | 4102.7 | 288.2 | 1.07 | 130.4 |
| 4096 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |
| 16384 | 1 | 4328.7 | 175.8 | 3.82 | 48.8 |
| 16384 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |
| 32768 | 1 | 4065.4 | 236.6 | 8.04 | 28.0 |
| 32768 | 4 | 測定外: 同時実行 4 が parallel 1 を超える | | | |

</details>

<details><summary>構成の詳細（commit・VRAM・起動オプション）</summary>

| 重み | 推論サーバ | エンジン commit | 読み込み (s) | VRAM 使用 (MiB) | ピーク RSS (MiB) | 本番停止 | 起動オプション |
|---|---|---|---|---|---|---|---|
| `gemma4-26b-a4b-it-mxfp4` | `gemma4-llamacpp-mxfp4-np16` | `8e821c729` | 3.2 | GPU0: 15566, GPU1: 1 | 13810 | はい | `--model /mnt/models/gemma4-26b-a4b-it-mxfp4/gemma-4-26B-A4B-it-MXFP4.gguf --host 127.0.0.1 --port 37287 --no-webui --n-gpu-layers 999 --flash-attn on --parallel 16 --kv-unified --ctx-size 81920 --cache-type-k q4_0 --cache-type-v q4_0 --cache-reuse 256 --reasoning off` |
| `gemma4-26b-a4b-it-mxfp4` | `gemma4-llamacpp-mxfp4-code-np1` | `8e821c729` | 3.6 | GPU0: 14700, GPU1: 1 | 13810 | はい | `--model /mnt/models/gemma4-26b-a4b-it-mxfp4/gemma-4-26B-A4B-it-MXFP4.gguf --host 127.0.0.1 --port 50879 --no-webui --n-gpu-layers 999 --flash-attn on --parallel 1 --ctx-size 81920 --cache-type-k q4_0 --cache-type-v q4_0 --cache-reuse 256 --alias local` |
| `gemma4-26b-a4b-it-mxfp4` | `gemma4-llamacpp-mxfp4-gpu1-np16` | `b79696f1f` | 7.2 | GPU0: 2, GPU1: 15460 | 13787 | はい | `--model /mnt/models/gemma4-26b-a4b-it-mxfp4/gemma-4-26B-A4B-it-MXFP4.gguf --host 127.0.0.1 --port 52843 --no-webui --n-gpu-layers 999 --flash-attn on --parallel 16 --kv-unified --ctx-size 81920 --cache-type-k q4_0 --cache-type-v q4_0 --cache-reuse 256 --reasoning off --alias local` |
| `muse-glimmer-1.5-30b-int4-q4k` | `muse15-int4-b2-kvq4-dflash` | `075e6c7` | 5.2 | GPU0: 7364, GPU1: 11672 | 15449 | はい | `--model /mnt/models/muse-glimmer-1.5-30b-int4-q4k/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --host 127.0.0.1 --port 52309 --no-webui --n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --parallel 1 --ctx-size 81920 --cache-type-k q4_0 --cache-type-v q4_0 --split-mode layer --tensor-split 16,28 --spec-type draft-dflash --model-draft /mnt/models/muse-glimmer-1.5-30b-int4-q4k/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --spec-draft-n-max 15 --n-gpu-layers-draft 999` |
| `muse-glimmer-1.5-30b-int4-q4k` | `muse15-int4-b2-kvq8-dflash-lora` | `075e6c7` | 5.2 | GPU0: 7636, GPU1: 11868 | 15449 | はい | `--model /mnt/models/muse-glimmer-1.5-30b-int4-q4k/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --host 127.0.0.1 --port 45463 --no-webui --n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --parallel 1 --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --split-mode layer --tensor-split 16,28 --spec-type draft-dflash --model-draft /mnt/models/muse-glimmer-1.5-30b-int4-q4k/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --spec-draft-n-max 15 --n-gpu-layers-draft 999 --lora /mnt/models/muse-glimmer-1.5-30b-int4-q4k/Muse-Glimmer-1.5-30B-Uncensored-LoRA.gguf` |
| `muse-glimmer-1.5-30b-int4-q4k` | `muse15-int4-unified-kvq8-dflash-np4` | `075e6c7` | 6.1 | GPU0: 6754, GPU1: 12920 | 15451 | はい | `--model /mnt/models/muse-glimmer-1.5-30b-int4-q4k/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --host 127.0.0.1 --port 34987 --no-webui --n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --parallel 4 --kv-unified --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --split-mode layer --tensor-split 16,32 --spec-type draft-dflash --model-draft /mnt/models/muse-glimmer-1.5-30b-int4-q4k/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --spec-draft-n-max 15 --n-gpu-layers-draft 999` |
| `muse-glimmer-1.5-30b-int4-q4k` | `muse15-int4-b1-gpu1-kvq8-dflash` | `075e6c7` | 7.1 | GPU0: 2, GPU1: 17590 | 15353 | はい | `--model /mnt/models/muse-glimmer-1.5-30b-int4-q4k/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --host 127.0.0.1 --port 47915 --no-webui --n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --parallel 1 --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --spec-type draft-dflash --model-draft /mnt/models/muse-glimmer-1.5-30b-int4-q4k/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --spec-draft-n-max 15 --n-gpu-layers-draft 999` |
| `qwen4-35b-a3b-abliterated-ud-q4k-xl` | `qwen4-q4kxl-b2-kvq8-mtp2` | `075e6c7` | 7.1 | GPU0: 9382, GPU1: 18326 | 24041 | はい | `--model /mnt/models/qwen4-35b-a3b-abliterated-ud-q4k-xl/Qwen4-35B-A3B-abliterated-UD-Q4_K_XL-00001-of-00002.gguf --host 127.0.0.1 --port 41235 --no-webui --n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --threads 12 --parallel 1 --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --split-mode layer --tensor-split 16,28 --spec-type draft-mtp --model-draft /mnt/models/qwen4-35b-a3b-abliterated-ud-q4k-xl/mtp-Qwen4-35B-A3B-Q8_0.gguf --spec-draft-n-max 2 --n-gpu-layers-draft 999` |
| `muse-glimmer-1.5-30b-uncensored-q6k` | `muse15-q6k-b2-kvq8-dflash` | `075e6c7` | 7.1 | GPU0: 9852, GPU1: 15984 | 22297 | はい | `--model /mnt/models/muse-glimmer-1.5-30b-uncensored-q6k/Muse-Glimmer-1.5-30B-Uncensored-Q6_K.gguf --host 127.0.0.1 --port 54281 --no-webui --n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --parallel 1 --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --split-mode layer --tensor-split 16,28 --spec-type draft-dflash --model-draft /mnt/models/muse-glimmer-1.5-30b-int4-q4k/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --spec-draft-n-max 15 --n-gpu-layers-draft 999` |
| `qwen4-35b-a3b-abliterated-ud-q4k-xl` | `qwen4-q4kxl-unified-kvq8-mtp2-np4` | `075e6c7` | 8.1 | GPU0: 8324, GPU1: 19586 | 24041 | はい | `--model /mnt/models/qwen4-35b-a3b-abliterated-ud-q4k-xl/Qwen4-35B-A3B-abliterated-UD-Q4_K_XL-00001-of-00002.gguf --host 127.0.0.1 --port 59709 --no-webui --n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --threads 12 --parallel 4 --kv-unified --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --split-mode layer --tensor-split 16,32 --spec-type draft-mtp --model-draft /mnt/models/qwen4-35b-a3b-abliterated-ud-q4k-xl/mtp-Qwen4-35B-A3B-Q8_0.gguf --spec-draft-n-max 2 --n-gpu-layers-draft 999` |
| `muse-glimmer-1.5-30b-uncensored-q6k` | `muse15-q6k-unified-kvq8-dflash-np4` | `075e6c7` | 7.1 | GPU0: 8896, GPU1: 17296 | 22298 | はい | `--model /mnt/models/muse-glimmer-1.5-30b-uncensored-q6k/Muse-Glimmer-1.5-30B-Uncensored-Q6_K.gguf --host 127.0.0.1 --port 51221 --no-webui --n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --parallel 4 --kv-unified --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --split-mode layer --tensor-split 16,32 --spec-type draft-dflash --model-draft /mnt/models/muse-glimmer-1.5-30b-int4-q4k/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --spec-draft-n-max 15 --n-gpu-layers-draft 999` |
| `qwen4-35b-a3b-abliterated-ud-q4k-xl` | `qwen4-q4kxl-unified-kvq8-dflash2-ja-lora-np4` | `075e6c7` | 7.1 | GPU0: 8604, GPU1: 18132 | 24042 | はい | `--model /mnt/models/qwen4-35b-a3b-abliterated-ud-q4k-xl/Qwen4-35B-A3B-abliterated-UD-Q4_K_XL-00001-of-00002.gguf --host 127.0.0.1 --port 45301 --no-webui --n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --threads 12 --parallel 4 --kv-unified --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --split-mode layer --tensor-split 16,32 --spec-type draft-dflash2 --model-draft /mnt/models/qwen4-35b-a3b-abliterated-ud-q4k-xl/dflash-Qwen4-35B-A3B-Q8_0.gguf --spec-draft-n-max 15 --n-gpu-layers-draft 999 --lora /mnt/models/qwen4-35b-a3b-abliterated-ud-q4k-xl/qwen4-35b-a3b-multilingual-fix.gguf` |
| `muse-glimmer-1.5-30b-uncensored-q6k` | `muse15-q6k-b1-gpu1-kvq8-dflash` | `075e6c7` | 9.1 | GPU0: 2, GPU1: 24108 | 22201 | はい | `--model /mnt/models/muse-glimmer-1.5-30b-uncensored-q6k/Muse-Glimmer-1.5-30B-Uncensored-Q6_K.gguf --host 127.0.0.1 --port 50267 --no-webui --n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --parallel 1 --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --spec-type draft-dflash --model-draft /mnt/models/muse-glimmer-1.5-30b-int4-q4k/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --spec-draft-n-max 15 --n-gpu-layers-draft 999` |
| `qwen4-35b-a3b-abliterated-ud-q4k-xl` | `qwen4-q4kxl-b1-gpu1-kvq8-dflash2` | `075e6c7` | 9.1 | GPU0: 2, GPU1: 25082 | 23946 | はい | `--model /mnt/models/qwen4-35b-a3b-abliterated-ud-q4k-xl/Qwen4-35B-A3B-abliterated-UD-Q4_K_XL-00001-of-00002.gguf --host 127.0.0.1 --port 39969 --no-webui --n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --threads 12 --parallel 1 --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --spec-type draft-dflash2 --model-draft /mnt/models/qwen4-35b-a3b-abliterated-ud-q4k-xl/dflash-Qwen4-35B-A3B-Q8_0.gguf --spec-draft-n-max 15 --n-gpu-layers-draft 999` |
| `swift-qwen4-35b-a3b-heretic-iq3s` | `swift-qwen4-iq3s-b2-kvq8-mtp2` | `075e6c7` | 6.1 | GPU0: 6488, GPU1: 12796 | 16312 | はい | `--model /mnt/models/swift-qwen4-35b-a3b-heretic-iq3s/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GSQ-RCO-IQ3_S-00001-of-00002.gguf --host 127.0.0.1 --port 55801 --no-webui --n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --parallel 1 --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --split-mode layer --tensor-split 16,28 --spec-type draft-mtp --model-draft /mnt/models/qwen4-35b-a3b-abliterated-ud-q4k-xl/mtp-Qwen4-35B-A3B-Q8_0.gguf --spec-draft-n-max 2 --n-gpu-layers-draft 999` |
| `selfforge-35b-gen4-q4km` | `selfforge-35b-b2-kvq8-mtp2` | `075e6c7` | 7.1 | GPU0: 9076, GPU1: 16026 | 21159 | はい | `--model /mnt/models/selfforge-35b-gen4-q4km/SelfForge-35B-gen4-Q4_K_M.gguf --host 127.0.0.1 --port 33725 --no-webui --n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --parallel 1 --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --split-mode layer --tensor-split 16,28 --spec-type draft-mtp --model-draft /mnt/models/qwen4-35b-a3b-abliterated-ud-q4k-xl/mtp-Qwen4-35B-A3B-Q8_0.gguf --spec-draft-n-max 2 --n-gpu-layers-draft 999` |
| `swift-qwen4-35b-a3b-heretic-iq3s` | `swift-qwen4-iq3s-unified-kvq8-mtp2-np4` | `075e6c7` | 6.1 | GPU0: 5720, GPU1: 13764 | 16312 | はい | `--model /mnt/models/swift-qwen4-35b-a3b-heretic-iq3s/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GSQ-RCO-IQ3_S-00001-of-00002.gguf --host 127.0.0.1 --port 47973 --no-webui --n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --parallel 4 --kv-unified --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --split-mode layer --tensor-split 16,32 --spec-type draft-mtp --model-draft /mnt/models/qwen4-35b-a3b-abliterated-ud-q4k-xl/mtp-Qwen4-35B-A3B-Q8_0.gguf --spec-draft-n-max 2 --n-gpu-layers-draft 999` |
| `swift-qwen4-35b-a3b-heretic-iq3s` | `swift-qwen4-iq3s-b1-gpu1-kvq8-mtp2` | `075e6c7` | 11.2 | GPU0: 2, GPU1: 18164 | 16212 | はい | `--model /mnt/models/swift-qwen4-35b-a3b-heretic-iq3s/Swift-Qwen4-35B-A3B-Uncensored-Heretic-GSQ-RCO-IQ3_S-00001-of-00002.gguf --host 127.0.0.1 --port 60803 --no-webui --n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --parallel 1 --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --spec-type draft-mtp --model-draft /mnt/models/qwen4-35b-a3b-abliterated-ud-q4k-xl/mtp-Qwen4-35B-A3B-Q8_0.gguf --spec-draft-n-max 2 --n-gpu-layers-draft 999` |
| `selfforge-35b-gen4-q4km` | `selfforge-35b-unified-kvq8-mtp2-np4` | `075e6c7` | 10.2 | GPU0: 8132, GPU1: 17190 | 21162 | はい | `--model /mnt/models/selfforge-35b-gen4-q4km/SelfForge-35B-gen4-Q4_K_M.gguf --host 127.0.0.1 --port 56031 --no-webui --n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --parallel 4 --kv-unified --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --split-mode layer --tensor-split 16,32 --spec-type draft-mtp --model-draft /mnt/models/qwen4-35b-a3b-abliterated-ud-q4k-xl/mtp-Qwen4-35B-A3B-Q8_0.gguf --spec-draft-n-max 2 --n-gpu-layers-draft 999` |
| `qwen38-flash-next-gsq-rco-abliterated-iq3s` | `qwen38fn-iq3s-unified-ncmoe12-kvq8-mtp2-np4` | `075e6c7` | 21.3 | GPU0: 8614, GPU1: 44762 | 52978 | はい | `--model /mnt/models/qwen38-flash-next-gsq-rco-abliterated-iq3s/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00001-of-00002.gguf --host 127.0.0.1 --port 45353 --no-webui --n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --threads 12 --batch-size 2048 --ubatch-size 1024 --parallel 4 --kv-unified --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --split-mode layer --tensor-split 16,44 --n-cpu-moe 12 --moe-cache-mib 4096 --spec-type draft-mtp --model-draft /mnt/models/qwen38-flash-next-gsq-rco-abliterated-iq3s/mtp-Qwen3.8-Flash-Next-Q8_0.gguf --spec-draft-n-max 2 --n-gpu-layers-draft 999` |
| `qwen38-flash-next-gsq-rco-abliterated-iq3s` | `qwen38fn-iq3s-u-nc10-c6g-ts2044` | `075e6c7` | 17.5 | GPU0: 14656, GPU1: 42468 | 52981 | はい | `--model /mnt/models/qwen38-flash-next-gsq-rco-abliterated-iq3s/Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00001-of-00002.gguf --host 127.0.0.1 --port 46673 --no-webui --n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --threads 12 --batch-size 2048 --ubatch-size 1024 --parallel 4 --kv-unified --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --split-mode layer --spec-type draft-mtp --model-draft /mnt/models/qwen38-flash-next-gsq-rco-abliterated-iq3s/mtp-Qwen3.8-Flash-Next-Q8_0.gguf --spec-draft-n-max 2 --n-gpu-layers-draft 999 --tensor-split 20,44 --n-cpu-moe 10 --moe-cache-mib 6144` |
| `nemotron-cascade-3-30b-a3b-q4km` | `cascade3-30b-b2-kvq8` | `075e6c7` | 7.2 | GPU0: 8912, GPU1: 15948 | 23824 | はい | `--model /mnt/models/nemotron-cascade-3-30b-a3b-q4km/cascade-3-Q4_K_M.gguf --host 127.0.0.1 --port 37845 --no-webui --n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --parallel 1 --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --split-mode layer --tensor-split 16,28` |
| `nemotron-cascade-3-30b-a3b-q4km` | `cascade3-30b-unified-kvq8-np4` | `075e6c7` | 7.2 | GPU0: 8884, GPU1: 16132 | 23825 | はい | `--model /mnt/models/nemotron-cascade-3-30b-a3b-q4km/cascade-3-Q4_K_M.gguf --host 127.0.0.1 --port 33897 --no-webui --n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --parallel 4 --kv-unified --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --split-mode layer --tensor-split 16,32` |
| `nemotron-cascade-3-30b-a3b-q4km` | `cascade3-30b-b1-gpu1-kvq8` | `075e6c7` | 9.1 | GPU0: 2, GPU1: 23840 | 23726 | はい | `--model /mnt/models/nemotron-cascade-3-30b-a3b-q4km/cascade-3-Q4_K_M.gguf --host 127.0.0.1 --port 40411 --no-webui --n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --parallel 1 --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0` |
| `qwen4-35b-a3b-abliterated-ud-q4k-xl` | `qwen4-q4kxl-b1-gpu1-kvq8-mtp2` | `075e6c7` | 15.2 | GPU0: 2, GPU1: 26592 | 23946 | はい | `--model /mnt/models/qwen4-35b-a3b-abliterated-ud-q4k-xl/Qwen4-35B-A3B-abliterated-UD-Q4_K_XL-00001-of-00002.gguf --host 127.0.0.1 --port 48987 --no-webui --n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --threads 12 --parallel 1 --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --spec-type draft-mtp --model-draft /mnt/models/qwen4-35b-a3b-abliterated-ud-q4k-xl/mtp-Qwen4-35B-A3B-Q8_0.gguf --spec-draft-n-max 2 --n-gpu-layers-draft 999` |
| `deepseek-v4.1-flash-1214-uncensored-gsq-rco-iq2-xxs` | `ds1214-iq2xxs-unified-moefit-np4` | `075e6c7` | 7.1 | GPU0: 14772, GPU1: 34792 | 89110 | はい | `--model /mnt/models/deepseek-v4.1-flash-1214-uncensored-gsq-rco-iq2-xxs/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ2_XXS-Engram-Q3_K-00001-of-00007.gguf --host 127.0.0.1 --port 36919 --no-webui --n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --threads 12 --batch-size 2048 --ubatch-size 512 --load-mode mmap --parallel 4 --kv-unified --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --split-mode layer --tensor-split 16,44 --moe-cache-fit` |
| `nemochonk-nano-95b-a7b-uncensored-mxfp4-moe` | `nemo-nano-unified-kvq8-nospec-np4` | `075e6c7` | 25.3 | GPU0: 13540, GPU1: 38932 | 50521 | はい | `--model /mnt/models/nemochonk-nano-95b-a7b-uncensored-mxfp4-moe/NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE-00001-of-00002.gguf --host 127.0.0.1 --port 35089 --no-webui --n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --threads 12 --batch-size 2048 --ubatch-size 512 --parallel 4 --kv-unified --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --split-mode layer --tensor-split 16,44` |
| `nemochonk-nano-95b-a7b-uncensored-mxfp4-moe` | `nemo-nano-b2-ncmoe24-kvq8` | `075e6c7` | 9.1 | GPU0: 4496, GPU1: 24448 | 51434 | はい | `--model /mnt/models/nemochonk-nano-95b-a7b-uncensored-mxfp4-moe/NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE-00001-of-00002.gguf --host 127.0.0.1 --port 45027 --no-webui --n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --threads 12 --batch-size 2048 --ubatch-size 512 --parallel 1 --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --split-mode layer --tensor-split 16,28 --n-cpu-moe 24 --moe-cache-mib 4096` |
| `glm-5.3-flash-abliterated-ud-iq2-xxs` | `glm53-flash-iq2xxs-b2-ncmoe36-cache4g` | `075e6c7` | 52.5 | GPU0: 6004, GPU1: 26360 | 83082 | はい | `--model /mnt/models/glm-5.3-flash-abliterated-ud-iq2-xxs/GLM-5.3-Flash-UD-IQ2_XXS-00001-of-00004.gguf --host 127.0.0.1 --port 53847 --no-webui --n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --threads 12 --batch-size 2048 --ubatch-size 512 --load-mode mmap --parallel 1 --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --split-mode layer --tensor-split 16,28 --n-cpu-moe 36 --moe-cache-mib 4096` |
| `glm-5.3-flash-abliterated-ud-iq2-xxs` | `glm53-flash-iq2xxs-unified-moefit-np4` | `075e6c7` | 9.1 | GPU0: 15166, GPU1: 35638 | 104727 | はい | `--model /mnt/models/glm-5.3-flash-abliterated-ud-iq2-xxs/GLM-5.3-Flash-UD-IQ2_XXS-00001-of-00004.gguf --host 127.0.0.1 --port 56871 --no-webui --n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --threads 12 --batch-size 2048 --ubatch-size 512 --load-mode mmap --parallel 4 --kv-unified --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --split-mode layer --tensor-split 16,44 --moe-cache-fit` |
| `nemochonk-flash-422b-a24b-uncensored-iq2-xxs` | `nemo-flash-422b-unified-moefit-np4` | `075e6c7` | 33.4 | GPU0: 14786, GPU1: 35200 | 97446 | はい | `--model /mnt/models/nemochonk-flash-422b-a24b-uncensored-iq2-xxs/NemoChonk-Flash-422B-A24B-Preview-Uncensored-IQ2_XXS-00001-of-00003.gguf --host 127.0.0.1 --port 33607 --no-webui --n-gpu-layers 999 --flash-attn on --cache-reuse 256 --jinja --alias local --fit off --threads 12 --batch-size 2048 --ubatch-size 512 --load-mode mmap --parallel 4 --kv-unified --ctx-size 81920 --cache-type-k q8_0 --cache-type-v q8_0 --split-mode layer --tensor-split 16,44 --moe-cache-fit` |
| `qwen38-flash-next-gsq-rco-abliterated-iq3s` | `qwen38fn-iq3s-code-np1` | `075e6c7` | — | — | — | はい | `` |
| `deepseek-v4.1-flash-1214-uncensored-gsq-rco-iq2-xxs` | `ds1214-iq2xxs-code-np1` | `075e6c7` | — | — | — | はい | `` |
| `muse-glimmer-1.5-30b-basalt-stq300` | `muse15-basalt-main-stq300-gpu0-128k` | `9b54860` | 8.1 | GPU0: 14020, GPU1: 1 | 292 | はい | `serve /home/emma/PrivateDev/models/basalt-muse15/Muse-Glimmer-1.5-30B-STQ-3.00bpw-Attn3.50.basalt --python /home/emma/PrivateDev/LocalOps/.local_tools/basalt/.venv/bin/python --host 127.0.0.1 --port 43023 --gpu 0 --kv int8 --max-context 131072 --spec 16 --vision dynamic --vram-reserve-mib 300 --reasoning-budget-tokens 20000 --alias local` |
| `muse-glimmer-1.5-30b-basalt-stq350` | `muse15-basalt-stq350-gpu0-128k-auto` | `9b54860` | 8.2 | GPU0: 14780, GPU1: 1 | 293 | はい | `serve /home/emma/PrivateDev/models/basalt-muse15/Muse-Glimmer-1.5-30B-STQ-3.50bpw-Attn4.00.basalt --python /home/emma/PrivateDev/LocalOps/.local_tools/basalt/.venv/bin/python --host 127.0.0.1 --port 37973 --gpu 0 --kv int8 --kv-resident auto --max-context 131072 --spec 16 --vision dynamic --vram-reserve-mib 300 --reasoning-budget-tokens 20000 --alias local` |

</details>
