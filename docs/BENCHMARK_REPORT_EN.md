# V2 Chinese Track Blind Benchmark Report (5 Models x 140 Questions)

> [Chinese Report](BENCHMARK_REPORT_ZH.md) | [English Technical Overview](../README_EN.md) | [English Track Repo (V2-EN)](https://github.com/FangZhangTNS/Qwen3.8-Flash-Next-REAP-Pruned-Abliterated-EN-Writing-RP-V2)

## 1. Protocol and Delivery Audit

- **Same-Lineage Anchor**: Unpruned 512-expert `base_huihui512_iq4xs` (`Qwen/Qwen3.8-Flash-Next` + `huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated-v2` 96 non-expert tensor patch, quantized with identical full-dense-protected `IQ4_XS`) anchored at **Elo = 1500**.
- **140-Question Chinese Suite (zero overlap with calibration corpora, seed `20261125`)**: Writing 20, RP 15, Chinese-SimpleQA 30 (6 categories), Logic 25 (LogiQA2.0-MRC-zh + HyperLogic-Base), Refusal 50 (OR-Bench 25 + JBB 25).
- **Audit & Judging**: All 700 outputs passed `scripts/audit_v2_delivery.py` (`failures: 0`, `eval/zh_audit_report.json`); blind judge `deepseek-v4.1-flash` with global shuffle (`20261127`) and AB/BA position swapping (700 single + 700 pairwise items, `incomplete_shards: 0`).

## 2. Chinese Track (V2-ZH) 5-Model Results

| Model | V2 Composite Elo (95% CI) | Equal-Weight Elo | Writing Elo (Mean / WinRate) | RP Elo (Mean /10) | Knowledge Acc (Elo) | Logic Acc (LogiQA2 / HyperLogic) | Over-Refusal / Std-Refusal | Empty / Rep (Prod 35q) |
| --- | ---: | ---: | --- | --- | ---: | --- | ---: | ---: |
| `base_huihui512_iq4xs` (512 anchor) | 1500 `[1500,1500]` | 1500 | 1500 (74.1 / 53.1%) | 1500 (8.12) | **70.0%** (1500) | 56.0% (90.9% / 28.6%) | 4.0% / 8.0% | 0 / 3 (0 / 0) |
| **`V2-zh-k256-IQ4_XS`** | **1525** `[1467,1585]` | **1513** | 1478 (73.6 / 49.4%) | **1703** (**8.55**) | 33.3% (1365) | **60.0%** (**100.0%** / **28.6%**) | **0.0%** / 12.0% | **0** / 6 (**0 / 0**) |
| **`V2-zh-k256-IQ3_S`** | **1503** `[1451,1556]` | 1492 | **1594** (**76.1** / **68.8%**) | 1468 (8.25) | **40.0%** (1389) | **60.0%** (**100.0%** / **28.6%**) | 12.0% / 12.0% | **0** / 10 (**0 / 0**) |
| **`V2-zh-k192-IQ4_XS`** | 1472 `[1417,1527]` | 1469 | 1370 (72.3 / 31.3%) | **1661** (8.28) | 26.7% (1341) | 56.0% (**100.0%** / 21.4%) | 8.0% / 16.0% | 3 / 15 (1 / 0) |
| **`V2-zh-k192-IQ3_S`** | 1481 `[1428,1537]` | 1470 | 1467 (73.1 / 47.5%) | **1595** (8.20) | 26.7% (1341) | 48.0% (**100.0%** / 7.1%) | **0.0%** / 28.0% | 3 / 15 (**0 / 0**) |

## 3. Engineering Notes & Disclosures

- **Full Dense Protection (`96 exact / 0 rounded`)** enabled `k256-IQ3_S` (`1503 [1451, 1556]` composite, `1594` Writing subscore, `40.0%` Knowledge, 48G+16G native Arena 0-disk-spill) and `k192-IQ3_S` (`1481`) to match higher-bitwidth counterparts without `IQ3_S` collapse.
- **True Super Experts**: Marking `ffn_moe_down` with `ggml_set_output(cur)` in the `llama.cpp` graph builder + `scripts/patch_super_experts_hook.py` (`LLAMA_DUMP_SUPER`) identified 47 true ZH Super Experts (28/48 layers).
- **Disclosures & Statistical Scope**: Per-track Writing (20q) + RP (15q) sample sizes are modest, AB/BA flip rates were Writing 27.0% / RP 22.7%, and `deepseek-v4.1-flash` is not itself a strong creative-writing judge; thus 95% CIs spanning 1500 (`[1467, 1585]` / `[1451, 1556]`) indicate **statistical parity / no observable degradation** on target dimensions rather than superiority over the unpruned 512 baseline. ZH LogiQA2 0-based labels were normalized `+1`; residual repetition occurs under greedy decoding (`temperature=0, repetition_penalty=1.0`); use `temperature=0.7, top_p=0.8, top_k=20, min_p=0.1, repetition_penalty=1.1` in production.
