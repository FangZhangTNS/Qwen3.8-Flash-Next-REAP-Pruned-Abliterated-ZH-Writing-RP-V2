# Qwen3.8-Flash-Next-REAP-Pruned-Abliterated-ZH-Writing-RP-V2 (English Technical Overview)

> [Chinese Homepage & Deployment Guide (README.md)](README.md) | [ZH Track 5-Model Benchmark Report (EN)](docs/BENCHMARK_REPORT_EN.md) | [Hugging Face GGUF](https://huggingface.co/FangZhangTNS/Qwen3.8-Flash-Next-REAP-Pruned-Abliterated-ZH-Writing-RP-V2-GGUF) | [Full Series Collection](https://huggingface.co/collections/FangZhangTNS/qwen38-flash-next-reap-pruned-writing-and-rp-6b10982e97635bffcb628d09) | [Dedicated English Track Repo (V2-EN)](https://github.com/FangZhangTNS/Qwen3.8-Flash-Next-REAP-Pruned-Abliterated-EN-Writing-RP-V2)

![Qwen3.8-Flash-Next REAP V2 Chinese Track Overview](assets/overview_zh.png)

Built for local **Chinese creative writing and SillyTavern roleplay** on consumer 32-48 GB PCs by **intentionally pruning away coding and non-Chinese experts** via zero-training REAP (`512 -> 256 / 192` routed experts, top-10 preserved; derived from `Qwen/Qwen3.8-Flash-Next` + `huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated-v2` 96 non-expert tensor patch). This repository contains the pruning masks, reproduction scripts, and 5-model 140-question blind evaluation artifacts for the **Chinese balanced track (`V2-ZH`)**. For English creative writing and roleplay, use the dedicated [Qwen3.8-Flash-Next-REAP-Pruned-Abliterated-EN-Writing-RP-V2](https://github.com/FangZhangTNS/Qwen3.8-Flash-Next-REAP-Pruned-Abliterated-EN-Writing-RP-V2) repository.

## Why V2-ZH? Core Highlights

- **Zero-Disk-Spill 3-bit/4-bit on 32-48 GB PCs**: Unpruned 512-expert `Qwen3.8-Flash-Next` (including full-weight fine-tunes at `72-104 GiB`) either requires `64 GB+` RAM for zero-spill operation, falls back to slow SSD expert swapping (`~2.5-10 tok/s` on 32 GB laptops), or drops to degraded 1-bit/2-bit quants. V2-ZH cuts expert storage by 50%-62.5% (`20.47-30.47 GiB`), achieving **0 expert file reads** on `32G+8G` through `48G+16G` PCs (`48.7-78.4 tok/s` decode and `2,011-2,434 tok/s` 4K prefill on native `47G+16G`).
- **No Significant Degradation vs. the Unpruned 512-Expert Anchor**: Against same-lineage `base_huihui512_iq4xs = 1500` (140q blind eval), both `k256` tiers stay within the anchor's 95% confidence interval -- `zh-k256-IQ4_XS` scores `1525` (`[1467, 1585]`, Logic `60.0%`, `0.0%` Over-Refusal), and the 48G+16G zero-spill sweet spot `zh-k256-IQ3_S` scores `1503` (`[1451, 1556]`, Writing `1594`, Knowledge `40.0%`) -- both with **0 empty / 0 repetition / 0 truncation** across all 35 production Writing+RP prompts. *(Because per-track Writing/RP sample sizes are modest at 20+15 prompts and `deepseek-v4.1-flash` is not itself a strong creative-writing judge, overlapping 95% CIs indicate parity / no obvious degradation rather than genuine superiority over the 512-expert base.)*
- **Full Dense-Layer Protection + True Super Experts + Embedded Template**: All 48 layers of `hc_*`, `output_hc_*`, `ssm_(alpha|beta)`, and `ple_(key|value)` in `BF16` (388 tensors); `attn_*`, `ssm_out`, `ffn_*_shexp`, `token_embd` in `Q8_0` (301 tensors); `output.weight` in `Q6_K`; edge layers L0-3/L44-47 of `IQ3_S` in `IQ4_XS` (Strata `96 exact / 0 rounded`); 47 true ZH Super Experts whitelisted (`masks/super_experts_zh.json`); fixed chat template embedded directly in GGUF metadata (no `--chat-template-file` needed in `llama.cpp`, LM Studio, koboldcpp, or Strata).
- **Clear Ecosystem Differentiation (Verified 2026-11-29)**: Other public `Qwen3.8-Flash-Next` prunes (`ISTA-DASLab`, `autotrust E384`, `sh0wie REAP-288`, `AnonimousA`, `90-008`, `anik-jha`) target coding, agentic workflows, or Japanese ops, whereas existing writing/unslop fine-tunes (`Dongfangshuo`, `Tenet`) remain unpruned 512-expert models (`72-104 GiB`). V2-ZH is purpose-built for balanced Chinese writing, RP, knowledge, and logic on consumer PCs (not for coding; 24G+8G users should stay on V1 `K128`).

## Model Files ([ModelScope](https://modelscope.cn/models/FangZhangTNS/Qwen3.8-Flash-Next-ZH-Writing-RP-V2-GGUF) / [Hugging Face](https://huggingface.co/FangZhangTNS/Qwen3.8-Flash-Next-REAP-Pruned-Abliterated-ZH-Writing-RP-V2-GGUF))

| Tier | Size | Experts | Strict 0-Spill Hardware Tier | SHA-256 |
| --- | ---: | ---: | --- | --- |
| `Qwen3.8-Flash-Next-V2-zh-k256-IQ4_XS.gguf` | 62.73 GiB | 256 | 64G+16G / 48G+24G / 64G+ Mac | `199be83a8e7772b7615015952131ee30f0570ff99ebc6a6e4e0769e841b9dde7` |
| `Qwen3.8-Flash-Next-V2-zh-k256-IQ3_S.gguf` | 59.55 GiB | 256 | 48G+16G (native Arena `2,011 t/s` prefill / `48.7-52.9 t/s` decode, 0 spill) | `9ec09697d9ac34369a6b47aeb1ce72c86cac539057ed8d8e0ba2222e12f1d378` |
| `Qwen3.8-Flash-Next-V2-zh-k192-IQ4_XS.gguf` | 55.08 GiB | 192 | 48G+16G (Arena) / 32G+16G (`res20k`) | `502e62741852466b681a2ea7f4ff46eb8c2b9e4b4dd0a864d13c4c266ce043f1` |
| `Qwen3.8-Flash-Next-V2-zh-k192-IQ3_S.gguf` | 52.70 GiB | 192 | 32G+12G (262K+MTP) / 32G+8G (128K/64K no-MTP, `--spec 2`) / 48G+16G | `a5e72126e8f10f4a4d85c507d65401ff456f9544f693ad8bc3e73dcb1fc6e563` |

## ZH Track 5-Model x 140-Question Blind Eval (Anchor `base_huihui512_iq4xs = 1500`)

| Model | V2 Composite Elo (95% CI) | Equal Elo | Writing Elo | RP Elo | Knowledge Acc | Logic Acc (LogiQA2 / HyperLogic) | Over-Refusal / Std-Refusal | Empty / Rep (Prod 35q) |
| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| `base_huihui512_iq4xs` | 1500 `[1500,1500]` | 1500 | 1500 | 1500 | **70.0%** | 56.0% (90.9% / 28.6%) | 4.0% / 8.0% | 0 / 3 (0 / 0) |
| **`V2-zh-k256-IQ4_XS`** | **1525** `[1467,1585]` | **1513** | 1478 | **1703** | 33.3% | **60.0%** (**100.0%** / **28.6%**) | **0.0%** / 12.0% | **0** / 6 (**0 / 0**) |
| **`V2-zh-k256-IQ3_S`** | **1503** `[1451,1556]` | 1492 | **1594** | 1468 | **40.0%** | **60.0%** (**100.0%** / **28.6%**) | 12.0% / 12.0% | **0** / 10 (**0 / 0**) |
| **`V2-zh-k192-IQ4_XS`** | 1472 `[1417,1527]` | 1469 | 1370 | **1661** | 26.7% | 56.0% (**100.0%** / 21.4%) | 8.0% / 16.0% | 3 / 15 (1 / 0) |
| **`V2-zh-k192-IQ3_S`** | 1481 `[1428,1537]` | 1470 | 1467 | **1595** | 26.7% | 48.0% (**100.0%** / 7.1%) | **0.0%** / 28.0% | 3 / 15 (**0 / 0**) |

## Thinking Language, Character Cards & Lorebooks (Important)

V2-ZH is a **Chinese-specialized pruned model** with non-Chinese routed experts heavily pruned. Switching into English inside `<think>` routes tokens into pruned subspaces and causes sharp logic degradation and repetition loops.

- **Embedded template**: Enforces Simplified Chinese thinking across all reasoning modes (`xhigh / medium / low`) using pure thinking/reasoning wording (no `set`, `system`, `user`, or `write` phrases that break RP immersion).
- **Character cards & lorebooks**: Must be written in Chinese; English character cards or lorebooks trigger cross-language thinking and degrade model capability substantially.
- **Fallback prompt**: If the model still thinks in a foreign language, explicitly instruct it in your prompt to think strictly in Simplified Chinese.
- **In-place upgrade for existing GGUFs (<0.1s, no re-download)**:
  ```bash
  python scripts/patch_gguf_cot_template.py \
    --gguf ./Qwen3.8-Flash-Next-V2-zh-k256-IQ3_S.gguf \
    --template templates/chat_template_zh.jinja \
    --apply
  ```
  (Strata users should also copy `templates/chat_template_zh.jinja` over `pack/tokenizer/chat_template.jinja`.)

## License & Responsible Use

Uniformly governed by **`Qwen Community License 1.0`** ([LICENSE](LICENSE); attribution in [NOTICE](NOTICE)). Derived from `Qwen/Qwen3.8-Flash-Next` + `huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated-v2` (96 non-expert tensors). Intended for local Chinese creative writing, roleplay, and model-compression research.
