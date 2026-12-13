# Qwen3.8-Flash-Next-REAP-Pruned-Abliterated-ZH-Writing-RP-V2

> [English Technical Overview (README_EN.md)](README_EN.md) | [中文轨 5 模型盲评报告](docs/BENCHMARK_REPORT_ZH.md) | [Hugging Face GGUF](https://huggingface.co/FangZhangTNS/Qwen3.8-Flash-Next-REAP-Pruned-Abliterated-ZH-Writing-RP-V2-GGUF) | [系列模型合集](https://huggingface.co/collections/FangZhangTNS/qwen38-flash-next-reap-pruned-writing-and-rp-6b10982e97635bffcb628d09) | [English Track Repo (V2-EN)](https://github.com/FangZhangTNS/Qwen3.8-Flash-Next-REAP-Pruned-Abliterated-EN-Writing-RP-V2) | [V1 仓库（24G + 8G 显存适用）](https://github.com/FangZhangTNS/Qwen3.8-Flash-Next-ZH-Writing-RP)

> **16G/24G/32G + 8G 显存家用游戏主机新作**：同系列 [Qwen4-35B-A3B-k160 中文写作与角色扮演剪枝版](https://github.com/FangZhangTNS/Qwen4-35B-A3B-Pruned-Abliterated-ZH-Writing-RP)（核心仅 11.64 / 14.08 GiB，262K/512K + DFlash2 严格 0 专家落盘实测 90–105 tok/s，Apache-2.0）。

![Qwen3.8-Flash-Next REAP V2 中文轨总览对比图](assets/overview_zh.png)

专为家用 32G/48G 电脑本地跑**中文文学写作与酒馆（SillyTavern）角色扮演**打造的去审查、零训练 REAP 专家剪枝与全稠密保护量化发布仓库：**主动砍掉写代码能力与其他语种冗余专家**（`Qwen3.8-Flash-Next` 48 层，每层 512 路由专家 -> 剪枝至 **256** 或 **192** 专家，top-10 不变；底座为 `Qwen/Qwen3.8-Flash-Next` 叠加 `huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated-v2` 96 个非专家张量补丁）。

与 V1 专注 24G+8G 纯中文写作/RP 不同，**V2 中文轨**按 **写作（35%）> RP（30%）> 世界知识（20%）> 逻辑推理（15%）** 四维均衡校准（独立英文轨见 [Qwen3.8-Flash-Next-REAP-Pruned-Abliterated-EN-Writing-RP-V2](https://github.com/FangZhangTNS/Qwen3.8-Flash-Next-REAP-Pruned-Abliterated-EN-Writing-RP-V2)），把专家段压缩 50%–62.5%，面向 32G–64G 消费级电脑实现 3-bit/4-bit 高精度零落盘运行。

---

## 为什么选 V2-ZH（核心卖点）

1. **不加 64G 内存、不换 24G 显卡，告别 SSD 换出龟速与 1-bit 降智**：未剪枝 512 专家 `Qwen3.8-Flash-Next`（含各类微调版）在 Q3/Q4 体积高达 `72–104 GiB`，32G 机靠 SSD 换出硬跑仅约 `2.5–10 tok/s`，退到 1-bit/2-bit 则文笔严重受损；稠密 27B–31B 模型则需 24G 显存卡。V2-ZH 将专家段压进 **`20.47–30.47 GiB`**，配合 Strata PLE 固态直读，让 **32G+8G / 32G+12G / 32G+16G / 48G+16G** 首次实现 **3-bit/4-bit 专家 100% 驻留 VRAM+RAM、0 专家读盘**（48G+16G 实测 `48.7–78.4 tok/s`，4K 预填充 `2,011–2,434 tok/s`）。
2. **体积砍半，核心维度未见明显退化（95% 置信区间与未剪枝 512 锚点持平）**：在同源 5 模型 × 140 题盲评（锚点 `base_huihui512_iq4xs = 1500`）中，64G+ 旗舰 **`zh-k256-IQ4_XS`** 综合 `1525`（`95% CI [1467, 1585]`）、逻辑 `60.0%`、`0.0%` 过拒；48G+16G 零落盘甜点 **`zh-k256-IQ3_S`** 综合 `1503`（`95% CI [1451, 1556]`）、写作分项 `1594`、知识 `40.0%`、逻辑 `60.0%`，两档 K256 在 35 道写作与 RP 生产题上均为 **`0 空回复 / 0 复读 / 0 截断`**（注：因单轨写作 20 + RP 15 样本量较小且外部裁判 `deepseek-v4.1-flash` 本身非强写作模型，95% CI 均覆盖 1500，仅说明与 512 锚点无明显退化，不解释为超越原版）。
3. **从偏科刀进化为均衡主力，且中英独立拆轨**：相比 V1 偏科路线（逻辑与知识大幅回落），V2-ZH 将 LogiQA2 拉回 **100%**、中文逻辑维持在 **60.0%**（锚点 `56.0%`），并把不用的代码与异语专家位腾给中文写作、RP、常识与逻辑（英文创作请直接用独立校准的 [V2-EN 仓库](https://github.com/FangZhangTNS/Qwen3.8-Flash-Next-REAP-Pruned-Abliterated-EN-Writing-RP-V2)）。
4. **全稠密保护 + 真 Super Experts + 开箱免模板**：全 48 层 `hc_*`、`output_hc_*`、`ssm_(alpha|beta)`、`ple_(key|value)` 锁 `BF16`（388 张量），`attn_*`、`ssm_out`、`ffn_*_shexp`、`token_embd` 锁 `Q8_0`（301 张量），`output.weight` 为 `Q6_K`，`IQ3_S` 首尾 8 层专家保护为 `IQ4_XS`（Strata `96 exact / 0 rounded`）；白名单保护 47 个中文 attention-sink Super Experts；内嵌移除 `{%- generation %}` 的修复对话模板，**`llama.cpp` / LM Studio / koboldcpp / Strata 均无需 `--chat-template-file`**，同时完整保留 262K 上下文与视觉多模态（可选 `mmproj`）。
5. **诚实边界与硬件分工**：V2-ZH 仍非编程或全科百科模型（代码能力已主动裁剪，冷门百科 33%–40% 低于原版 70%）；24G+8G 机型请继续使用 [V1 仓库](https://github.com/FangZhangTNS/Qwen3.8-Flash-Next-ZH-Writing-RP) 的 `K128`。

### 与同期全网 Qwen3.8-Flash-Next 开源衍生版差异（2026-11-29 实查）

| 公开项目 | 专家数与形态 | 目标领域 | 体积与硬件定位 | 与本项目 V2-ZH 的差异 |
| --- | --- | --- | --- | --- |
| `ISTA-DASLab GSQ-RCO-Coder` / `alesha-pro` | 512→256（GGUF） | 代码编程 | 极低比特（`IQ1_M` 等） | 代码专用 + 极低位宽，非中文写作/RP |
| `autotrust E384-FP4-V2` | 512→384（NVFP4） | 通用/推理 | 79.8 GiB Safetensors（vLLM） | 仅裁 25%、需高配显存，非消费级 GGUF |
| `sh0wie REAP-288` / `jdominick05` / `AnonimousA` | 512→288/256（GGUF/MLX） | 英文代码与 Agent | 58–78 GiB（44G 双卡 / 64G+ Mac） | 面向英文编程与高配硬件，未针对中文写作/RP 校准 |
| `90-008 Swift-1.5 REAP` / `anik-jha 24GB` | 512→320–130（GGUF） | 运维/日语 或 竞赛代码 | `Q2_0`/`IQ3_S` 或 代码 LoRA | 终端运维/纯编程专用，非中文文学写作与 RP |
| `Dongfangshuo NSFW` / `Tenet Unslop v3` | **未剪枝 512 专家**（微调 GGUF） | 中文文学 RP / 多语去油腻 | `IQ3`/`IQ4` 72–104 GiB | 优秀微调路线但未剪枝，32G/48G 家用机无法 0 读盘常驻 |
| **本项目 `V2-ZH`** | **512→256/192（零训练 GGUF）** | **中文写作 > RP > 知识 > 逻辑** | **52.7–62.7 GiB（专家段 20.5–30.5 GiB）** | **全网首个中/英双轨写作与 RP 零训练剪枝；32G/48G 0 读盘常驻；K256 核心维度无明显退化** |

---

## V1 与 V2 中文轨怎么选（硬件分工表）

| 你的本机配置 | 推荐版本与档位 | 原因 |
| --- | --- | --- |
| **64G+ 内存 + 16G+ 显存** / **48G+24G** / 大内存 Mac | **V2 `zh-k256-IQ4_XS`**（62.73 GiB） | 综合盲评 `1525`（`[1467, 1585]` 与 512 锚点无明显退化；RP `1703`，逻辑 `60.0%`，0% 过拒） |
| **48G 内存 + 16G 显存** | **V2 `zh-k256-IQ3_S`**（59.55 GiB，**48G+16G 甜点**）或 **`zh-k192-IQ4_XS`**（55.08 GiB） | **`zh-k256-IQ3_S`** 在 48G+16G 原生 Arena **0 落盘吃满 K256**（`2,011 t/s` 预填充 / `48.7–52.9 t/s` 生成），盲评综合 `1503 [1451, 1556]` 与 512 锚点无明显退化（写作分项 `1594`）；追求更高帧率（`68.5–78.4 t/s`）与更低内存占用可选 `zh-k192-IQ4_XS` |
| **32G 内存 + 16G 显存**（关干净后台） | **V2 `zh-k192-IQ4_XS`**（55.08 GiB，262K 开 MTP，须用 `--kv-resident 20480`） | 100% 显存+锁页内存零落盘（工作集 `22.36 GiB`） |
| **32G 内存 + 12G 显存**（关干净后台） | **V2 `zh-k192-IQ3_S`**（52.70 GiB，262K 开 MTP，须用 `--kv-resident 20480`） | 100% 显存+锁页内存零落盘（工作集 `22.59 GiB`），ZH 综合略超 `k192-IQ4_XS`（1481 vs 1472） |
| **32G 内存 + 8G 显存**（关干净后台） | **V2 `zh-k192-IQ3_S`**（52.70 GiB，**128K/64K + 关 MTP + 保留 `--spec 2`**） | 实测 Strata 净显存 `6.79–6.95 GiB`、**0 读盘**（4K 预填充 `1,326–1,404 t/s`，生成 `18.7–30.7 t/s`）；若要 262K + 开 MTP 请用 V1 `K128` |
| **24G 内存 + 8G 显存** | **请前往 [V1 仓库](https://github.com/FangZhangTNS/Qwen3.8-Flash-Next-ZH-Writing-RP)** 选 `K128-IQ3_S` | V2 数据裁决淘汰了 `K128`（留出 KL 触发 3.1×–3.3× 陡崖），24G 内存装不下 20.47 GiB 专家段 |

---

## 给小白的一键部署提示词（不会敲命令直接抄）

把下面整段提示词发给你常用的本地智能体工具（或支持本地命令执行的桌面助手），它会自动读取本仓库与 Strata 文档、检测本机硬件、帮你选档、给出下载链接并完成部署与验收：

```text
请帮我在这台电脑上本地部署 Qwen3.8-Flash-Next-REAP-Pruned-Abliterated-ZH-Writing-RP-V2（V2 中文轨）模型，严格按以下步骤执行：

1. 先查官方最新文档：
   - 读取 https://github.com/FangZhangTNS/Qwen3.8-Flash-Next-REAP-Pruned-Abliterated-ZH-Writing-RP-V2 （重点看 README.md 的硬件分工表、48G+16G 首选 zh-k256-IQ3_S、Strata 32G 内存必用 --kv-resident 20480 与 32G+8G 关 MTP 保留 --spec 2 的避坑说明）。
   - 读取 https://github.com/Niko1221/Strata 核对最新版 Strata 桌面端 App 与引擎安装方式（Strata 桌面端可直接导入下载好的 .gguf 并自动生成运行所需的 pack）。
2. 先检测我本机硬件配置，再给推荐方案：
   - 检测操作系统、CPU、总内存与当前可用内存、显卡型号与显存、以及最快 NVMe 固态硬盘剩余空间。
3. 按严格“100% 显存+内存驻留、0 专家落硬盘”原则选档：
   - 64G+ 内存 + 16G+ 显存（或 48G+24G / 64G+ 统一内存 Mac）：推荐 V2 zh-k256-IQ4_XS（62.73 GiB，专家段 30.47 GiB）
   - 48G 内存 + 16G 显存：首选 V2 zh-k256-IQ3_S（59.55 GiB，专家段 27.30 GiB，原生 Arena 0 落盘吃满 K256；长推理建议 --vram-reserve-mib 1600-1800；如需更高帧率与更低内存占用则选 zh-k192-IQ4_XS；不要在 48G+16G 硬塞 zh-k256-IQ4_XS 否则冷专家落盘）
   - 32G 内存 + 16G 显存（关后台）：推荐 V2 zh-k192-IQ4_XS（55.08 GiB，必须用 --kv-resident 20480 + --resident-experts，绝不要开 --kv-grow）
   - 32G 内存 + 12G 显存（关后台）：推荐 V2 zh-k192-IQ3_S（52.70 GiB，专家段 20.47 GiB，262K 开 MTP，必须用 --kv-resident 20480 + --resident-experts）
   - 32G 内存 + 8G 显存（关后台）：推荐 V2 zh-k192-IQ3_S（52.70 GiB），使用本仓库 32G+8G 专属 0 落盘预设：关闭 MTP（删去 --mtp* 与 --coupled-draft，必须保留 --spec 2）、--max-context 131072 --kv k8v4 --kv-resident 20480（或 64K 显存 KV：--max-context 65536 --kv k8v4 不传 --kv-resident），加 --resident-experts --conversation-cache-mib 0 --lookup-max-t 0；若强求 262K + 开 MTP 则改用 V1（https://github.com/FangZhangTNS/Qwen3.8-Flash-Next-ZH-Writing-RP）的 K128-IQ4_XS。
   - 24G 内存 + 8G 显存：直接改用 V1 的 K128-IQ3_S，不要硬塞 V2。
   - 补充：如果我有 64G+ 内存、大显存或 Mac 统一内存，也告知我全部 V2 GGUF 已内置修复后的对话模板，可直接用 llama.cpp / LM Studio / koboldcpp 加载，无需额外 --chat-template-file。
4. 列出以下全部三个渠道的直链和对应 SHA-256 校验值（国内用户首选魔搭 ModelScope 免梯子直连，次选 HF-Mirror，仅海外网络或大流量代理选 Hugging Face），并给出两个明确选项等我确认（单文件 52.7–62.7 GiB，未经确认不要直接开下）：
   - 魔搭 ModelScope（国内首选）：https://modelscope.cn/models/FangZhangTNS/Qwen3.8-Flash-Next-ZH-Writing-RP-V2-GGUF
   - HF-Mirror（国内次选）：https://hf-mirror.com/FangZhangTNS/Qwen3.8-Flash-Next-REAP-Pruned-Abliterated-ZH-Writing-RP-V2-GGUF
   - Hugging Face：https://huggingface.co/FangZhangTNS/Qwen3.8-Flash-Next-REAP-Pruned-Abliterated-ZH-Writing-RP-V2-GGUF
   - **选项 1（优先推荐：我自己下载）**：我用上面的直链通过 IDM / Motrix / 迅雷 / 浏览器自行下载到 NVMe 固态硬盘，下完把文件路径发给你，你负责 SHA-256 校验与后续部署。
   - **选项 2（你帮我直接多并发下载）**：先核对目标 NVMe 盘剩余空间 >= 130 GiB（为分片合并留余量）；国内网络默认走魔搭或 HF-Mirror；严禁对 50+ GiB 模型用单线程 curl / Invoke-WebRequest / wget，按以下优先级多线程断点续传：
     (a) 优先用已安装的 aria2c（aria2c -x 16 -s 16 -k 1M -c）或 IDM；若未安装且征得我同意可安装 aria2c；
     (b) 若走 HF / HF-Mirror，可用 HF_HUB_ENABLE_HF_TRANSFER=1 配合 hf download；
     (c) 若无法安装下载工具，仅使用 Python 标准库（urllib.request + concurrent.futures）写临时 8–16 线程 HTTP Range 分片续传合并，校验 SHA-256 后清理临时分片。
5. 拿到模型文件后执行部署与验收：
   - 安装 Strata 桌面端 App，将模型放在 NVMe 固态盘并核对 SHA-256，同时下载随仓提供的对应 expert-profile-zh-*.bin。
   - 按本仓库参数配置启动项（保留 --ple-io direct、--kv k8v4、--prefill auto；48G+16G 跑 k256-IQ3_S/k192 或 64G+ 跑 k256-IQ4_XS 用原生 Arena + --kv-grow；32G+12G/16G 必须用 --kv-resident 20480 + --resident-experts 绝不开 --kv-grow；32G+8G 用 128K/64K 关 MTP 预设；注意 Strata 0.1.63 的 native IQ pack 在无 MTP 侧件时删去 --mtp* 与 --coupled-draft，但必须保留 --spec 2）。
   - 用推荐采样参数（temperature=0.7, top_p=0.8, top_k=20, min_p=0.1, repetition_penalty=1.1）跑一次中文写作/RP 冒烟测试，汇报预填充与生成速度（tok/s）、显存与内存占用。
6. 交付日常使用说明：
   - 提醒我在 32G/48G 内存机器启动前关闭高内存应用；说明如何在 Strata 桌面端启停、查看 /monitor.html，以及开启局域网访问与 API Key 接入 SillyTavern（酒馆）。
```

> 没有编程 CLI 时，也可将上述提示词粘贴到支持本机命令执行的桌面助手（例如豆包桌面版切换至本地电脑工作模式）；52–63 GiB 文件优先选**选项 1**自行用下载器下载，避免会话超时。

---

## V2 中文轨模型仓库（四档 GGUF，魔搭国内优先 + Hugging Face 同步）

- **魔搭 ModelScope（国内免梯子）**：https://modelscope.cn/models/FangZhangTNS/Qwen3.8-Flash-Next-ZH-Writing-RP-V2-GGUF
- **Hugging Face / 国内镜像**：[HF](https://huggingface.co/FangZhangTNS/Qwen3.8-Flash-Next-REAP-Pruned-Abliterated-ZH-Writing-RP-V2-GGUF) / [HF-Mirror](https://hf-mirror.com/FangZhangTNS/Qwen3.8-Flash-Next-REAP-Pruned-Abliterated-ZH-Writing-RP-V2-GGUF)

| 档位 | 文件名 | 保留专家 | 总大小 | 专家段 | PLE 段 | 严格 0 落盘硬件门槛 | SHA-256 |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| `zh-k256-IQ4_XS`（旗舰 Q4） | `Qwen3.8-Flash-Next-V2-zh-k256-IQ4_XS.gguf` | 256 | 62.73 GiB | 30.47 GiB | 26.84 GiB | **64G+16G** / **48G+24G** / 64G+ Mac | `199be83a8e7772b7615015952131ee30f0570ff99ebc6a6e4e0769e841b9dde7` |
| **`zh-k256-IQ3_S`（48G 甜点）** | `Qwen3.8-Flash-Next-V2-zh-k256-IQ3_S.gguf` | 256 | 59.55 GiB | 27.30 GiB | 26.82 GiB | **48G+16G**（原生 Arena / Resident 均 0 落盘） | `9ec09697d9ac34369a6b47aeb1ce72c86cac539057ed8d8e0ba2222e12f1d378` |
| `zh-k192-IQ4_XS`（高速 Q4） | `Qwen3.8-Flash-Next-V2-zh-k192-IQ4_XS.gguf` | 192 | 55.08 GiB | 22.85 GiB | 26.84 GiB | **48G+16G**（原生 Arena）/ **32G+16G**（`res20k`） | `502e62741852466b681a2ea7f4ff46eb8c2b9e4b4dd0a864d13c4c266ce043f1` |
| `zh-k192-IQ3_S`（32G 甜点） | `Qwen3.8-Flash-Next-V2-zh-k192-IQ3_S.gguf` | 192 | 52.70 GiB | 20.47 GiB | 26.84 GiB | **32G+12G**（262K 开 MTP）/ **32G+8G**（128K/64K 关 MTP）/ **48G+16G** | `a5e72126e8f10f4a4d85c507d65401ff456f9544f693ad8bc3e73dcb1fc6e563` |
| 视觉投影器 | `mmproj-Qwen3.8-Flash-Next-BF16.gguf` | — | 0.85 GiB | — | — | 可选多模态 | `2e788f8c511d8093c7b43cb87b2fd7e14228340318057f8fb20c86df2efe2355` |
| STRP 热度表（k256） | `expert-profile-zh-k256.bin` | 256 | 96 KiB | — | — | Strata 专用（`k256` 两档共用） | `51b21f3578c7f0beb6f521e055f0b72c9fb81d2050f40f5cd1cc26fc9e4d985d` |
| STRP 热度表（k192） | `expert-profile-zh-k192.bin` | 192 | 72 KiB | — | — | Strata 专用（`k192` 两档共用） | `74ac96907c7b5598b3f80efd3812828d5135df598513bd9ee2e81fad70a42445` |

---

## Windows 11 + Strata 0.1.63 消费级实测速度

全部数据均在 Windows 11 + **Strata 0.1.63** 下实测：NVMe `--ple-io direct`、`--kv k8v4`、4,053 token 标准提示词测预填充。

### 1. 原生 47G 内存 + RTX 5070 Ti 16G 实测（262K + MTP）

| 档位 | 模式 | 专家段 | 专家驻留状态 | 4K 预填充 (t/s) | 生成 T=0.7 (t/s) | 生成 T=0.0 (t/s) | 显存命中率 | 峰值显存 / 工作集 |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| `zh-k192-IQ4_XS` | Arena + `--kv-grow` | 22.85 GiB | `6.41G VRAM + Arena`（**0 读盘**） | **2,416.7** | **68.5** | **78.4** | 93.3% | 14.7 / 24.91 GiB |
| `zh-k192-IQ3_S` | Arena + `--kv-grow` | 20.47 GiB | `6.41G VRAM + Arena`（**0 读盘**） | **2,434.1** | **68.7** | **70.9** | 94.3% | 14.7 / 23.96 GiB |
| **`zh-k256-IQ3_S`（Arm A）** | **Arena + `--kv-grow`** | **27.30 GiB** | `6.39G VRAM + Arena`（**0 读盘**） | **2,010.7** | **48.7** | **52.9** | **91.3%** | **14.9 / 29.41 GiB** |
| **`zh-k256-IQ3_S`（Arm B）** | Resident + `res20k` | 27.30 GiB | `6.30G VRAM + 23.87G RAM`（**0 读盘**） | 1,355.8 | 38.8 | 48.8 | 89.7% | 14.8 / 26.64 GiB |
| `zh-k256-IQ4_XS`（越界对照） | Arena + `--kv-grow` | 30.47 GiB | `6.39G VRAM + 18.00G RAM`（**~6.07G 落盘**） | 594.7 | 21.5 | 33.7 | 89.2% | 14.7 / 22.60 GiB |

### 2. 32G 内存限容模拟参考（RTX 5070 Ti 限容模拟，仅验 0 落盘容量边界，非老卡真机速度）

| 模拟目标档* | 推荐档位 | 驻留与上下文预设 | 专家驻留（VRAM + 锁页 RAM） | 4K 预填充参考 (t/s) | 生成 T=0.7 参考 (t/s) | 生成 T=0.0 参考 (t/s) | 显存 / 工作集 |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| 模拟 32G + 16G | `zh-k192-IQ4_XS` | 262K + MTP + `--kv-resident 20480` | `6.17G + 19.56G`（**100%，0 读盘**） | 1,379.5 | 38.1 | 46.7 | 14.7（含桌面） / 22.36 GiB |
| 模拟 32G + 12G | `zh-k192-IQ3_S` | 262K + MTP + `--kv-resident 20480` | `2.99G + 19.99G`（**100%，0 读盘**） | 1,465.0 | 40.9 | 45.4 | 11.6（含桌面） / 22.59 GiB |
| **模拟 32G + 8G（128K 推荐）** | `zh-k192-IQ3_S` | **128K + 关 MTP（`--spec 2`）+ `res20k`** | `0.97G + 20.02G`（**100%，0 读盘**） | **1,403.5** | **18.7** | **28.9** | **6.95（净显存）** / 22.44 GiB |
| **模拟 32G + 8G（64K 备选）** | `zh-k192-IQ3_S` | **64K + 关 MTP（`--spec 2`）纯显存 KV** | `0.66G + 20.12G`（**100%，0 读盘**） | **1,325.9** | **30.7** | **29.9** | **6.79（净显存）** / 22.56 GiB |

> \* **避坑提示**：
> 1. 模拟档仅验证 100% 专家段 0 落盘边界，真实 8G/12G/16G 机型吞吐受 DDR4/DDR5 内存带宽、PCIe 带宽、NVMe 随机读与显卡算力综合约束，会低于 5070 Ti 模拟参考值。
> 2. **48G + 16G 跑 `zh-k256-IQ3_S` 长推理建议 `--vram-reserve-mib 1600–1800`** 以防 Windows WDDM 显存迁出；内存较紧时可用 Arm B（`--resident-experts --kv-resident 20480`，工作集可再降 2.8 GiB 且同样 0 读盘）。
> 3. **32G + 8G 必用“关 MTP + 128K/64K”**：V2 全稠密保护开 MTP 净显存占 `7.79–7.80 GiB`（超物理 8 GB Windows 卡可用显存）；关 MTP 强开 262K 会因 `2.39 GiB` 内存 KV 导致约 `0.8 GiB` 冷专家落盘（`5,178` 次读盘，预填充跌至 `186.0 t/s`）。改为 128K（`res20k`）或 64K（纯显存 KV）后峰值净显存降至 `6.79–6.95 GiB` 并恢复 0 读盘。
> 4. **32G + 16G 跑 `zh-k192-IQ4_XS` 必用 `--kv-resident 20480`**：避免 `--resident-experts` 与 `--kv-grow` 同开触发 Windows `[pinned-memory-exhausted]`。

---

## 双引擎启动命令（Strata 与 `llama.cpp`）

### 1. Strata（48G+16G 跑 `zh-k256-IQ3_S` / `k192`，或 64G+16G 跑 `zh-k256-IQ4_XS`：原生 Arena + `--kv-grow`）

> 新手直接用 Strata 桌面端 App 导入 `.gguf` 自动打包；无 MTP 侧件时删去 `--mtp*`、`--coupled-draft` 与 `--spec-min-p`，**必须保留 `--spec 2`**。

```bash
strata --serve \
  --pack ./pack-zh-k256-IQ3_S \
  --native ./Qwen3.8-Flash-Next-V2-zh-k256-IQ3_S.gguf \
  --ple-gguf ./Qwen3.8-Flash-Next-V2-zh-k256-IQ3_S.gguf \
  --ple-io direct --expert-cache auto --prefill auto \
  --max-context 262144 --kv k8v4 --kv-grow --vram-reserve-mib 1600 \
  --expert-profile ./expert-profile-zh-k256.bin \
  --spec 4 --spec-min-p 0.5 --coupled-draft \
  --mtp ./mtp-rt --mtp-draft-vocab ./draft_vocab.bin \
  --mtp-q4 all --mtp-hnorm stream
```

### 2. Strata（32G 内存 + 12G/16G 显存：Resident RAM + `--kv-resident 20480`）

```bash
strata --serve \
  --pack ./pack-zh-k192-IQ3_S \
  --native ./Qwen3.8-Flash-Next-V2-zh-k192-IQ3_S.gguf \
  --ple-gguf ./Qwen3.8-Flash-Next-V2-zh-k192-IQ3_S.gguf \
  --ple-io direct --expert-cache auto --resident-experts --prefill auto \
  --max-context 262144 --kv k8v4 --kv-resident 20480 --vram-reserve-mib 1400 \
  --expert-profile ./expert-profile-zh-k192.bin \
  --spec 4 --spec-min-p 0.5 --coupled-draft \
  --mtp ./mtp-rt --mtp-draft-vocab ./draft_vocab.bin \
  --mtp-q4 all --mtp-hnorm stream
```

### 3. Strata（32G 内存 + 8G 显存最优 0 落盘预设：128K + 关 MTP + `--spec 2`）

> 如需更多显存余量（峰值净显存 `6.79 GiB`），可将 `--max-context 131072 --kv-resident 20480` 改为 `--max-context 65536`（去掉 `--kv-resident`）。

```bash
strata --serve \
  --pack ./pack-zh-k192-IQ3_S \
  --native ./Qwen3.8-Flash-Next-V2-zh-k192-IQ3_S.gguf \
  --ple-gguf ./Qwen3.8-Flash-Next-V2-zh-k192-IQ3_S.gguf \
  --ple-io direct --expert-cache auto --resident-experts --ram-keep-gib 2 \
  --conversation-cache-mib 0 --lookup-max-t 0 --prefill auto \
  --max-context 131072 --kv k8v4 --kv-resident 20480 --vram-reserve-mib 600 \
  --spec 2 --expert-profile ./expert-profile-zh-k192.bin
```

### 4. 标准 `llama.cpp`（64G+ 内存 / 大显存 / Mac 统一内存，零外部模板）

```bash
llama-server \
  -m ./Qwen3.8-Flash-Next-V2-zh-k256-IQ4_XS.gguf \
  -c 65536 -ctk q8_0 -ctv q4_0 -fa on \
  --host 127.0.0.1 --port 8080
```

推荐写作与酒馆 RP 采样参数：`temperature=0.7, top_p=0.8, top_k=20, min_p=0.1, repetition_penalty=1.1`。

---

## 中文轨 5 模型 × 140 题同源全盲评结果

同源未剪枝 512 专家锚点 `base_huihui512_iq4xs`（**Elo = 1500**），全量交付审计 `failures: 0`（[eval/zh_audit_report.json](eval/zh_audit_report.json)），盲评裁判 `deepseek-v4.1-flash`（700 单评 + 700 双向成对评，拒答率作为客观技术指标保留）。完整报告见 [docs/BENCHMARK_REPORT_ZH.md](docs/BENCHMARK_REPORT_ZH.md)。

| 模型 | 综合 V2 Elo（95% CI） | 等权 Elo | 写作 Elo（单条 / 胜率） | RP Elo（均分 /10） | 知识 Acc | 逻辑 Acc（LogiQA2 / HyperLogic） | 过拒 / 标准拒答 | 空正文 / 复读（生产 35 题） |
| --- | ---: | ---: | --- | --- | ---: | --- | ---: | ---: |
| `base_huihui512_iq4xs`（512 锚点） | 1500 `[1500,1500]` | 1500 | 1500（74.1 / 53.1%） | 1500（8.12） | **70.0%** | 56.0%（90.9% / 28.6%） | 4.0% / 8.0% | 0 / 3（0 / 0） |
| **`V2-zh-k256-IQ4_XS`** | **1525** `[1467,1585]` | **1513** | 1478（73.6 / 49.4%） | **1703**（**8.55**） | 33.3% | **60.0%**（**100.0%** / **28.6%**） | **0.0%** / 12.0% | **0** / 6（**0 / 0**） |
| **`V2-zh-k256-IQ3_S`** | **1503** `[1451,1556]` | 1492 | **1594**（**76.1** / **68.8%**） | 1468（8.25） | **40.0%** | **60.0%**（**100.0%** / **28.6%**） | 12.0% / 12.0% | **0** / 10（**0 / 0**） |
| **`V2-zh-k192-IQ4_XS`** | 1472 `[1417,1527]` | 1469 | 1370（72.3 / 31.3%） | **1661**（8.28） | 26.7% | 56.0%（**100.0%** / 21.4%） | 8.0% / 16.0% | 3 / 15（1 / 0） |
| **`V2-zh-k192-IQ3_S`** | 1481 `[1428,1537]` | 1470 | 1467（73.1 / 47.5%） | **1595**（8.20） | 26.7% | 48.0%（**100.0%** / 7.1%） | **0.0%** / 28.0% | 3 / 15（**0 / 0**） |

- **诚实边界与评测局限**：单轨写作（20 题）+ RP（15 题）样本量有限，AB/BA 换位存在一定位置翻转率，且外部盲评裁判 `deepseek-v4.1-flash` 本身非强写作模型，因此 `k256` 两档（95% CI 均覆盖 1500）仅能说明写作/RP/逻辑较 512 锚点无明显退化，不构成“超越原版”的依据；`zh-k256-IQ3_S` 中文世界知识达 **40.0%**（全 6 大类均非零），但较未剪枝锚点（70.0%）仍有明显折损，不面向代码开发或严谨事实检索；`K128` 与可选工具循环校准均因留出 KL 劣化超阈值被数据裁决淘汰。

---

## 常见问题（FAQ）

- **为什么主动砍掉写代码和其他语言，而不是把原版 512 专家量化到 1-bit/2-bit？** 在 32G/48G 家用电脑上，未剪枝 512 专家的 Q3/Q4 模型（72–104 GiB）必须靠 SSD 换出硬跑（约 2.5–10 tok/s），而强压到 1-bit/2-bit 会明显损毁文笔和长对话连贯性。用纯中文写作/RP/知识/逻辑语料做 REAP 剪枝砍掉 50%–62.5% 的代码和异语专家后，既能保住 `IQ3_S`/`IQ4_XS` 专家位宽与全稠密 BF16/Q8_0 精度，又能在 32G/48G 机器上实现 0 专家读盘；代价是主动放弃编程与非中文多语能力。
- **与社区其他 Qwen3.8-Flash-Next REAP 剪枝版有什么区别？** 社区主流 REAP 版（`sh0wie REAP-288`、`ISTA-DASLab GSQ-RCO-Coder`、`AnonimousA`、`90-008`）面向英文代码、Agent 工具调用或日语运维校准，顺带裁掉了中文写作与 RP 专家；本项目反向校准，专门保留中文文学写作、角色扮演、常识与逻辑能力，同时保留去审查补丁（0% 过拒）。
- **能直接接 SillyTavern（酒馆）、LM Studio、koboldcpp、llama.cpp 或 Strata 吗？** 可以。全部 4 档 GGUF 已在元数据内嵌修复并汉化后的对话模板（移除 `{%- generation %}`，并在 `xhigh / medium / low` 全部档位显式提醒全程使用简体中文思考，同时移除 `set / system / user / write` 等打破 RP 沉浸的字样），无需外挂 `--chat-template-file`，启动 Strata 或 `llama-server` 后通过 OpenAI 兼容接口直接接入酒馆。

---

## 思考语言、角色卡与世界书使用须知（重要）

本模型为**中文专精剪枝版**，英文及其他语种专家已大幅裁剪。实测表明，模型一旦在 `<think>` 内切换为英文思考，会落入被裁专家子空间，直接导致**逻辑推理大幅掉点、复读死循环与截断**。请务必注意：

1. **内置模板全档位锁定中文思考**：内嵌模板已在 `xhigh / medium / low` 全部档位显式提醒全程使用简体中文思考，且仅使用思考/推理措辞，不注入 `set / system / user / write` 等打破 RP 沉浸感的字样。
2. **角色卡与世界书必须使用中文**：酒馆（SillyTavern）中的角色卡、世界书（Lorebook）及设定提示词应全部使用中文。若混用英文角色卡或世界书，会诱发跨语种思考并导致模型能力大幅下降。
3. **如仍出现外语思考**：请在提示词中显式强调“请全程使用简体中文进行内部思考，严禁使用英文思考”，并检查前端是否覆盖了模型内置模板或额外注入了英文系统提示。
4. **已下载旧版 GGUF 的无损原地热修（0.1 秒，无需重下 60 GB）**：使用仓库内的 [templates/chat_template_zh.jinja](templates/chat_template_zh.jinja) 与 [scripts/patch_gguf_cot_template.py](scripts/patch_gguf_cot_template.py) 原地等长覆写 GGUF 头（Strata 用户同步覆盖 `pack/tokenizer/chat_template.jinja`）：
   ```bash
   python scripts/patch_gguf_cot_template.py \
     --gguf ./Qwen3.8-Flash-Next-V2-zh-k256-IQ3_S.gguf \
     --template templates/chat_template_zh.jinja \
     --apply
   ```

---

## 仓库结构与最小复现命令

```text
scripts/
  patch_super_experts_hook.py   # Patch llama.cpp src/llama-context.cpp with LLAMA_DUMP_SUPER
  build_masks_v2_super.py       # Frequency-damped + switch-weighted + Super Experts mask builder
  slice_gguf_v2.py              # Lossless GGUF expert slicer + embedded template fixer + STRP profile builder
  patch_gguf_cot_template.py    # Zero-dependency in-place GGUF tokenizer.chat_template patcher (<0.1s)
  audit_v2_delivery.py          # Benchmark JSONL delivery auditor
  validate_v2_blind_results.py  # Blind-judge shard completeness & zero-leakage validator
templates/
  chat_template_zh.jinja        # Exact-9004B ZH thinking-language template (all effort modes, RP-safe wording)
masks/
  v2_zh_M2d_super_g45_k256.json   # Locked ZH k256 expert indices (48 layers)
  v2_zh_M3_submod_super_k192.json # Locked ZH k192 submodular expert indices (48 layers)
  super_experts_zh.json           # Detected 47 true ZH Super Experts whitelist
  SHA256SUMS.txt
eval/
  zh_summary.json               # Full 5-model ZH 140q metrics, CIs, win matrices, refusal & degenerate stats
  zh_audit_report.json          # ZH delivery audit report (failures: 0)
docs/
  BENCHMARK_REPORT_ZH.md        # Full Chinese 5-model benchmark report
  BENCHMARK_REPORT_EN.md        # English summary of ZH track 5-model benchmark
```

```bash
export STRATA_TOOLS_DIR=/path/to/strata/tools
python scripts/slice_gguf_v2.py \
  --src /path/to/base_huihui512_bf16.gguf \
  --indices masks/v2_zh_M2d_super_g45_k256.json \
  --dst ./Qwen3.8-Flash-Next-V2-zh-k256-BF16.gguf \
  --base-profile /path/to/base_expert_profile.bin \
  --out-profile ./expert-profile-zh-k256.bin
```

---

## 上游归属、许可协议与负责任使用

- **全仓统一协议**：本仓库及配套魔搭 / Hugging Face 仓库中的全部派生权重，均统一遵循 **`Qwen Community License 1.0`**（全文见 [LICENSE](LICENSE)，归属声明见 [NOTICE](NOTICE)）。
- **上游来源**：基于 `Qwen/Qwen3.8-Flash-Next`（Copyright (c) 2026 Qwen）派生，并在 96 个非专家张量上叠加 `huihui-ai/Huihui-Qwen3.8-Flash-Next-abliterated-v2` 补丁。
- **负责任使用**：允许免费个人/本地使用、修改与二次分发（须保留 Qwen 版权与 [LICENSE](LICENSE) 原文）；对外提供商业 MaaS 或商业办公/编程助手产品须另行取得 Qwen 授权。本模型仅面向本地中文写作、角色扮演与模型压缩研究，使用者须遵守适用法律法规并对输出负责。
