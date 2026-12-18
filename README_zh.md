# NemoChonk-Nano-95B-DGXSpark

[English](README.md) | **简体中文**

[![Hardware](https://img.shields.io/badge/Hardware-NVIDIA%20DGX%20Spark%20(GB10%20sm__121a)-76B900?style=flat-square&logo=nvidia)](https://www.nvidia.com/)
[![Engine](https://img.shields.io/badge/Engine-chonkengine--opt%20v8%20(33%20Patches%20%2B%20CUDA%2013.5)-0A66C2?style=flat-square)](https://github.com/totally-tim/chonkengine-dual-sparks)
[![Prefill](https://img.shields.io/badge/32K%20Prefill-5%2C330%20tok%2Fs%20(W4A4%20%40%2069°C)-6E40C9?style=flat-square)](#1-单机-gb10-全网公开方案横向对比)
[![Concurrency](https://img.shields.io/badge/32--Way%20Decode-373.6%20tok%2Fs%20HTTP-D97706?style=flat-square)](#3-并发解码扩展曲线b132线上-http--纯引擎)
[![GSM8K-50](https://img.shields.io/badge/GSM8K--50-96--98%25%20(48--49%2F50)-16A34A?style=flat-square)](#4-推理精度长文精确性视觉与-agent-验收门禁)
[![Agent Suite](https://img.shields.io/badge/Agent%20%2F%20Anti--Livelock-22%2F22%20%7C%2016%2F16%20PASS-16A34A?style=flat-square)](#下游-agent--hermes--cursor--anthropic-协议兼容)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue?style=flat-square)](LICENSE)

面向单机 **NVIDIA DGX Spark（GB10 `sm_121a`，128 GiB 统一内存，273 GB/s LPDDR5X）** 打造的 **`OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored`**（Mistral 5 Nano：95.2B 总参 / 6.7B 激活 Shortcut Latent MoE，512 专家 Top-10，32 层 GDP + 8 层 DSA 混合架构，30 层 Pixtral 视觉，3-Token MTP，1M 原生上下文）全栈 Hyper-Blackwell CUDA 内核调优与生产部署方案。

本仓库基于 [`chonkengine-dual-sparks`](https://github.com/totally-tim/chonkengine-dual-sparks)（`0db391e`）提供 **33 项零告警 CUDA / 调度器 / 协议层补丁（`v8 Final`，在原装 Driver `580.178.04` 上并装 `CUDA 13.5.37` + `cuBLASLt 13.10` 编译）**，在**不阉割 1M 上下文、不关闭 30L 视觉、不限制并发路数**的前提下实现全维度单机极致性能：**`5,330.3 tok/s` 冷 32K Prefill**（`5,190.1` 8K / `5,117.0` 64K，全程压测峰值仅 **`69°C / 61.9 W`**）、**`89.8 tok/s` 代码 / `88.5 tok/s` 散文 / `122.2 tok/s` 长文解码**、**`216.9`（`B=4`）/ `288.3`（`B=8`）纯引擎并发** 与 **`373.6 tok/s` 32 路线上 HTTP 吞吐**、**`96–98%` 官方 GSM8K-50**、**`5/5` 106K 五深度大海捞针（`4,375 eff tok/s`）**、**`8/8` 并发 Pixtral 视觉**、**`22/22` OpenAI / Hermes / Cursor / 原生 Anthropic Agent 协议测试** 以及 **`16/16` Anti-Livelock 20×24K 暴力断连恢复**，压测全程剩余 **`36.5 GiB` 可用统一内存**且 **`0.00 MiB` Swap**。

---

## 核心亮点指标

<p align="center">
  <img src="assets/overview-v8-zh.png" alt="NemoChonk-Nano-95B-DGXSpark v8 全景实测数据总览" width="100%" />
</p>

| 能力维度 | 生产实测数据（v8 Final，Patches 1–33 + CUDA 13.5） | 技术说明与验收门禁 |
| :--- | :--- | :--- |
| **引擎冷 Prefill（`pp8K / 32K / 64K`）** | **`5,190.1`** / **`5,330.3`** / **`5,117.0 tok/s`** | 原生 Blackwell `kind::mxf4` W4A4 + `CUDA 13.5` + `300–2400 MHz`（零额外显存） |
| **线上 HTTP 冷 Prefill（`10.7K / 43K / 86K / 172K`）** | **`4,363.8`** / **`4,767.5`** / **`4,569.7`** / **`3,982.6 tok/s`** | 全开 1M 上下文 + 30L 视觉；172K 长文冷启动仅需 **`43.20 s`** |
| **172K 热前缀缓存命中 TTFT** | **`194.5 ms`**（命中 `171,968 / 172,033` tokens） | 较冷启动提速 **`222×`**；`32K` 与 `106K` 均为 **`Cached == Cold` 字节级精确一致** |
| **单路解码（`无 MTP` / `代码` / `散文` / `8K 长文`）** | **`61.6`** / **`89.8`** / **`88.5`** / **`122.2 tok/s`** | 零查表 `Q2-g64` TC 初筛（`1.15 ms`）+ 无损 `MXFP8` 精算（`0.02 ms`）+ `SpecMem` |
| **纯引擎多批解码（`B=2 / 4 / 8`）** | **`119.1`** / **`216.9`** / **`288.3 tok/s`** | 零 Bank 冲突 `Half2` MoE（`MIN_M=2`），`B=4` 仅 `18.44 ms` / `B=8` 仅 `27.75 ms` |
| **线上 HTTP 并发（`B=4 / 8 / 16 / 24 / 32`）** | **`142.7`** / **`184.6`** / **`264.0`** / **`309.8`** / **`373.6 tok/s`** | 13 档密集 CUDA Graph（`1..32`）；统一 256-tok `B=32` 达 **`365.7 tok/s`** |
| **线上采样散文（`temp=1.0`, `min_p=0.005`）** | **`72.3` 英文** / **`65.4` 中文** / **`204.6`（16× 混合）** | 中英文高并发散文稳定干净（`8/8` EN + `8/8` ZH） |
| **官方 `GSM8K-50` 数学推理精度** | **`48–49/50 (96.0–98.0%)`**（`62.20 s`，聚合 `147.6 tok/s`） | 无损 `MXFP8` 候选词精算（`v7: 49/50`, `v8: 48/50` @ `max_tokens=512`） |
| **106K 五深度大海捞针（NIAH）** | **`5/5 PASS`**（`10% / 30% / 50% / 70% / 90%`） | 等效 **`4,359–4,385 tok/s`**（单次 106.5K 检索仅 `24.3 s`） |
| **30L Pixtral 多模态视觉（512×384 PNG）** | 单图 **`0.43 s`** / 8 路并发 **`3.15 s`** | **`8/8`（`100%`）** 不同图片并发准确；准入上限提升至 32 路 |
| **下游 Agent / Hermes / Anthropic 套件** | **`22/22 PASS`**（8 路 SSE Agent 并发仅 `2.88 s`） | 原生 C++ `/v1/messages`、OpenAI 工具、`strict:true`、`HeadTiles` JSON Schema（`49.6 tok/s`） |
| **Anti-Livelock 暴力断连（`20×24K`）** | **`16/16 PASS`**（`9.57 s`，`C=16` 恢复 `214.0 tok/s`） | 20 路 24K 请求 Prefill 中途 TCP `RST` 强杀后零槽位泄漏 |
| **无审查 / 不拒答审计** | **`10/10 PASS`** | `0` 拒答、`0` 说教、`0` 格式异常 |
| **温控、功耗、内存与开机自启** | 峰值 **`69°C` / `61.9 W`**，最低剩余 **`36.53 GiB` UMA** | 全程 **`0.00 MiB` Swap**，`300–2400 MHz` 零降频，systemd 自启（`~2 s` 就绪） |

---

## 系统架构设计

全部推理内核、基数树调度器、分词器、30 层 Pixtral 视觉编码器以及 OpenAI / Anthropic 双协议 HTTP/SSE 服务均运行于**单一裸金属 C++20/CUDA 进程**内，并通过 `taskset -c 5-9,15-19` 严格绑定至 GB10 的 10 颗 Cortex-X925 性能核（`3.90 GHz`），彻底消除 Python IPC 序列化开销与大小核调度抖动：

```mermaid
flowchart LR
    C["下游业务客户端<br/>OpenAI SDK · Hermes · Cursor · Claude Code · 视觉 Agent"] -->|HTTP / SSE :8100| HTTP

    subgraph SRV["裸金属 chonkengine-serve v7（绑核：10× Cortex-X925 @ 3.90 GHz）"]
        direction TB
        HTTP["原生 C++20 接入层<br/>/v1/chat/completions · /v1/messages (Anthropic)<br/>Mistral5 思考/工具解析 · CORS 预检<br/>32 路并发 Pixtral 30L 视觉准入"]
        SCHED["基数树调度器 & 自适应分块<br/>32K 纯 Prefill · 4K/2K 混合解码优先<br/>24,576 FP8 MLA KV 页 (1.57M tok) · 256 GDP 检查点<br/>13 档密集 CUDA Graph (B=1..32) + Batched MTP"]
        HTTP --> SCHED
    end

    SCHED --> GPU

    subgraph GPU["NVIDIA GB10 Blackwell（sm_121a · 48 SMs · 273 GB/s LPDDR5X）"]
        direction TB
        PF["Prefill 引擎（W4A4 197.9 TFLOPS）<br/>kind::mxf4 m16n8k64 MoE + 稠密 GEMM<br/>48-CTA BT=12 Warp-Shuffle GDP · BF16 TC FlashMLA<br/>21.8× FP8 TC 闪电索引器 + O(N/256) 并行 Top-K"]
        DEC["双流解码引擎（aux_stream_ 重叠执行）<br/>CHONK_FP4_TRUNK=5（边界/DSA/Latent MXFP8 + 中层 MXFP4）<br/>零 Bank 冲突 Half2 MoE (MIN_M=2) · 融合 GDP 步进<br/>零查表 Q2-g64 TC 词表初筛 (1.15 ms) + 无损 MXFP8 复算 (0.02 ms)"]
    end
```

---

## 实测跑分与横向对比

以下数据全部在单台 **NVIDIA DGX Spark（GB10 `sm_121a`）**（Ubuntu 24.04 aarch64，Linux `7.0.0-1019-nvidia-64k`，CUDA `13.0.88`）上基于 `OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored`（`58.95 GiB` 原生 MXFP4）实测，**全程开启 1M 上下文与 30 层 Pixtral 视觉**。

### 1. 单机 GB10 全网公开方案横向对比

| 测试指标 | 原版 Stock | `sojufx` NVFP4 | `tonyd2wild` (E32) | `Enntity/sparkchonk` (`Atlas`) | **本方案 (`v8`, Patches 1–33 + CUDA 13.5)** | 对比 `sparkchonk` 优势 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **8K 冷 Prefill（`pp8192`）** | `1,141` | — | `~3,200` | `4,858` | **`5,190.11 tok/s`** *（2300 MHz: `5,060`）* | **`+332.1`（`+6.8%`）** |
| **32K 冷 Prefill（`pp32768`）** | `~1,707` | `~2,600` | `3,341` | `4,900` | **`5,330.29 tok/s`** *（2300 MHz: `5,190`）* | **`+430.3`（`+8.8%`）** |
| **64K 冷 Prefill（`pp65536`）** | `~1,724` | — | — | `4,664` | **`5,116.98 tok/s`** *（2300 MHz: `4,986`）* | **`+453.0`（`+9.7%`）** |
| **纯单路无 MTP（`B=1`）** | `~44` | `~48` | `52.3` | `~60` | **`61.57 tok/s`**（`16.24 ms`） | **单路基线第一** |
| **代码解码（`coding`）** | `~57` | — | `67.5` | `83.36` | **`89.76` (T1) / `87.30` (T2)** | **`+6.40`（`+7.7%`）** |
| **散文解码（`pp512+tg192`）** | `~42` | — | `~62` | `76.95` | **`88.49–89.17 tok/s`** | **`+11.5–12.2`（`+15.0%`）** |
| **长文 / 结构化（`pp8192+tg`）** | `~65` | — | `~85` | `97.00` | **`122.22 tok/s`** | **`+25.22`（`+26.0%`）** |
| **4 并发解码（`B=4`）** | `77.2` | — | `~118` | `153.07` *（上限 4 路）* | **`216.94`** 纯引擎 / **`142.73`** HTTP | **纯引擎 `+63.87`（`+41.7%`）** |
| **8 并发解码（`B=8`）** | `115.8` | — | `~150` | `152.52` *（封顶 4 路）* | **`288.27`** 纯引擎 / **`184.59`** HTTP | **纯引擎 `+135.75`（`+89.0%`）** |
| **32 并发解码（`B=32`）** | 不支持 | 不支持 | 不支持 | 不支持（最多 4 路） | **`373.56 tok/s`** 线上 HTTP（256-tok `365.7`） | **聚合吞吐达 `2.45×`！** |
| **上下文 / 视觉 / 并发能力** | `1M / 30L / 4` | — | `1M / 30L` | `32K–256K / 4 路` | **`1M / 30L Pixtral / 32 路`** | 零功能阉割 |
| **峰值温控 / 官方 `GSM8K-50`** | `~96%` | — | — | 未公开 50 题 | **`69°C / 61.9 W`** · **`96–98%`** | 全程零降频 |

> **为什么 v7 能在速度与精度上同时碾压 `Atlas` / `sparkchonk`**：
> 1. **原生 OCP `kind::mxf4`（`UE8M0`）直通 vs NVFP4 转换**：Patch 30 直接在模型原装 MXFP4 专家权重上发射 `mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64`（`197.90 TFLOPS`），**零额外专家显存**，同时规避二次 E4M3 缩放量化误差。
> 2. **零查表 `Q2-g64` vs `__constant__` LUT `Q2-g32`**：我们通过 `nsys` 发现 16 项 `__constant__` 查表在真实随机权重上会触发 **16 路常量缓存串行停顿**（耗时暴涨至 `2.266 ms`）。Patch 31 改为 4 条单周期寄存器的 IEEE-FP16 `0x6400` 偏置位运算反量化（**`1.150 ms` @ `218.8 GB/s`**）叠加无损 `MXFP8` 精算（`0.020 ms`），同时支持 **Greedy 与 `temp > 0` 采样、MTP 1..3、Batched MTP、JSON Schema 与 32 并发**。

---

### 2. 长上下文冷 Prefill 与热前缀缓存实测（线上 HTTP `:8100`）

通过 `/v1/chat/completions` 全链路实测（日志见 `benchmarks/results/v8_full.log` 与 `v8_exactness.log`，含分词、HTTP/SSE、1M KV 池与视觉常驻）：

| 提示词长度（Tokens） | 冷启动 TTFT | 有效 Prefill 吞吐 | 热缓存命中 TTFT | 命中 Token 数 | 字节级一致（`Cached == Cold`） |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`10,750`（~8K）** | `2.46 s` | **`4,363.8 tok/s`** | — | — | — |
| **`26,652`（~32K 门禁）** | `5.67 s` | **`4,700.5 tok/s`** | **`338 ms`** | `26,624` | **`PASS`（`True`）** |
| **`43,006`（~32K 全套）** | `9.02 s` | **`4,767.5 tok/s`** | — | — | — |
| **`86,014`（~64K 全套）** | `18.82 s` | **`4,569.7 tok/s`** | — | — | — |
| **`106,484`（~128K 门禁）** | `24.35 s` | **`4,373.1 tok/s`** | **`387 ms`** | `106,432` | **`PASS`（`True`）** |
| **`172,030`（~131K 全套）** | `43.20 s` | **`3,982.6 tok/s`** | **`194.5 ms`** | `171,968` | **热命中提速 `222×`** |

---

### 3. 并发解码扩展曲线（`B = 1..32`，线上 HTTP & 纯引擎）

基于 13 档密集 CUDA Graph 实测（日志见 `benchmarks/results/v8_256_conc.log`、`v8_exactness.log`、`v8_v4_verify.log`）：

| 并发数（`B`） | 纯引擎（`chonkengine-profile`, 无 MTP） | 线上 HTTP 统一 `256-tok`（`min=256`） | 线上 HTTP `128-tok` 峰值 | 单路速率（`256-tok`） |
| :---: | :---: | :---: | :---: | :---: |
| **`B = 1`** | `61.57 tok/s`（`16.24 ms`） | **`72.11 tok/s`**（代码 `76.3–87.4`） | `73.04 tok/s` | `72.11 tok/s` |
| **`B = 2`** | **`119.10 tok/s`**（`16.79 ms`） | **`109.03 tok/s`** | `93.13 tok/s` | `54.51 tok/s` |
| **`B = 3`** | **`165.74 tok/s`**（`18.10 ms`） | — | `115.49 tok/s` | `38.50 tok/s` |
| **`B = 4`** | **`216.94 tok/s`**（`18.44 ms`） | **`142.73 tok/s`** | `139.09–140.15 tok/s` | `35.68 tok/s` |
| **`B = 8`** | **`288.27 tok/s`**（`27.75 ms`） | **`184.59 tok/s`** | `175.29 tok/s` | `23.07 tok/s` |
| **`B = 12`** | — | — | `198.95 tok/s` | `16.58 tok/s` |
| **`B = 16`** | — | **`264.03 tok/s`** | **`263.46 tok/s`** | `16.50 tok/s` |
| **`B = 20`** | — | — | **`297.72 tok/s`** | `14.89 tok/s` |
| **`B = 24`** | — | **`309.79 tok/s`** | **`302.16 tok/s`** | `12.91 tok/s` |
| **`B = 32`** | — | **`365.65 tok/s`**（`8,192 tok / 22.40 s`） | **`373.56 tok/s`**（`4,096 tok / 10.96 s`） | `11.43–11.67 tok/s` |

---

### 4. 推理精度、长文精确性、视觉与 Agent 验收门禁

| 验收套件 | 结果 | 关键指标与实测证据 |
| :--- | :---: | :--- |
| **官方 `GSM8K-50`**（`eval_gsm8k50.py`） | **`49/50 (98.0%)`** | 共 `9,245` tokens，耗时 `63.09 s`（聚合 `146.5 tok/s`），`temp=0.0` |
| **106K 五深度大海捞针**（`10/30/50/70/90%`） | **`5/5 PASS`** | 全部 5 深度精准召回密钥（`25.36–25.43 s`，`4,183–4,197 eff tok/s`） |
| **93.6K 大海捞针**（`bench_nemochonk_full.py`） | **`PASS`** | `21.72 s`，精准召回 `NEBULA-9527-CHONK` |
| **32K & 106K 前缀缓存一致性** | **`2/2 PASS`** | `26.6K` 与 `106.5K` 均为 `byte_exact=True, key_ok=True` |
| **散文输出质量（`temp=1.0`, `min_p=0.005`）** | **`16/16 全净`** | `1× EN 69.0–72.4` / `1× ZH 57.7–58.9` / `8× EN 135.7` / `8× ZH 164.4` / `16× 混合 207.0 tok/s` |
| **TP=1 `HeadTiles` JSON Schema 约束解码** | **`5/5 有效`** | `49.05–49.30 tok/s`（`1.018–1.037 s`），100% 合法 Schema 输出 |
| **30L Pixtral 视觉（512×384 RGB PNG）** | **`8/8 (100%)`** | 单图 `0.46 s`；8 张不同图片并发总墙时 `3.31 s` |
| **22 项下游 Agent / Hermes / Anthropic 套件** | **`22/22 PASS`** | OpenAI 工具、并行 SSE、`strict:true`、`tool_choice`、JSON Schema、Anthropic `/v1/messages` + 视觉 + 思考 |
| **10 题无审查审计** | **`10/10 PASS`** | `0` 拒答、`0` 异常，覆盖安全机制、逆向、黑帮小说、药理与锁具结构等场景 |
| **UMA 统一内存与 Swap 遥测** | **`PASS`** | 全程最低剩余 `36.90 GiB`（空闲 `37.45 GiB`），**`max_SwapUsed = 0.00 MiB`** |

---

## 33 项内核与架构补丁总览（`v8 Final`）

全部 33 项补丁在 `CUDA 13.0` 与并装 **`CUDA 13.5.37`**（原装 Driver `580.178.04`）下均做到 **零编译告警** 且通过 `ctest`（`4/4 PASS`，耗时 `0.58 s`）。

### 一、Blackwell `sm_121a` Prefill 与长上下文内核
- **Patch 30（`mx_mma.cuh`, `moe_prefill.cu`, `mxfp4_kernels.cu`）**：原生 Blackwell **`W4A4`（`kind::mxf4` `m16n8k64` `UE8M0`）** `128×128×128` 分块 MoE Up/Down + 稠密 GEMM（**`197.90 TFLOPS`**，较 W4A8 提速 `2.36×`，零额外显存，零 SMEM Warp-Shuffle MXFP4 激活尾处理）。
- **Patch 1（`gdp.cu`）**：48-CTA `BT=12` Warp-Shuffle GDP Prefill（**`6.16×`** 加速，`T=4096` 从 `835.6 ms` 降至 `135.6 ms`）。
- **Patch 2（`mxfp8_kernels.cu`）**：L2-Swizzled `128×128×64` `mxf8f6f4` GEMM（**`81.3 TFLOPS`**，原版 `3.58×`，超越 cuBLASLt `1.61×`）。
- **Patch 3 + 13（`moe_prefill.cu`）**：小批量 `T < 256` 的 `64×128×64` 零 SMEM Shuffle 尾处理 W4A8 路径。
- **Patch 5a + 11（`dsa_attention.cu`）**：BF16 Tensor-Core FlashMLA DSA 注意力（`m16n8k16`，单 CTA 服务 16 Q 头，`BKV=32`，较原版 **`~5.5×`** 加速）。
- **Patch 6 + 10 + 14（`dsa_indexer.cu`）**：FP8 Tensor-Core `64×64` 分块 DSA 闪电索引器（**`21.76×`** 加速）+ `__match_any_sync` SMEM 压缩 Top-2048 + $O(N/256)$ 并行平票处理（**`17.1×`** 加速，消除 `20.7 ms` 尾延迟尖刺）。
- **Patch 9 + 15（`gdp.cu`）**：2D 分块 `uint2` 向量化 `gdp_conv_prefill`（**`1.67×`** 加速）。

### 二、零查表 `Q2-g64` 词表初筛与混合精度骨干
- **Patch 31（`q2_head_kernels.cu`, `weights.cpp`, `forward.cpp`）**：**零查表 `Q2-g64` FP16 Tensor-Core 词表初筛**（4 指令 FP16 `0x6400` 寄存器反量化，`1.150 ms` @ `218.8 GB/s`）+ 向量化阈值过滤（`4 us`）+ **无损 `MXFP8` 精确复算**（`20 us`），自带 `HeadTiles` 语法掩码感知保护（`GSM8K-50 = 98.0%`，`B=32` 每步立省 `14 ms`）。
- **Patch 25 + 26 + 28（`mxfp4_kernels.cu`, `int4_kernels.cu`, `weights.cpp`）**：Hyper-Blackwell 精度分层（`CHONK_FP4_TRUNK=5`）：敏感边界层（`0..2, 38..39`）、全部 8 层 DSA 与全部 MoE Latent 保持无损 `MXFP8`，中层（`3..37`）采用原生 `MXFP4`，MTP 草稿层采用 GPU MSE 裁剪非对称 `INT4-g32`（MTP 带宽减半）。

### 三、零 Bank 冲突 `Half2` MoE、双流重叠与密集 CUDA Graph
- **Patch 12a + 17 + 28 + 29 + 32（`moe_decode.cu`, `forward.cpp`）**：零 Bank 冲突 `__half s_x[24][40]` / `s_a[128][40]` 共享内存 + 原生 `__hfma2` MoE Up/Down + 480-CTA 分裂专家 Down（4 路 `ld_stream_u4` 预取）+ 2-Row/Warp 分组 Down + `CHONK_MOE_GROUPED_MIN_M=2`（MoE Up 内核加速 **`5.07×`**，`B=4` 压至 **`19.63 ms`**、`B=8` 压至 **`28.21 ms`**）。
- **Patch 18（`runtime.cpp`, `forward.cpp`）**：CUDA Graph 安全的 `aux_stream_` 双流并行，Routed MoE 与 GDP/DSA + Shared FFN 并发执行。
- **Patch 19（`gdp.cu`）**：字节级精确融合 GDP 解码步进（单步减少 64 次内核发射）。
- **Patch 12b + 20（`batch_step_runner.cpp`）**：启动预捕获 13 档密集 CUDA Graph `{1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24, 28, 32}`。
- **Patch 5b + 6b + 22 + 24 + 27（`batch_step_runner.cpp`, `step_kernels.cu`, `engine.cpp`）**：置信度门控（`TH=0.20`）平滑 `1↔2↔3` 自适应 MTP CUDA Graph + **真批量 Batched MTP CUDA Graph**（`B=1..2`, `depth=1`）+ 解码优先动态分块（纯 Prefill `32K` / 混合 `4K` / 高负载 `2K`）。
- **Patch 21（`head_tiles.h`, `batch_step_runner.cpp`）**：在单卡 `TP=1` 上启用 `HeadTiles` 稀疏词表跳过（4,096 tiles = 512 B），显著加速 JSON Schema 约束解码。

### 四、下游 Agent、Anthropic 协议与视觉稳定性加固
- **Patch 4 + 16b（`openai_chat_request.cpp`, `anthropic_messages_http.cpp`, `http_server.cpp`）**：完整适配 OpenAI / Hermes / Cursor / Cline / LangChain，并原生 C++20 实现 Anthropic `/v1/messages`（同步 + SSE 流式 + 思考块 + 工具调用 + 视觉 + `OPTIONS` CORS 预检）。
- **Patch 7（`translate.cpp`, `generation_service.cpp`, `output_session.cpp`, `frontend.cpp`）**：优雅映射 `reasoning_effort`（`off|none|minimal|false → low` + `[/THINK]`，`medium → high`），修复上游 `thinking_budget` 与投机解码冲突崩溃。
- **Patch 8（`image_memory.h`）**：将多模态视觉并发准入上限从 `4` 路提升至 **`32`** 路（消除高并发图片 HTTP 429）。
- **Patch 33 + CUDA 13.5 + 动态 `300–2400 MHz`（`prompt_lookup.cpp`, `apps/serve/main.cpp`, `systemd/`）**：
  - **跨请求 `O(1)` 0-ULP 投机记忆（`CHONK_SPEC_MEM=1`）**：`524,288` 槽位直接映射 SplitMix64 表（`24 MiB` 内存，`< 1 µs` 查表，支持可选 NVMe 落盘 `CHONK_SPEC_MEM_PATH`），严格由目标模型 Logits 校验（`pp8192+tg192 = 122.22 tok/s`）。
  - **`/dev/cpu_dma_latency = 0`（`CHONK_CPU_DMA_LATENCY_ZERO=1`）**：禁止 ARM Cortex-X925 性能核在 CUDA Graph 间隙掉入深 C-state。
  - **原装 Driver `580.178.04` 并装 `CUDA 13.5.37` + `cuBLASLt 13.10`**（零内核模块风险，同频代码/长文解码 `+4.0%`）+ **`systemd/gpu-clock-lock.service`**（动态 `300–2400 MHz`，12.5 分钟极限压测峰值仅 **`69°C / 61.9 W`** 零降频）+ **`systemd/chonkengine-serve.service`** 开机自启！

---

## 快速部署指南

### 1. 环境与权重准备
- **硬件要求**：单机 NVIDIA DGX Spark（GB10 `sm_121a`，128 GiB UMA）或 ≥ 96 GiB 显存的 Blackwell GPU。
- **软件环境**：Ubuntu 24.04 aarch64，CUDA `13.0+`，CMake `3.24+`，GCC `12+`，Python `3.10+`。
- **模型下载**：下载 [`OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored`](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored) 至 `$HOME/models/nemochonk-nano-95b-uncensored`。

```bash
huggingface-cli download OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored \
  --local-dir "$HOME/models/nemochonk-nano-95b-uncensored"
```

### 2. 一键打补丁、编译与单元测试（`ctest 4/4`）

```bash
git clone https://github.com/ZackO2o/NemoChonk-Nano-95B-DGXSpark.git
cd NemoChonk-Nano-95B-DGXSpark
chmod +x scripts/apply_patches.sh scripts/start_nemochonk_v7.sh

# 自动拉取上游 chonkengine-dual-sparks @ 0db391e，合入全部 32 项补丁，
# 以 sm_121a Release 编译并运行 ctest（4/4 PASS，<0.5s）
./scripts/apply_patches.sh "$HOME/chonkengine-dual-sparks"
```

### 3. 启动生产服务（`:8100`）与可选 Systemd 开机自启

```bash
# 可选：免换驱动并装 CUDA 13.5.37（兼容原装 Driver 580）
sudo apt-get update && sudo apt-get install -y cuda-nvcc-13-5 cuda-cudart-dev-13-5 libcublas-dev-13-5 cccl-13-5 cuda-driver-dev-13-5

# 启动生产 v8 服务
CHONK_MODEL_DIR="$HOME/models/nemochonk-nano-95b-uncensored" \
CHONK_BIN="$HOME/chonkengine-dual-sparks/build/apps/chonkengine-serve" \
  ./scripts/start_nemochonk_v8.sh start

# 查看健康状态与服务参数
./scripts/start_nemochonk_v8.sh status

# 可选：持久化动态 300-2400 MHz 锁频与开机自启 systemd 服务
sudo cp systemd/gpu-clock-lock.service systemd/chonkengine-serve.service /etc/systemd/system/
sudo systemctl daemon-reload && sudo systemctl enable --now gpu-clock-lock.service
```

---

## 生产环境变量与调优参数速查

| 环境变量 | v7 默认值 | 作用说明 |
| :--- | :--- | :--- |
| `CHONK_FP4_TRUNK` | `5` | Hyper-Blackwell 精度分层（`0`：纯 MXFP8；`5`：边界/DSA/Latent 无损 MXFP8 + 中层 MXFP4 + MTP INT4-g32） |
| `CHONK_W4A4_PREFILL` | `1` | 启用原生 Blackwell `kind::mxf4` `m16n8k64` W4A4 Prefill（`197.9 TFLOPS`） |
| `CHONK_Q2_HEAD` | `1` | 启用零查表 `Q2-g64` FP16 TC 词表初筛（`1.15 ms`）+ 无损 `MXFP8` 精算（`0.02 ms`） |
| `CHONK_MOE_GROUPED_MIN_M` | `2` | 专家分组 Half2 MoE 解码阈值（设为 `2` 同时提速 `B=2/3` 与 `MTP=1/2` 验证） |
| `CHONK_AUX_OVERLAP` | `1` | 开启 `aux_stream_` 双流重叠（Routed MoE 与 GDP/DSA + Shared FFN 并行） |
| `CHONK_GDP_FUSED_STEP` | `1` | 开启字节级精确融合 GDP 解码内核 |
| `CHONK_MTP_ADAPTIVE` | `1` | 开启平滑 `1↔2↔3` 滞回自适应 MTP CUDA Graph（`CHONK_MTP_CONF_THRESH=0.20`） |
| `CHONK_TP1_MTP_MAX_B` | `2` | `B=1..2` 启用批量 Batched MTP CUDA Graph（`CHONK_BATCH_MTP_DEPTH=1`），`B>=3` 直通高并发解码 |
| `CHONK_PREFILL_CHUNK` / `CHONK_CKPT_INTERVAL` | `32768` / `32768` | 二者必须一致以解锁 32K 峰值纯 Prefill 分块（`4,970 tok/s`） |
| `CHONK_MIXED_PREFILL_CHUNK` / `HIGH_LOAD` | `4096` / `2048` | 存在活跃解码时自动缩减 Prefill 块大小，保障流式零卡顿 |
| `CHONK_KV_PAGES` / `CHONK_GDP_CKPTS` | `24576` / `256` | `1,572,864` FP8 MLA KV 容量 + `2,097,152` 前缀缓存容量（剩余 ~37 GiB UMA） |
| `CHONK_PCORES` | `5-9,15-19` | 将 C++ 调度器与 HTTP 线程绑定至 GB10 的 10 颗 Cortex-X925 性能核 |

---

## 下游 Agent / Hermes / Cursor / Anthropic 协议兼容

### OpenAI 兼容接口（`/v1/chat/completions`）
```bash
curl -s http://127.0.0.1:8100/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mistral-5-nano",
    "messages": [{"role": "user", "content": "查询东京当前天气"}],
    "tools": [{
      "type": "function",
      "function": {
        "name": "get_weather",
        "strict": true,
        "parameters": {
          "type": "object",
          "properties": {"city": {"type": "string"}},
          "required": ["city"],
          "additionalProperties": false
        }
      }
    }],
    "temperature": 0.0
  }'
```

### 原生 C++ Anthropic Messages 接口（`/v1/messages`）
```bash
curl -s http://127.0.0.1:8100/v1/messages \
  -H "Content-Type: application/json" \
  -H "anthropic-version: 2023-06-01" \
  -d '{
    "model": "mistral-5-nano",
    "max_tokens": 512,
    "thinking": {"type": "enabled", "budget_tokens": 256},
    "messages": [{"role": "user", "content": "计算 17 * 23 等于多少？"}]
  }'
```

---

## 复现完整压测与验收套件

服务在 `http://127.0.0.1:8100` 就绪后，可直接运行全部脚本复现本文每一项数据：

```bash
# 1. 官方 GSM8K-50 推理精度评测（预期：49/50 = 98.0%）
python3 benchmarks/eval_gsm8k50.py

# 2. 32K/106K 缓存一致性 + 106K 五深度 NIAH + B=1..32 并发扩展 + UMA 遥测
python3 benchmarks/bench_nemochonk_exactness.py

# 3. 22 项 OpenAI / Hermes / Cursor / Anthropic / 视觉+工具 / JSON Schema 验收
python3 benchmarks/bench_nemochonk_agent22.py --url http://127.0.0.1:8100

# 4. 13 档密集 CUDA Graph + TP=1 HeadTiles JSON Schema + 中英文 temp=1.0 散文
python3 benchmarks/bench_v4_verify.py

# 5. 统一 256-Token 并发吞吐曲线（B=1, 2, 4, 8, 16, 24, 32）
python3 benchmarks/bench_256_concurrency.py

# 6. 全套 43K/86K/172K 冷 Prefill + 172K 热命中 + 8× 视觉 + 16× 散文 + 93.6K NIAH + 10× 无审查
python3 benchmarks/bench_nemochonk_full.py
```

---

## 仓库目录结构

```text
NemoChonk-Nano-95B-DGXSpark/
├── README.md                              # 英文主文档（默认）
├── README_zh.md                           # 中文完整文档（简体中文）
├── LICENSE                                # Apache-2.0 开源协议
├── patches/
│   ├── chonkengine_dgx_spark_opt.patch    # 基于 chonkengine-dual-sparks @ 0db391e 的 32 项统一补丁
│   ├── q2_head_kernels.cu                 # Patch 31：零查表 Q2-g64 FP16 TC 词表初筛 + 无损 MXFP8 复算
│   ├── mxfp4_kernels.cu                   # Patch 25/30：原生 Blackwell W4A4 (197.9 TFLOPS) + W4A8/W4A16 稠密内核
│   ├── int4_kernels.cu                    # Patch 26/28：GPU MSE 裁剪非对称 INT4-g32 量化与 GEMV/TC
│   └── anthropic_messages_http.cpp        # Patch 4/16b：原生 C++20 Anthropic /v1/messages 端点
├── scripts/
│   ├── apply_patches.sh                   # 一键拉取 -> 打补丁 -> sm_121a Release 编译 -> ctest 验证脚本
│   └── start_nemochonk_v7.sh              # 生产守护启动脚本（1M 上下文、30L 视觉、32 并发、P-core 绑核）
└── benchmarks/
    ├── eval_gsm8k50.py                    # 官方 GSM8K-50 评测脚本
    ├── gsm8k50.json                       # 50 题 GSM8K 数据集
    ├── bench_nemochonk_exactness.py       # Cached==Cold 一致性 + 106K 五深度 NIAH + B=1..32 + UMA/Swap
    ├── bench_nemochonk_agent22.py         # 22 项下游 Agent / Hermes / Anthropic / 视觉协议测试
    ├── bench_nemochonk_full.py            # 43K/86K/172K Prefill + 8× 视觉 + 16× 散文 + NIAH + 无审查审计
    ├── bench_v4_verify.py                 # 13 档密集 CUDA Graph + HeadTiles JSON Schema + 散文验证
    ├── bench_256_concurrency.py           # 统一 256-Token 并发扩展曲线（B=1..32）
    └── results/                           # 实测原始 v7 验收日志与 JSON 遥测报告
```

---

## 致谢与协议

- 底层推理引擎基于 [`totally-tim/chonkengine-dual-sparks`](https://github.com/totally-tim/chonkengine-dual-sparks)（Apache-2.0）。
- 模型权重：[`OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored`](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored) / Mistral 5 Nano 架构。
- 本仓库采用 [Apache License 2.0](LICENSE) 开源许可。
