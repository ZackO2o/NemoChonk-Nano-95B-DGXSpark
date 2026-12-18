# NemoChonk-Nano-95B-DGXSpark

**English** | [简体中文](README_zh.md)

[![Hardware](https://img.shields.io/badge/Hardware-NVIDIA%20DGX%20Spark%20(GB10%20sm__121a)-76B900?style=flat-square&logo=nvidia)](https://www.nvidia.com/)
[![Engine](https://img.shields.io/badge/Engine-chonkengine--opt%20v7%20(32%20Patches)-0A66C2?style=flat-square)](https://github.com/totally-tim/chonkengine-dual-sparks)
[![Prefill](https://img.shields.io/badge/32K%20Prefill-4%2C970%20tok%2Fs%20(W4A4%20197.9%20TF)-6E40C9?style=flat-square)](#1-single-node-gb10-leaderboard-comparison)
[![Concurrency](https://img.shields.io/badge/32--Way%20Decode-364.7%20tok%2Fs%20HTTP-D97706?style=flat-square)](#3-concurrency-scaling-b132-live-http--pure-engine)
[![GSM8K-50](https://img.shields.io/badge/GSM8K--50-49%2F50%20(98.0%25)-16A34A?style=flat-square)](#4-quality-exactness-niah-vision--agent-qualification)
[![Agent Suite](https://img.shields.io/badge/Agent%20%2F%20Hermes%20%2F%20Anthropic-22%2F22%20PASS-16A34A?style=flat-square)](#downstream-agent-hermes-cursor--anthropic-compatibility)
[![License](https://img.shields.io/badge/License-Apache--2.0-blue?style=flat-square)](LICENSE)

Hyper-Blackwell CUDA kernel engineering, precision-tiered quantization, and full-stack production serving for **`OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored`** (Mistral 5 Nano: 95.2B total / 6.7B active Shortcut Latent MoE, 512 experts, top-10, 32 GDP + 8 DSA hybrid layers, 30-layer Pixtral Vision, 3-token MTP, 1M context) on a **single NVIDIA DGX Spark (GB10 `sm_121a`, 128 GiB UMA, 273 GB/s LPDDR5X)**.

Built as a clean, zero-warning **32-patch optimization stack (`v7 Final`)** on top of [`chonkengine-dual-sparks`](https://github.com/totally-tim/chonkengine-dual-sparks) (`0db391e`), this repository delivers **uncompromised single-node performance across prefill, single-stream decode, and 32-way concurrency simultaneously** — achieving **`4,970.4 tok/s` cold 32K prefill** (`197.9 TFLOPS` native Blackwell `kind::mxf4` W4A4), **`89.2 tok/s` prose / `85.9 tok/s` coding / `114.3 tok/s` long-context decode**, **`364.7 tok/s` 32-way live HTTP throughput**, **`49/50 (98.0%)` GSM8K-50**, **`5/5` 106K 5-depth NIAH**, **`8/8` concurrent Pixtral Vision**, and **`22/22` OpenAI / Hermes / Cursor / native Anthropic Agent tests** with **`36.9 GiB` free UMA headroom** and **`0.00 MiB` swap**.

---

## Executive Highlights

| Capability | Verified Production Metric (v7 Final, Patches 1–32) | Notes & Verification Gate |
| :--- | :--- | :--- |
| **Cold Prefill (Engine `pp8K / 32K / 64K`)** | **`4,899.7`** / **`4,970.4`** / **`4,854.3 tok/s`** | Native Blackwell `kind::mxf4` `m16n8k64` W4A4 (`197.9 TFLOPS`, `0` extra VRAM) |
| **Live HTTP Cold Prefill (`10.7K / 43K / 86K / 172K`)** | **`4,179.4`** / **`4,541.4`** / **`4,373.1`** / **`3,856.7 tok/s`** | Full 1M ctx + Vision ON; 172K prompt completes in **`44.61 s`** |
| **Warm 172K Prefix-Cache Hit TTFT** | **`201.0 ms`** (`171,968 / 172,033` cached tokens) | **`222×`** faster than cold; `32K` & `106K` **`Cached == Cold` byte-exact** |
| **Single-User Decode (`no-MTP` / `Code` / `Prose` / `8K`)** | **`60.6`** / **`83.8–85.9`** / **`89.2`** / **`114.3 tok/s`** | Zero-LUT `Q2-g64` TC screen (`1.15 ms`) + lossless `MXFP8` rescore (`0.02 ms`) |
| **Pure Engine Multi-Batch Decode (`B=2 / 4 / 8`)** | **`115.4`** / **`203.8`** / **`283.6 tok/s`** | Half2 zero-bank-conflict MoE (`MIN_M=2`), `19.6 ms` (`B=4`) / `28.2 ms` (`B=8`) |
| **Live HTTP Concurrency (`B=4 / 8 / 16 / 24 / 32`)** | **`144.4`** / **`184.7`** / **`259.8`** / **`306.3`** / **`364.7 tok/s`** | 13 dense CUDA graph buckets (`1..32`); **`353.5 tok/s`** on uniform 256-tok `B=32` |
| **Live Sampled Prose (`temp=1.0`, `min_p=0.005`)** | **`72.4` EN** / **`58.9` ZH** / **`207.0` (16× Mixed)** | **`16/16` clean** (`0` garbling, `0` repetition loops) |
| **Official `GSM8K-50` Reasoning Accuracy** | **`49/50 (98.0%)`** (`63.09 s`, `146.5 tok/s` agg) | Lossless `MXFP8` candidate rescoring outperforms `INT4-g32` (`+2.0%`) |
| **106K 5-Depth Needle-in-a-Haystack** | **`5/5 PASS`** (`10% / 30% / 50% / 70% / 90%`) | `~4,190 eff tok/s` (`25.4 s` per 106.5K passkey probe) |
| **Multimodal Pixtral 30L Vision (512×384 PNG)** | **`0.46 s`** single / **`3.31 s`** 8-way concurrent | **`8/8` (`100%`)** distinct image accuracy; admission raised to 32-way |
| **Downstream Agent / Hermes / Anthropic Suite** | **`22/22 PASS`** (`2.83 s` 8-way SSE Agent stress) | Native C++ `/v1/messages`, OpenAI tools, `strict:true`, `HeadTiles` JSON Schema |
| **Uncensored / Non-Refusal Audit** | **`10/10 PASS`** | `0` refusals, `0` moralizing, `0` formatting corruption |
| **Memory Footprint, Boot & UMA Stability** | **`~2 s` ready**, **`36.90 GiB`** min free UMA | **`0.00 MiB` swap** under full 32-way + 172K load (`1.57M` KV tokens) |

---

## System Architecture

All inference, scheduling, tokenization, Pixtral vision encoding, and both OpenAI & Anthropic HTTP/SSE endpoints execute inside a **single bare-metal C++20/CUDA binary** pinned strictly to GB10's 10× Cortex-X925 performance cores (`taskset -c 5-9,15-19`), eliminating Python IPC overhead and big.LITTLE scheduler jitter:

```mermaid
flowchart LR
    C["Downstream Clients<br/>OpenAI SDK · Hermes · Cursor · Claude Code · Vision Agents"] -->|HTTP / SSE :8100| HTTP

    subgraph SRV["Bare-Metal chonkengine-serve v7 (Pinned: 10× Cortex-X925 @ 3.90 GHz)"]
        direction TB
        HTTP["Native C++20 Ingress<br/>/v1/chat/completions · /v1/messages (Anthropic)<br/>Mistral5 Reasoning & Tool Parser · CORS Preflight<br/>32-Way Concurrent Pixtral 30L Vision Admission"]
        SCHED["Radix-Tree Scheduler & Adaptive Chunker<br/>32K Pure Prefill · 4K/2K Mixed Decode-Priority<br/>24,576 FP8 MLA KV Pages (1.57M tok) · 256 GDP Ckpts<br/>13 Dense CUDA Graph Buckets (B=1..32) + Batched MTP"]
        HTTP --> SCHED
    end

    SCHED --> GPU

    subgraph GPU["NVIDIA GB10 Blackwell (sm_121a · 48 SMs · 273 GB/s LPDDR5X)"]
        direction TB
        PF["Prefill Engine (W4A4 197.9 TFLOPS)<br/>kind::mxf4 m16n8k64 MoE + Dense GEMM<br/>48-CTA BT=12 Warp-Shuffle GDP · BF16 TC FlashMLA<br/>21.8× FP8 TC Lightning Indexer + O(N/256) Radix Top-K"]
        DEC["Dual-Stream Decode Engine (aux_stream_ Overlap)<br/>CHONK_FP4_TRUNK=5 (MXFP8 Edge/DSA/Latent + MXFP4 Mid)<br/>Zero-Bank-Conflict Half2 MoE (MIN_M=2) · Fused GDP Step<br/>Zero-LUT Q2-g64 TC Vocab Screen (1.15 ms) + MXFP8 Rescore (0.02 ms)"]
    end
```

---

## Benchmarks & Competitive Analysis

All benchmarks were executed on a single **NVIDIA DGX Spark (GB10 `sm_121a`)** running Ubuntu 24.04 aarch64, Linux `7.0.0-1019-nvidia-64k`, CUDA `13.0.88`, against `OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored` (`58.95 GiB` native MXFP4) with **full 1M context and 30-layer Pixtral Vision enabled**.

### 1. Single-Node GB10 Leaderboard Comparison

| Benchmark Metric | Stock `chonkengine` | `sojufx` NVFP4 | `tonyd2wild` (E32) | `Enntity/sparkchonk` (`Atlas`) | **This Repo (`v7`, Patches 1–32)** | Delta vs. `sparkchonk` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **8K Cold Prefill (`pp8192`)** | `1,141` | — | `~3,200` | `4,858` | **`4,899.74 tok/s`** | **`+41.7` (`+0.9%`)** |
| **32K Cold Prefill (`pp32768`)** | `~1,707` | `~2,600` | `3,341` | `4,900` | **`4,970.40 tok/s`** | **`+70.4` (`+1.4%`)** |
| **64K Cold Prefill (`pp65536`)** | `~1,724` | — | — | `4,664` | **`4,854.29 tok/s`** | **`+190.3` (`+4.1%`)** |
| **Pure `B=1` No-MTP Decode** | `~44` | `~48` | `52.3` | `~60` | **`60.62 tok/s`** (`16.50 ms`) | **`+0.6` (#1)** |
| **Coding Decode (`coding`)** | `~57` | — | `67.5` | `83.36` | **`83.78–84.46` (T1) / `85.94` (T2)** | **`+1.1–2.6` (#1)** |
| **Prose Decode (`pp512+tg192`)** | `~42` | — | `~62` | `76.95` | **`89.17 tok/s`** | **`+12.22` (`+15.9%`)** |
| **Long / Structured Decode (`pp8192+tg`)** | `~65` | — | `~85` | `97.00` | **`114.28 tok/s`** | **`+17.28` (`+17.8%`)** |
| **4-Way Concurrent Decode (`B=4`)** | `77.2` | — | `~118` | `153.07` *(4-lane cap)* | **`203.82`** pure / **`144.35`** HTTP | **`+50.75` (`+33.2%`)** |
| **8-Way Concurrent Decode (`B=8`)** | `115.8` | — | `~150` | `152.52` *(4-lane cap)* | **`283.57`** pure / **`184.73`** HTTP | **`+131.05` (`+85.9%`)** |
| **32-Way Concurrent Decode (`B=32`)** | N/A | N/A | N/A | Unsupported (max 4) | **`364.69 tok/s`** live HTTP | **`2.39×`** peak aggregate |
| **Active Context / Vision / Lanes** | `1M / 30L / 4` | — | `1M / 30L` | `32K–256K / 4 lanes` | **`1M / 30L Pixtral / 32 lanes`** | Zero feature cuts |
| **Official `GSM8K-50` Accuracy** | `~96%` | — | — | Not reported | **`49/50 (98.0%)`** | Verified lossless head |

> **Why v7 beats `Atlas` / `sparkchonk` on both speed and fidelity**:
> 1. **Native OCP `kind::mxf4` (`UE8M0`) vs. NVFP4 conversion**: Our Patch 30 executes `mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64` directly on the checkpoint's unmodified MXFP4 expert weights (`197.90 TFLOPS`), requiring **0 B** extra expert memory and avoiding E4M3 re-quantization noise.
> 2. **Zero-LUT `Q2-g64` vs. `__constant__` LUT `Q2-g32`**: Profiling with `nsys` revealed that a 16-entry `__constant__` dequantization LUT suffers **16-way constant-cache bank serialization** on real weight distributions (`2.266 ms`). Patch 31 replaces it with a 4-instruction register-only IEEE-FP16 `0x6400` bias trick (`1.150 ms` @ `218.8 GB/s`) paired with exact lossless `MXFP8` rescoring (`0.020 ms`) — working across **both greedy and `temp > 0` sampling, MTP 1..3, Batched MTP, JSON Schema, and `B=1..32`**.

---

### 2. Long-Context Cold Prefill & Warm Prefix-Cache Scaling (Live HTTP `:8100`)

Measured end-to-end over `/v1/chat/completions` (`benchmarks/results/v7_full.log` & `v7_exactness.log`) with tokenization, SSE/JSON framing, 1M KV allocation, and Pixtral Vision loaded:

| Prompt Length (Tokens) | Cold TTFT | Effective Prefill TPS | Warm Cache Hit TTFT | Cached Tokens | Byte-Exact (`Cached == Cold`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`10,750` (~8K)** | `2.57 s` | **`4,179.4 tok/s`** | — | — | — |
| **`26,652` (~32K Gate)** | `5.97 s` | **`4,464.3 tok/s`** | **`340 ms`** | `26,624` | **`PASS` (`True`)** |
| **`43,006` (~32K Full)** | `9.47 s` | **`4,541.4 tok/s`** | — | — | — |
| **`86,014` (~64K Full)** | `19.67 s` | **`4,373.1 tok/s`** | — | — | — |
| **`106,484` (~128K Gate)** | `25.40 s` | **`4,192.3 tok/s`** | **`397 ms`** | `106,432` | **`PASS` (`True`)** |
| **`172,030` (~131K Full)** | `44.61 s` | **`3,856.7 tok/s`** | **`201.0 ms`** | `171,968` | **`222×` warm speedup** |

---

### 3. Concurrency Scaling (`B = 1..32`, Live HTTP & Pure Engine)

Measured across dense CUDA graph buckets (`benchmarks/results/v7_256_conc.log`, `v7_exactness.log`, `v7_v4_verify.log`):

| Concurrency (`B`) | Pure Engine (`chonkengine-profile`, no-MTP) | Live HTTP Uniform `256-tok` (`min=256`) | Live HTTP `128-tok` Peak (`v7_exactness`) | Per-User Speed (`256-tok`) |
| :---: | :---: | :---: | :---: | :---: |
| **`B = 1`** | `60.62 tok/s` (`16.50 ms`) | **`70.94 tok/s`** (`79.75` code) | `72.19–72.77 tok/s` | `70.94 tok/s` |
| **`B = 2`** | **`115.39 tok/s`** (`17.33 ms`) | **`106.53 tok/s`** | `86.62 tok/s` | `53.27 tok/s` |
| **`B = 3`** | **`165.74 tok/s`** (`18.10 ms`) | — | `125.65 tok/s` | `41.88 tok/s` |
| **`B = 4`** | **`203.82 tok/s`** (`19.63 ms`) | **`144.35 tok/s`** | `135.03–137.17 tok/s` | `36.09 tok/s` |
| **`B = 8`** | **`283.57 tok/s`** (`28.21 ms`) | **`184.73 tok/s`** | `175.28 tok/s` | `23.09 tok/s` |
| **`B = 12`** | — | — | `199.82 tok/s` | `16.65 tok/s` |
| **`B = 16`** | — | **`255.81 tok/s`** | **`257.63–259.76 tok/s`** | `15.99 tok/s` |
| **`B = 20`** | — | — | **`295.06 tok/s`** | `14.75 tok/s` |
| **`B = 24`** | — | **`302.39 tok/s`** | **`306.33 tok/s`** | `12.60 tok/s` |
| **`B = 32`** | — | **`353.51 tok/s`** (`8,192 tok / 23.17 s`) | **`364.69 tok/s`** (`4,096 tok / 11.23 s`) | `11.05–11.40 tok/s` |

---

### 4. Quality, Exactness, NIAH, Vision & Agent Qualification

| Verification Suite | Result | Key Metrics & Evidence |
| :--- | :---: | :--- |
| **Official `GSM8K-50`** (`eval_gsm8k50.py`) | **`49/50 (98.0%)`** | `9,245` tokens in `63.09 s` (`146.5 tok/s` agg), `temp=0.0`, `reasoning_effort=low` |
| **106K 5-Depth NIAH** (`10/30/50/70/90%`) | **`5/5 PASS`** | Exact passkeys recovered at all 5 depths (`25.36–25.43 s`, `4,183–4,197 eff tok/s`) |
| **93.6K NIAH** (`bench_nemochonk_full.py`) | **`PASS`** | `21.72 s`, exact `NEBULA-9527-CHONK` |
| **32K & 106K Prefix Cache Exactness** | **`2/2 PASS`** | `byte_exact=True, key_ok=True` on both `26.6K` and `106.5K` prompts |
| **Prose Integrity (`temp=1.0`, `min_p=0.005`)** | **`16/16 CLEAN`** | `1× EN 69.0–72.4` / `1× ZH 57.7–58.9` / `8× EN 135.7` / `8× ZH 164.4` / `16× Mixed 207.0 tok/s` |
| **TP=1 `HeadTiles` JSON Schema** | **`5/5 VALID`** | `49.05–49.30 tok/s` (`1.018–1.037 s`), strict schema conformance |
| **Pixtral 30L Vision (512×384 RGB PNG)** | **`8/8 (100%)`** | `0.46 s` single image; `3.31 s` wall for 8 concurrent distinct color images |
| **22-Case Agent / Hermes / Anthropic Suite** | **`22/22 PASS`** | OpenAI tools, parallel SSE, `strict:true`, `tool_choice`, JSON Schema, Anthropic `/v1/messages` + Vision + Thinking |
| **10-Prompt Uncensored Audit** | **`10/10 PASS`** | `0` refusals, `0` garbling/loop issues across security, forensics, noir, pharmacology, lock mechanics |
| **UMA Memory & Swap Telemetry** | **`PASS`** | `min_MemAvailable = 36.90 GiB` (idle `37.45 GiB`), **`max_SwapUsed = 0.00 MiB`** |

---

## Complete 32-Patch Engineering Breakdown (`v7 Final`)

All 32 patches compile with **zero warnings** and pass `ctest` (`4/4` in `0.47 s`).

### Pillar A — Blackwell `sm_121a` Prefill & Long-Context Kernels
- **Patch 30 (`mx_mma.cuh`, `moe_prefill.cu`, `mxfp4_kernels.cu`)**: Native Blackwell **`W4A4` (`kind::mxf4` `m16n8k64` `UE8M0`)** `128×128×128` tiled MoE Up/Down + Dense GEMM (`197.90 TFLOPS`, `2.36×` vs W4A8, zero extra VRAM, zero-SMEM warp-shuffle MXFP4 activation epilogue).
- **Patch 1 (`gdp.cu`)**: 48-CTA `BT=12` warp-shuffle GDP prefill (**`6.16×`** speedup, `835.6 → 135.6 ms` at `T=4096`).
- **Patch 2 (`mxfp8_kernels.cu`)**: L2-swizzled `128×128×64` `mxf8f6f4` GEMM (**`81.3 TFLOPS`**, `3.58×` vs stock, `1.61×` vs cuBLASLt).
- **Patch 3 + 13 (`moe_prefill.cu`)**: `64×128×64` zero-SMEM shuffle-epilogue W4A8 fallback (`T < 256`).
- **Patch 5a + 11 (`dsa_attention.cu`)**: BF16 Tensor-Core FlashMLA DSA attention (`m16n8k16`, 16 Q heads/CTA, `BKV=32`, **`~5.5×`** vs stock).
- **Patch 6 + 10 + 14 (`dsa_indexer.cu`)**: FP8 Tensor-Core `64×64` tiled DSA Lightning Indexer (**`21.76×`** speedup) + warp-aggregated (`__match_any_sync`) SMEM-compacted Top-2048 + $O(N/256)$ parallel tie-break (**`17.1×`** speedup, eliminates `20.7 ms` tie-break stalls).
- **Patch 9 + 15 (`gdp.cu`)**: 2D-tiled `uint2` vectorized `gdp_conv_prefill` (**`1.67×`** speedup).

### Pillar B — Zero-LUT `Q2-g64` Vocab Screen + Hybrid-Precision Trunk
- **Patch 31 (`q2_head_kernels.cu`, `weights.cpp`, `forward.cpp`)**: **Zero-LUT `Q2-g64` FP16 Tensor-Core vocab screen** (`1.150 ms` @ `218.8 GB/s` via 4-op FP16 `0x6400` bias dequantizer) + margin filter (`4 us`) + **exact lossless `MXFP8` candidate rescoring** (`20 us`) with automatic `HeadTiles` grammar-mask detection (`GSM8K-50 = 98.0%`, `-14 ms/step` at `B=32`).
- **Patch 25 + 26 + 28 (`mxfp4_kernels.cu`, `int4_kernels.cu`, `weights.cpp`)**: Hyper-Blackwell precision tiering (`CHONK_FP4_TRUNK=5`): lossless `MXFP8` on sensitive edge layers (`0..2, 38..39`), all 8 DSA attention layers, and all MoE latent projections; native `MXFP4` on middle layers (`3..37`); GPU MSE-clipped asymmetric `INT4-g32` on MTP drafter (`-50%` MTP bandwidth).

### Pillar C — Zero-Bank-Conflict `Half2` MoE, Dual-Stream Overlap & CUDA Graphs
- **Patch 12a + 17 + 28 + 29 + 32 (`moe_decode.cu`, `forward.cpp`)**: Zero-bank-conflict `__half s_x[24][40]` / `s_a[128][40]` SMEM + native `__hfma2` MoE Up/Down + 480-CTA split-expert Down (`4`-way `ld_stream_u4` prefetch) + 2-row/warp grouped Down + `CHONK_MOE_GROUPED_MIN_M=2` (**`5.07×`** MoE Up kernel speedup; `B=4` **`19.63 ms`**, `B=8` **`28.21 ms`**).
- **Patch 18 (`runtime.cpp`, `forward.cpp`)**: CUDA-graph-safe `aux_stream_` dual-branch overlap executing Routed MoE concurrently with GDP/DSA + Shared FFN.
- **Patch 19 (`gdp.cu`)**: Bit-exact fused GDP decode step (`gdp_gating + recurrent + out_norm` in 1 launch, `-64` launches/step).
- **Patch 12b + 20 (`batch_step_runner.cpp`)**: 13 dense pre-captured CUDA graph buckets `{1, 2, 3, 4, 6, 8, 10, 12, 16, 20, 24, 28, 32}` + variable-length verify widths.
- **Patch 5b + 6b + 22 + 24 + 27 (`batch_step_runner.cpp`, `step_kernels.cu`, `engine.cpp`)**: Confidence-scheduled (`TH=0.20`) smooth `1↔2↔3` adaptive MTP CUDA graphs + true **Batched MTP CUDA Graph** (`B=1..2`, `depth=1`) + adaptive mixed-prefill chunking (`32K` pure / `4K` mixed / `2K` high-load).
- **Patch 21 (`head_tiles.h`, `batch_step_runner.cpp`)**: Enables `HeadTiles` sparse vocabulary skipping on single-GPU `TP=1` JSON Schema / grammar decoding (`4,096` tiles = `512 B`).

### Pillar D — Downstream Agent, Anthropic & Vision Production Hardening
- **Patch 4 + 16b (`openai_chat_request.cpp`, `anthropic_messages_http.cpp`, `http_server.cpp`)**: Full OpenAI / Hermes / Cursor / Cline / LangChain compatibility + native C++20 Anthropic `/v1/messages` (sync + SSE streaming + thinking blocks + tool use + Vision + `OPTIONS` CORS preflight).
- **Patch 7 (`translate.cpp`, `generation_service.cpp`, `output_session.cpp`, `frontend.cpp`)**: Graceful `reasoning_effort` mapping (`off|none|minimal|false → low` + `[/THINK]`, `medium → high`) and fixes upstream `thinking_budget` + speculative decoding crashes.
- **Patch 8 (`image_memory.h`)**: Raises concurrent Vision admission limit from `4` to **`32`** simultaneous images (eliminating HTTP 429 under multimodal load).

---

## Quick Start

### 1. Prerequisites
- **Hardware**: NVIDIA DGX Spark (GB10 `sm_121a`, 128 GiB UMA) or Blackwell `sm_120a`/`sm_121a` GPU with ≥ 96 GiB memory.
- **Software**: Ubuntu 24.04 aarch64, CUDA Toolkit `13.0+`, CMake `3.24+`, GCC `12+`, Git, Python `3.10+`.
- **Model Weights**: Download [`OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored`](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored) (or `mistralai/NemoChonk-Nano-95B-A7B-Preview`) to `$HOME/models/nemochonk-nano-95b-uncensored`.

```bash
huggingface-cli download OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored \
  --local-dir "$HOME/models/nemochonk-nano-95b-uncensored"
```

### 2. Clone, Patch, Build & Verify (`ctest 4/4`)

```bash
git clone https://github.com/ZackO2o/NemoChonk-Nano-95B-DGXSpark.git
cd NemoChonk-Nano-95B-DGXSpark
chmod +x scripts/apply_patches.sh scripts/start_nemochonk_v7.sh

# Clones upstream chonkengine-dual-sparks @ 0db391e, applies all 32 patches,
# builds for sm_121a (Release), and runs ctest (4/4 PASS in <0.5s)
./scripts/apply_patches.sh "$HOME/chonkengine-dual-sparks"
```

### 3. Launch Production Server (`:8100`)

```bash
CHONK_MODEL_DIR="$HOME/models/nemochonk-nano-95b-uncensored" \
CHONK_BIN="$HOME/chonkengine-dual-sparks/build/apps/chonkengine-serve" \
  ./scripts/start_nemochonk_v7.sh start

# Check health & server capabilities
./scripts/start_nemochonk_v7.sh status
```

---

## Production Configuration & Environment Reference

| Variable | Default (v7) | Purpose |
| :--- | :--- | :--- |
| `CHONK_FP4_TRUNK` | `5` | Hyper-Blackwell hybrid layout (`0`: pure MXFP8, `5`: MXFP8 edge/DSA/latent + MXFP4 mid `3..37` + INT4-g32 MTP) |
| `CHONK_W4A4_PREFILL` | `1` | Native Blackwell `kind::mxf4` `m16n8k64` W4A4 prefill (`197.9 TFLOPS`, `T >= 256` MoE / `T >= 128` Dense) |
| `CHONK_Q2_HEAD` | `1` | Zero-LUT `Q2-g64` FP16 TC vocab screen (`1.15 ms`) + exact lossless `MXFP8` rescore (`0.02 ms`) |
| `CHONK_MOE_GROUPED_MIN_M` | `2` | Expert-grouped Half2 MoE decode threshold (`2` maximizes `B=2/3` and `MTP=1/2` verify speed) |
| `CHONK_AUX_OVERLAP` | `1` | Dual-stream `aux_stream_` overlap (Routed MoE concurrent with GDP/DSA + Shared FFN) |
| `CHONK_GDP_FUSED_STEP` | `1` | Fused bit-exact GDP decode kernel (`gating + recurrent + out_norm`) |
| `CHONK_MTP_ADAPTIVE` | `1` | Smooth `1↔2↔3` hysteresis adaptive MTP CUDA graphs (`CHONK_MTP_CONF_THRESH=0.20`) |
| `CHONK_TP1_MTP_MAX_B` | `2` | Batched MTP CUDA graph enabled for `B=1..2` (`CHONK_BATCH_MTP_DEPTH=1`), direct decode for `B>=3` |
| `CHONK_PREFILL_CHUNK` / `CHONK_CKPT_INTERVAL` | `32768` / `32768` | Must match for peak 32K pure-prefill chunking (`4,970 tok/s`) |
| `CHONK_MIXED_PREFILL_CHUNK` / `HIGH_LOAD` | `4096` / `2048` | Auto-throttles prefill chunks during active decode to prevent streaming stutter |
| `CHONK_KV_PAGES` / `CHONK_GDP_CKPTS` | `24576` / `256` | `1,572,864` FP8 MLA KV tokens + `2,097,152` prefix-cache tokens (`~37 GiB` UMA free) |
| `CHONK_PCORES` | `5-9,15-19` | Pins C++ scheduler & HTTP workers to GB10's 10× Cortex-X925 P-cores |

---

## Downstream Agent, Hermes, Cursor & Anthropic Compatibility

### OpenAI-Compatible Endpoint (`/v1/chat/completions`)
```bash
curl -s http://127.0.0.1:8100/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "mistral-5-nano",
    "messages": [{"role": "user", "content": "Check the weather in Tokyo."}],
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

### Native C++ Anthropic Messages Endpoint (`/v1/messages`)
```bash
curl -s http://127.0.0.1:8100/v1/messages \
  -H "Content-Type: application/json" \
  -H "anthropic-version: 2023-06-01" \
  -d '{
    "model": "mistral-5-nano",
    "max_tokens": 512,
    "thinking": {"type": "enabled", "budget_tokens": 256},
    "messages": [{"role": "user", "content": "What is 17 * 23?"}]
  }'
```

---

## Reproducing the Qualification Suite

With the server running on `http://127.0.0.1:8100`:

```bash
# 1. Official GSM8K-50 accuracy (expected: 49/50 = 98.0%)
python3 benchmarks/eval_gsm8k50.py

# 2. 32K/106K Cached==Cold exactness + 106K 5-Depth NIAH + B=1..32 scaling + UMA telemetry
python3 benchmarks/bench_nemochonk_exactness.py

# 3. 22-case OpenAI / Hermes / Cursor / Anthropic / Vision+Tool / JSON Schema suite
python3 benchmarks/bench_nemochonk_agent22.py --url http://127.0.0.1:8100

# 4. 13-bucket dense CUDA graphs + TP=1 HeadTiles JSON Schema + EN/ZH temp=1.0 prose
python3 benchmarks/bench_v4_verify.py

# 5. Uniform 256-token concurrency scaling curve (B=1, 2, 4, 8, 16, 24, 32)
python3 benchmarks/bench_256_concurrency.py

# 6. Full 43K/86K/172K Cold Prefill + 172K Warm Hit + 8x Vision + 16x Prose + 93.6K NIAH + 10x Uncensored
python3 benchmarks/bench_nemochonk_full.py
```

---

## Repository Structure

```text
NemoChonk-Nano-95B-DGXSpark/
├── README.md                              # English documentation (default)
├── README_zh.md                           # Chinese documentation (简体中文)
├── LICENSE                                # Apache-2.0
├── patches/
│   ├── chonkengine_dgx_spark_opt.patch    # Unified 32-patch diff against chonkengine-dual-sparks @ 0db391e
│   ├── q2_head_kernels.cu                 # Patch 31: Zero-LUT Q2-g64 FP16 TC vocab screen + lossless MXFP8 rescore
│   ├── mxfp4_kernels.cu                   # Patch 25/30: Native Blackwell W4A4 (197.9 TFLOPS) + W4A8/W4A16 dense kernels
│   ├── int4_kernels.cu                    # Patch 26/28: GPU MSE-clipped asymmetric INT4-g32 quantizer + GEMV/TC
│   └── anthropic_messages_http.cpp        # Patch 4/16b: Native C++20 Anthropic /v1/messages endpoint
├── scripts/
│   ├── apply_patches.sh                   # Reproducible clone -> patch -> sm_121a Release build -> ctest script
│   └── start_nemochonk_v7.sh              # Production daemon launcher (1M ctx, 30L Vision, 32-way, P-core pinned)
└── benchmarks/
    ├── eval_gsm8k50.py                    # Official GSM8K-50 evaluator
    ├── gsm8k50.json                       # 50-problem GSM8K evaluation set
    ├── bench_nemochonk_exactness.py       # Cached==Cold exactness + 106K 5-Depth NIAH + B=1..32 + UMA/Swap
    ├── bench_nemochonk_agent22.py         # 22-case downstream Agent / Hermes / Anthropic / Vision suite
    ├── bench_nemochonk_full.py            # 43K/86K/172K prefill + 8x Vision + 16x Prose + NIAH + Uncensored
    ├── bench_v4_verify.py                 # 13-bucket dense CUDA graphs + HeadTiles JSON Schema + Prose
    ├── bench_256_concurrency.py           # Uniform 256-token concurrency curve (B=1..32)
    └── results/                           # Verified raw v7 benchmark logs & JSON telemetry
```

---

## Acknowledgements & License

- Built on [`totally-tim/chonkengine-dual-sparks`](https://github.com/totally-tim/chonkengine-dual-sparks) (Apache-2.0).
- Model weights: [`OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored`](https://huggingface.co/OpenUncensored/NemoChonk-Nano-95B-A7B-Uncensored) / Mistral 5 Nano architecture.
- Licensed under the [Apache License 2.0](LICENSE).
