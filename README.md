# Strata — Language-Adaptive PLE & Qwen4-35B-A3B Fork

> **Upstream Project:** This repository is a fork of **[Niko1221/Strata](https://github.com/Niko1221/Strata)** — the original open-source local inference engine. All core architecture, CUDA/HIP/Metal/SYCL backends, speculative drafting, and UI belong to the upstream [Strata](https://github.com/Niko1221/Strata) project.
>
> **Ready PLE Pack (HuggingFace):** **[A-not-the/Qwen4-35B-A3B-Strata-PLE-Pack](https://huggingface.co/A-not-the/Qwen4-35B-A3B-Strata-PLE-Pack)** — 8 ready language masks & bundles (`code`, `en`, `ru`, `de`, `fr`, `es`, `ja`, `zh`), 4 foreign-script filters, F16 abliteration control vector (`157.8 KB`), and ready serve configs.

---

## Contents

1. [Overview](#1-overview)
2. [Language-Adaptive PLE (`.aple` + `.plemask` + `.plebundle`)](#2-language-adaptive-ple-aple--plemask--plebundle)
   - [2.1 Motivation](#21-motivation)
   - [2.2 Orthogonal Language Masks (`.plemask`)](#22-orthogonal-language-masks-plemask)
   - [2.3 Three Precision & Storage Tiers (`.aple` v1 / v2 / v3)](#23-three-precision--storage-tiers-aple-v1--v2--v3)
   - [2.4 Cache-Line N-gram Bundles (`.plebundle`)](#24-cache-line-n-gram-bundles-plebundle)
   - [2.5 Zero-Config Auto-Detection](#25-zero-config-auto-detection)
3. [Universal Foreign-Script Filter (`--script-ban-file`)](#3-universal-foreign-script-filter---script-ban-file)
4. [Additional Engine Additions](#4-additional-engine-additions)
5. [Benchmarks](#5-benchmarks)
   - [5.1 Adaptive PLE Modes (`UD-Q5_K_XL`, 4,096 ctx)](#51-adaptive-ple-modes-ud-q5_k_xl-4096-ctx)
   - [5.2 `GSQ-RCO-IQ3_S` vs `UD-Q5_K_XL` (RTX 3080 10 GB)](#52-gsq-rco-iq3_s-vs-ud-q5_k_xl-rtx-3080-10-gb)
6. [Quick Start](#6-quick-start)
7. [Upstream & Credits](#7-upstream--credits)

---

## 1. Overview

`Qwen4-35B-A3B` pairs a 35B MoE backbone (3B active parameters) with a **160,003,584-row Per-Layer Embedding (PLE) n-gram table** (`10.73 GiB` in `IQ4_NL`, `20.27 GiB` in `Q8_0`, `38.15 GiB` in `BF16`).

This fork focuses on making the PLE table **language-aware, memory-efficient, and cache-friendly** without sacrificing speed or quality, alongside universal foreign-script suppression and native CUDA support for ISTA-DASLab `GSQ-RCO` quants.

---

## 2. Language-Adaptive PLE (`.aple` + `.plemask` + `.plebundle`)

### 2.1 Motivation

- In Qwen4's 248,320-token vocabulary, ~41% of tokens belong to scripts (CJK, Kana, Hangul, Arabic, Devanagari, etc.) that a given user rarely or never uses.
- **Full RAM (`--ple-io ram`)** locks all `10.73–38.15 GiB` in memory, crowding out the expert arena and KV cache on 32–64 GB hosts.
- **Pure Direct SSD (`--ple-io direct`)** avoids RAM cost, but random 16-head lookups per token stall long prompts (`391–1284 tok/s`, `1.4–9.4 s` spent in PLE on a 4.5K prompt).
- **Zeroing misses (`--ple-miss-zero`)** recovers full-RAM prefill speed (`~2800 tok/s`), but degrades perplexity by `+15.3%` on English and `+20.2%` (`-4.8%` Top-1) on unseen code.

**Language-Adaptive PLE** resolves this tradeoff by keeping user-selected languages and code in high precision while compressing or offloading the unused tail.

### 2.2 Orthogonal Language Masks (`.plemask`)

Language and domain coverage is composed from independent, tiny (`19.1 MiB`) binary bitmasks (`PLMASK01`):

- **`code.plemask`** — programming languages (Python, C++, CUDA, JS/TS, Markdown, algorithmic benchmarks).
- **`en.plemask`** — English prose.
- **`<lang>.plemask`** — any user language (`ru`, `de`, `fr`, `ja`, `zh`, `es`, `uk`, …), built in ~35 seconds from Leipzig Corpora or Wikipedia via [`terminal/tools/ple_mask_build.py`](terminal/tools/ple_mask_build.py).

Masks combine via bitwise `OR` at load time (`0.02 s`) and use a **64-bit bitmap + 512-row `std::popcount` rank superblock** (`21.25 MiB` total metadata for 160M rows) for exact **`O(1)`** indexing.

### 2.3 Three Precision & Storage Tiers (`.aple` v1 / v2 / v3)

| Version | Flags | Layout | SSD I/O | RAM (160M rows) | Quality |
| :--- | :--- | :--- | :---: | ---: | :--- |
| **v1** | `--ple-hot <masks>` | Hot rows in RAM + Direct SSD fallback | Misses only | `1.7–2.6 GiB` | **Bit-exact** (`0.00%` loss) |
| **v2** | `--ple-hot <masks> --ple-cold-q2` | Hot rows (`IQ4_NL`) + Cold rows (`Q2_NL`, 2.5 bpw Lloyd-Max) in RAM | **None (0)** | `~7.2 GiB` | Parity with full `IQ4_NL` |
| **v3** | `--ple-hot <m1> --ple-warm <m2> --ple-cold-q2` *(from `Q8_0`/`BF16` shard)* | **Tier 1 Hot:** `Q5_0` (5.5 bpw) · **Tier 2 Warm:** `Q4_0` (4.5 bpw) · **Tier 3 Cold:** `Q2_NL` (2.5 bpw) | **None (0)** | `~7.5–8.5 GiB` | **Higher than `IQ4_NL`** on prioritized languages |

**Key implementation details:**
- **Complementary Cold Indexing (zero extra bitmap):** For any row $r$ absent from the Hot (and Warm) bitmaps, its dense index in `cold_data` is computed directly from the existing rank table:
  $$\text{cold\_idx}(r) = r - \text{rank}_{\text{hot}}(r) - \text{rank}_{\text{warm}}(r)$$
- **Lloyd-Max `Q2_NL` Cold Quantizer (2.50 bpw, 40 B/row):** Per-32-element block with FP16 scale and MSE-refined symmetric Gaussian codebook `{-1.0, -0.30, +0.30, +1.0}`, quantized in parallel across 16 CPU threads during the single linear GGUF scan.
- **No Precision Upscaling Waste:** When built from an `IQ4_NL` shard, `--ple-hot` and `--ple-warm` automatically merge into `v2` (`IQ4_NL` + `Q2_NL`); when built from a `Q8_0` or `BF16` shard, `v3` (`Q5_0` + `Q4_0` + `Q2_NL`) activates automatically.

### 2.4 Cache-Line N-gram Bundles (`.plebundle`)

In Qwen4's PLE hash, all 8 bigram heads (`h=0..7`) share one 64-bit hash `mix2`, and all 8 trigram heads (`h=8..15`) share `mix3`, yet their rows are scattered across 16 separate 10M-row segments — causing **16 random DRAM/TLB misses per token**.

- **`--ple-bundles PATH[,PATH...]`** packs all 8 heads of the hottest 2-grams and 3-grams contiguously (`576–704 B` per n-gram) into an open-addressed hash table keyed by the coprime CRT pair `(row[0], row[1])` for 2-grams and `(row[8], row[9])` for 3-grams (zero API changes, collision probability $< 10^{-8}$).
- **Result:** `40–50%` of all PLE lookups resolve in **1 sequential cache-line burst** instead of 8 random memory reads.

### 2.5 Zero-Config Auto-Detection

- If `<ple_gguf_stem>.aple` exists next to `--ple-gguf` (and `--ple-io` is not forced to `ram`/`mmap`), Strata loads it automatically (`~2.3 s` for v1, `~6.2 s` for v2).
- If `--ple-hot` / `--ple-warm` are passed and the `.aple` file is missing or its FNV-1a mask hash changed, Strata streams the GGUF once, builds the `.aple` cache atomically, and reuses it on all subsequent runs.

---

## 3. Universal Foreign-Script Filter (`--script-ban-file`)

Multilingual MoE models (including Qwen4) occasionally emit stray cross-script tokens (e.g., CJK ideographs inside Russian or English prose) under sampling.

- **`ple_mask_build.py --export-script-ban <out.bin> --allow-langs <langs>`** exports a `uint32_t[]` list of all vocabulary tokens belonging to scripts outside the user's chosen language set (`cjk`, `kana`, `hangul`, `arabic`, `devanagari`, `hebrew`, `thai`, `cyrillic`), while always preserving Latin, ASCII, code, and math symbols.
- **`--script-ban-file PATH --ban-scripts on|auto|off`** applies `-inf` on the GPU logit bias buffer (`0.00 ms` runtime overhead, cached on device):
  - **`on` (default):** hard suppression regardless of earlier chat history.
  - **`auto`:** suppresses foreign scripts unless the last 256 prompt tokens contain $\ge 3$ tokens from those scripts.
- **Fair to every language:** e.g., `--allow-langs code,en,ja` keeps Latin + CJK + Kana and suppresses Cyrillic/Arabic/Hangul/Devanagari; `--allow-langs code,en,ru` keeps Latin + Cyrillic (`81,975` foreign tokens suppressed).

---

## 4. Additional Engine Additions

- **F16 Control Vectors + Smooth Fractional Scale (`0..100%`)** (`engine/src/kernels/cuda/cvec.cu`, `engine/src/prefill/kernels.cu`, `engine/src/program/generate.cpp`, `terminal/serve/`) — loads F16 control vectors (`qwen4-35b-a3b-cvec-f16.gguf`, `157.8 KB`), applies smooth `cvec=0.00..1.00` scaling for both `project` and `add` modes without rebuilding CUDA graphs, isolates KV/conversation cache per scale step, and exposes `experimental_speed_projection` (`0..1` or `0..100`) in the OpenAI API and a `0%..100%` slider in the Web UI.
- **Native CUDA `IQ2_XXS` / `IQ2_XS` / `IQ2_S` down-kernel unlock** (`engine/src/kernels/cuda/iq_kernels.cu`, ported from [`alesha-pro/Strata`](https://github.com/alesha-pro/Strata) commit `85ad041e1`) — enables **ISTA-DASLab `GSQ-RCO`** mixed-precision GGUFs (`IQ3_S`, `IQ3_XXS`, `Q2_K_XL`, `IQ2_S`) natively on Strata.
- **DFlash2 + `STRATA_HC_BF16TC=1` (#8159) + `reasoning_degeneracy: "wrap"` (#5218)** + wide `STRATA_WINDOW_MAX_T=16` batched decode.
- **Dynamic `route_prior`** and Looped + `--batch` support + Web UI controls.

---

## 5. Benchmarks

All benchmarks measured on **RTX 3080 10 GB** (`sm_86`) + 64 GB RAM, `k8v4` KV cache, **4,096-token held-out context + 400 continuation tokens** (unseen Wikipedia & Python stdlib files excluded from masks), `temperature=0.7`, `seed=42`, without DFlash2 drafting.

### 5.1 Adaptive PLE Modes (`UD-Q5_K_XL`, 4,096 ctx)

| Domain | Mode | Peak RAM | Prefill (PLE ms) | Decode | PPL (Δ vs RAM) | Top-1 |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **EN** | `--ple-io ram` (`10.73 GiB`) | `36.33 GiB` | `2805 tok/s` (`0.2 ms`) | `56.1` | `6.192` *(ref)* | `53.5%` |
| **EN** | `--ple-io direct` (`0 GiB`) | `25.67 GiB` | `1284 tok/s` (`1421 ms`) | `50.8` | `6.192` (`0.0%`) | `53.5%` |
| **EN** | `APLE v1 + SSD` (`2.64 GiB`) | `28.31 GiB` | `2011 tok/s` (`570 ms`) | `53.8` | `6.167` (`0.0%`) | `54.5%` |
| **EN** | `APLE miss=0` *(ablation)* | `28.23 GiB` | `2742 tok/s` (`0.1 ms`) | `60.2` | `7.142` (`+15.3%`) | `51.8%` |
| **EN** | **`APLE v2 (Hot Q4 + Cold Q2) + Bundles + Filter`** | **`33.22 GiB`** | **`2797 tok/s` (`0.3 ms`)** | **`56.2`** | **`6.189` (`-0.05%`)** | **`54.0%`** |
| **RU** | `--ple-io ram` (`10.73 GiB`) | `36.33 GiB` | `2770 tok/s` (`0.1 ms`) | `64.6` | `7.407` *(ref)* | `59.0%` |
| **RU** | **`APLE v2 (Hot Q4 + Cold Q2) + Bundles + Filter`** | **`33.22 GiB`** | **`2793 tok/s` (`0.2 ms`)** | **`66.1`** | **`7.383` (`-0.32%`)** | **`58.2%`** |
| **CODE** | `--ple-io ram` (`10.73 GiB`) | `36.33 GiB` | `2695 tok/s` (`0.2 ms`) | `56.2` | `1.423` *(ref)* | `89.0%` |
| **CODE** | `APLE miss=0` *(ablation)* | `28.23 GiB` | `2836 tok/s` (`0.2 ms`) | `60.0` | `1.711` (`+20.2%`) | `84.2%` |
| **CODE** | **`APLE v2 (Hot Q4 + Cold Q2) + Bundles + Filter`** | **`33.22 GiB`** | `2458 tok/s` | `51.2` | **`1.495` (`+5.0%`)** | **`87.2%`** |

### 5.2 `GSQ-RCO-IQ3_S` vs `UD-Q5_K_XL` (RTX 3080 10 GB)

Both running with **`APLE v2 + 3 Bundles + Foreign-Script Filter`** (0 SSD reads):

| Metric | `UD-Q5_K_XL` (`25.93 GiB`) | **`GSQ-RCO-IQ3_S` (`15.47 GiB`)** | Delta |
| :--- | ---: | ---: | :--- |
| **VRAM Expert Cache Slots** | `2,179` (`21.3%`) | **`4,490` (`43.8%`)** | **2.06× VRAM slots** |
| **Peak Process RAM** | `33.22 GiB` | **`23.56 GiB`** | **`-9.66 GiB` RAM** |
| **EN Prefill / Decode** | `2797` / `56.2 tok/s` | **`2864` / `83.6 tok/s`** | **`+49%` decode** |
| **EN PPL / Top-1** | `6.189` / `54.0%` | `6.378` / `53.0%` | `+3.0%` PPL |
| **RU Prefill / Decode** | `2793` / `66.1 tok/s` | **`2828` / `84.7 tok/s`** | **`+28%` decode** |
| **RU PPL / Top-1** | `7.383` / `58.2%` | **`7.263` / `59.0%`** | **`-1.6%` PPL, `+0.8%` Top-1** |
| **CODE Prefill / Decode** | `2458` / `51.2 tok/s` | **`2801` / `83.2 tok/s`** | **`+63%` decode** |
| **CODE PPL / Top-1** | `1.495` / `87.2%` | `1.531` / `86.5%` | `+2.4%` PPL |

---

## 6. Quick Start

### 1. Build Orthogonal Masks, Bundles & Foreign-Script Filter

```bash
# Code mask + bundles + foreign-script ban list (e.g. allow code, en, ru)
python terminal/tools/ple_mask_build.py \
  --tokenizer <pack>/tokenizer \
  --model-gguf <shard1.gguf> --ple-gguf <ple_shard2.gguf> \
  --export-script-ban foreign_scripts_en_ru.bin --allow-langs code,en,ru \
  --dir <your_code_dirs> --max-tokens 9000000 \
  --out ple_mask_code.plemask --out-bundles ple_bundles_code.bin

# English mask + bundles
python terminal/tools/ple_mask_build.py \
  --tokenizer <pack>/tokenizer \
  --model-gguf <shard1.gguf> --ple-gguf <ple_shard2.gguf> \
  --wiki en:35:250 --max-tokens 10000000 \
  --out ple_mask_en.plemask --out-bundles ple_bundles_en.bin

# Any additional language via Leipzig Corpora (e.g. rus, deu, fra, spa, jpn)
python terminal/tools/ple_mask_build.py \
  --tokenizer <pack>/tokenizer \
  --model-gguf <shard1.gguf> --ple-gguf <ple_shard2.gguf> \
  --leipzig rus:300K:2021 --max-tokens 12000000 \
  --out ple_mask_ru.plemask --out-bundles ple_bundles_ru.bin
```

### 2. Run Strata with Adaptive PLE

```bash
strata --pack <pack> --native <shard1.gguf> --ple-gguf <ple_shard2.gguf> \
  --ple-hot ple_mask_code.plemask,ple_mask_en.plemask \
  --ple-warm ple_mask_ru.plemask \
  --ple-cold-q2 \
  --ple-bundles ple_bundles_code.bin,ple_bundles_en.bin,ple_bundles_ru.bin \
  --script-ban-file foreign_scripts_en_ru.bin --ban-scripts on
```

On the first run, Strata builds and caches `<ple_shard2_stem>.aple` next to the PLE GGUF; subsequent startups load it in ~6 seconds with zero SSD I/O.

---

## 7. Upstream & Credits

- **Original Strata Engine:** **[https://github.com/Niko1221/Strata](https://github.com/Niko1221/Strata)**
- **Ready PLE Masks, Bundles, Script Filters & F16 Control Vector:** **[A-not-the/Qwen4-35B-A3B-Strata-PLE-Pack](https://huggingface.co/A-not-the/Qwen4-35B-A3B-Strata-PLE-Pack)**
- **GSQ-RCO Quants:** [ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF)
- **`IQ2_XXS` / `IQ2_XS` / `IQ2_S` CUDA unlock:** ported from [alesha-pro/Strata](https://github.com/alesha-pro/Strata) (`85ad041e1`)
