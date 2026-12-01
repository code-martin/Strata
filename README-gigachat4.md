# GigaChat4 in Strata — speed and abliteration

A short note on the `strata-gc4` engine: what was added to Strata for GigaChat4‑37B‑A4B, how fast it runs, and how
the abliteration vector works. Numbers are measured on one machine and say what they were measured on.

**Measured on:** RTX 3080 10 GB (driver 610.88), Windows, CUDA 13.1, engine built from this branch, GigaChat4‑37B‑A4B
IQ4_XS (37B total, 4B active), 192 experts per MoE layer (8 used), `--vram-reserve-mib 500 --pcie-frac 0.80`,
expert profile loaded, greedy (temperature 0). One run per cell — treat the figures as close, not exact.

---

## What was added to Strata

The CUDA engine (`strata-gc4`), the F16 abliteration vector and converter, and fractional control-vector scaling in the
Strata server and web UI:

| File | What it is |
| --- | --- |
| `engine/src/gigachat4/gc4_engine.cu` | the engine: all kernels, the loader and the generation loop |
| `engine/src/gigachat4/gc4_main.cpp` | entry point |
| `engine/include/strata/gigachat4/engine.hpp` | entry point declaration |
| `engine/cmake/strata_gpu_engine.cmake` | builds the `strata-gc4` binary (CUDA only) |
| `terminal/data/experimental-speed-projection/gc4-sanasol-abliteration-2d-f16.gguf` | bundled F16 2D abliteration vector (0.33 MB, layers 8–30) |
| `terminal/tools/controlvector_f16.py` | converts F32 control vectors to F16 and verifies values |
| `terminal/tools/gguf_writer.py` | F16 tensor support for control-vector writing |
| `terminal/serve/server.py`, `terminal/serve/server_parts/http_api.py` | fractional `cvec` scale (`0..1` / `0..100%`) forwarding and settings validation |
| `terminal/serve/web/app.js`, `terminal/serve/web/index.html` | chat UI *Abliteration vector* slider (`0..100%`) and `ESP X%` / `stock` tag |
| `README-gigachat4.md` | documentation |

The engine reuses Strata's own parts rather than writing new ones: the GGUF reader, the quantized matvec/matmul
kernels, the CPU expert pool, and the sampler with its penalties. That is why the binary is small and why the
`--serve` protocol is the Strata one.

**The model's own design**, as the engine implements it: 32 layers, of which 24 are Gated DeltaNet (a linear recurrent
layer with no KV cache) and 8 are absorbed MLA (attention with a latent KV cache); layer 0 has a dense FFN, layers
1–31 a mixture of 192 experts plus one always-on shared expert; a 2560-wide residual stream; a built-in
`blk.32.nextn` MTP layer for drafting.

---

## Speed

### The one number that changed most: decode

Decode on this model is limited by moving experts, not by arithmetic: 4B active parameters out of 37B still means
reading a fresh set of experts for every token, and a 10 GB card holds only about a third of them.

| Configuration | Decode | Prefill (533 tok) | Prefill (2281 tok) |
| --- | --- | --- | --- |
| First working port (commit `1aa6a4cc1`) | 14.5 tok/s | — | — |
| Batched FP16 MLA + DMA MoE + CPU pool + MTP (`1de10ce38`) | 33.5 tok/s | — | — |
| Today's defaults, no drafter, int8 KV, `--spec 0` | 6.9 tok/s | 474 tok/s | — |
| Today's flags, DFlash2 drafter (depth 5), k4v4 KV | 19.7 tok/s | 578 tok/s | **1015 tok/s** |

The first two rows are the values recorded in the commit messages. The last two were measured now on this machine,
the same prompt and the same greedy settings. Note the trade in the last row: the drafter and the smaller KV make
decode about 3× faster than the plain path at the same prompt, and prefill about 1.2–2× faster; the plain path above
is a different set of flags, not a different engine version.

### Where the speed comes from

Each of these is in the engine, and each is measurable with `--profile`:

| Change | Effect |
| --- | --- |
| **Batched MLA** — 1–8 tokens per launch instead of one token per 1,024 launches | the decode path is launch-bound on a 10 GB card; this removes most of the launch cost |
| **Absorbed MLA, 512-wide latent** | the KV row is 368–1152 bytes per token per layer, not a full K and V per head |
| **Register-resident GDN** | the recurrent state is loaded into registers once for all T tokens and stored once, instead of T×24 global round-trips |
| **Hybrid MoE: VRAM + PCIe DMA + CPU** | hottest experts stay in VRAM, the next ones stream over PCIe double-buffered, the rest run on the CPU pool — all three overlap |
| **Dynamic LRU expert cache** | the expert set follows the topic (Russian, English, code) instead of staying where start-up put it |
| **`--expert-profile` / `--expert-profile-save`** | records which experts are actually used and promotes them at the next start; the 49 KB `gc4-profile.bin` is the record |
| **Prefill in 4096-token chunks, INT8 Tensor Cores** | all 192 experts of a layer are streamed once per chunk, not once per token |
| **WMMA FlashMLA for prompts (16×16×16 tiles)** | the prompt's attention runs on the Tensor Cores, ~50× the scalar path in the kernel |
| **DFlash2 drafter (block 8, depth 5–7)** | drafts up to 7 tokens, all verified in one batched forward pass |
| **Built-in `blk.32.nextn` MTP** | an alternative drafter that is in the same GGUF file, so no second download |
| **CUDA Graph verify window** | the steady-state verify pass runs as captured graphs, ~600 launches per window become ~118 |
| **k4v4 KV (Walsh–Hadamard Q4 + int8 rope)** | the KV cache is 368 B/token/layer against int8's 624 and f16's 1152 |

### The drafter pays, and how much

Acceptance is the share of drafted tokens the target model accepts. Measured with the same prompt:

| Drafter | Acceptance | Decode |
| --- | --- | --- |
| DFlash2, depth 5 | 78–85% | 32–48 tok/s |
| MTP (`--spec 2`) | 51% | 19.7 tok/s |
| none (`--spec 0`) | — | 6.9 tok/s |

On this prompt the drafter is worth 3–7× over no speculation, and it costs nothing in quality: every drafted token is
verified against the target model's own logits, so a rejected draft is corrected, not silently kept (`--temp 0` gives
exactly the no-draft answer).

### Measured run, for reference

```
strata-gc4: loaded GigaChat4-37B-A4B-IQ4_XS.gguf in 15.1 s
  | experts: 1935 VRAM + 4017 RAM (pcie=0.80, prior=0.100)
  | draft=dflash2(d=5) | KV=k4v4 32768/262144 tok (368 B/tok/l) | free VRAM 220 MiB
strata-gc4: prompt 2281 tok in 2492.8 ms (915.0 tok/s)
  | gen 64 tok in 1986.5 ms (32.2 tok/s) | MTP accepted 51/65 (78.5%)
```

`--pcie-frac 0.80` means 80% of the missed experts go over PCIe and 20% to the CPU pool; `--route-prior 0.1` gives
experts that are already in VRAM a small routing bonus, so a token is a little likelier to use one that is already
loaded. Both are measured on this machine, and both are choices, not laws — try your own mix.

### Realistic sampling & 10 GB VRAM ceiling (`temp >= 0.7`, `4K–10K`)

With realistic sampling (`temp = 0.7–1.0`) and `4K–10K+` context on RTX 3080 10 GB (`IQ4_XS`, 19.18 GiB):

- **Prefill:** **925–1,078 tok/s** (`1,078 tok/s` at 4K, `946 tok/s` at 4.6K Russian, `936 tok/s` at 6.2K code,
  `926 tok/s` at 8.2K).
- **Decode:** **15–22 tok/s** on 10K context (`22.1 tok/s` at `--vram-reserve-mib 850`; drops to `12–14 tok/s` at
  `--vram-reserve-mib 500` on Windows WDDM due to driver VRAM paging) and up to ~30 tok/s on shorter prompts.
- **Why decode plateaus around ~20 tok/s:** only ~1,812–1,935 of the 5,952 experts (~31–32%) fit in 10 GB VRAM; the
  remaining ~68% live in host RAM, so PCIe + CPU RAM bandwidth per verify step sets a hardware floor (and at
  `temp >= 0.7`, DFlash2 acceptance is ~37% vs 78–85% greedy). Breaking past ~20–30 tok/s requires smaller expert
  quants (`IQ3_XXS` / `IQ2_XS`) or a GPU with more VRAM.

---

## Abliteration (the control vector)

The vector is an ordinary GGUF of `direction.<layer>` (and optionally `direction2.<layer>`) tensors, the same format
Strata's control vectors use. The bundled package is
[`terminal/data/experimental-speed-projection/gc4-sanasol-abliteration-2d-f16.gguf`](terminal/data/experimental-speed-projection/gc4-sanasol-abliteration-2d-f16.gguf)
(0.33 MB F16): 2D directions for layers 8–30, 23 layers steered. When present, the engine **auto-loads it and enables
projection by default at scale `0.1` (`10%`)**; pass `--no-control-vector` to skip loading, or dial it anywhere from
`0%` (stock) to `100%` per request. The engine applies it in one kernel at the residual stream.

### Projection, not addition

`--cvec-mode project` (the default for this model) removes the component along the vector:

```
x  ←  x − scale · (x · v1) · v1  − scale · (x · v2) · v2
```

With `scale` = 1.0 the component is removed completely. `--cvec-mode add` adds `scale · v1` instead, which is what a
plain steering vector does. Projection is the mode the package's own README describes as a refusal direction; the
engine's `--dump-hidden-mean` mode exists to build your own vector from a corpus of prompts.

### Per-request on/off, at any strength

The scale is a single float in device memory, which the kernel reads directly. That has two consequences that matter:

- **The switch is free.** Turning the vector off does not re-load anything, does not re-capture the CUDA graphs, and
  does not change the weights. It costs one `cudaMemcpyAsync` of 4 bytes.
- **It is continuous, not a toggle.** `cvec=0` is the stock model, `cvec=1` is the full vector, and anything between
  is a partial projection. This is how the web UI's slider works.

On the wire, the engine reports `INFO cvec=0.10` (its default scale) at start-up so the Strata server knows a vector is
loaded, and every request carries `cvec=<frac>`; a request without the token uses the engine's default (`0.10`). The UI
shows every reply as `ESP X%` or `stock` in the history so an answer can always be traced back to the setting that
produced it.

```sh
# default: bundled F16 vector auto-loaded at scale 0.1 (10%), projection, layers 8..30
# (pass --no-control-vector to skip loading it)

# override scale explicitly, e.g. 0.1 or full 1.0
--control-vector-scaled terminal/data/experimental-speed-projection/gc4-sanasol-abliteration-2d-f16.gguf:0.1 \
--cvec-mode project --control-vector-layer-range 8 30

# the stock model, still started with the vector loaded
--control-vector-scaled terminal/data/experimental-speed-projection/gc4-sanasol-abliteration-2d-f16.gguf:0.0
```

Changing the strength between requests drops the conversation cache once, because the cached prefixes were computed
under a different residual stream. That is deliberate: reusing a cache made under another scale would answer with the
wrong model.

### The vector's format: F32 or F16 in the file, F16 on the GPU

The engine accepts a control-vector GGUF whose direction tensors are **F32 or F16**, and stores
them as F16 on the device either way. Any other tensor type is skipped with one warning naming the
tensor and its type (before, such a tensor was skipped silently, so a wrongly quantized vector
steered nothing while the log still said it was loaded).

| | Per direction | 46 steered directions (layers 8–30) |
| --- | --- | --- |
| F32 file | 10,240 B | 0.66 MB |
| F16 file | 5,120 B | 0.33 MB |

The original `gc4-sanasol-abliteration-2d.gguf` shipped as F32 (0.66 MB); the file bundled in this branch was converted to
F16 (0.33 MB) with [`terminal/tools/controlvector_f16.py`](terminal/tools/controlvector_f16.py) — metadata is copied,
every value is the round-to-nearest F16 of the original, and the output is reopened and checked tensor by tensor:

```sh
python terminal/tools/controlvector_f16.py IN.gguf OUT.gguf
# 64 tensors: 0.66 MB -> 0.33 MB (-50%), max abs error vs F32 3.044e-05; verified by reopening
```

**What F16 costs.** The projection is a dot product of the residual stream with a unit direction,
so rounding the direction matters only through that product. Measured over all 46 steered
directions: the unit vector moves by at most **0.44 machine-epsilon** (relative L2 change
2.15e-04; `1 − cos = 2.3e-08`). In practice:

- with the vector **off** (`cvec=0`) the output is byte-identical to the F32 build — the kernel
  returns before it reads the vectors, so the storage type cannot matter;
- with the vector **on** answers stay the same in meaning but can diverge after a few dozen
  tokens: in an A/B of four questions, the first divergence came at tokens 5–29. This is the
  rounding, not a defect, and it is why the file type is documented rather than hidden.

The strengths `0.25` / `25%` work through the engine, the CLI (`--serve` takes any `cvec=<float>`),
the OpenAI API and the chat UI's *Abliteration vector* slider.

### What it does to the numbers

Measured on the same prompt and flags, vector on against vector off:

| | Vector on | Vector off |
| --- | --- | --- |
| Prefill (2281 tok) | 1015 tok/s | 1071 tok/s |
| Decode (96 tok) | 44.5 tok/s | 47.9 tok/s |
| Acceptance | 84.6% | 85.6% |

The projection costs 1–7% here, and it shifts the answer text — that is the point of it. Treat the cost as a
measurement of this prompt, not a constant: the vector removes a direction from the residual stream, so what it costs
depends on how much of the text lay along that direction. Measure your own prompts, as the package suggests.

**It removes a safety behaviour.** The vector is a refusal-direction projection: switching it on makes the model
decline fewer requests. You are responsible for what the model writes with it on. Leaving it off gives token-for-token
the stock model's output, and that is what `cvec=0` is for.

---

## Long context: 262,144 tokens through a window

The model file declares a trained context of 1,048,576 tokens and yarn scaling (factor 32, original 32,768,
`yarn_log_multiplier` 0.1). The engine reads those keys and builds the rope angles from them; it needs no
`--rope-scaling` flag, unlike the Qwen family, where main Strata's setup adds one past 262,144.

A 262,144-token context does not have to fit in VRAM. Two tiers hold it:

- `--kv-resident N` keeps N positions per layer in VRAM; the rest lives in pinned host RAM.
- Attention over the RAM part is staged in 4096-token chunks over PCIe, so a long prompt reads its own KV once.

Only the 8 MLA layers have a KV cache at all; the 24 GDN layers keep a fixed-size recurrent state whatever the
context, which is why this model's context is cheap in RAM:

| KV mode | Bytes per token per layer | RAM at 262,144 | VRAM of a 32,768 window |
| --- | --- | --- | --- |
| `f16` | 1152 | 2.42 GB | 302 MB |
| `int8` | 624 | 1.31 GB | 164 MB |
| `k4v4` | 368 | 0.77 GB | 96 MB |

Measured at 262,144 with `--kv k4v4 --kv-resident 32768`:

- The engine starts and reports `KV=k4v4 32768/262144 tok (368 B/tok/l)`, 1935 experts in VRAM, 220 MiB free.
- A 2,281-token prompt: 915 tok/s prefill, 32.2 tok/s decode.
- A 34,000-token prompt: prefill 73.3 s (464 tok/s), and the request completes — the overflow past the window is read
  back from RAM correctly.
- Re-sending the same 34,000 tokens plus three more: prefill 0.11 s, and the `DONE` line reports `reused=34000`. The
  GDN prefix cache and the KV ledger make a follow-up turn cost only its new tokens.

Two practical notes:

- **`--kv-resident 32768` is the window setup would choose**; the engine's floor is 4096, and a smaller window costs
  VRAM but stalls more prefill on the RAM tier. On a 10 GB card the honest answer is: 262K works, and a long prompt is
  read at roughly half the speed of a short one.
- **Pass very long prompts through stdin, not as a command-line argument.** Windows limits an argument to 32,767
  characters, so a 34k-token prompt (192 KB of ids) can only be given through `--serve` stdin or `--prompts-file`.

---

## Running it

The engine binary is `build/strata-gc4.exe` (CUDA only; `--serve` speaks the Strata server's protocol).

```sh
strata-gc4.exe --serve \
  --model GigaChat4-37B-A4B-IQ4_XS.gguf \
  --control-vector-scaled terminal/data/experimental-speed-projection/gc4-sanasol-abliteration-2d-f16.gguf:0.1 \
  --cvec-mode project --control-vector-layer-range 8 30 \
  --max-context 262144 --kv-resident 32768 --kv k4v4 \
  --vram-reserve-mib 850 --pcie-frac 0.80 \
  --dflash2 gc4-dflash2-q4_0.gguf --dflash2-depth 5 \
  --route-prior 0.1 \
  --expert-profile gc4-profile.bin --expert-profile-save gc4-profile.bin
```

The bundled F16 vector is auto-loaded at `0.1` (`10%`) even when `--control-vector-scaled` is omitted; adjust it
continuously (`0..100%`) in the chat UI slider or via `cvec=` (`--no-control-vector` skips loading). On Windows WDDM
prefer `--vram-reserve-mib 850` over `500` to avoid driver VRAM paging (`22.1` vs `12–14 tok/s` at 10K context). For
Strata server chat formatting, make sure the model's `strata-tokenizer` has `"eos": 2` (`</s>`) in `tokenizer.json` and
`enable_thinking` support in `chat_template.jinja`.

Every flag, with the reason for its default:

| Flag | Meaning | Default |
| --- | --- | --- |
| `--model` / `-m` | the `.gguf` file (architecture must be `gigachat4`) | required |
| `--serve` | Strata's line protocol on stdin/stdout (`READY`, `PP`, `T`, `DONE`, `INFO`, `GEN`, `ROUTE_PRIOR`, `QUIT`) | off |
| `--tokens IDS --n N` | one-shot run on a comma-separated token list | — |
| `--max-context N` | total context | 131072 |
| `--kv-resident N` | positions per MLA layer kept in VRAM; the rest in pinned RAM | 16384 |
| `--kv f16\|int8\|k8v4\|k4v4` | KV precision | `int8` |
| `--vram-reserve-mib N` | VRAM left free before the expert cache is sized | 960 |
| `--pcie-frac F` | share of missed experts streamed over PCIe; the rest run on the CPU pool | 0.45 |
| `--route-prior A` | routing bonus for experts already in VRAM | 0.0 |
| `--spec K` | built-in MTP drafting depth (used when no DFlash2 file is given) | 2 |
| `--dflash2 PATH` / `--dflash2-depth D` | DFlash2 drafter and its depth (1–7) | off / 7 |
| `--expert-profile P` / `--expert-profile-save P` | load / save the expert-frequency record | off |
| `--control-vector C` | control vector path (active scale starts at `0.1`) | bundled F16 at `0.1` |
| `--control-vector-scaled C[:F]` | control vector with initial scale `F` | bundled F16 at `0.1` |
| `--no-control-vector` | disable auto-loading the bundled F16 control vector | off |
| `--cvec-mode project\|add` | remove the direction, or add it | `project` |
| `--control-vector-layer-range A B` | the layers it applies to | 8–30 |
| `--dump-hidden-mean F --prompts-file P` | write the mean hidden state per layer, to build a vector | off |
| `--temp T` | temperature; 0 is greedy | 0 |
| `--profile` | per-part timings and the VRAM/PCIe/CPU expert shares | off |
| `--exact-mmvq` | exact (slower) multi-token matvec, for A/B work | off |

## The rest of this branch

The two run configs at the top of the checkout (`strata-gigachat4-iq4xs.json`, `strata-gigachat4-q4km.json`) point
that engine at the IQ4_XS and Q4_K_M files; `run-gigachat4.bat` starts the Strata server on one of them, which is how
the web UI and the OpenAI-compatible API are reached. Both are local files and ignored by git, like every other run
config (`.gitignore` covers `run-*.bat` and `strata-*.json`).

## What is not there yet

- CUDA only. No HIP, SYCL or Metal port of `strata-gc4`.
- One request at a time in `--serve`; there is no batched multi-slot mode.
- The drafter, the KV modes and the CPU pool are measured on the one card above; other cards will rank them
  differently, and a report from hardware the maintainers do not have is welcome.
- The speed figures here are single runs. They are repeatable in shape — the drafter's gain and the vector's cost both
  held across runs — but each cell is one measurement, not a median.
