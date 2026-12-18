# qwen36-35b-metal

A custom bare-metal **C++20 / Objective-C++ / Metal 4.1 + NAX** single-Mac inference engine and OpenAI/Anthropic-compatible HTTP server for **Qwen3.6-35B-A3B (4-bit MLX)** with lossless **DFlash2 Block-8** speculative decoding, **Auto-Scaling Bayes-Optimal Verify Depth Pruning**, **GPU-Resident Prefix Caching**, and **Batched Multi-Stream (`c2..c4`) DFlash2**.

> **Headline Verified Results (Move 37 Round 3 Winner, 100% Lossless Speculative Decoding, 0.0 MB Swap):**
> - **Apple M5 Ultra (512 GiB, 80-core GPU):** **519.8 tok/s** median `c1` (`T=0.0`, peak **625.0 tok/s**), **473.2 tok/s** `c1` (`T=0.6`), **631.7 tok/s** `c4` agg E2E (**870.8 tok/s** sum decode), **9,848 tok/s** 4K cold prefill (**6.7 ms** warm TTFT), **8,978 tok/s** 16K cold prefill (**3/3 Needle PASS**), **2.74 s** cold start, **20.33 GiB** peak RSS.
> - **Apple M5 Max (128 GiB, 40-core GPU):** **427.9 tok/s** median `c1` (`T=0.0`, peak **505.9 tok/s** — **2.82x** `mlx-vlm` Control 0), **377.4 tok/s** `c1` (`T=0.6`), **532.2 tok/s** `c4` agg E2E (**726.1 tok/s** sum decode), **4,697 tok/s** 4K cold prefill (**7.9 ms** warm TTFT), **4,574 tok/s** 16K cold prefill (**3/3 Needle PASS**), **3.55 s** cold start, **20.31 GiB** peak RSS.

---

## 1. Target Hardware & Requirements

This engine targets Apple Silicon Macs with Metal 4.1 Neural Accelerator Extensions (MPP NAX):

- **Single Apple M5 Ultra Mac Studio (512 GiB unified memory, 80-core GPU, ~991 GB/s DRAM BW)** — auto-enables `QWEN36_BAYES_PRUNE=2` and `Split-K=8` Q4/BN=32 NAX tuning.
- **Single Apple M5 Max MacBook Pro (128 GiB unified memory, 40-core GPU, ~494 GB/s DRAM BW)** — fits comfortably in **~20.3 GiB** peak RSS with zero swap.
- **OS & Toolchain:** macOS 26.2+ / 27+, Xcode Command Line Tools (`clang++` with C++20, Metal 4.1 compiler), and [`uv`](https://docs.astral.sh/uv/) for an isolated Python 3.12+ `.venv`.

---

## 2. Intended Model Weights

This repository contains **engine code only** (no weights). Download the target model and optional DFlash2 speculative drafter from Hugging Face using the `hf` CLI:

| Role | Hugging Face Repository | Footprint |
| --- | --- | --- |
| **Target Model** | [`ddalcu/Qwen3.6-35B-A3B-MLX-Serve-4bit`](https://huggingface.co/ddalcu/Qwen3.6-35B-A3B-MLX-Serve-4bit) | ~18.5 GiB (40 layers: 30 GDN + 10 Full Attn, 256-expert / 8-active MoE, MLX affine Q4 g64 + Q8 router) |
| **Speculative Drafter** | [`incoai/Qwen3.6-35B-A3B-DFlash2`](https://huggingface.co/incoai/Qwen3.6-35B-A3B-DFlash2) | ~0.6 GiB runtime (quantized on load to de-interleaved Q4_0 g32) |

```bash
# Install Hugging Face CLI if needed: brew install huggingface-cli (or uv tool install huggingface_hub)
hf download ddalcu/Qwen3.6-35B-A3B-MLX-Serve-4bit \
  --local-dir "$HOME/models/ddalcu/Qwen3.6-35B-A3B-MLX-Serve-4bit"

hf download incoai/Qwen3.6-35B-A3B-DFlash2 \
  --local-dir "$HOME/models/incoai/Qwen3.6-35B-A3B-DFlash2"
```

If `--draft-dir` / `DRAFT_DIR` is omitted or not found, the engine automatically falls back to the target model's built-in 4-bit Multi-Token Prediction (MTP) head.

---

## 3. What Changes Were Made & Metrics Optimized

Built from scratch in bare-metal Metal 4.1 and iteratively hill-climbed through **Move 37 Rounds 1, 2, and 3**:

### Key Engineering Breakthroughs
- **Move 37 Round 1 (Bare-Metal Architecture & 80-Core Scaling):**
  - Native Metal 4.1 MPP NAX prefill & verify kernels (`metal/kernels_qwen36.metal`) directly consuming MLX affine Q4 (g64) + Q8 router safetensors with zero-LUT `u4_dot8_f4` unpacking and zero Python/MLX overhead in the hot loop.
  - 256-thread zero-serial-loop parallel histogram + prefix-sum compaction in `moe_router_and_dedup`, 4-row/SG `moe_dn_dedup`, transposed `[R, 2048, 8]` coalesced `float4` MoE combine, and selective `half4` multi-row Q4 GEMV (`lm_head` at >1,000 GB/s effective BW on M5 Ultra).
  - Parallel 16-tok/TG `gdn_conv_silu_qk_norm_pf`, BQ=32 Flash Attention with `fast::exp2` unmasked causal fast-path, reverse causal wave scheduling, and dual-die MoE prefill striping.
- **Move 37 Round 2 (De-interleaved Q4_0 DFlash2, B≤32 Dedup MoE & Vectorized 4-dv GDN):**
  - Converted 6-layer DFlash2 + `fc_w` on load to **de-interleaved Q4_0 (g32)** with dedicated zero-spill GEMV (`M≤8`) and 4-SG `BN=32 BK=128` NAX (`M>8`) kernels, plus single-pass batched multi-slot DFlash2 ingest across `c4`.
  - Extended deduplicated MoE (`moe_router_and_dedup`, `moe_up_swiglu_mlx4_dedup`, `moe_dn_mlx4_dedup`) from `B≤16` to **`B≤32`**, eliminating the BM=64 prefill cliff during concurrent `c4` verification.
  - Added bit-exact FP32 4-`dv`/SG vectorized `gdn_recurrence_f32_4dv` (0 bit mismatches, 1.40x faster recurrence) and **Simpson collision index** (`sqrt(sum(q^2))`) confidence estimation for `T>0` speculation.
- **Move 37 Round 3 (Exact Arena Slabs, Split-K Q4 NAX, GPU Prefix Pool & Auto-Scaling Bayes Pruner):**
  - Exact `MetalArena` sizing hints eliminated **4.13 GiB** of unused wired GPU slab overhead (peak RSS dropped from 24.3 GiB to **20.3 GiB**).
  - Coalesced Split-K `BN=32` NAX (`SK=8` on M5 Ultra, `SK=4` on M5 Max) + Q4_0 NAX Split-K for DFlash2, plus hardware auto-scaling **Bayes-Optimal Verify Depth Pruning** (`QWEN36_BAYES_PRUNE=2` on Ultra / `1` on Max, plus dynamic multi-stream `QWEN36_C4_BAYES=1`).
  - **4-Slot GPU-Resident Prefix Cache Pool** using single-CB GPU buffer copies (`exact prompt`, `system turn boundary`, and `chunk boundary`), driving warm 4K TTFT down to **6.7 ms** (M5 Ultra) / **7.9 ms** (M5 Max) and emitting the first SSE token before prefix snapshot archival.
  - Noise-controlled A/B verification confirmed linear `BR=1` strictly outperforms multi-branch trees on 256-expert sparse MoE (`QWEN36_MAX_TREE_BR=1` default).

### Before / After Verified Benchmark Table

| Metric | M5 Max Control 0 (`mlx-vlm`) | M5 Max Move 37 R3 (`qwen36-35b-metal`) | M5 Ultra Control 0 (`mlx-serve`) | M5 Ultra Move 37 R3 (`qwen36-35b-metal`) |
| --- | ---: | ---: | ---: | ---: |
| **Cold Start** | 2.16 s (load only) | **3.55 s** (full HTTP) | 3.14 s | **2.74 s** |
| **Peak RSS / Swap Delta** | — | **20.31 GiB / 0.0 MB** | 18.29 GiB | **20.33 GiB / 0.0 MB** |
| **`c1` `T=0.0` Median Decode** | 152.0 tok/s | **427.9 tok/s (2.82x)** | 358.9 tok/s | **519.8 tok/s (+44.8%)** |
| **`c1` `T=0.0` Peak Decode** | 152.5 tok/s | **505.9 tok/s** | 492.9 tok/s | **625.0 tok/s** |
| **`c1` `T=0.6` Median Decode** | — | **377.4 tok/s** | 411.5 tok/s | **473.2 tok/s** |
| **Thinking Mode Decode** | — | **446.0 tok/s** | — | **511.6 tok/s** |
| **`c4` `T=0.0` Agg E2E / Sum Dec** | — | **532.2 / 726.1 tok/s** | 544.9 / 702.0 tok/s | **631.7 / 870.8 tok/s** |
| **`c4` `T=0.6` Agg E2E / Sum Dec** | — | **471.4 / 679.9 tok/s** | — | **548.6 / 769.2 tok/s** |
| **4K Cold Prefill** | 3,217.4 tok/s | **4,696.8 tok/s** | 6,271.5 tok/s | **9,847.6 tok/s (+57.0%)** |
| **4K Warm Exact / System TTFT** | — | **7.9 ms / 38.4 ms** | — | **6.7 ms / 30.8 ms** |
| **16K Cold Prefill (3/3 Needle)** | — | **4,573.6 tok/s (3/3)** | 10,470.7 tok/s | **8,977.8 tok/s (3/3)** |
| **16K Warm TTFT** | — | **62.5 ms** | — | **56.5 ms** |
| **Anthropic `/v1/messages` (NS + SSE)** | — | **PASS** | — | **PASS** |

---

## 4. How We Did It & Skills Used

Every kernel, speculative pruning rule, and memory layout decision was driven by roofline math, isolated microbenchmarks, noise-controlled A/B experiments, and full 8-stage live HTTP qualification gates using two open-source agent skills:

- **[`inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill)** — Theoretical DRAM/compute ceiling derivation, Control 0 parity baselines, disciplined A/B experiment ledger, and end-to-end live HTTP qualification.
- **[`move-37`](https://github.com/DannyMac180/skills/tree/main/move-37)** ([Attention Heads](https://www.attentionheads.ai/move-37)) — Reframing bottlenecks to surface non-obvious architectural leaps (de-interleaved Q4_0 NAX drafter, B≤32 deduplicated MoE, hardware-auto-scaling Bayes-optimal verify-length pruning, and zero-copy GPU prefix pools).

---

## 5. Self-Contained Recreation Prompt

If you prefer not to run third-party C++/Metal code and want to recreate this exact bare-metal engine and optimization loop from scratch on your own Apple Silicon Mac, paste the prompt below into your coding agent:

```text
Build a bare-metal C++20 + Objective-C++ + Metal 4.1 (MPP NAX) single-Mac inference engine and OpenAI/Anthropic HTTP server from scratch for `ddalcu/Qwen3.6-35B-A3B-MLX-Serve-4bit` with `incoai/Qwen3.6-35B-A3B-DFlash2` speculative decoding on macOS (Apple M5 Max / M5 Ultra).

Follow the `inference-optimisation-skill` (https://github.com/sybil-solutions/inference-optimisation-skill) and `move-37` (https://github.com/DannyMac180/skills/tree/main/move-37) methodology strictly:
1. Measure hardware DRAM bandwidth and FP16/BF16 GEMM TFLOPS first, then capture a Control 0 baseline (6 standard prompts at T=0.0, 4K & 16K Needle-in-a-Haystack prefill, and exact logit top-5 parity) against `mlx-vlm` / `mlx-serve`.
2. Implement a zero-copy safetensors loader + wired `MetalArena` with exact sizing hints (~20.3 GiB total RSS, 0 MB swap) supporting the 40-layer hybrid Qwen3.6-35B-A3B architecture (30 Gated DeltaNet layers + 10 Full Attention layers, 256-expert / 8-active MoE in MLX affine Q4 g64 with Q8 router).
3. Write Metal 4.1 kernels (`kernels_qwen36.metal`):
   - Zero-LUT `u4_dot8_f4` & selective `half4` multi-row Q4 GEMV (`lm_head` >1 TB/s on M5 Ultra).
   - 256-thread parallel histogram + prefix-sum `moe_router_and_dedup` and deduplicated MoE kernels supporting up to `B=32` so concurrent `c4` verification never hits the BM=64 prefill cliff.
   - Vectorized bit-exact FP32 4-dv/SG `gdn_recurrence_f32_4dv` and parallel 16-tok/TG GDN conv + QK-norm prefill.
   - BQ=32 Flash Attention with `fast::exp2` unmasked causal fast-path and reverse causal waves.
   - De-interleaved Q4_0 (g32) DFlash2 Block-8 drafter with Split-K NAX (`SK=8` Ultra / `SK=4` Max), single-pass batched `c4` ingest, Simpson collision-index confidence for `T>0`, and hardware-auto-scaling Bayes-optimal verify-length pruning for `c1` and `c4`.
   - 4-slot GPU-resident prefix cache pool (exact prompt, system turn, chunk boundary) with single-CB GPU copies and first-token SSE emission before snapshot archival.
4. Expose a `ctypes` C API wrapped by a FastAPI/Uvicorn server (`server.py`) supporting OpenAI `/v1/chat/completions`, Anthropic `/v1/messages` (streaming & non-streaming, thinking blocks), `/health`, and `/stats`.
5. Run noise-controlled A/B experiments logged to a JSONL ledger and qualify the final winner on a live 8-stage HTTP gate (cold start, `c1` T=0.0 & T=0.6, `c4`, 4K & 16K cold/warm prefill + 3/3 Needle, thinking mode, Anthropic parity, 0 MB swap).
```

---

## 6. Build, CLI Flags, Environment Variables & Usage

### Build & Isolated Python Setup (`uv`)

```bash
# 1. Build the Metal C++ shared library and native test binary
make -j8

# 2. Create an isolated Python environment with uv
uv venv .venv
uv pip install -e .
```

### Start, Stop & Check Status

```bash
# Background daemon with tuned Move 37 R3 defaults
./start.sh start \
  --model-dir "$HOME/models/ddalcu/Qwen3.6-35B-A3B-MLX-Serve-4bit" \
  --draft-dir "$HOME/models/incoai/Qwen3.6-35B-A3B-DFlash2" \
  --port 8115

# Foreground run
./start.sh run --port 8115

# Health / Stop / Restart
./start.sh status
./start.sh stop
./start.sh restart
```

### CLI Flags (`start.sh` & `server.py`)

| Flag | Default | Description |
| --- | --- | --- |
| `--host` | `0.0.0.0` | HTTP bind host |
| `--port` | `8115` | HTTP bind port |
| `--model-dir` | `$HOME/models/ddalcu/Qwen3.6-35B-A3B-MLX-Serve-4bit` | Target model weights directory |
| `--draft-dir` / `--dflash-dir` | `$HOME/models/incoai/Qwen3.6-35B-A3B-DFlash2` (if present) | Optional DFlash2 drafter directory (falls back to built-in MTP if empty) |
| `--max-ctx` | `32768` | Maximum context length in tokens |
| `--model-name` | `qwen3.6-35b-a3b` | Model identifier reported by `/v1/models` |
| `--dflash-tau` (`server.py`) | `0.60` | Confidence threshold when Bayes pruning is disabled |
| `--df-prune-v` (`server.py`) | `100000` | Draft LM-head vocabulary prune size (`0` = full vocab) |
| `--bayes-prune` (`server.py`) | `2` (Ultra) / `1` (Max) | Bayes-optimal verify-length pruner mode (`0`, `1`, `2`) |
| `--c4-bayes` (`server.py`) | `1` | Enable dynamic per-stream Bayes block sizing for `c2..c4` |
| `--c4-verify-b` (`server.py`) | `8` | Max verify block size per stream under `c4` |
| `--disable-dflash` (`server.py`) | off | Force built-in MTP fallback instead of DFlash2 |

### Environment Variables

| Variable | Default | Description |
| --- | --- | --- |
| `MODEL_DIR` / `QWEN36_MODEL_DIR` | `$HOME/models/ddalcu/Qwen3.6-35B-A3B-MLX-Serve-4bit` | Target weights path |
| `DRAFT_DIR` / `QWEN36_DFLASH_DIR` | `$HOME/models/incoai/Qwen3.6-35B-A3B-DFlash2` | DFlash2 drafter path |
| `HOST` / `QWEN36_HOST` | `0.0.0.0` | Bind host |
| `PORT` / `QWEN36_PORT` | `8115` | Bind port |
| `MAX_CTX` / `QWEN36_MAX_CTX` | `32768` | Max KV/SSM context length |
| `MODEL_NAME` / `QWEN36_MODEL_NAME` | `qwen3.6-35b-a3b` | Served model ID |
| `PYTHON_BIN` / `QWEN36_PYTHON` | `.venv/bin/python` | Python interpreter path |
| `QWEN36_BAYES_PRUNE` | `2` (Ultra) / `1` (Max) | Single-stream Bayes verify-length pruner |
| `QWEN36_C4_BAYES` | `1` | Multi-stream Bayes verify-length pruner |
| `QWEN36_DFLASH_TAU` | `0.60` | Confidence threshold for DFlash2 drafting |
| `QWEN36_DF_PRUNE_V` | `100000` | SLC-friendly pruned draft `lm_head` vocabulary |
| `QWEN36_DRAFT_V` | `65536` | Fallback MTP draft head vocabulary size |
| `QWEN36_C4_VERIFY_B` | `8` | Concurrent verify block size per stream |
| `QWEN36_C4_MTP_K` | `0` | Built-in MTP K for `c4` when DFlash2 is disabled |
| `QWEN36_MAX_TREE_BR` | `1` | Speculative tree branching factor (`1` = linear, optimal on 256-expert MoE) |
| `QWEN36_SK_VAL` / `QWEN36_Q4_SK` | Auto (`8` Ultra / `4` Max) | Split-K partition count for target BN=32 and DFlash2 Q4 NAX |
| `QWEN36_DISABLE_DFLASH` | `0` | Set to `1` to disable DFlash2 and use built-in MTP |

### API Examples

**OpenAI Chat Completions (Streaming):**
```bash
curl -s http://127.0.0.1:8115/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.6-35b-a3b",
    "messages": [{"role": "user", "content": "Write fast-doubling Fibonacci in Python."}],
    "max_tokens": 256,
    "temperature": 0.0,
    "stream": true
  }'
```

**Anthropic Messages API:**
```bash
curl -s http://127.0.0.1:8115/v1/messages \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.6-35b-a3b",
    "max_tokens": 256,
    "messages": [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}]
  }'
```

**Health & Speculation Telemetry:**
```bash
curl -s http://127.0.0.1:8115/health
curl -s http://127.0.0.1:8115/stats
```

---

## License

MIT License — see [LICENSE](LICENSE).
