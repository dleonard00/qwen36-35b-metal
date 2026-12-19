# qwen36-35b-metal

A custom bare-metal **C++20 / Objective-C++ / Metal 4.1 + NAX** single-Mac inference engine and native **C++20 HTTP/1.1 Keep-Alive + SSE server (`qwen36-http`)** for **Qwen3.6-35B-A3B (4-bit MLX)** with lossless **DFlash2 Block-8** speculative decoding, **GPU Batched Top-K `T>0` Verification**, **Auto-Scaling Bayes-Optimal Verify Depth Pruning**, **GPU-Resident Prefix Caching with Inline `split_pt` Checkpointing**, and **32-Slot Continuous Batching (`c1..c32`)**.

> **Headline Verified Results (Move 37 Round 7 Winner, 100% Exact 4-bit MLX + BF16 KV Cache, 0.0 MB Swap):**
> - **Apple M5 Ultra (512 GiB, 80-core GPU, Move 37 R7, 32 slots, `slot_prefill_batch`):** **537.3 tok/s** median `c1` (`T=0.0`, peak **620.0 tok/s**), **954.6 tok/s** verbatim `file_edit` (bit-exact escalating 8-gram lookup), **492.4 tok/s** median `c1` (`T=0.6`, peak **601.8 tok/s**), **702.3 agg / 1,082.0 sum** `c4` (`T=0.0`, `62.7 ms` `max_ttft`), **1,187.3 agg / 1,525.6 sum** `c16` (`T=0.0`, **`+15.3%` agg** vs R6, `131.2 ms` `max_ttft`), **1,165.4 agg / 1,478.6 sum** `c16` (`T=0.6`, **`+10.2%` agg**, `96.0 ms` `max_ttft`), **1,780.6 agg / 2,333.1 sum** `c32` (`T=0.0`, **`+20.8%` agg / `+15.5%` sum** vs R6, **`157.1 ms` `max_ttft` for 32 simultaneous requests!**), **12,456.2 tok/s** 4K cold prefill (**2.1 ms** exact warm TTFT = `2.48×` faster vs R6, **33.8 ms** warm sys), **12,273.4 tok/s** 16K cold prefill (**3/3 Needle PASS**, **60.1 ms** warm sys = `-16.8%` vs R6), **23.40 GiB** peak RSS (`0.0 MB` swap).
> - **Apple M5 Max (128 GiB, 40-core GPU, Move 37 R7, auto-16 slots):** **419.2–427.9 tok/s** median `c1` (`T=0.0`, peak **514.4 tok/s**), **740.6–755.3 tok/s** verbatim `file_edit` (`+43–46%`, bit-exact 8-gram lookup), **391.9 tok/s** `c1` (`T=0.6`, peak **480.7**, `+4.6%` A/B via auto `BR=2`), **542.7 agg / 727.5 sum** `c4` (`T=0.0`), **764.7 agg / 951.5 sum** `c16` (`T=0.0`, **`+39.1%`** & **`3.09×–3.40×` faster `c16` TTFT** via `slot_prefill_batch`!), **5,454.8 tok/s** 4K cold prefill (**2.2 ms** warm exact / **42.8 ms** warm sys), **4,505 tok/s** 16K cold prefill (**75.2 ms** warm sys, **3/3 Needle PASS**), **1.91–2.19 s** parallel cold start, **21.47 GiB** peak RSS (`0.0 MB` swap).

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

- **Move 37 Round 4–6 (12,300+ tok/s 4K & 16K Prefill, GPU Top-K `T>0` Verify, Native C++20 `qwen36-http` 32-Slot Continuous Batching):**
  - **4-SG GQA-Grouped `BQ=32` (8 Q-heads × 4 toks), `BK=128` Zero-`sm_kv` Direct-Device NAX Flash Attention (`fa_gqa_prefill_nax_gqa32_bk128`)** in exact 16.000 KB FP32 SRAM (2 TGs/core, 0.0000 logit diff vs baseline), cutting `10× FullAttn @ 12K..16K` by **1.53×** (`151.6 ms -> 99.3 ms`, ~97 TFLOPS).
  - **8-SG 32 KB Double-Buffered `BK=128` `uint4` Q4 NAX Dense & Grouped MoE Prefill** (`gemm_mlx4_nax_m128_bk128_db`, `moe_pf_up_nax_mlx4`, `moe_pf_dn_nax_mlx4`) paired with **16 KB `BK=64` 2-TG/core Small-Batch MoE** (`moe_pf_up/dn_nax_mlx4_small` for `B ≤ 512`), **Zero-Barrier 1-Warp/Head `bfloat4` GDN Conv & Norm-Gate**, register-cached double-buffered `rms_norm_bf16`, **`MAX_CHUNK=16384` single-pass 16K prefill**, and **Inline 32-Aligned `split_pt` GDN Checkpointing** (zero tail chunk or prefix-save stall on cold 4K/16K TTFT), pushing **4K cold prefill to 12,488 tok/s** and **16K cold prefill to 12,317 tok/s** (+23.2% vs R4, +17.6% vs `mlx-serve` Control 0).
  - **Exact GPU Batched Top-K `T>0` Speculative Verification (`topk_f32_stage1`/`stage2`)** inspired by oMLX PR `#6203`: replaces the 281 µs/row CPU 248K-vocab scan with exact GPU top-K (`1 ≤ K ≤ 64`, `0.00000000` max probability diff vs full-vocab scan), lifting `c4 T=0.6` sum decode from `866.0 -> 949.2 tok/s` and bringing `c16 T=0.6` (`1,381.8`) past `c16 T=0.0` (`1,366.3`).
  - **Native C++20 HTTP/1.1 Keep-Alive + SSE Server (`qwen36-http`)** with O(1) native ByteLevel BPE detokenizer (`src/bpe_detok.hpp`), prompt-only tokenizer sidecar (`tokenizer_helper.py`), `QOS_CLASS_USER_INTERACTIVE` P-core GPU worker thread, smart concurrent burst coalescing, dynamic 32-slot KV/GDN/DFlash2 pool (`23.40 GiB` RSS, `0.0 MB` swap), and OpenAI (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/stats`) + Anthropic (`/v1/messages` NS+SSE) endpoints, scaling continuous batching to **2,019.1 tok/s** sum decode (**1,474.3 tok/s** agg E2E) at `c=32`.
- **Move 37 Round 7 (Multi-Slot Batched Short-Prompt Prefill `slot_prefill_batch`, Zero-Penalty Burst Coalescing, `212×` Turn-Boundary LRU Tokenizer Cache, Escalating 8-Gram Lookup & Auto `BR=2` `T>0`):**
  - **`slot_prefill_batch` + `enc_forward_40layers_batched` (up to 32 streams / 2,048 rows):** Packs simultaneous short fresh prompts into ONE target Metal 4.1 + NAX forward pass using Parallel-L FIR `p_gdn_conv_pf` + concurrent `p_gdn_rec_4dv`, single-launch multi-slot `fa_gqa_decode_sdpa_gate`, sorted NAX MoE (loading experts ONCE across all active streams), gathered `N`-row `lm_head`, and deferred batched `enc_flush_all_pending()` DFlash2 ingest — slashing `c8`/`c16` `max_ttft` by **`2.41×–3.40×`** (`695.2 -> 224.8 ms` `c16 T=0`, `707.4 -> 208.1 ms` `c16 T=0.6`) and boosting `c16` `agg_e2e` by **`+37.0%–39.1%`** (`549.8 -> 764.7 tok/s`) on M5 Max (ready for 32-stream single-pass `c32` prefill on M5 Ultra!).
  - **Zero-Penalty `inflight_tok` Burst Coalescing & Parallel Cold Start (`src/http_server.cpp`):** Atomic `inflight_tok` counter adds **0.000 ms** to lone `c1` requests while coalescing simultaneous `c4..c32` HTTP arrivals into a single prefill batch; loading BPE detok & Python tokenizer helper concurrently with Metal engine init brings 16-slot cold start to **1.91 s**.
  - **Exact `<|im_end|>\n` Turn-Boundary LRU Tokenizer Cache (`tokenizer_helper.py`):** 100% bit-exact multi-turn & shared-system prefix caching (`36×` shared-sys, `33×` multi-turn, `212×` exact repeat), cutting 4K warm exact TTFT **`2.64×`** (`5.8 -> 2.2 ms`) and 16K warm shared-system TTFT **`-10.7%`** (`84.2 -> 75.2 ms`).
  - **Zero-Cost Escalating 8-Gram Prompt-Lookup Hybrid (`QWEN36_NGRAM=1`, `K=15->31`, `T=0` greedy):** Boosts verbatim `file_edit` codegen by **`+42.8%–45.6%`** (`518.7 -> 740.6–755.3 tok/s`) with 100% bit-exact AR parity (`diff == 0`), plus temperature-adaptive `QWEN36_MAX_TREE_BR=0` (`BR=1 @ T=0`, `BR=2 @ T>0`, `+4.6%` `c1 T=0.6` median in controlled A/B) and auto-16 slots on `>= 96 GiB` M5 Max (`32` slots preserved on M5 Ultra).

### Before / After Verified Benchmark Table (Apple M5 Ultra 512 GiB)

| Metric | M5 Ultra Control 0 (`mlx-serve`) | Move 37 R4 (`server.py`, 4 slots) | Move 37 R6 (`qwen36-http`, 32 slots) | **Move 37 R7 (`qwen36-http` + `slot_prefill_batch`, 32 slots)** |
| --- | ---: | ---: | ---: | ---: |
| **Peak RSS / Swap Delta** | 18.29 GiB | 20.31 GiB / 0.0 MB | 23.40 GiB / 0.0 MB | **23.40 GiB / 0.0 MB** (32 slots) |
| **`c1` `T=0.0` Median / Peak** | 358.9 / 492.9 tok/s | 525.8 / 628.4 tok/s | 536.2 / 614.6 tok/s | **537.3 / 620.0 tok/s** (`code_fib`) |
| **Verbatim `file_edit` (8-gram)** | — | — | — | **954.6 tok/s (PASS, bit-exact)** |
| **`c1` `T=0.6` Median / Peak** | 411.5 tok/s | 483.5 tok/s | 431.4–498.7 tok/s | **492.4 / 601.8 tok/s** |
| **Thinking Mode Decode** | — | 495.5 tok/s | 480.0 tok/s (PASS) | **465.8 tok/s (PASS)** |
| **`c4` `T=0.0` Agg / Sum Dec** | 544.9 / 702.0 tok/s | 685.9 / 987.3 tok/s | 697.6 / 1,030.0 tok/s | **702.3 / 1,082.0 tok/s (`+5.0%` sum, `62.7 ms` TTFT)** |
| **`c4` `T=0.6` Agg / Sum Dec** | — | 684.5 / 866.0 tok/s | 657.4 / 949.2 tok/s | **674.0 / 934.0 tok/s (`+2.5%` agg, `86.7 ms` TTFT)** |
| **`c16` `T=0.0` Agg / Sum Dec** | — | — | 1,029.6 / 1,366.3 tok/s | **1,187.3 (`+15.3%`) / 1,525.6 tok/s (`131.2 ms` TTFT)** |
| **`c16` `T=0.6` Agg / Sum Dec** | — | — | 1,057.9 / 1,381.8 tok/s | **1,165.4 (`+10.2%`) / 1,478.6 tok/s (`96.0 ms` TTFT)** |
| **`c32` `T=0.0` Agg / Sum Dec** | — | — | 1,474.3 / 2,019.1 tok/s | **1,780.6 (`+20.8%`) / 2,333.1 tok/s (`+15.5%`, `157.1 ms` TTFT!)** |
| **4K Cold Prefill (Needle)** | 6,271.5 tok/s | 11,067.1 tok/s | 12,488.2 tok/s | **12,456.2 tok/s (0.329 s, PASS)** |
| **4K Warm Exact / System TTFT** | — | 6.6 ms / 29.4 ms | 5.2 ms / 37.1 ms | **2.1 ms (`2.48×` faster!) / 33.8 ms (`-8.9%`)** |
| **16K Cold Prefill (3/3 Needle)** | 10,470.7 tok/s | 9,995.0 tok/s (3/3) | 12,317.3 tok/s (3/3) | **12,273.4 tok/s (1.327 s, 3/3 PASS)** |
| **16K Warm System TTFT** | — | 54.4 ms | 72.2 ms | **60.1 ms (`-16.8%`, `16,224/16,271` cached)** |
| **`/v1/completions` & Anthropic NS+SSE** | — | PASS | PASS | **PASS (`ALL_PASS=True`)** |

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
| `--slots` | Auto (`32` Ultra / `4` Max) | Concurrent continuous-batching KV/SSM slots (`1..32`) |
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

## 7. Acknowledgements & Credits

This project builds on insights, open benchmarks, quantized checkpoints, and algorithmic ideas shared by the Apple Silicon and open-source LLM inference community:

- **`@ddalcu` (`mlx-serve`):** For the 4-bit MLX quantized Qwen3.6-35B-A3B checkpoint ([`ddalcu/Qwen3.6-35B-A3B-MLX-Serve-4bit`](https://huggingface.co/ddalcu/Qwen3.6-35B-A3B-MLX-Serve-4bit)) and `mlx-serve` ([github.com/ddalcu/mlx-serve](https://github.com/ddalcu/mlx-serve), [v26.12.3 release](https://github.com/ddalcu/mlx-serve/releases/tag/v26.12.3)), which served as our Control 0 reference baseline and high-concurrency serving benchmark.
- **`incoai`:** For training and publishing the lossless DFlash2 Block-8 speculative drafter checkpoint ([`incoai/Qwen3.6-35B-A3B-DFlash2`](https://huggingface.co/incoai/Qwen3.6-35B-A3B-DFlash2)).
- **`bleugreen` & `jundot` (`oMLX`):** For [oMLX PR `#6203`](https://github.com/jundot/omlx/pull/6203) (batched fused top-K speculative verification eliminating vocab-wide logprob scans for lossless `T>0` decoding, directly inspiring our Metal `topk_f32_stage1`/`stage2` verifier) and [oMLX PR `#6059`](https://github.com/jundot/omlx/pull/6059) (shared-cost verify-depth budgeting for multi-stream speculative decoding).
- **`@bebuu_ai`:** For public M5 Ultra high-concurrency benchmarks ([X post](https://x.com/bebuu_ai/status/2132040072405143747)) and highlighting oMLX PR `#6203`'s vectorized `T>0` speculative verify speedup ([X post](https://x.com/bebuu_ai/status/2132377554426138797)).
- **`@VTX_727` (VTX_Vortex / Ultima Forge):** For demonstrating 15K+ tok/s prefill and high-concurrency swarm decode rooflines on Apple M5 Ultra 512 GiB ([X post](https://x.com/VTX_727/status/2129959061118468563)), motivating our 16K prefill roofline breakdown and 32-slot continuous-batching architecture.
- **Qwen Team (Alibaba):** For the Qwen3.6-35B-A3B hybrid Gated DeltaNet + Full Attention + 256-expert MoE architecture.

---

## License

MIT License — see [LICENSE](LICENSE).
