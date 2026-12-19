# qwen36-35b-metal

A custom bare-metal **C++20 / Objective-C++ / Metal 4.1 + NAX** single-Mac inference engine and native **C++20 HTTP/1.1 Keep-Alive + SSE server (`qwen36-http`)** for **Qwen3.6-35B-A3B (4-bit MLX)** with lossless **DFlash2 Block-8** speculative decoding, **GPU Batched Top-K `T>0` Verification**, **Auto-Scaling Bayes-Optimal Verify Depth Pruning**, **GPU-Resident Prefix Caching with Inline `split_pt` Checkpointing**, and **32-Slot Continuous Batching (`c1..c32`)**.

> **Headline Verified Results (Move 37 Round 10 Winner, 100% Exact 4-bit MLX + BF16 KV Cache, Zero-Xcode Runtime `.metal`, 0.0 MB Swap):**
> - **Apple M5 Ultra (512 GiB, 80-core GPU, Move 37 R10, 32 slots + `17.0 KiB` Padded `LDS=136` Software-Pipelined `BK=128` NAX + `<=15.1 KiB` 2-TG/core GDN WY R10 + Escalating `K=15→31→63` 8-Gram PLD):** **13,164.9 tok/s** (`+5.85%` vs R9, `13,628.6 tok/s` raw, `0.312 s` TTFT, Needle PASS) 4K cold prefill (**1.7 ms** exact warm / **33.9 ms** warm sys), **12,556.5 med / 12,596.4 peak tok/s** (`+5.50%` vs R9, `1.293–1.297 s`, **3/3 Needle PASS**, **60.6 ms** warm sys) 16K cold prefill, **1,603.9 tok/s** dec / **1,203.6 tok/s** e2e (`+26.9%` vs R9, `PASS`) verbatim `file_edit` (`K=63`), **518.6 tok/s** med `c1` (`T=0.0`, peak **621.0 tok/s**, **`6/6` char-for-char exact vs R9**), **454.7 tok/s** med `c1` (`T=0.6`, peak **580.6 tok/s**), **523.0 tok/s** Thinking (PASS), **754.3 agg / 1,143.3 sum** `c4` (`T=0.0`), **1,434.4 agg (+2.2%) / 2,218.8 sum (+3.1%!)** `c16` (`T=0.0`), **1,420.5 agg (+4.6%!) / 1,969.5 sum (+1.0%)** `c16` (`T=0.6`), **2,099.2 agg (+2.8%!) / 2,973.5 sum (+2.5%!)** `c32` (`T=0.0`, pushing to ~2,100 agg / ~3,000 sum!), **19.56 GiB** cold / **23.40 GiB** peak RSS (`32` slots, `0.0 MB` swap, `0` IOGPU errors).
> - **Apple M5 Max (128 GiB, 40-core GPU, Move 37 R10, 32 slots):** **6,713.1 tok/s** (`+9.72%` vs R9, `7,597.6` raw) 4K cold prefill (**2.1 ms** exact / **43.7 ms** warm sys), **5,960.7 med / 5,978.2 peak tok/s** (`+16.66%` vs R9, **3/3 Needle PASS**, **70.5 ms** warm sys) 16K cold prefill, **868.2–911.1 tok/s** e2e verbatim `file_edit` (`K=63`, PASS), **424.4 tok/s** med `c1` (`T=0.0`, peak **530.3 tok/s**), **405.8 tok/s** Thinking (`+1.9%`), **577.0 / 840.7** `c4` (`T=0.0`), **594.4 / 766.6** `c4` (`T=0.6`, `+9.1%` agg), **945.7 / 1,360.1** `c16` (`T=0.0`, `+3.2%`), **881.1 / 1,145.8** `c16` (`T=0.6`, `+7.3%` sum), **1,201.0 / 1,646.9** `c32` (`T=0.0`), **1.68 s** cold start (`19.52 -> 23.37 GiB` RSS, `0.0 MB` swap, `0` IOGPU errors).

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
- **Move 37 Round 10 (`17.0 KiB` Padded `LDS=136` Software-Pipelined `BK=128` NAX, `<=15.1 KiB` 2-TG/core GDN WY R10, ARM NEON Q4_0 Load & `K=63` 8-Gram PLD):**
  - **Apple M5 `17.0 KiB` Padded `LDS=136` + Software-Pipelined DRAM Prefetch `BK=128` NAX (`gemm_mlx4_nax_m128_bk128_lds136`, `moe_pf_up/dn_nax_lds136`, plus `8.7 KiB` `LDS=136` decode/DFlash2 `BN=32` NAX):** Eliminates 16-way threadgroup SRAM bank conflicts in 8-SG NAX while keeping 3 TGs/core resident in Apple M5's 64 KiB TG SRAM (`0.000000` max logit diff vs R9!). Boosts M5 Ultra **4K cold prefill `+5.85%` (`12,436.8 → 13,164.9 tok/s`, `13,628.6` raw)**, **16K cold prefill `+5.50%` (`11,901.9 → 12,556.5 med / 12,596.4 peak tok/s`)**, **`c16` `+2.2%–4.6%` agg (`1,434.4 / 2,218.8` `T=0`, `1,420.5 / 1,969.5` `T=0.6`)**, and **`c32` `+2.8%` agg / `+2.5%` sum (`2,099.2 / 2,973.5`)**, while boosting M5 Max 4K **`+9.72%`** (`6,713.1`) and 16K **`+16.66%`** (`5,960.7`)!
  - **`<= 15.1 KiB` (`2 TGs/core`) GDN WY Stage 1 & Stage 2 (`gdn_wy_stage1_c32_r10`, `gdn_wy_stage2_c32_r10`):** Direct `tQ` + `LDS=136` cuts GDN WY Stage 1 `-12.3%` with `0/16.7M` bit-diffs (`ssm_max_abs_diff = 0.00000000`).
  - **ARM NEON Vectorized `quantize_bf16_to_q4` (`src/weights.hpp`) + Escalating `K=15→31→63` 8-Gram Hybrid (`StreamEvent::toks[64]`):** Accelerates DFlash2 load (`1.70 s` weights load on Ultra, `1.68 s` cold start on Max) and catapults verbatim `file_edit` **`+26.9%` (`1,263.4 → 1,603.9 tok/s` dec / `1,203.6` e2e)** with `6/6` char-for-char exact `c1 T=0.0` parity vs R9 (`5,744/5,744` chars identical)!
- **Move 37 Round 9 (`97.3%` DRAM Roofline MoE at `B=128`, Piecewise `BM=64/128` Dense & `lm_head`, UltraFusion Dual-Die Eager GDN State, `c16` `bs_lim=8` `HETERO_BATCH` & `NSActivityLatencyCritical`):**
  - **8-SG `BM=8/16/32/64/128` Small-Batch Grouped MoE (`moe_pf_up_nax_mlx4_small` / `moe_pf_dn_nax_mlx4_small`):** Eliminated the `BM=32` NAX row-padding cliff across 256 experts (`B = 33..512`, where >90% of experts have `mc ≤ 8..16`), cutting 40-layer MoE time by **`-25.3%` at `B=48` (`17.77 → 13.28 ms`)**, **`-23.1%` at `B=64` (`18.51 → 14.23 ms`)**, **`-24.2%` at `B=96` (`21.94 → 16.62 ms`)**, and **`-21.4%` at `B=128` (`23.46 → 18.45 ms`, `97.3%` of M5 Ultra's `17.95 ms` DRAM roofline!)**.
  - **Piecewise Optimal `BM=64/128` Dense & `lm_head` NAX (`gemm_mlx4_nax_bn32_m64`, `gemm_mlx4_nax_sk_m64/m128`, `gemm_mlx8_nax_sk_m64/m128`, `gemm_mlx4_nax_m64`, `gemm_mlx4_nax_m128_sb8`):** Eliminated the `m32` 2×–8× weight re-read cliff across `B = 33..256` (`0.000000` single-layer parity!), cutting 40-layer dense time **`-45.0%` at `B=64` (`6.15 → 3.38 ms`)**, **`-34.4%` at `B=96` (`7.53 → 4.94 ms`)**, **`-31.9%` at `B=128` (`7.65 → 5.21 ms`)**, **`-16.6%` at `B=192` (`9.92 → 8.27 ms`)**, and `lm_head` **`-20.0%` at `B=64`** & **`-16.7%` at `B=192` (`2.87 → 2.39 ms`)**.
  - **UltraFusion Dual-Die Eager GDN+DFlash2 State + `NSActivityLatencyCritical` + `c16` `bs_lim=8` `HETERO_BATCH`:** Keeping `gdn_conv[30]`, `gdn_ssm[30]`, and `df_k/v_ring[5]` GPU-first-touched in `s_arena_` on Apple Ultra (while keeping the 20 GiB FA KV cache lazy in `kv_arena_`) eliminates Die-0 CPU `memset` pinning without increasing peak RSS (`23.40 GiB`, `0.0 MB` swap). Raising `c16` `bs_lim` from `6 → 8` with the calibrated R9 piecewise `t_ver_bt_ema_` curve jumped **`c16 T=0.0` `+15.3% agg / +27.7% sum` (`1,403.3 / 2,152.4 tok/s`)**, **`c16 T=0.6` `+16.9% agg / +29.0% sum` (`1,357.8 / 1,950.8 tok/s`)**, **`c32 T=0.0` `+9.9% agg / +11.8% sum` (`2,041.6 / 2,899.6 tok/s`)**, and **`c4 T=0.0` `+3.6% agg / +4.3% sum` (`754.6 / 1,149.6 tok/s`)**.
  - **Exact 2nd-to-Last `<|im_end|>` (`248046`) Turn-Boundary Detection:** Cleanly detects the system-turn split point even for short `< 16`-token user questions.

- **Move 37 Round 8 (Heterogeneous Per-Stream Marginal-Gain Bayes Packing, Split Lazy `kv_arena_` 32-Slot Unlock, `BM=64` DFlash2 NAX, `pf_chunk=4096` & Cold-Spike-Proof Calibration):**
  - **Heterogeneous Per-Stream Marginal-Gain Bayes Packing (`QWEN36_HETERO_BATCH=1`, 100% Lossless):** Because 256-expert MoE verification scales linearly with total batch `B_tot`, `step_batch` now greedily packs heterogeneous per-stream verify lengths `bs[i] ∈ [1..BS_cap]` in descending order of marginal acceptance probability `∏ p_hat[i][j]` against an online-calibrated `T_ver(B_tot)` curve, using a zero-overhead `toks_per_slot == 0` segment table in `gdn_conv_silu_qk_norm` and `gdn_recurrence_f32[_4dv]` (`0.00000000` bit-exact vs uniform GDN). Raises speculative acceptance efficiency from `68.1% -> 81.4%` (`+13.3 pp`), lifting M5 Max `c4 T=0` to **562–567 agg / 794–838 sum** (`+8.5%`), `c4 T=0.6` to **558.4 agg** (`+8.6%`), `c16 T=0` to **835.7 agg / 1,110.6 sum** (`+8.5% / +13.2%`), and `c32 T=0` to **1,115.3 agg / 1,508.6 sum** (`+6.9% / +10.8%`).
  - **Split Lazy `kv_arena_` (Zero Upfront Wired KV) + 32-Slot Unlock on `>= 96 GiB` Macs:** Moves FA KV, GDN SSM/conv, and DFlash2 KV rings into a GPU-demand-faulted residency arena (`kv_arena_`, zero upfront `first_touch`) while keeping active scratch (`~1.83 GiB`) eager in `s_arena_`, cutting cold RSS to **19.52 GiB** and peak RSS under full `c32` to **23.37 GiB** (`0.0 MB` swap), unlocking 32 simultaneous slots on 128 GiB M5 Max (`c32` `410 -> 1,115 tok/s`, **`2.72×`**!) and eliminating ~21.5 GiB of upfront wired KV on M5 Ultra.
  - **`BM=64` Q4 DFlash2 NAX (`gemm_q4_nax_m64` + `draft_lm_nax_m64`), `fast::exp2` Decode SDPA, Optimal Prefill Chunking & Reliability Fixes:** Cuts `B=64` (`c8+`) DFlash2 draft latency `-9.8%` (`4.28 -> 3.85 ms`); adds `MAX_CHUNK=8192` + auto `pf_chunk_=4096` (`<=5120` single-shot) on 40C M5 Max (`+17.7%` native 16K prefill to **6,316 tok/s**, `-1.35 GiB` scratch) while preserving `pf_chunk_=8192` on 80C M5 Ultra; adds `ngram_cooldown=24` on low-accept misses (fixing `json_api` `81.5 -> 451.7 tok/s`), cold-spike-proof Bayes calibration (skipping cycle-0 cold JIT/page-fault spikes), and `caffeinate -dims` in `start.sh`.

- **Move 37 Round 7 (Multi-Slot Batched Short-Prompt Prefill `slot_prefill_batch`, Zero-Penalty Burst Coalescing, `212×` Turn-Boundary LRU Tokenizer Cache, Escalating 8-Gram Lookup & Auto `BR=2` `T>0`):**
  - **`slot_prefill_batch` + `enc_forward_40layers_batched` (up to 32 streams / 2,048 rows):** Packs simultaneous short fresh prompts into ONE target Metal 4.1 + NAX forward pass using Parallel-L FIR `p_gdn_conv_pf` + concurrent `p_gdn_rec_4dv`, single-launch multi-slot `fa_gqa_decode_sdpa_gate`, sorted NAX MoE (loading experts ONCE across all active streams), gathered `N`-row `lm_head`, and deferred batched `enc_flush_all_pending()` DFlash2 ingest — slashing `c8`/`c16` `max_ttft` by **`2.41×–3.40×`** (`695.2 -> 224.8 ms` `c16 T=0`, `707.4 -> 208.1 ms` `c16 T=0.6`) and boosting `c16` `agg_e2e` by **`+37.0%–39.1%`** (`549.8 -> 764.7 tok/s`) on M5 Max (ready for 32-stream single-pass `c32` prefill on M5 Ultra!).
  - **Zero-Penalty `inflight_tok` Burst Coalescing & Parallel Cold Start (`src/http_server.cpp`):** Atomic `inflight_tok` counter adds **0.000 ms** to lone `c1` requests while coalescing simultaneous `c4..c32` HTTP arrivals into a single prefill batch; loading BPE detok & Python tokenizer helper concurrently with Metal engine init brings 16-slot cold start to **1.91 s**.
  - **Exact `<|im_end|>\n` Turn-Boundary LRU Tokenizer Cache (`tokenizer_helper.py`):** 100% bit-exact multi-turn & shared-system prefix caching (`36×` shared-sys, `33×` multi-turn, `212×` exact repeat), cutting 4K warm exact TTFT **`2.64×`** (`5.8 -> 2.2 ms`) and 16K warm shared-system TTFT **`-10.7%`** (`84.2 -> 75.2 ms`).
  - **Zero-Cost Escalating 8-Gram Prompt-Lookup Hybrid (`QWEN36_NGRAM=1`, `K=15->31`, `T=0` greedy):** Boosts verbatim `file_edit` codegen by **`+42.8%–45.6%`** (`518.7 -> 740.6–755.3 tok/s`) with 100% bit-exact AR parity (`diff == 0`), plus temperature-adaptive `QWEN36_MAX_TREE_BR=0` (`BR=1 @ T=0`, `BR=2 @ T>0`, `+4.6%` `c1 T=0.6` median in controlled A/B) and auto-16 slots on `>= 96 GiB` M5 Max (`32` slots preserved on M5 Ultra).

### Before / After Verified Benchmark Table (Apple M5 Ultra 512 GiB)

| Metric | M5 Ultra Control 0 (`mlx-serve`) | Move 37 R6 (`qwen36-http`, 32 slots) | Move 37 R9 (`BM8..128` MoE + Dual-Die GDN) | **Move 37 R10 (`LDS=136` NAX + GDN WY R10 + `K=63` PLD)** |
| --- | ---: | ---: | ---: | ---: |
| **Cold Start / Cold & Peak RSS / Swap** | — / 18.29 GiB | — / 23.40 GiB / 0.0 MB | 2.51 s / 19.55→23.40 GiB / 0.0 MB | **1.70 s load (3.59 s `.metal` JIT) / 19.56→23.40 GiB (32 slots) / 0.0 MB** |
| **`c1` `T=0.0` Median / Peak** | 358.9 / 492.9 tok/s | 536.2 / 614.6 tok/s | 522.2 / 623.2 tok/s | **518.6 / 621.0 tok/s** (`6/6` char-exact vs R9, `1.45×` C0) |
| **Verbatim `file_edit` (`K=63` 8-gram)** | — | — | 1,263.4 tok/s | **1,603.9 dec / 1,203.6 e2e (`+26.9%` vs R9, PASS, `466` toks)** |
| **`c1` `T=0.6` Median / Peak** | 411.5 tok/s | 431.4–498.7 tok/s | 472.5 / 584.2 tok/s | **454.7 / 580.6 tok/s** (`code_fib`) |
| **Thinking Mode Decode** | — | 480.0 tok/s (PASS) | 526.5 tok/s (PASS) | **523.0 tok/s (PASS, `400`)** |
| **`c4` `T=0.0` Agg / Sum Dec** | 544.9 / 702.0 tok/s | 697.6 / 1,030.0 tok/s | 754.6 / 1,149.6 tok/s | **754.3 / 1,143.3 tok/s** (`1.38×` / `1.63×` C0) |
| **`c4` `T=0.6` Agg / Sum Dec** | — | 657.4 / 949.2 tok/s | 717.7 / 1,029.0 tok/s | **667.3 / 1,028.7 tok/s** |
| **`c16` `T=0.0` Agg / Sum Dec** | — | 1,029.6 / 1,366.3 tok/s | 1,403.3 / 2,152.4 tok/s | **1,434.4 (`+2.2%`) / 2,218.8 tok/s (`+3.1%`!)** |
| **`c16` `T=0.6` Agg / Sum Dec** | — | 1,057.9 / 1,381.8 tok/s | 1,357.8 / 1,950.8 tok/s | **1,420.5 (`+4.6%`!) / 1,969.5 tok/s (`+1.0%`)** |
| **`c32` `T=0.0` Agg / Sum Dec** | — | 1,474.3 / 2,019.1 tok/s | 2,041.6 / 2,899.6 tok/s | **2,099.2 (`+2.8%`!) / 2,973.5 tok/s (`+2.5%`!)** |
| **4K Cold Prefill (Needle)** | 6,271.5 tok/s | 12,488.2 tok/s | 12,436.8 tok/s | **13,164.9 tok/s (`+5.85%` vs R9, `2.10×` C0! `0.312 s`, PASS)** |
| **4K Warm Exact / System TTFT** | — | 5.2 ms / 37.1 ms | 1.9 ms / 33.8 ms | **1.7 ms (`183.5×` cold!) / 33.9 ms** |
| **16K Cold Prefill (3/3 Needle)** | 10,470.7 tok/s | 12,317.3 tok/s (3/3) | 11,901.9 tok/s (3/3) | **12,556.5 med / 12,596.4 pk (`+5.50%` vs R9, `1.293–1.297 s`, 3/3 PASS)** |
| **16K Warm System TTFT** | — | 72.2 ms | 60.8 ms | **60.6 ms (`16,224/16,271` cached)** |
| **Parity / Runtime `.metal` / APIs** | — | PASS | PASS | **`6/6` R9==R10 exact / `0.000000` PF4K diff / 0 IOGPU errs / Zero-Xcode `.metal` / OpenAI+Anthropic PASS** |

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
- **`@VTX_727` (VTX_Vortex / Ultima Forge):** For demonstrating 15K+ tok/s prefill, barrier-wave analysis, and high-concurrency swarm decode rooflines on Apple M5 Ultra 512 GiB ([X post](https://x.com/VTX_727/status/2129959061118468563)), motivating our 16K prefill roofline breakdown and 32-slot continuous-batching architecture.
- **`@LazyLocalLLM`, `@u1tra_instinct`, and `@ashxhart`:** For Apple Silicon M5 Ultra/Max local LLM inference benchmarking, NAX memory-hierarchy insights, and community verification discussions that informed our Move 37 R9–R10 `LDS=136` threadgroup SRAM and concurrency work.
- **Songlin Yang et al. (Flash Linear Attention / Gated DeltaNet):** For the chunked WY representation for Gated DeltaNet linear attention ([`fla-org/flash-linear-attention`](https://github.com/fla-org/flash-linear-attention)) underlying our `<=15.1 KiB` 2-TG/core `gdn_wy_stage1/2_c32_r10` Metal kernels.
- **Apoorv Saxena (Prompt Lookup Decoding):** For Prompt Lookup Decoding ([`apoorvumang/prompt-lookup-decoding`](https://github.com/apoorvumang/prompt-lookup-decoding)) inspiring our lossless escalating `K=15→31→63` 8-gram `file_edit` hybrid (`1,603.9 tok/s` on M5 Ultra).
- **Tri Dao et al. (FlashAttention-2):** For the online-softmax tiled attention algorithm ([arXiv:2307.08691](https://arxiv.org/abs/2307.08691)) underlying our Metal 4.1 NAX GQA-grouped FlashAttention prefill kernels.
- **Yaniv Leviathan, Matan Kalman, Yossi Matias & Charlie Chen et al.:** For mathematically lossless speculative decoding / rejection sampling ([arXiv:2211.17192](https://arxiv.org/abs/2211.17192), [arXiv:2302.01318](https://arxiv.org/abs/2302.01318)).
- **Qwen Team (Alibaba):** For the Qwen3.6-35B-A3B hybrid Gated DeltaNet + Full Attention + 256-expert MoE architecture.
- **Joint Move 37 R10 Campaign (`salts` M5 Max 40C + `bottom` M5 Ultra 80C) & Methodology:** [`inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill) and [`move-37`](https://github.com/DannyMac180/skills/tree/main/move-37) ([Attention Heads](https://www.attentionheads.ai/move-37)).

---

## License

MIT License — see [LICENSE](LICENSE).
