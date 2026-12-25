# qwen36-35b-metal

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

A custom C++20 and Apple Metal 4.1 inference engine and native HTTP server for **[`ddalcu/Qwen3.6-35B-A3B-MLX-Serve-4bit`](https://huggingface.co/ddalcu/Qwen3.6-35B-A3B-MLX-Serve-4bit)**, built and optimized for a **single Apple M5 Ultra Mac Studio (512 GB unified memory)** with full native **262,144-token (256K) context** and **Qwen-VL 3D M-RoPE multi-image vision**.

Qwen3.6-35B-A3B is a 40-layer hybrid linear-attention and full-attention Mixture-of-Experts vision-language model (256 experts, 3 billion active parameters per token, ~18.5 GB in Apple's 4-bit **MLX** quantized format). Paired with **[`incoai/Qwen3.6-35B-A3B-DFlash2`](https://huggingface.co/incoai/Qwen3.6-35B-A3B-DFlash2)** (**DFlash2**, a lightweight companion draft model that proposes blocks of upcoming tokens for parallel verification), this engine delivers **518+ tokens/s** single-user chat (peak **621 tokens/s**), **1,600+ tokens/s** verbatim code edits, **13,076+ tokens/s** 4K prompt reading, **2,338+ tokens/s** at 32 simultaneous users, full **256K needle-in-a-haystack retrieval**, and **multi-image vision**—all 100% mathematically lossless with **0.00 MB** disk swap.

## Performance at a Glance

![qwen36-35b-metal Performance Comparison](docs/performance.svg)

All measurements were verified on a single Apple M5 Ultra Mac Studio (512 GB unified memory, 80-core GPU) with zero disk swap and zero GPU errors:

| Benchmark | Stock Baseline (`mlx-serve`) | `qwen36-35b-metal` | Improvement |
| --- | ---: | ---: | --- |
| **Single-User Speed (deterministic)** | 358.9 tokens/s (492.9 peak) | **518.6 tokens/s** median (**621.0** peak) | **+45% faster** |
| **Single-User Speed (creative, temp 0.6)** | 411.5 tokens/s | **454.7 tokens/s** median (**580.6** peak) | **+10.5% faster** |
| **Thinking Mode (step-by-step reasoning)** | 292.3 tokens/s (417.8 peak) | **523.0 tokens/s** | **1.79x faster** median (100% lossless) |
| **Code & File Editing (verbatim edits)** | 544.7 decode / 168.1 e2e | **1,603.9 tokens/s** decode (**1,203.6** end-to-end) | **2.9x faster** decode (**7.2x** end-to-end) |
| **4 Simultaneous Users** | 544.9 end-to-end / 702.0 combined | **754.3** end-to-end / **1,143.3 tokens/s** combined | **1.38x–1.63x faster** |
| **16 Simultaneous Users** | 642.8 end-to-end / 828.0 combined | **1,434.4** end-to-end / **2,218.8 tokens/s** combined | **2.2x–2.7x faster** (100% exact parallel decode) |
| **32 Simultaneous Users** | 832.4 end-to-end / 1,053.6 combined | **2,099.2** end-to-end / **2,973.5 tokens/s** combined | **2.5x–2.8x faster** (32/32 exact) |
| **4K Prompt Reading (cold / exact repeat)** | 6,271.5 tokens/s | **13,164.9 tokens/s** / **1.3–1.7 ms** repeat | **2.1x faster** cold |
| **16K Prompt Reading (cold / shared prefix)** | 10,470.7 tokens/s | **12,672.3 tokens/s** / **2.3–60.6 ms** warm | **+21% faster**, 3/3 needle pass |

### Native 256K Context & 3D M-RoPE Vision Verification

Upgrading from 32K text-only to full native **262,144-token** context + **Qwen-VL 3D M-RoPE multi-image vision** preserved short-context performance in back-to-back A/B benchmarks (**106.7%** `c1 T=0` at `473.4 tok/s`, **95.6%** `c1 T=0.6`, **97.4–101.1%** across `c4–c32` up to `2,337.6 tok/s`, and **100.1–100.2%** on 4K/16K prefill at `13,076` / `12,672 tok/s`):

| Verification Suite | Measured Result | Memory / Overhead |
| --- | --- | --- |
| **Long-Context Needle (64K–250K)** | **6/6 PASS** (64K @ 50%, 131K @ 15%, 200K @ 50%, **250K @ 10% & 85%** depths) + clean HTTP 400 guard above 262,144 | **19.6 → 23.5 GiB** RSS (`47.5 → 60.3 GiB` `phys_footprint`), **0.00 MB** swap |
| **64K Multi-Turn Prefix Cache** | **143.2 ms** Turn-2 TTFT (`65,472` cached tokens, **11.7x faster** than cold/chunk fallback) | Bounded 4-snapshot / 8 GiB prefix pool |
| **Qwen-VL 3D M-RoPE Vision (`image_url`)** | **100% PASS** on OpenAI single-image, Anthropic `/v1/messages` image, real high-res photos (up to 16K vision tokens), and **10-image batch at 492.6 tok/s** with DFlash2 active | **0 ms** boot & **0 GiB** cold RSS overhead on text-only prompts (lazy `mm_sidecar/`, ~4.1 GiB only after first image) |
| **Tool Calling & Reasoning** | OpenAI `tool_calls`, `enable_thinking=true/false`, and Anthropic `/v1/messages` verified alongside 256K & vision | Zero decode-loop changes |

## Quality & Accuracy (gBench)

Evaluated live over HTTP on the local `gBench` suite (Dec 2026):

- **Tier 1 Golden Set:** **13/14** (1 `code_canonical` hit the 2048-token thinking cap; zero genuine failures)
- **Tier 2 Evals (`--eval-limit 10`, 8/8 text suites):** **65.9%** raw overall | **65.9%** nuanced adjusted (+0.0)
- **Standout Suites:** `gsm8k` **100.0%**, `seal_tools` **91.4%**, `multilingual_mmlu` **80.0%**, `mmlu_redux` **70.0%**, `amc_aime` **70.0%**

## How We Achieved These Improvements

- **Elastic 256K Attention KV Pool & Exact 64-Bit RoPE:** The 10 full-attention layers share an elastic **1,048,576-token** head-major KV pool (`32×32K`, dynamically coalescing up to `4×262K` with zero-copy right-extension and GPU blits), while the 30 linear-attention layers use fixed O(1) recurrent state—keeping cold RSS flat at **19.6 GiB** and peak RSS at **23.5 GiB** with **0.00 MB** swap. Exact Q0.64 RoPE phase-step tables (`fa_rope_sincos` / `df_rope_sincos`) eliminate fast-math trigonometric drift past 1M positions.
- **Zero-Overhead Qwen-VL 3D M-RoPE Vision:** Text-only traffic never starts the multimodal sidecar (`0 ms` boot, `0 GiB` RSS). Multimodal requests lazily invoke the vendored MLX sidecar (`mm_sidecar/`), scatter BF16 visual embeddings directly on GPU, run exact 3D interleaved M-RoPE (`[11, 11, 10]`, `partial_rotary_factor = 0.25`) during prefill, and apply a per-slot scalar RoPE offset during decode so the Metal decode loop and DFlash2 speculative drafter stay 100% untouched.
- **Bank-Conflict-Free Apple M5 Matrix & Linear-Attention Kernels:** Custom **Metal 4.1** shaders use padded shared memory, software-pipelined prefetching, chunked parallel linear attention, and adaptive 256-expert tile sizing to reach **97.3% of M5 Ultra memory bandwidth** during batched verification and **12,670–13,165 tokens/s** prompt reading.
- **Heterogeneous Speculative Packing & Inline Prefix Checkpointing:** Per-stream confidence-scaled speculative verification, GPU-accelerated creative top-K sampling, escalating 63-token prompt-lookup code edits (**1,603.9 tokens/s**), and inline turn-boundary prefix snapshots deliver fast interactive chat, **1.3 ms** 4K repeats, and **143 ms** 64K multi-turn follow-ups.

## Development Methodology

This engine was built and tuned with an AI coding assistant guided by **agent skills**:

- **[Inference Optimisation Skill](https://github.com/sybil-solutions/inference-optimisation-skill):** Enforces roofline analysis, strict baselines, controlled A/B experiments, and live-HTTP accuracy and memory qualification.
- **[Move 37 Skill](https://github.com/DannyMac180/skills/tree/main/move-37)** *(inspired by [Attention Heads](https://www.attentionheads.ai/move-37))*: Used to challenge structural assumptions and design breakthroughs such as heterogeneous per-stream speculative packing, right-sized 256-expert tiles, inline turn-boundary prefix checkpointing, and the elastic 256K head-major KV pool.

## Getting Started

### Hardware & Software Requirements

- **Mac:** Single **Apple M5 Ultra Mac Studio (512 GB unified memory)** with default macOS settings.
- **OS & Tools:** **macOS 26.2+ / 27+**, Xcode Command Line Tools (`clang++` with C++20 and Metal 4.1 support), [`uv`](https://docs.astral.sh/uv/), and the Hugging Face CLI (`hf`).

### 1. Download Model Weights

Download the 4-bit MLX target model (~18.5 GB) and the DFlash2 speculative drafter (~0.6 GB runtime; if omitted, the engine automatically falls back to the model's built-in multi-token prediction head):

```bash
hf download ddalcu/Qwen3.6-35B-A3B-MLX-Serve-4bit \
  --local-dir "$HOME/models/ddalcu/Qwen3.6-35B-A3B-MLX-Serve-4bit"

hf download incoai/Qwen3.6-35B-A3B-DFlash2 \
  --local-dir "$HOME/models/incoai/Qwen3.6-35B-A3B-DFlash2"
```

### 2. Build & Start the Server

```bash
# Build the standalone Metal C++ server, shared library, and native test binary
make -j8

# Create an isolated Python environment for the tokenizer helper
uv venv .venv
uv pip install -e .

# Optional: install the lazy MLX vision sidecar for Qwen-VL multi-image support
(cd mm_sidecar && uv sync)

# Start the server (defaults to full 262,144-token context)
./start.sh start \
  --model-dir "$HOME/models/ddalcu/Qwen3.6-35B-A3B-MLX-Serve-4bit" \
  --draft-dir "$HOME/models/incoai/Qwen3.6-35B-A3B-DFlash2" \
  --port 8115

# Check status, restart, or stop
./start.sh status
./start.sh restart
./start.sh stop
```

### 3. Quick API Test

```bash
# OpenAI-compatible Chat Completions (streaming, up to 262,144-token context)
curl -s http://127.0.0.1:8115/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.6-35b-a3b",
    "messages": [{"role": "user", "content": "Write fast-doubling Fibonacci in Python."}],
    "max_tokens": 256,
    "temperature": 0.0,
    "stream": true
  }'

# Anthropic-compatible Messages API (text or base64 image blocks)
curl -s http://127.0.0.1:8115/v1/messages \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.6-35b-a3b",
    "max_tokens": 256,
    "messages": [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}]
  }'
```

## Credits & Acknowledgements

- **Target Model, Baseline & Drafter:** `@ddalcu` for [`ddalcu/Qwen3.6-35B-A3B-MLX-Serve-4bit`](https://huggingface.co/ddalcu/Qwen3.6-35B-A3B-MLX-Serve-4bit) and [`mlx-serve`](https://github.com/ddalcu/mlx-serve) ([v26.12.3 release](https://github.com/ddalcu/mlx-serve/releases/tag/v26.12.3)); `incoai` for [`incoai/Qwen3.6-35B-A3B-DFlash2`](https://huggingface.co/incoai/Qwen3.6-35B-A3B-DFlash2); and the Qwen Team (Alibaba) for the Qwen3.6-35B-A3B architecture.
- **Speculative Verification & Concurrency Insights:** `bleugreen` and `jundot` for [oMLX PR `#6203`](https://github.com/jundot/omlx/pull/6203) (GPU batched top-K verification) and [oMLX PR `#6059`](https://github.com/jundot/omlx/pull/6059) (shared-cost multi-stream verify budgeting); [`@bebuu_ai`](https://x.com/bebuu_ai/status/2132040072405143747) for M5 Ultra concurrency benchmarks and highlighting vectorized speculative verification ([X post](https://x.com/bebuu_ai/status/2132377554426138797)); and [`@VTX_727`](https://x.com/VTX_727/status/2129959061118468563) (Ultima Forge), `@LazyLocalLLM`, `@u1tra_instinct`, and `@ashxhart` for Apple M5 memory-hierarchy, barrier-wave, and high-concurrency benchmark insights.
- **Foundational Research:** Songlin Yang et al. ([`fla-org/flash-linear-attention`](https://github.com/fla-org/flash-linear-attention)) for chunked Gated DeltaNet linear attention; Apoorv Saxena ([`apoorvumang/prompt-lookup-decoding`](https://github.com/apoorvumang/prompt-lookup-decoding)) for Prompt Lookup Decoding; Tri Dao et al. ([`arXiv:2307.08691`](https://arxiv.org/abs/2307.08691)) for FlashAttention-2; and Yaniv Leviathan, Matan Kalman, Yossi Matias & Charlie Chen et al. ([`arXiv:2211.17192`](https://arxiv.org/abs/2211.17192), [`arXiv:2302.01318`](https://arxiv.org/abs/2302.01318)) for lossless speculative decoding.
- **Optimization Methodology:** [`inference-optimisation-skill`](https://github.com/sybil-solutions/inference-optimisation-skill) and [`move-37`](https://github.com/DannyMac180/skills/tree/main/move-37) ([Attention Heads](https://www.attentionheads.ai/move-37)).

## License

[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) ([the-shop/mitnc](https://github.com/the-shop/mitnc)). Model weights remain subject to their respective upstream licenses.
