# qwen36-35b-metal

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

A custom C++20 and Apple Metal 4.1 inference engine and native HTTP server for **[`ddalcu/Qwen3.6-35B-A3B-MLX-Serve-4bit`](https://huggingface.co/ddalcu/Qwen3.6-35B-A3B-MLX-Serve-4bit)**, built and optimized specifically for a **single Apple M5 Ultra Mac Studio (512 GB unified memory)**.

Qwen3.6-35B-A3B is a 40-layer hybrid linear-attention and full-attention Mixture-of-Experts model (256 experts, 3 billion active parameters per token, ~18.5 GB in Apple's 4-bit **MLX** quantized format). Paired with **[`incoai/Qwen3.6-35B-A3B-DFlash2`](https://huggingface.co/incoai/Qwen3.6-35B-A3B-DFlash2)** (**DFlash2**, a lightweight companion draft model that proposes blocks of upcoming tokens for parallel verification), this engine pushes single-user speed past **518 tokens/s** (peak **621 tokens/s**), verbatim code edits past **1,600 tokens/s**, 4K prompt reading past **13,160 tokens/s**, and 32 simultaneous users past **2,099 tokens/s**—all 100% mathematically lossless.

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
| **4K Prompt Reading (cold / exact repeat)** | 6,271.5 tokens/s | **13,164.9 tokens/s** / **1.7 ms** repeat | **2.1x faster** cold |
| **16K Prompt Reading (cold / shared prefix)** | 10,470.7 tokens/s | **12,556.5 tokens/s** / **60.6 ms** warm | **+20% faster**, 3/3 needle pass |

## Quality & Accuracy (gBench)

Evaluated live over HTTP on the local `gBench` suite (Dec 2026):

- **Tier 1 Golden Set:** **13/14** (1 `code_canonical` hit the 2048-token thinking cap; zero genuine failures)
- **Tier 2 Evals (`--eval-limit 10`, 8/8 text suites):** **65.9%** raw overall | **65.9%** nuanced adjusted (+0.0)
- **Standout Suites:** `gsm8k` **100.0%**, `seal_tools` **91.4%**, `multilingual_mmlu` **80.0%**, `mmlu_redux` **70.0%**, `amc_aime` **70.0%**
- **API & Tool Calling:** Verified structured OpenAI `tool_calls` (streaming & non-streaming) and `role: "tool"` / chat-template round-trip handling.

## What This Engine Accomplishes

- **Ultra-fast interactive and reasoning speeds:** Delivers **518.6 tokens/s** median (**621.0 tokens/s** peak) for everyday chat, **523.0 tokens/s** in thinking mode, and **1,603.9 tokens/s** during verbatim code edits with identical output quality to the stock model.
- **2x faster long-prompt reading:** Processes 4K prompts in **312 ms** (**13,164.9 tokens/s**) and 16K prompts in **1.29 seconds** (**12,556.5 tokens/s**) with 3/3 needle-in-a-haystack recall accuracy.
- **High-throughput 32-user serving in ~23.4 GB of RAM:** Sustains **2,099.2 tokens/s** end-to-end (**2,973.5 tokens/s** combined decode) across 32 simultaneous users while keeping memory at **~19.6 GB** idle and **~23.4 GB** peak with zero swap.
- **Native C++20 OpenAI & Anthropic server:** Provides streaming and non-streaming `/v1/chat/completions`, `/v1/completions`, `/v1/messages` (with thinking blocks), `/v1/models`, `/health`, and `/stats`.

## How We Achieved These Improvements

- **Bank-Conflict-Free Apple M5 Matrix & Linear-Attention Kernels:** Custom **Metal 4.1** (Apple's GPU programming framework) shaders use padded shared memory and software-pipelined memory prefetching to keep multiple compute groups active on every M5 Ultra GPU core. Combined with chunked parallel linear attention and grouped full-attention tiles, this lifts both 4K and 16K prompt reading past 12,500 tokens/s.
- **Adaptive Mixture-of-Experts Tile Sizing:** Across 256 experts, small and medium batches used to waste compute padding tiny expert groups. Right-sized expert matrix tiles eliminate that waste, reaching **97.3% of the M5 Ultra's memory-bandwidth ceiling** during multi-user verification.
- **Heterogeneous Per-Stream Speculative Packing:** Because Mixture-of-Experts verification scales with the total batch size, the engine dynamically assigns each concurrent user a custom speculative depth based on its live confidence probability—raising acceptance efficiency from 68% to over 81% while staying 100% lossless.
- **GPU-Accelerated Creative Sampling & Code-Edit Lookup:** Exact GPU-side top-K filtering replaces slow CPU vocabulary scans during creative sampling, while zero-cost escalating prompt-lookup decoding verifies up to 63 copied tokens per step on code edits (**1,603.9 tokens/s**).
- **Zero-Copy Prefix Caching & Lazy 32-Slot Memory:** Inline prefix checkpoints capture reusable conversation state during normal prompt reading with zero extra weight passes, cutting exact 4K repeat latency to **1.7 ms** and shared-prefix 16K latency to **60.6 ms**. Lazy GPU-demand allocation keeps 32 concurrent slots inside **~23.4 GB** of memory.

## Development Methodology

This engine was built and tuned with an AI coding assistant guided by **agent skills**—reusable Markdown playbooks that direct an AI assistant through a disciplined engineering process:

- **[Inference Optimisation Skill](https://github.com/sybil-solutions/inference-optimisation-skill):** Enforces theoretical memory/compute roofline analysis, strict stock-server baselines, controlled A/B experiments, and full live-HTTP accuracy and memory qualification.
- **[Move 37 Skill](https://github.com/DannyMac180/skills/tree/main/move-37)** *(inspired by [Attention Heads](https://www.attentionheads.ai/move-37))*: Invoked once incremental optimizations level off to challenge underlying assumptions and design structural breakthroughs—such as heterogeneous per-stream speculative batch packing, right-sized 256-expert matrix tiles, and inline mid-pass prefix checkpointing.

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
# Build the Metal C++ server, shared library, and native test binary
make -j8

# Create an isolated Python environment with uv
uv venv .venv
uv pip install -e .

# Start the server in the background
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
# OpenAI-compatible Chat Completions (streaming)
curl -s http://127.0.0.1:8115/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "qwen3.6-35b-a3b",
    "messages": [{"role": "user", "content": "Write fast-doubling Fibonacci in Python."}],
    "max_tokens": 256,
    "temperature": 0.0,
    "stream": true
  }'

# Anthropic-compatible Messages API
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
