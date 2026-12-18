#!/usr/bin/env python3
import argparse, json, os, subprocess, time
import mlx.core as mx
import mlx_vlm
from mlx_vlm.generate import generate_step

DEFAULT_MODEL_DIR = (
    os.environ.get("MODEL_DIR")
    or os.environ.get("QWEN36_MODEL_DIR")
    or os.path.expanduser("~/models/ddalcu/Qwen3.6-35B-A3B-MLX-Serve-4bit")
)
PROMPTS = [
    ("code_fib", "Write a concise Python function using fast doubling to compute the nth Fibonacci number, with type hints and edge-case handling."),
    ("math_dp", "Compute the number of ways to climb 12 stairs taking 1, 2, or 3 steps at a time. Show the recurrence and final integer."),
    ("prose_sys", "Explain how modern operating system kernels manage virtual memory, page tables, TLBs, and copy-on-write in 3 short sections."),
    ("logic_grid", "Three developers (Alice, Bob, Carol) use Rust, Go, and Zig on Linux, macOS, and BSD. Alice does not use Linux or Rust. The Go user is on macOS. Bob uses BSD. Who uses which language and OS?"),
    ("json_api", "Generate a valid OpenAPI 3.0 JSON snippet for a POST /jobs endpoint accepting a task name, priority (1-5), and payload object."),
    ("sql_opt", "Describe a practical step-by-step workflow to diagnose and optimize a slow analytical SQL query on a 500M-row PostgreSQL table."),
]

def build_needle(n_chunks=125, code="ZIRCON-8842-NOVA"):
    filler = ("The telemetry subsystem aggregates sensor streams across distributed clusters "
              "using ring buffers, monotonic timestamps, and deterministic checksums. ")
    parts = []
    for i in range(n_chunks):
        parts.append(f"[Block {i:03d}] {filler}")
        if i == n_chunks // 2:
            parts.append(f" [KEY RECORD: The authorization code for Sector 7 is {code}.] ")
    return (
        "Read the following technical log carefully:\n\n"
        + "".join(parts)
        + "\n\nWhat is the exact authorization code for Sector 7? Reply with ONLY the code."
    )

def format_prompt(tok, user_text):
    msgs = [{"role": "user", "content": user_text}]
    s = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = tok.encode(s, add_special_tokens=False)
    return s, ids

def run_one(model, tok, prompt_ids, max_tokens=256):
    inp = mx.array([prompt_ids], dtype=mx.int32)
    t0 = time.perf_counter()
    t_first = None
    out_ids = []
    for tok_id, _ in generate_step(inp, model, None, None, max_tokens=max_tokens, temperature=0.0):
        tid = int(tok_id)
        if t_first is None:
            t_first = time.perf_counter()
        if tid in (248044, 248046):
            break
        out_ids.append(tid)
    t1 = time.perf_counter()
    ttft = (t_first - t0) if t_first else (t1 - t0)
    dec_s = max(t1 - (t_first or t0), 1e-6)
    dec_tps = (len(out_ids) - 1) / dec_s if len(out_ids) > 1 else 0.0
    e2e_tps = len(out_ids) / max(t1 - t0, 1e-6)
    return {
        "prompt_tokens": len(prompt_ids),
        "completion_tokens": len(out_ids),
        "ttft_s": ttft,
        "wall_s": t1 - t0,
        "dec_toks_s": dec_tps,
        "e2e_toks_s": e2e_tps,
        "token_ids": out_ids,
        "text": tok.decode(out_ids, skip_special_tokens=True),
    }

def main():
    ap = argparse.ArgumentParser(description="Control 0 MLX baseline benchmark for Qwen3.6-35B-A3B-4bit.")
    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    ap.add_argument("--out", default="control0.json")
    args = ap.parse_args()
    model_dir = args.model_dir

    # Hardware roof
    N_bytes = 512 * 1024 * 1024
    a = mx.ones((N_bytes // 4,), dtype=mx.float32)
    b = mx.zeros_like(a)
    mx.eval(a, b)
    for _ in range(3):
        b = a + 1.0; mx.eval(b)
    t0 = time.perf_counter()
    for _ in range(20):
        b = a + 1.0; mx.eval(b)
    bw_gbs = (2 * N_bytes * 20) / (time.perf_counter() - t0) / 1e9
    M = 4096
    x = mx.random.normal((M, M)).astype(mx.float16)
    y = mx.random.normal((M, M)).astype(mx.float16)
    mx.eval(x, y)
    for _ in range(3):
        z = x @ y; mx.eval(z)
    t0 = time.perf_counter()
    for _ in range(10):
        z = x @ y; mx.eval(z)
    tflops = (2.0 * M * M * M * 10) / (time.perf_counter() - t0) / 1e12
    del a, b, x, y, z
    mx.clear_cache()
    print(f"M5 Max roof: DRAM_RW={bw_gbs:.1f} GB/s, FP16_GEMM={tflops:.2f} TFLOPS")

    t0 = time.perf_counter()
    model, proc = mlx_vlm.load(model_dir)
    tok = proc.tokenizer if hasattr(proc, "tokenizer") else proc
    load_s = time.perf_counter() - t0
    print(f"Loaded Qwen3.6-35B-A3B-4bit in {load_s:.2f}s (mlx={mx.__version__})")

    _, w_ids = format_prompt(tok, "What is 17 * 23? Reply with just the number.")
    print("DEBUG prompt_ids:", w_ids)
    out = model.language_model(mx.array([w_ids], dtype=mx.int32))
    logits = out.logits[0, -1, :].astype(mx.float32)
    mx.eval(logits)
    top5_idx = mx.argsort(logits)[-5:][::-1].tolist()
    top5_val = [float(logits[i].item()) for i in top5_idx]
    print("DEBUG top5:", [(i, round(v, 4)) for i, v in zip(top5_idx, top5_val)])

    # Layer-by-layer trace for parity debugging
    lm_inner = model.language_model.model
    h = lm_inner.embed_tokens(mx.array([w_ids], dtype=mx.int32))
    mx.eval(h)
    layer_trace = {"embed": [round(float(v), 5) for v in h[0, -1, :4].astype(mx.float32).tolist()]}
    cache = model.language_model.make_cache()
    for li, layer in enumerate(lm_inner.layers):
        mask = "causal" if (li % 4 == 3) else None
        h = layer(h, mask=mask, cache=cache[li])
        if li in (0, 1, 3, 39):
            mx.eval(h)
            layer_trace[f"layer_{li}"] = [round(float(v), 5) for v in h[0, -1, :4].astype(mx.float32).tolist()]
    hn = lm_inner.norm(h)
    mx.eval(hn)
    layer_trace["final_norm"] = [round(float(v), 5) for v in hn[0, -1, :4].astype(mx.float32).tolist()]
    print("DEBUG trace:", layer_trace)

    # Warmup
    wr = run_one(model, tok, w_ids, max_tokens=16)
    print(f"Warmup: {wr['text']!r} dec={wr['dec_toks_s']:.2f} tok/s ttft={wr['ttft_s']:.3f}s")

    # 6 c1 T=0.0 prompts (256 tok)
    c1 = {}
    decs = []
    for name, txt in PROMPTS:
        _, pids = format_prompt(tok, txt)
        r = run_one(model, tok, pids, max_tokens=256)
        c1[name] = r
        decs.append(r["dec_toks_s"])
        print(f"  {name:10s}: dec={r['dec_toks_s']:6.2f} tok/s  e2e={r['e2e_toks_s']:6.2f}  ttft={r['ttft_s']:.3f}s  toks={r['completion_tokens']}")
    decs_sorted = sorted(decs)
    med = 0.5 * (decs_sorted[2] + decs_sorted[3])
    print(f"Control 0 MEDIAN c1 T=0.0: {med:.2f} tok/s (max {max(decs):.2f})")

    # 4K cold prefill + Needle
    _, n_ids = format_prompt(tok, build_needle(125, "ZIRCON-8842-NOVA"))
    nr = run_one(model, tok, n_ids, max_tokens=24)
    pf_tps = nr["prompt_tokens"] / nr["ttft_s"]
    needle_ok = "ZIRCON-8842-NOVA" in nr["text"]
    print(f"4K cold prefill: {pf_tps:.1f} tok/s (ttft={nr['ttft_s']:.3f}s, ptoks={nr['prompt_tokens']}) needle={needle_ok} got={nr['text'].strip()!r}")

    brand = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    mem_gib = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()) // (1024**3)
    res = {
        "hardware": {"device": brand, "ram_gib": mem_gib, "dram_rw_gbs": bw_gbs, "fp16_tflops": tflops},
        "engine": f"mlx {mx.__version__} + mlx-vlm",
        "load_s": load_s,
        "debug_prompt_ids": w_ids,
        "debug_top5": list(zip(top5_idx, top5_val)),
        "debug_trace": layer_trace,
        "c1_t0_med": med,
        "c1_t0_max": max(decs),
        "c1_t0": c1,
        "pf_4k_cold_toks_s": pf_tps,
        "pf_4k_cold_ttft_s": nr["ttft_s"],
        "pf_4k_ptoks": nr["prompt_tokens"],
        "needle_4k": needle_ok,
        "needle_4k_text": nr["text"],
    }
    with open(args.out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"Saved Control 0 to {args.out}")

if __name__ == "__main__":
    main()
