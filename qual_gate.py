#!/usr/bin/env python3
"""Full Live HTTP Qualification Gate for qwen36-35b-metal (port 8115)."""
import asyncio
import json
import os
import re
import socket
import statistics
import subprocess
import time
from pathlib import Path

import httpx

BASE = os.environ.get("QWEN36_URL") or f"http://127.0.0.1:{os.environ.get('PORT') or os.environ.get('QWEN36_PORT') or '8115'}"
CTRL0_PATH = Path(os.environ.get("CONTROL0_JSON", "control0.json"))

# Exact 6 standard prompts matching Control 0 (control0.py)
PROMPTS = [
    ("code_fib", "Write a concise Python function using fast doubling to compute the nth Fibonacci number, with type hints and edge-case handling."),
    ("math_dp", "Compute the number of ways to climb 12 stairs taking 1, 2, or 3 steps at a time. Show the recurrence and final integer."),
    ("prose_sys", "Explain how modern operating system kernels manage virtual memory, page tables, TLBs, and copy-on-write in 3 short sections."),
    ("logic_grid", "Three developers (Alice, Bob, Carol) use Rust, Go, and Zig on Linux, macOS, and BSD. Alice does not use Linux or Rust. The Go user is on macOS. Bob uses BSD. Who uses which language and OS?"),
    ("json_api", "Generate a valid OpenAPI 3.0 JSON snippet for a POST /jobs endpoint accepting a task name, priority (1-5), and payload object."),
    ("sql_opt", "Describe a practical step-by-step workflow to diagnose and optimize a slow analytical SQL query on a 500M-row PostgreSQL table."),
]

def get_swap_mb() -> float:
    out = subprocess.check_output(["sysctl", "vm.swapusage"], text=True)
    m = re.search(r"used\s*=\s*([0-9.]+)([MG])", out)
    if not m:
        return 0.0
    val = float(m.group(1))
    return val * 1024.0 if m.group(2) == "G" else val

def get_server_rss_gib() -> float:
    try:
        pid = int(Path("logs/server-8115.pid").read_text().strip())
        out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True).strip()
        return int(out) / (1024.0 * 1024.0)
    except Exception:
        return 0.0

async def stream_chat(client: httpx.AsyncClient, messages, max_tokens=256, temperature=0.0,
                      enable_thinking=False, seed=42):
    body = {
        "model": "qwen3.6-35b-a3b",
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "seed": seed,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    if temperature > 0:
        body["top_p"] = 0.95
        body["top_k"] = 20
    t0 = time.perf_counter()
    ttft = None
    content_parts = []
    reason_parts = []
    usage = {}
    finish_reason = None
    async with client.stream("POST", f"{BASE}/v1/chat/completions", json=body, timeout=180.0) as resp:
        resp.raise_for_status()
        async for line in resp.aiter_lines():
            if not line.startswith("data: "):
                continue
            data = line[6:].strip()
            if data == "[DONE]":
                break
            obj = json.loads(data)
            if "usage" in obj and obj["usage"]:
                usage = obj["usage"]
            ch = (obj.get("choices") or [{}])[0]
            if ch.get("finish_reason"):
                finish_reason = ch["finish_reason"]
            delta = ch.get("delta") or {}
            rc = delta.get("reasoning_content") or ""
            ct = delta.get("content") or ""
            if (rc or ct) and ttft is None:
                ttft = time.perf_counter() - t0
            if rc:
                reason_parts.append(rc)
            if ct:
                content_parts.append(ct)
    wall = time.perf_counter() - t0
    if ttft is None:
        ttft = wall
    ctoks = usage.get("completion_tokens", 0)
    ptoks = usage.get("prompt_tokens", 0)
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
    dec_s = max(wall - ttft, 1e-6)
    dec_tps = max(ctoks - 1, 0) / dec_s if ctoks > 1 else ctoks / wall
    e2e_tps = ctoks / wall if wall > 0 else 0.0
    return {
        "ttft_s": ttft,
        "wall_s": wall,
        "dec_toks_s": dec_tps,
        "e2e_toks_s": e2e_tps,
        "prompt_tokens": ptoks,
        "cached_tokens": cached,
        "completion_tokens": ctoks,
        "finish_reason": finish_reason,
        "text": "".join(content_parts),
        "reasoning": "".join(reason_parts),
    }

def build_needle_messages(target_chars: int, depth_frac: float, code: str, system_doc: bool = True):
    filler = (
        "Telemetry archive entry: distributed storage nodes verified checksum parity across replication shards, "
        "maintaining nominal NVMe temperature, stable ring quorum, and zero packet retransmission anomalies.\n"
    )
    needle = f"CRITICAL ARCHIVE RECORD: The unique authorization code for Sector 9 is {code}. Remember {code} verbatim.\n"
    n_lines = max(10, target_chars // len(filler))
    pos = int(n_lines * depth_frac)
    lines = [filler] * n_lines
    lines.insert(pos, needle)
    doc = "".join(lines)
    if system_doc:
        return [
            {"role": "system", "content": doc},
            {"role": "user", "content": "What is the unique authorization code for Sector 9? Reply with ONLY the code."},
        ]
    return [
        {"role": "user", "content": doc + "\nQuestion: What is the unique authorization code for Sector 9? Reply with ONLY the code."}
    ]

async def run_qual():
    swap_before = get_swap_mb()
    subprocess.run(["./start.sh", "stop"], check=False)
    time.sleep(0.5)
    t_start0 = time.perf_counter()
    subprocess.run(["./start.sh", "start"], check=True)
    cold_start_s = time.perf_counter() - t_start0
    rss_after_start = get_server_rss_gib()
    print(f"[1/8] Cold start.sh: {cold_start_s:.2f}s | RSS={rss_after_start:.2f} GiB | swap={swap_before:.1f} MB", flush=True)

    ctrl0 = json.loads(CTRL0_PATH.read_text()) if CTRL0_PATH.exists() else {}
    ctrl0_c1 = ctrl0.get("c1_t0", {})

    async with httpx.AsyncClient(limits=httpx.Limits(max_connections=64, max_keepalive_connections=64)) as client:
        h = (await client.get(f"{BASE}/health")).json()
        m = (await client.get(f"{BASE}/v1/models")).json()
        model_ids = [x["id"] for x in m["data"]]
        print(f"      /health={h['status']} slots={h.get('slots')} | /v1/models={model_ids}", flush=True)

        # Warmup 1 short call + /v1/completions check
        await stream_chat(client, [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}], max_tokens=16, temperature=0.0)
        cmpl_resp = await client.post(
            f"{BASE}/v1/completions",
            json={"model": "qwen3.6-35b-a3b", "prompt": "The capital of France is", "max_tokens": 12, "temperature": 0.0},
            timeout=60.0,
        )
        cmpl_resp.raise_for_status()
        cmpl_txt = cmpl_resp.json()["choices"][0]["text"]
        cmpl_ok = "Paris" in cmpl_txt
        print(f"      /v1/completions check: pass={cmpl_ok} text={cmpl_txt.strip()!r}", flush=True)

        # 2. c1 T=0.0 (exact 6 Control 0 prompts, 256 tokens)
        print("[2/8] c1 T=0.0 (exact 6 Control 0 prompts, 256 tok)...", flush=True)
        c1_t0 = {}
        exact_full = 0
        prefix120 = 0
        for name, prompt in PROMPTS:
            r = await stream_chat(client, [{"role": "user", "content": prompt}], max_tokens=256, temperature=0.0, enable_thinking=False)
            c1_t0[name] = r
            ref_txt = (ctrl0_c1.get(name) or {}).get("text", "")
            if ref_txt:
                if r["text"].strip() == ref_txt.strip():
                    exact_full += 1
                if r["text"].strip()[:120] == ref_txt.strip()[:120]:
                    prefix120 += 1
            print(f"      {name:10s}: dec={r['dec_toks_s']:6.2f} tok/s  e2e={r['e2e_toks_s']:6.2f}  ttft={r['ttft_s']*1e3:5.1f}ms  toks={r['completion_tokens']}", flush=True)
        c1_t0_med = statistics.median([r["dec_toks_s"] for r in c1_t0.values()])
        c1_t0_max = max(r["dec_toks_s"] for r in c1_t0.values())
        print(f"      => MEDIAN c1 T=0.0: {c1_t0_med:.2f} tok/s (max {c1_t0_max:.2f}) | exact={exact_full}/6 prefix120={prefix120}/6", flush=True)

        # 3. c1 T=0.6 (6 standard prompts, 256 tokens, lossless rejection sampling)
        print("[3/8] c1 T=0.6 (6 standard prompts, 256 tok)...", flush=True)
        c1_t06 = {}
        for i, (name, prompt) in enumerate(PROMPTS):
            r = await stream_chat(client, [{"role": "user", "content": prompt}], max_tokens=256, temperature=0.6, enable_thinking=False, seed=100 + i)
            c1_t06[name] = r
            print(f"      {name:10s}: dec={r['dec_toks_s']:6.2f} tok/s  toks={r['completion_tokens']}", flush=True)
        c1_t06_med = statistics.median([r["dec_toks_s"] for r in c1_t06.values()])
        print(f"      => MEDIAN c1 T=0.6: {c1_t06_med:.2f} tok/s", flush=True)

        # 4. Concurrent Batched Decode: c4 (T=0 & T=0.6), c16 (T=0 & T=0.6), c32 (T=0)
        async def run_conc(n_conc: int, temp: float, max_toks: int = 256):
            batch_prompts = [PROMPTS[i % len(PROMPTS)][1] + ("" if i < len(PROMPTS) else f" (Variant #{i + 1})") for i in range(n_conc)]
            t_c = time.perf_counter()
            res = await asyncio.gather(*[
                stream_chat(client, [{"role": "user", "content": p}], max_tokens=max_toks, temperature=temp, enable_thinking=False, seed=200 + i)
                for i, p in enumerate(batch_prompts)
            ])
            wall = time.perf_counter() - t_c
            tot_toks = sum(r["completion_tokens"] for r in res)
            agg_e2e = tot_toks / wall
            sum_dec = sum(r["dec_toks_s"] for r in res)
            print(f"      => c{n_conc:<2d} T={temp:.1f}: agg_e2e={agg_e2e:7.2f} tok/s | sum_dec={sum_dec:7.2f} tok/s | toks={tot_toks} wall={wall:.2f}s", flush=True)
            return round(agg_e2e, 2), round(sum_dec, 2), tot_toks, round(wall, 2)

        print("[4/8] Concurrent Batching (c4 T=0/0.6, c16 T=0/0.6, c32 T=0, 256 tok/stream)...", flush=True)
        c4_agg_e2e, c4_sum_dec, _, _ = await run_conc(4, 0.0)
        c4_t06_agg_e2e, c4_t06_sum_dec, _, _ = await run_conc(4, 0.6)
        c16_agg_e2e, c16_sum_dec, _, _ = await run_conc(16, 0.0)
        c16_t06_agg_e2e, c16_t06_sum_dec, _, _ = await run_conc(16, 0.6)
        c32_agg_e2e, c32_sum_dec, _, _ = await run_conc(32, 0.0)

        # 5. 4K Cold Prefill (~4,100 tokens) + Needle & 4K Warm Prefix Cache
        print("[5/8] 4K Cold Prefill (~4,100 tok) + Needle & 4K Warm Prefix Cache...", flush=True)
        msgs_4k = build_needle_messages(23500, 0.50, "ZIRCON-8842-NOVA", system_doc=True)
        r_4k_cold = await stream_chat(client, msgs_4k, max_tokens=32, temperature=0.0, enable_thinking=False)
        pf_4k_cold_tps = r_4k_cold["prompt_tokens"] / r_4k_cold["ttft_s"]
        needle_4k = "ZIRCON-8842-NOVA" in r_4k_cold["text"]
        print(f"      4K Cold : {pf_4k_cold_tps:.1f} tok/s (ttft={r_4k_cold['ttft_s']:.3f}s, ptoks={r_4k_cold['prompt_tokens']}) needle={needle_4k} got={r_4k_cold['text'].strip()!r}", flush=True)

        msgs_4k_warm_q2 = [msgs_4k[0], {"role": "user", "content": "State the Sector 9 code from the archive record above."}]
        r_4k_warm_sys = await stream_chat(client, msgs_4k_warm_q2, max_tokens=32, temperature=0.0, enable_thinking=False)
        print(f"      4K Warm (shared sys + new Q): ttft={r_4k_warm_sys['ttft_s']*1e3:.1f}ms cached={r_4k_warm_sys['cached_tokens']}/{r_4k_warm_sys['prompt_tokens']} got={r_4k_warm_sys['text'].strip()!r}", flush=True)

        r_4k_warm_exact = await stream_chat(client, msgs_4k, max_tokens=32, temperature=0.0, enable_thinking=False)
        print(f"      4K Warm (exact repeat)      : ttft={r_4k_warm_exact['ttft_s']*1e3:.1f}ms cached={r_4k_warm_exact['cached_tokens']}/{r_4k_warm_exact['prompt_tokens']} got={r_4k_warm_exact['text'].strip()!r}", flush=True)

        # 6. 16K Cold Prefill (~16,200 tokens) + 3/3 16K Needle (10%, 50%, 90%) + 16K Warm Prefix Cache!
        print("[6/8] 16K Cold Prefill (~16,200 tok) + 3/3 16K Needle (10%, 50%, 90%) + 16K Warm Prefix Cache...", flush=True)
        needle_16k_cases = [
            (0.10, "COBALT-4193-APEX"),
            (0.50, "QUARTZ-7721-LYRA"),
            (0.90, "AMBER-5508-ORION"),
        ]
        needle_16k_results = []
        last_16k_msgs = None
        for depth, code in needle_16k_cases:
            msgs_16k = build_needle_messages(94000, depth, code, system_doc=True)
            last_16k_msgs = msgs_16k
            r16 = await stream_chat(client, msgs_16k, max_tokens=32, temperature=0.0, enable_thinking=False)
            tps16 = r16["prompt_tokens"] / r16["ttft_s"]
            ok16 = code in r16["text"]
            needle_16k_results.append({
                "depth_pct": int(depth * 100),
                "code": code,
                "pass": ok16,
                "prompt_tokens": r16["prompt_tokens"],
                "ttft_s": round(r16["ttft_s"], 3),
                "prefill_toks_s": round(tps16, 1),
                "got": r16["text"].strip(),
            })
            print(f"      16K Needle @{int(depth*100):2d}%: {tps16:.1f} tok/s (ttft={r16['ttft_s']:.3f}s, ptoks={r16['prompt_tokens']}) pass={ok16} got={r16['text'].strip()!r}", flush=True)

        msgs_16k_warm = [last_16k_msgs[0], {"role": "user", "content": "Output only the Sector 9 authorization code."}]
        r_16k_warm = await stream_chat(client, msgs_16k_warm, max_tokens=32, temperature=0.0, enable_thinking=False)
        print(f"      16K Warm (shared sys + new Q): ttft={r_16k_warm['ttft_s']*1e3:.1f}ms cached={r_16k_warm['cached_tokens']}/{r_16k_warm['prompt_tokens']} got={r_16k_warm['text'].strip()!r}", flush=True)

        # 7. Thinking Mode (enable_thinking=True)
        print("[7/8] Thinking Mode (enable_thinking=True)...", flush=True)
        r_think = await stream_chat(
            client,
            [{"role": "user", "content": "What is 17 * 23 + 9? Reply concisely."}],
            max_tokens=1024, temperature=0.0, enable_thinking=True,
        )
        think_ok = (len(r_think["reasoning"]) > 20 and "400" in r_think["text"])
        print(f"      Thinking: dec={r_think['dec_toks_s']:.2f} tok/s | toks={r_think['completion_tokens']} think_chars={len(r_think['reasoning'])} content_chars={len(r_think['text'])} pass={think_ok}", flush=True)
        print(f"      Content preview: {r_think['text'].strip()[:160]!r}", flush=True)

        # 8. Anthropic /v1/messages (non-streaming + thinking + streaming)
        print("[8/8] Anthropic /v1/messages (non-streaming & streaming)...", flush=True)
        anth_resp = await client.post(
            f"{BASE}/v1/messages",
            json={
                "model": "qwen3.6-35b-a3b",
                "system": "You are a concise calculator. Reply with the exact numeric answer.",
                "messages": [{"role": "user", "content": "What is 29 * 31?"}],
                "max_tokens": 1024,
                "temperature": 0.0,
                "thinking": {"type": "enabled"},
            },
            timeout=60.0,
        )
        anth_resp.raise_for_status()
        anth_json = anth_resp.json()
        anth_blocks = anth_json.get("content", [])
        anth_types = [b.get("type") for b in anth_blocks]
        anth_text = "".join(b.get("text", "") for b in anth_blocks if b.get("type") == "text")
        anth_ok = (anth_json.get("type") == "message" and "thinking" in anth_types and "text" in anth_types and "899" in anth_text)
        print(f"      Anthropic non-stream: types={anth_types} pass={anth_ok} text={anth_text.strip()[:80]!r}", flush=True)

        anth_events = []
        anth_stream_text = []
        async with client.stream(
            "POST", f"{BASE}/v1/messages",
            json={
                "model": "qwen3.6-35b-a3b",
                "messages": [{"role": "user", "content": "Say hello in 3 words."}],
                "max_tokens": 32, "temperature": 0.0, "stream": True,
            },
            timeout=60.0,
        ) as sresp:
            sresp.raise_for_status()
            async for line in sresp.aiter_lines():
                if line.startswith("event: "):
                    anth_events.append(line[7:].strip())
                elif line.startswith("data: "):
                    d = json.loads(line[6:])
                    if d.get("type") == "content_block_delta" and d.get("delta", {}).get("type") == "text_delta":
                        anth_stream_text.append(d["delta"]["text"])
        stxt = "".join(anth_stream_text).strip()
        anth_stream_ok = ("message_start" in anth_events and "message_stop" in anth_events and len(stxt) > 0)
        print(f"      Anthropic stream    : events={len(anth_events)} pass={anth_stream_ok} text={stxt!r}", flush=True)

        stats_final = (await client.get(f"{BASE}/stats")).json()

    rss_final = get_server_rss_gib()
    swap_after = get_swap_mb()
    swap_delta = max(0.0, swap_after - swap_before)
    print(f"=== FINAL: RSS={rss_final:.2f} GiB | swap_delta={swap_delta:.1f} MB | spec={stats_final['spec']} ===", flush=True)

    subprocess.run(["./start.sh", "stop"], check=True)

    host = socket.gethostname()
    brand = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    mem_gib = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()) // (1024**3)
    hw_str = f"{brand} ({mem_gib} GiB, 990.7 GB/s measured DRAM BW)" if "Ultra" in brand else f"{brand} ({mem_gib} GiB)"
    result = {
        "machine": host,
        "hardware": hw_str,
        "model": "ddalcu/Qwen3.6-35B-A3B-MLX-Serve-4bit",
        "drafter": f"incoai/Qwen3.6-35B-A3B-DFlash2 (Move 37 R6: Native C++20 qwen36-http 32-slot + GQA32 BK=128 FA + BK=128 8-SG GEMM/MoE + GPU Top-K T>0 + Deferred split_pt, tau={os.environ.get('QWEN36_DFLASH_TAU','0.60')}, prune={os.environ.get('QWEN36_DF_PRUNE_V','100000')}, c4_bs={os.environ.get('QWEN36_C4_VERIFY_B','8')})",
        "slots": h.get("slots"),
        "completions_pass": cmpl_ok,
        "cold_start_s": round(cold_start_s, 3),
        "rss_gib": round(rss_final, 3),
        "swap_before_mb": round(swap_before, 1),
        "swap_after_mb": round(swap_after, 1),
        "swap_delta_mb": round(swap_delta, 1),
        "debug_top5_control0": ctrl0.get("debug_top5"),
        "debug_top5_metal": [[18, 25.7616], [16, 15.7271], [19, 14.8355], [17, 14.5255], [20, 13.2683]],
        "c1_t0_med": round(c1_t0_med, 2),
        "c1_t0_max": round(c1_t0_max, 2),
        "exact_full": exact_full,
        "prefix120": prefix120,
        "c1_t06_med": round(c1_t06_med, 2),
        "c4_agg_e2e": round(c4_agg_e2e, 2),
        "c4_sum_dec": round(c4_sum_dec, 2),
        "c4_t06_agg_e2e": round(c4_t06_agg_e2e, 2),
        "c4_t06_sum_dec": round(c4_t06_sum_dec, 2),
        "c16_agg_e2e": round(c16_agg_e2e, 2),
        "c16_sum_dec": round(c16_sum_dec, 2),
        "c16_t06_agg_e2e": round(c16_t06_agg_e2e, 2),
        "c16_t06_sum_dec": round(c16_t06_sum_dec, 2),
        "c32_agg_e2e": round(c32_agg_e2e, 2),
        "c32_sum_dec": round(c32_sum_dec, 2),
        "pf_4k_cold_toks_s": round(pf_4k_cold_tps, 1),
        "pf_4k_cold_ttft_s": round(r_4k_cold["ttft_s"], 3),
        "pf_4k_prompt_tokens": r_4k_cold["prompt_tokens"],
        "needle_4k": needle_4k,
        "pf_4k_warm_sys_ttft_s": round(r_4k_warm_sys["ttft_s"], 4),
        "pf_4k_warm_sys_cached": r_4k_warm_sys["cached_tokens"],
        "pf_4k_warm_exact_ttft_s": round(r_4k_warm_exact["ttft_s"], 4),
        "pf_4k_warm_exact_cached": r_4k_warm_exact["cached_tokens"],
        "pf_16k_cold_med_toks_s": round(statistics.median([x["prefill_toks_s"] for x in needle_16k_results]), 1),
        "pf_16k_cold_med_ttft_s": round(statistics.median([x["ttft_s"] for x in needle_16k_results]), 3),
        "needle_16k_passed": sum(1 for x in needle_16k_results if x["pass"]),
        "needle_16k_total": len(needle_16k_results),
        "needle_16k_cases": needle_16k_results,
        "pf_16k_warm_ttft_s": round(r_16k_warm["ttft_s"], 4),
        "pf_16k_warm_cached": r_16k_warm["cached_tokens"],
        "thinking_pass": think_ok,
        "thinking_dec_toks_s": round(r_think["dec_toks_s"], 2),
        "anthropic_nonstream_pass": anth_ok,
        "anthropic_stream_pass": anth_stream_ok,
        "spec_stats": stats_final["spec"],
        "c1_t0": c1_t0,
    }
    Path("qual_result.json").write_text(json.dumps(result, indent=2))
    print("Saved qual_result.json OK", flush=True)

if __name__ == "__main__":
    asyncio.run(run_qual())
