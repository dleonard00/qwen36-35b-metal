#!/usr/bin/env python3
import argparse, ctypes, json, os, sys, time
from transformers import AutoTokenizer

DEFAULT_MODEL_DIR = (
    os.environ.get("MODEL_DIR")
    or os.environ.get("QWEN36_MODEL_DIR")
    or os.path.expanduser("~/models/ddalcu/Qwen3.6-35B-A3B-MLX-Serve-4bit")
)
DEFAULT_DRAFT_DIR = os.environ.get("DRAFT_DIR") or os.environ.get("QWEN36_DFLASH_DIR") or ""
DYLIB = "./build/libqwen36_metal.dylib"
SHADER = "metal/kernels_qwen36.metal"
STOP_IDS = {248044, 248046}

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
    return tok.encode(s, add_special_tokens=False)

def main():
    ap = argparse.ArgumentParser(description="Direct dylib benchmark for qwen36-35b-metal.")
    ap.add_argument("--model-dir", default=DEFAULT_MODEL_DIR)
    ap.add_argument("--draft-dir", "--dflash-dir", dest="draft_dir", default=DEFAULT_DRAFT_DIR)
    ap.add_argument("--control0", default="control0.json")
    args = ap.parse_args()
    model_dir = args.model_dir
    tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
    lib = ctypes.CDLL(DYLIB)
    lib.qwen36_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint32]
    lib.qwen36_create.restype = ctypes.c_void_p
    lib.qwen36_destroy.argtypes = [ctypes.c_void_p]
    lib.qwen36_slot_prefill.argtypes = [
        ctypes.c_void_p, ctypes.c_int32, ctypes.POINTER(ctypes.c_int32), ctypes.c_uint32,
        ctypes.c_float, ctypes.c_int32, ctypes.c_float, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int32),
    ]
    lib.qwen36_slot_prefill.restype = ctypes.c_int32
    lib.qwen36_slot_save_prefix.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.qwen36_slot_release.argtypes = [ctypes.c_void_p, ctypes.c_int32]
    lib.qwen36_step_c1.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32)]
    lib.qwen36_step_c1.restype = ctypes.c_int32
    lib.qwen36_step_batch.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int32, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32)]
    lib.qwen36_step_batch.restype = ctypes.c_int32
    lib.qwen36_get_spec_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)]

    t_init = time.perf_counter()
    df_dir = args.draft_dir.encode()
    h = lib.qwen36_create(model_dir.encode(), SHADER.encode(), df_dir, 32768)
    init_s = time.perf_counter() - t_init
    assert h, "create failed"

    ctrl0 = json.load(open(args.control0)) if os.path.isfile(args.control0) else {"c1_t0": {}}

    def run_c1(pids, max_tokens=256, temp=0.0):
        arr = (ctypes.c_int32 * len(pids))(*pids)
        cached = ctypes.c_uint32(0)
        pf_ms = ctypes.c_double(0.0)
        ft = ctypes.c_int32(0)
        t0 = time.perf_counter()
        rc = lib.qwen36_slot_prefill(h, 0, arr, len(pids), ctypes.c_float(temp), 0, ctypes.c_float(1.0), 42,
                                      ctypes.byref(cached), ctypes.byref(pf_ms), ctypes.byref(ft))
        assert rc == 0
        t_first = time.perf_counter()
        out = []
        if ft.value not in STOP_IDS:
            out.append(ft.value)
            buf = (ctypes.c_int32 * 8)()
            cnt = ctypes.c_int32(0)
            while len(out) < max_tokens:
                rem = max_tokens - len(out)
                rc = lib.qwen36_step_c1(h, 0, rem, buf, ctypes.byref(cnt))
                assert rc == 0
                stopped = False
                for i in range(cnt.value):
                    if buf[i] in STOP_IDS:
                        stopped = True
                        break
                    out.append(buf[i])
                    if len(out) >= max_tokens:
                        stopped = True
                        break
                if stopped:
                    break
        t1 = time.perf_counter()
        lib.qwen36_slot_release(h, 0)
        dec_tps = (len(out) - 1) / max(t1 - t_first, 1e-6) if len(out) > 1 else 0.0
        return {
            "ptoks": len(pids), "ctoks": len(out), "cached": cached.value,
            "ttft_s": t_first - t0, "wall_s": t1 - t0, "dec_tps": dec_tps,
            "ids": out, "text": tok.decode(out, skip_special_tokens=True),
        }

    # Warmup
    w_ids = format_prompt(tok, "What is 17 * 23? Reply with just the number.")
    run_c1(w_ids, max_tokens=16)

    c0, p0, a0, e0 = [ctypes.c_uint64(0) for _ in range(4)]
    lib.qwen36_get_spec_stats(h, ctypes.byref(c0), ctypes.byref(p0), ctypes.byref(a0), ctypes.byref(e0))

    decs = []
    exact_cnt = 0
    pref64_cnt = 0
    for name, txt in PROMPTS:
        pids = format_prompt(tok, txt)
        r = run_c1(pids, max_tokens=256, temp=0.0)
        ref = ctrl0.get("c1_t0", {}).get(name, {}).get("token_ids", [])
        m_len = 0
        for a, b in zip(r["ids"], ref):
            if a == b: m_len += 1
            else: break
        if r["ids"] == ref: exact_cnt += 1
        if m_len >= 64: pref64_cnt += 1
        decs.append(r["dec_tps"])
        print(f"  {name:10s}: dec={r['dec_tps']:6.2f} tok/s  ttft={r['ttft_s']*1000:5.1f}ms  toks={r['ctoks']:3d}  match={m_len}/{len(ref)}")

    c1, p1, a1, e1 = [ctypes.c_uint64(0) for _ in range(4)]
    lib.qwen36_get_spec_stats(h, ctypes.byref(c1), ctypes.byref(p1), ctypes.byref(a1), ctypes.byref(e1))
    dc, dp, da, de = c1.value - c0.value, p1.value - p0.value, a1.value - a0.value, e1.value - e0.value
    decs_s = sorted(decs)
    med = 0.5 * (decs_s[2] + decs_s[3])
    print(f"MEDIAN c1 T=0.0: {med:.2f} tok/s (max {max(decs):.2f}) | exact={exact_cnt}/6 pref64={pref64_cnt}/6 | mean_emit={(de/dc if dc else 1.0):.2f} acc={(100.0*da/dp if dp else 0.0):.1f}%")

    # 4K cold + warm prefill
    n_ids = format_prompt(tok, build_needle(125, "ZIRCON-8842-NOVA"))
    arr = (ctypes.c_int32 * len(n_ids))(*n_ids)
    cached, pf_ms, ft = ctypes.c_uint32(0), ctypes.c_double(0.0), ctypes.c_int32(0)
    t0 = time.perf_counter()
    lib.qwen36_slot_prefill(h, 0, arr, len(n_ids), 0.0, 0, 1.0, 42, ctypes.byref(cached), ctypes.byref(pf_ms), ctypes.byref(ft))
    t_first = time.perf_counter()
    lib.qwen36_slot_save_prefix(h, 0)
    out = [ft.value]
    buf = (ctypes.c_int32 * 8)()
    cnt = ctypes.c_int32(0)
    while len(out) < 24:
        lib.qwen36_step_c1(h, 0, 24 - len(out), buf, ctypes.byref(cnt))
        for i in range(cnt.value):
            if buf[i] in STOP_IDS: break
            out.append(buf[i])
        else:
            continue
        break
    lib.qwen36_slot_release(h, 0)
    ntxt = tok.decode(out, skip_special_tokens=True)
    pf_cold_s = t_first - t0
    print(f"4K cold prefill: {len(n_ids)/pf_cold_s:.1f} tok/s (ttft={pf_cold_s:.3f}s, ptoks={len(n_ids)}) needle={'ZIRCON-8842-NOVA' in ntxt} got={ntxt.strip()!r}")

    # c4 concurrent decode (4 prompts x 128 tok)
    c4_prompts = [format_prompt(tok, PROMPTS[i][1]) for i in range(4)]
    t0 = time.perf_counter()
    outs = [[], [], [], []]
    for s in range(4):
        arr = (ctypes.c_int32 * len(c4_prompts[s]))(*c4_prompts[s])
        lib.qwen36_slot_prefill(h, s, arr, len(c4_prompts[s]), 0.0, 0, 1.0, 42+s, ctypes.byref(cached), ctypes.byref(pf_ms), ctypes.byref(ft))
        outs[s].append(ft.value)
    t_dec0 = time.perf_counter()
    s_arr = (ctypes.c_int32 * 4)(0, 1, 2, 3)
    b_out = (ctypes.c_int32 * 32)()
    b_cnt = (ctypes.c_int32 * 4)()
    done = [False]*4
    while not all(done):
        active = [s for s in range(4) if not done[s]]
        for i, s in enumerate(active): s_arr[i] = s
        lib.qwen36_step_batch(h, s_arr, len(active), b_out, b_cnt)
        for i, s in enumerate(active):
            for k in range(b_cnt[i]):
                tid = b_out[i * 8 + k]
                if tid in STOP_IDS or len(outs[s]) >= 128:
                    done[s] = True
                    break
                outs[s].append(tid)
    t1 = time.perf_counter()
    for s in range(4): lib.qwen36_slot_release(h, s)
    tot_gen = sum(len(x) for x in outs)
    c4_dec = (tot_gen - 4) / (t1 - t_dec0)
    c4_e2e = tot_gen / (t1 - t0)
    print(f"c4 concurrent: agg_dec={c4_dec:.2f} tok/s, agg_e2e={c4_e2e:.2f} tok/s ({tot_gen} toks)")

    lib.qwen36_destroy(h)

if __name__ == "__main__":
    main()
