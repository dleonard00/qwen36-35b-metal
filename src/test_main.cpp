#include "engine.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using namespace qwen36;

int main(int argc, char** argv) {
    const char* home = std::getenv("HOME") ? std::getenv("HOME") : ".";
    const char* env_model = std::getenv("MODEL_DIR") ? std::getenv("MODEL_DIR") : std::getenv("QWEN36_MODEL_DIR");
    const char* env_draft = std::getenv("DRAFT_DIR") ? std::getenv("DRAFT_DIR") : std::getenv("QWEN36_DFLASH_DIR");
    std::string default_model = env_model ? env_model : (std::string(home) + "/models/ddalcu/Qwen3.6-35B-A3B-MLX-Serve-4bit");
    const char* model_dir   = (argc > 1) ? argv[1] : default_model.c_str();
    const char* shader_path = (argc > 2) ? argv[2] : "metal/kernels_qwen36.metal";
    const char* draft_dir   = (argc > 3) ? argv[3] : (env_draft ? env_draft : "");

    auto t_start = std::chrono::steady_clock::now();
    Qwen36Engine eng;
    if (!eng.init(model_dir, shader_path, draft_dir, 262144)) {
        fprintf(stderr, "Engine init failed!\n");
        return 1;
    }
    double init_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
    printf("Init wall time: %.2fs\n", init_s);

    // 1. Exact Control 0 debug prompt parity!
    std::vector<int32_t> dbg_ids = {
        248045, 846, 198, 3710, 369, 220, 16, 22, 348, 220, 17, 18, 30, 17308,
        440, 1066, 279, 1324, 13, 248046, 198, 248045, 74455, 198, 248068, 271, 248069, 271
    };
    eng.debug_prefill_trace(dbg_ids.data(), (uint32_t)dbg_ids.size());

    // 2. Quick 256-token decode benchmark (using prompt_ids)
    uint32_t cached = 0;
    double pf_ms = 0.0;
    int32_t first_tok = 0;
    // Warmup
    eng.slot_prefill(0, dbg_ids.data(), (uint32_t)dbg_ids.size(), 0.0f, 0, 1.0f, 42, &cached, &pf_ms, &first_tok);
    int32_t out_toks[8];
    int32_t cnt = 0;
    printf("Warmup first_tok=%d (pf=%.1fms), gen: ", first_tok, pf_ms);
    std::vector<int32_t> gen = {first_tok};
    for (int step = 0; step < 16 && gen.size() < 16; ++step) {
        eng.step_c1(0, 16 - (int32_t)gen.size(), out_toks, &cnt);
        for (int i = 0; i < cnt; ++i) {
            if (out_toks[i] == Qwen36Config::EOS_ID || out_toks[i] == Qwen36Config::IM_END_ID) goto done_warm;
            gen.push_back(out_toks[i]);
        }
    }
done_warm:
    for (int32_t t : gen) printf("%d ", t);
    printf("\n");

    // 3. 256-token sustained decode speed test
    eng.spec_stats_ = {};
    // Simple prompt for 256 tokens
    eng.slot_prefill(0, dbg_ids.data(), (uint32_t)dbg_ids.size(), 0.0f, 0, 1.0f, 42, &cached, &pf_ms, &first_tok);
    auto t0 = std::chrono::steady_clock::now();
    int total_tok = 1;
    while (total_tok < 128) {
        eng.step_c1(0, 128 - total_tok, out_toks, &cnt);
        total_tok += cnt;
    }
    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double tps = (total_tok - 1) / dt;
    printf("Decode (MTP=%s K=%u): %.2f tok/s (%d tok in %.3fs) | cycles=%llu prop=%llu acc=%llu mean_emit=%.2f\n",
           eng.use_mtp_ ? "ON" : "OFF", eng.mtp_k_, tps, total_tok - 1, dt,
           eng.spec_stats_.cycles, eng.spec_stats_.proposed, eng.spec_stats_.accepted,
           eng.spec_stats_.cycles ? (double)eng.spec_stats_.emitted / eng.spec_stats_.cycles : 1.0);
    return 0;
}
