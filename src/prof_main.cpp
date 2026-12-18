#include "engine.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>

using namespace qwen36;

int main(int argc, char** argv) {
    const char* home = std::getenv("HOME") ? std::getenv("HOME") : ".";
    const char* env_model = std::getenv("MODEL_DIR") ? std::getenv("MODEL_DIR") : std::getenv("QWEN36_MODEL_DIR");
    std::string default_model = env_model ? env_model : (std::string(home) + "/models/ddalcu/Qwen3.6-35B-A3B-MLX-Serve-4bit");
    const char* model_dir = (argc >= 2) ? argv[1] : default_model.c_str();
    Qwen36Engine eng;
    if (!eng.init(model_dir, "metal/kernels_qwen36.metal", "", 8192)) return 1;

    auto bench_b = [&](uint32_t B, int iters) {
        eng.slot_reset(0);
        int32_t* ti = (int32_t*)eng.sc_tok_ids.cpu_ptr;
        int32_t* si = (int32_t*)eng.sc_slot_ids.cpu_ptr;
        uint32_t* pi = (uint32_t*)eng.sc_pos_ids.cpu_ptr;
        for (uint32_t i = 0; i < B; ++i) { ti[i] = 100 + (int32_t)i; si[i] = 0; pi[i] = 64 + i; }
        // Warmup
        for (int w = 0; w < 3; ++w) {
            mm_cmd_begin(eng.ctx_); mm_enc_begin(eng.ctx_);
            eng.enc_forward_40layers(B, B, 0, 64, false, 0u, 0u, false, false, true, 0, B);
            mm_enc_end(eng.ctx_); mm_cmd_submit_and_wait(eng.ctx_, nullptr);
        }
        auto t0 = std::chrono::steady_clock::now();
        for (int it = 0; it < iters; ++it) {
            mm_cmd_begin(eng.ctx_); mm_enc_begin(eng.ctx_);
            eng.enc_forward_40layers(B, B, 0, 64, false, 0u, 0u, false, false, true, 0, B);
            mm_enc_end(eng.ctx_); mm_cmd_submit_and_wait(eng.ctx_, nullptr);
        }
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
        printf("Target forward B=%u: %.3f ms (%.1f tok/s if 100%% acc)\n", B, ms, B * 1000.0 / ms);
    };

    for (uint32_t B : {1u, 2u, 3u, 4u, 6u, 8u}) bench_b(B, 20);

    // Component breakdown at B=1 and B=8
    for (uint32_t B : {1u, 4u, 8u}) {
        int iters = 30;
        // 1. GDN in_proj_all (30x)
        auto measure = [&](const char* name, auto fn) {
            for (int w = 0; w < 3; ++w) { mm_cmd_begin(eng.ctx_); mm_enc_begin(eng.ctx_); fn(); mm_enc_end(eng.ctx_); mm_cmd_submit_and_wait(eng.ctx_, nullptr); }
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) { mm_cmd_begin(eng.ctx_); mm_enc_begin(eng.ctx_); fn(); mm_enc_end(eng.ctx_); mm_cmd_submit_and_wait(eng.ctx_, nullptr); }
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
            printf("  B=%u %-20s: %.3f ms\n", B, name, ms);
        };
        printf("--- Breakdown B=%u ---\n", B);
        measure("30x GDN in_proj", [&]() {
            for (int l = 0; l < 40; ++l) if (!eng.W_.layers[l].is_full)
                eng.enc_linear(eng.W_.layers[l].gdn.in_proj_all, eng.sc_norm.gpu_addr, 0, eng.sc_qkvzba.gpu_addr, B, 1u, true);
        });
        measure("30x GDN rec+conv+ng", [&]() {
            for (int l = 0; l < 40; ++l) if (!eng.W_.layers[l].is_full) {
                int gi = Qwen36Config::gdn_idx(l);
                struct { uint32_t B, tps, slot, ro, im, om, ms, cd, sa, cs, ss; float eps; } gp{
                    B, B, 0, 0, 0, 0, 4, 8192, 12352, 3*8192, 32*128*128, 1e-6f};
                uint64_t gpa = mm_push_constants(eng.ctx_, &gp, sizeof(gp));
                mm_enc_set_pipeline(eng.ctx_, eng.p_gdn_rec);
                mm_argtable_set_addr(eng.at_, 0, eng.sc_gdn_q.gpu_addr);
                mm_argtable_set_addr(eng.at_, 1, eng.sc_gdn_k.gpu_addr);
                mm_argtable_set_addr(eng.at_, 2, eng.sc_gdn_v.gpu_addr);
                mm_argtable_set_addr(eng.at_, 3, eng.sc_gdn_gb.gpu_addr);
                mm_argtable_set_addr(eng.at_, 4, eng.gdn_ssm[gi].gpu_addr);
                mm_argtable_set_addr(eng.at_, 5, eng.gdn_ssm[gi].gpu_addr);
                mm_argtable_set_addr(eng.at_, 6, eng.sc_slot_ids.gpu_addr);
                mm_argtable_set_addr(eng.at_, 7, eng.sc_gdn_y.gpu_addr);
                mm_argtable_set_addr(eng.at_, 8, gpa);
                mm_enc_set_argtable(eng.ctx_, eng.at_);
                mm_enc_dispatch_tg(eng.ctx_, 32, 32, 1, 128, 1, 1);
                mm_enc_barrier(eng.ctx_);
            }
        });
        measure("40x MoE full", [&]() {
            for (int l = 0; l < 40; ++l)
                eng.enc_moe_block(eng.W_.layers[l].moe, eng.sc_norm.gpu_addr, eng.sc_h.gpu_addr, B);
        });
        measure("1x lm_head+argmax", [&]() {
            eng.enc_linear(eng.W_.lm_head, eng.sc_norm.gpu_addr, 0, eng.sc_logits.gpu_addr, B, 0u, true);
            eng.enc_argmax(eng.sc_logits.gpu_addr, B);
        });
        measure("1x MTP step (B=1)", [&]() {
            eng.enc_mtp_step(eng.slot_h_last[0].gpu_addr, 1, false, 64, 0, true);
        });
    }
    return 0;
}
