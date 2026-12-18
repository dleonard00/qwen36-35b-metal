#include "engine.hpp"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>

using namespace qwen36;

int main(int argc, char** argv) {
    const char* home = std::getenv("HOME") ? std::getenv("HOME") : ".";
    const char* env_model = std::getenv("MODEL_DIR") ? std::getenv("MODEL_DIR") : std::getenv("QWEN36_MODEL_DIR");
    const char* env_draft = std::getenv("DRAFT_DIR") ? std::getenv("DRAFT_DIR") : std::getenv("QWEN36_DFLASH_DIR");
    std::string default_model = env_model ? env_model : (std::string(home) + "/models/ddalcu/Qwen3.6-35B-A3B-MLX-Serve-4bit");
    std::string default_draft = env_draft ? env_draft : (std::string(home) + "/models/incoai/Qwen3.6-35B-A3B-DFlash2");
    const char* mdir = (argc >= 2) ? argv[1] : default_model.c_str();
    const char* dfdir = (argc >= 3) ? argv[2] : default_draft.c_str();
    Qwen36Engine eng;
    if (!eng.init(mdir, "metal/kernels_qwen36.metal", dfdir, 8192)) return 1;

    // 1. DFlash2 draft_block B=8 and draft_batch B=32 timing
    eng.slot_reset(0);
    for (int w = 0; w < 3; ++w) eng.dflash2_draft_block(0, 100, 64);
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 20; ++i) eng.dflash2_draft_block(0, 100, 64);
    double df8_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 20.0;
    printf("DFlash2 draft_block (B=8): %.3f ms\n", df8_ms);

    int32_t sl[4] = {0,1,2,3}, an[4] = {100,101,102,103};
    uint32_t st[4] = {64,64,64,64};
    for (int w = 0; w < 3; ++w) eng.dflash2_draft_batch(sl, an, st, 4);
    t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < 20; ++i) eng.dflash2_draft_batch(sl, an, st, 4);
    double df32_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / 20.0;
    printf("DFlash2 draft_batch (4x8=32): %.3f ms\n", df32_ms);

    // 2. Prefill B=512 component breakdown (x 7.2 chunks = 3688 tokens)
    uint32_t B = 512;
    auto measure = [&](const char* name, auto fn) {
        for (int w = 0; w < 2; ++w) { mm_cmd_begin(eng.ctx_); mm_enc_begin(eng.ctx_); fn(); mm_enc_end(eng.ctx_); mm_cmd_submit_and_wait(eng.ctx_, nullptr); }
        auto ts = std::chrono::steady_clock::now();
        for (int i = 0; i < 5; ++i) { mm_cmd_begin(eng.ctx_); mm_enc_begin(eng.ctx_); fn(); mm_enc_end(eng.ctx_); mm_cmd_submit_and_wait(eng.ctx_, nullptr); }
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts).count() / 5.0;
        printf("  PF B=512 %-22s: %6.2f ms (x7.2 = %.0f ms)\n", name, ms, ms * 7.2);
    };
    int32_t* ti = (int32_t*)eng.sc_tok_ids.cpu_ptr;
    int32_t* si = (int32_t*)eng.sc_slot_ids.cpu_ptr;
    uint32_t* pi = (uint32_t*)eng.sc_pos_ids.cpu_ptr;
    for (uint32_t i = 0; i < B; ++i) { ti[i] = 100 + (i % 500); si[i] = 0; pi[i] = i; }

    printf("--- Prefill B=512 Breakdown ---\n");
    measure("30x GDN in+out NAX", [&]() {
        for (int l = 0; l < 40; ++l) if (!eng.W_.layers[l].is_full) {
            eng.enc_linear(eng.W_.layers[l].gdn.in_proj_all, eng.sc_norm.gpu_addr, 0, eng.sc_qkvzba.gpu_addr, B, 1u, true);
            eng.enc_linear(eng.W_.layers[l].gdn.out_proj, eng.sc_attn_out.gpu_addr, eng.sc_h.gpu_addr, eng.sc_h.gpu_addr, B, 3u, true);
        }
    });
    measure("30x GDN rec (512 seq)", [&]() {
        for (int l = 0; l < 40; ++l) if (!eng.W_.layers[l].is_full) {
            int gi = Qwen36Config::gdn_idx(l);
            struct { uint32_t B, tps, slot, ro, im, om, ms, cd, sa, cs, ss; float eps; } gp{
                B, B, 0, 0, 0, 0, 4, 8192, 12352, 3*8192, 32*128*128, 1e-6f};
            mm_enc_set_pipeline(eng.ctx_, eng.p_gdn_rec);
            mm_argtable_set_addr(eng.at_, 0, eng.sc_gdn_q.gpu_addr);
            mm_argtable_set_addr(eng.at_, 1, eng.sc_gdn_k.gpu_addr);
            mm_argtable_set_addr(eng.at_, 2, eng.sc_gdn_v.gpu_addr);
            mm_argtable_set_addr(eng.at_, 3, eng.sc_gdn_gb.gpu_addr);
            mm_argtable_set_addr(eng.at_, 4, eng.gdn_ssm[gi].gpu_addr);
            mm_argtable_set_addr(eng.at_, 5, eng.gdn_ssm[gi].gpu_addr);
            mm_argtable_set_addr(eng.at_, 6, eng.sc_slot_ids.gpu_addr);
            mm_argtable_set_addr(eng.at_, 7, eng.sc_gdn_y.gpu_addr);
            mm_argtable_set_addr(eng.at_, 8, mm_push_constants(eng.ctx_, &gp, sizeof(gp)));
            mm_enc_set_argtable(eng.ctx_, eng.at_);
            mm_enc_dispatch_tg(eng.ctx_, 32, 32, 1, 128, 1, 1);
            mm_enc_barrier(eng.ctx_);
        }
    });
    measure("10x FA full (qkv+nax+o)", [&]() {
        for (int l = 0; l < 40; ++l) if (eng.W_.layers[l].is_full) {
            int fi = Qwen36Config::fa_idx(l);
            eng.enc_fa_layer(eng.W_.layers[l].fa, eng.kv_fa_k[fi], eng.kv_fa_v[fi], eng.sc_norm.gpu_addr, eng.sc_h.gpu_addr, B, true, 0, 0);
        }
    });
    // Populate realistic router outputs first
    mm_cmd_begin(eng.ctx_); mm_enc_begin(eng.ctx_);
    eng.enc_embed(eng.sc_tok_ids.gpu_addr, eng.sc_h.gpu_addr, B);
    eng.enc_rmsnorm(eng.sc_h.gpu_addr, eng.W_.layers[0].ffn_norm.gpu_addr, eng.sc_norm.gpu_addr, B);
    mm_enc_end(eng.ctx_); mm_cmd_submit_and_wait(eng.ctx_, nullptr);
    measure("40x MoE full NAX", [&]() {
        for (int l = 0; l < 40; ++l)
            eng.enc_moe_block(eng.W_.layers[l].moe, eng.sc_norm.gpu_addr, eng.sc_h.gpu_addr, B);
    });
    return 0;
}
