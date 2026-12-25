#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <sys/sysctl.h>
#include <thread>
#include <vector>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "arena.hpp"
#include "metal_bridge.h"
#include "weights.hpp"

namespace qwen36 {

using ergo::MetalArena;
using ergo::Slice;

struct SamplingParams {
    float temperature = 0.0f;
    int32_t top_k = 0;
    float top_p = 1.0f;
    uint64_t rng_state = 0x9E3779B97F4A7C15ull;

    double rand01() {
        uint64_t x = rng_state;
        if (x == 0) x = 0x9E3779B97F4A7C15ull;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        rng_state = x;
        return (double)((x * 2685821657736338717ull) >> 11) * (1.0 / 9007199254740992.0);
    }
};

struct FilteredDist {
    std::vector<std::pair<int32_t, float>> items;
};

struct SlotMeta {
    uint32_t pos = 0;
    uint32_t mtp_pos = 0;
    uint32_t df_len = 0;
    uint32_t df_start = 0;
    uint32_t gdn_buf = 0;
    uint32_t pending_gdn_commit = 0;
    uint32_t pending_gdn_row_off = 0;
    bool     pending_gdn_use_map = false;
    uint32_t pending_gdn_map_lo = 0;
    uint32_t pending_gdn_map_hi = 0;
    uint32_t pending_fa_copy_cnt = 0;
    uint32_t pending_fa_src_pos = 0;
    uint32_t pending_fa_dst_pos = 0;
    uint32_t pending_df_row_off = 0;
    uint32_t pending_df_pos = 0;
    uint32_t pending_df_cnt = 0;
    bool     pending_df_use_map = false;
    uint32_t pending_df_rows[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    uint32_t pending_mtp_cnt = 0;
    int32_t  pending_mtp_toks[4] = {0, 0, 0, 0};
    uint32_t pending_mtp_pos[4] = {0, 0, 0, 0};
    uint32_t pending_split_pt = 0;
    uint32_t pending_split_gdn_buf = 0;
    int32_t  last_tok = 0;
    bool     active = false;
    bool     mtp_primed = false;
    bool     is_multimodal = false;
    int32_t  rope_delta = 0;
    SamplingParams sp;
    std::vector<int32_t> prompt_tokens;
    std::vector<int32_t> token_hist;
    uint32_t ngram_streak = 0;
    uint32_t ngram_cooldown = 0;
};

struct PrefixSnapshot {
    std::vector<int32_t> tokens;
    uint32_t pos = 0;
    uint32_t mtp_pos = 0;
    uint32_t df_len = 0;
    uint32_t df_start = 0;
    bool     mtp_primed = false;
    uint64_t lru_tick = 0;
    MMBuffer* gpu_buf = nullptr;
    size_t   gpu_bytes = 0;
    size_t   off_fa_k[Qwen36Config::NUM_FA_LAYERS] = {};
    size_t   off_fa_v[Qwen36Config::NUM_FA_LAYERS] = {};
    size_t   off_mtp_k = 0, off_mtp_v = 0;
    size_t   off_gdn_conv[Qwen36Config::NUM_GDN_LAYERS] = {};
    size_t   off_gdn_ssm[Qwen36Config::NUM_GDN_LAYERS] = {};
    size_t   off_df_k[Qwen36Config::DF_LAYERS] = {};
    size_t   off_df_v[Qwen36Config::DF_LAYERS] = {};
    size_t   off_h_last = 0;
    std::vector<float>   last_logits;
    int32_t              first_argmax = 0;
};

struct SpecStats {
    uint64_t cycles = 0;
    uint64_t proposed = 0;
    uint64_t accepted = 0;
    uint64_t emitted = 0;
};

class Qwen36Engine {
public:
    static constexpr uint32_t MAX_SLOTS_CAP    = 32;
    static constexpr uint32_t MAX_CHUNK        = 8192;
    static constexpr uint32_t MAX_VERIFY_B_CAP = 192; // 32*6 = 192 (or 16*6 = 96, 4*8 = 32): peak c16/c32 + lean RSS!
    static constexpr uint32_t DF_RING          = 2048;
    static constexpr uint32_t DF_PF_WIN        = 512;
    static constexpr uint32_t DF_CAP_CAP       = 2048;
    static constexpr uint32_t ARGMAX_BLOCKS    = 256;
    static constexpr size_t   MAX_PREFIX_SNAPS = 4;
    static constexpr size_t   MAX_PREFIX_BYTES = 8ull * 1024ull * 1024ull * 1024ull;

    MMContext* ctx_ = nullptr;
    MMArgTable* at_ = nullptr;
    std::unique_ptr<MetalArena> w_arena_;
    std::unique_ptr<MetalArena> kv_arena_;
    std::unique_ptr<MetalArena> s_arena_;
    Qwen36Weights W_;
    uint32_t max_ctx_ = 262144;
    uint32_t max_slots_ = 4;
    // Elastic head-major FA KV pool: [FA_KV_HEADS=2, kv_pool_tokens_, 256] BF16 per K/V layer
    uint32_t kv_sub_ctx_ = 32768u;
    uint32_t kv_num_sub_ = 32u;
    uint32_t kv_pool_tokens_ = 1048576u;
    uint32_t max_subs_per_slot_ = 8u;
    std::vector<int32_t> kv_sub_owner_;
    uint32_t slot_kv_sub_start_[MAX_SLOTS_CAP] = {};
    uint32_t slot_kv_sub_cnt_[MAX_SLOTS_CAP] = {};
    uint32_t slot_kv_base_[MAX_SLOTS_CAP] = {};
    uint32_t slot_kv_cap_[MAX_SLOTS_CAP] = {};
    int32_t  slot_rope_delta_[MAX_SLOTS_CAP] = {};
    uint32_t max_verify_b_ = 32;
    uint32_t max_df_b_ = 32;
    uint32_t df_k_max_ = 28;
    uint32_t last_topk_k_ = 0;
    uint32_t moe_dedup_max_ = 32;
    uint32_t mtp_k_ = 2;
    uint32_t nax_m8_min_ = 5;
    uint32_t sk_nmax_ = 2048;
    uint32_t sk_val_ = 4;
    uint32_t q4_sk_ = 4;
    uint32_t draft_v_head_ = 65536;
    uint32_t df_prune_v_ = 151680;
    uint32_t c4_verify_b_ = 8;
    uint32_t c4_mtp_k_ = 0;
    float    dflash_tau_ = 0.60f;
    bool     use_mtp_ = true;
    bool     use_dflash_ = true;
    int      fa_pf_mode_ = 3;    // 0=q32_1h, 1=q64_8sg, 2=gqa32_bk64, 3=gqa32_bk128_4sg (winner!)
    int      m128_mode_ = 6;     // 0=4sg_n64, 1=8sg_n64_bk64, 3=8sg_bk128_1b, 4=8sg_bk128_db, 6=lds136_2tg (R10 winner!)
    bool     use_wy_c64_ = false;
    bool     use_wy_dv64_ = false; // dv=32 (10KB, 128-TG) won A/B by -18ms@4K / -71ms@16K!
    bool     use_moe_fused_up_ = false; // QWEN36_MOE_FUSED_UP=1 A/B candidate
    bool     use_dense_m64_    = true;  // QWEN36_DENSE_M64=1: Move 37 R9 BM=64/128 dense + lm_head!
    bool     lazy_gdn_         = false; // QWEN36_LAZY_GDN=1: force GDN/DF state into lazy kv_arena_ (off on Ultra -> dual-die!)
    bool     use_ngram_        = true;  // QWEN36_NGRAM=1: zero-cost escalating 8-gram prompt lookup (T=0 greedy)
    int      topk_mode_        = 0;     // QWEN36_TOPK_MODE: 0=GPU always, 1=Hybrid (NEON c1, GPU c4+), 2=NEON always
    uint32_t pf_chunk_         = 4096u; // QWEN36_PF_CHUNK: 4096 (single-shot <=5120) -> +17.7% 16K prefill & -2 GiB scratch!

    uint32_t slot_mask_all() const { return (max_slots_ >= 32u) ? 0xFFFFFFFFu : ((1u << max_slots_) - 1u); }

    // Move 37 R3: Unbiased Martingale / Wald-Identity Bayes-Optimal Verify Pruner (hardware auto-scaling!)
    // Mode: 0 = off (tau cutoff), 1 = always, 2 = stochastic-only (T>0 uses Simpson+Bayes, T=0 uses tau)
    int      bayes_prune_mode_ = 1;
    int      c4_bayes_prune_   = 1;
    int      hetero_batch_     = 1;    // Move 37 R8: Heterogeneous Per-Stream Marginal-Gain Bayes Packing (100% lossless!)
    int      max_tree_br_      = 0;    // 1 = linear Bayes (optimal on 256-expert MoE + 6/6 exact parity), 2 = 2-branch tree
    double   tree_pen_ms_      = 0.80; // MoE extra-expert tree penalty (ms)
    uint32_t t_ver_cal_      = 0u;
    double   t_df_ema_       = 1.72;
    double   t_rb_ema_       = 0.50;
    double   t_ver_ema_[9]   = {0.0, 4.65, 6.10, 7.00, 7.95, 9.10, 9.85, 10.65, 11.45};
    double   cal_alpha_g_    = 1.00;
    double   cal_alpha_s_    = 1.00;
    bool     t_ver_b_cal_[MAX_SLOTS_CAP + 1] = {};
    double   t_df_b_ema_[MAX_SLOTS_CAP + 1]  = {};
    double   t_ver_b_ema_[MAX_SLOTS_CAP + 1][9] = {};
    uint32_t t_ver_bt_cal_ = 0u;
    double   t_ver_bt_ema_[MAX_VERIFY_B_CAP + 1] = {};

    SlotMeta slots_[MAX_SLOTS_CAP];
    std::vector<PrefixSnapshot> prefix_cache_;
    uint64_t prefix_lru_ = 0;
    SpecStats spec_stats_;

    // Pipelines
    MMPipeline* p_first_touch     = nullptr;
    MMPipeline* p_embed_mlx4      = nullptr;
    MMPipeline* p_mm_scatter      = nullptr;
    MMPipeline* p_rms_norm        = nullptr;
    MMPipeline* p_gemv_mlx4       = nullptr;
    MMPipeline* p_gemv_mlx4_2r    = nullptr;
    MMPipeline* p_gemv_mlx4_b1    = nullptr;
    MMPipeline* p_gemv_mlx8       = nullptr;
    MMPipeline* p_gemm_mlx4_m8    = nullptr;
    MMPipeline* p_gemm_mlx4_m32   = nullptr;
    MMPipeline* p_gemm_mlx4_m64   = nullptr;
    MMPipeline* p_gemm_mlx4_m128  = nullptr;
    MMPipeline* p_gemm_mlx4_m128_8sg = nullptr;
    MMPipeline* p_gemm_mlx4_m128_sb8 = nullptr;
    MMPipeline* p_gemm_mlx4_m128_bk128_1b = nullptr;
    MMPipeline* p_gemm_mlx4_m128_bk128_db = nullptr;
    MMPipeline* p_gemm_mlx4_m128_bk128_lds136 = nullptr;
    MMPipeline* p_gemm_mlx4_m128n128_8sg = nullptr;
    MMPipeline* p_gemm_mlx4_bn32_m8  = nullptr;
    MMPipeline* p_gemm_mlx4_bn32_m16 = nullptr;
    MMPipeline* p_gemm_mlx4_bn32_m32 = nullptr;
    MMPipeline* p_gemm_mlx4_bn32_m64 = nullptr;
    MMPipeline* p_gemm_mlx4_sk_m8    = nullptr;
    MMPipeline* p_gemm_mlx4_sk_m16   = nullptr;
    MMPipeline* p_gemm_mlx4_sk_m32   = nullptr;
    MMPipeline* p_gemm_mlx4_sk_m64   = nullptr;
    MMPipeline* p_gemm_mlx4_sk_m128  = nullptr;
    MMPipeline* p_splitk_reduce      = nullptr;
    MMPipeline* p_gemm_mlx8_m32   = nullptr;
    MMPipeline* p_gemm_mlx8_m128  = nullptr;
    MMPipeline* p_gemm_mlx8_sk_m8 = nullptr;
    MMPipeline* p_gemm_mlx8_sk_m16= nullptr;
    MMPipeline* p_gemm_mlx8_sk_m32= nullptr;
    MMPipeline* p_gemm_mlx8_sk_m64= nullptr;
    MMPipeline* p_gemm_mlx8_sk_m128= nullptr;
    MMPipeline* p_gdn_conv        = nullptr;
    MMPipeline* p_gdn_conv_pf     = nullptr;
    MMPipeline* p_gdn_conv_tail   = nullptr;
    MMPipeline* p_gdn_gb          = nullptr;
    MMPipeline* p_gdn_rec         = nullptr;
    MMPipeline* p_gdn_rec_4dv     = nullptr;
    MMPipeline* p_gdn_wy_s1       = nullptr;
    MMPipeline* p_gdn_wy_s2       = nullptr;
    MMPipeline* p_gdn_wy_s2_dv64  = nullptr;
    MMPipeline* p_gdn_wy_s1_c64   = nullptr;
    MMPipeline* p_gdn_wy_s2_c64   = nullptr;
    MMPipeline* p_gdn_save_x      = nullptr;
    MMPipeline* p_gdn_conv_commit = nullptr;
    MMPipeline* p_gdn_ng          = nullptr;
    MMPipeline* p_fa_prep         = nullptr;
    MMPipeline* p_fa_prep_mrope   = nullptr;
    MMPipeline* p_fa_dec          = nullptr;
    MMPipeline* p_fa_pf_nax       = nullptr;
    MMPipeline* p_fa_pf_nax_q64   = nullptr;
    MMPipeline* p_fa_pf_gqa32_bk64  = nullptr;
    MMPipeline* p_fa_pf_gqa32_bk128 = nullptr;
    MMPipeline* p_fa_pf_gqa32_bk128_8sg = nullptr;
    MMPipeline* p_fa_pf_gqa32_bk128_2b = nullptr;
    MMPipeline* p_moe_router      = nullptr;
    MMPipeline* p_moe_router_dedup= nullptr;
    MMPipeline* p_moe_up_b1       = nullptr;
    MMPipeline* p_moe_dn_b1       = nullptr;
    MMPipeline* p_moe_dedup_build = nullptr;
    MMPipeline* p_moe_up_dedup    = nullptr;
    MMPipeline* p_moe_dn_dedup    = nullptr;
    MMPipeline* p_moe_comb_sh     = nullptr;
    MMPipeline* p_moe_pf_sort     = nullptr;
    MMPipeline* p_moe_pf_gather   = nullptr;
    MMPipeline* p_moe_pf_up_nax   = nullptr;
    MMPipeline* p_moe_pf_up_small = nullptr;
    MMPipeline* p_moe_pf_swiglu   = nullptr;
    MMPipeline* p_moe_pf_dn_nax   = nullptr;
    MMPipeline* p_moe_pf_dn_small = nullptr;
    MMPipeline* p_moe_pf_combine  = nullptr;
    MMPipeline* p_mtp_norm_cat    = nullptr;
    MMPipeline* p_argmax_s1       = nullptr;
    MMPipeline* p_argmax_s2       = nullptr;
    MMPipeline* p_topk_s1         = nullptr;
    MMPipeline* p_topk_s2         = nullptr;
    MMPipeline* p_draft_lm        = nullptr;
    MMPipeline* p_draft_arg2      = nullptr;
    // DFlash2 pipelines
    MMPipeline* p_bf16_mb         = nullptr;
    MMPipeline* p_bf16_nax_m32    = nullptr;
    MMPipeline* p_bf16_nax_sk_m8  = nullptr;
    MMPipeline* p_bf16_nax_sk_m32 = nullptr;
    MMPipeline* p_q4_mb           = nullptr;
    MMPipeline* p_q4_gu_mb        = nullptr;
    MMPipeline* p_q4_nax_m8       = nullptr;
    MMPipeline* p_q4_nax_m16      = nullptr;
    MMPipeline* p_q4_nax_m32      = nullptr;
    MMPipeline* p_q4_nax_m64      = nullptr;
    MMPipeline* p_q4_nax_sk_m8    = nullptr;
    MMPipeline* p_q4_nax_sk_m16   = nullptr;
    MMPipeline* p_q4_nax_sk_m32   = nullptr;
    MMPipeline* p_silu_split_gu   = nullptr;
    MMPipeline* p_df_qkv_prep     = nullptr;
    MMPipeline* p_df_concat8_gath = nullptr;
    MMPipeline* p_df_k_scatter    = nullptr;
    MMPipeline* p_df_v_scatter    = nullptr;
    MMPipeline* p_df_kv_ring      = nullptr;
    MMPipeline* p_df_kv_scatter   = nullptr;
    MMPipeline* p_topk16_s1       = nullptr;
    MMPipeline* p_topk16_s2       = nullptr;
    MMPipeline* p_df_concat8      = nullptr;
    MMPipeline* p_df_conv_prep    = nullptr;
    MMPipeline* p_df_conv_fin     = nullptr;
    MMPipeline* p_df_qk_prep      = nullptr;
    MMPipeline* p_df_v_ring       = nullptr;
    MMPipeline* p_df_sdpa         = nullptr;
    MMPipeline* p_df_sdpa_blk     = nullptr;
    MMPipeline* p_df_qk_batch     = nullptr;
    MMPipeline* p_df_sdpa_batch   = nullptr;
    MMPipeline* p_df_sdpa_bat_blk = nullptr;
    MMPipeline* p_df_gather_pred  = nullptr;
    MMPipeline* p_silu_pair       = nullptr;

    MMPipeline* p_draft_lm_nax_m8 = nullptr;
    MMPipeline* p_draft_lm_nax_m32= nullptr;
    MMPipeline* p_draft_lm_nax_m64= nullptr;
    MMPipeline* p_draft_lm_h4_mb  = nullptr;
    MMPipeline* p_draft_arg2_batch= nullptr;

    // Persistent KV & GDN State
    Slice kv_fa_k[Qwen36Config::NUM_FA_LAYERS];
    Slice kv_fa_v[Qwen36Config::NUM_FA_LAYERS];
    Slice kv_mtp_k, kv_mtp_v;
    Slice gdn_conv[Qwen36Config::NUM_GDN_LAYERS];
    Slice gdn_ssm[Qwen36Config::NUM_GDN_LAYERS];
    Slice slot_h_last[MAX_SLOTS_CAP];
    Slice slot_h_split[MAX_SLOTS_CAP];
    Slice slot_mtp_ref_h[MAX_SLOTS_CAP];
    Slice df_k_ring[Qwen36Config::DF_LAYERS]; // [max_slots_, 2048, 8, 128] BF16
    Slice df_v_ring[Qwen36Config::DF_LAYERS]; // [max_slots_, 2048, 8, 128] BF16

    // Per-layer verify replay buffers (max_verify_b_ up to 128!)
    Slice ver_gdn_x[Qwen36Config::NUM_GDN_LAYERS];
    Slice ver_gdn_q[Qwen36Config::NUM_GDN_LAYERS];
    Slice ver_gdn_k[Qwen36Config::NUM_GDN_LAYERS];
    Slice ver_gdn_v[Qwen36Config::NUM_GDN_LAYERS];
    Slice ver_gdn_gb[Qwen36Config::NUM_GDN_LAYERS];

    // Target scratch
    Slice sc_tok_ids, sc_slot_ids, sc_pos_ids;
    Slice sc_mm_pos, sc_mm_emb, sc_pos_3d;
    Slice sc_h, sc_norm, sc_qkvzba;
    Slice sc_gdn_q, sc_gdn_k, sc_gdn_v, sc_gdn_gb, sc_gdn_y;
    Slice sc_attn_out, sc_fa_q, sc_fa_gate;
    Slice sc_router_raw, sc_sh_gu, sc_sh_act, sc_sh_gate, sc_sh_out;
    Slice sc_moe_idx, sc_moe_sc, sc_moe_act, sc_moe_y;
    Slice sc_u_exp, sc_u_cnt, sc_u_rows, sc_u_slots, sc_u_scores, sc_u_num;
    Slice sc_ind_up, sc_ind_dn;
    Slice sc_sorted_tok, sc_inv_pos, sc_tile_exp, sc_tile_m0, sc_tile_mc, sc_x_packed;
    Slice sc_mtp_in4096, sc_mtp_h, sc_mtp_toks;
    Slice sc_mtp_h_in, sc_mtp_ref_h, sc_mtp_ref_toks, sc_mtp_ref_slots, sc_mtp_ref_pos;
    Slice sc_mtp_btoks, sc_mtp_bslots, sc_mtp_bpos;
    Slice sc_logits, sc_blk_val, sc_blk_idx, sc_argmax_out, sc_sk_tmp;
    Slice sc_ver_topk_pv, sc_ver_topk_pi, sc_ver_topk_val, sc_ver_topk_id;

    // DFlash2 scratch
    Slice sc_df_cap_h[Qwen36Config::DF_NUM_TAPS]; // [MAX_CHUNK, 2048] BF16
    Slice sc_df_concat;    // [MAX_CHUNK, 16384] BF16
    Slice sc_df_ctx_proj;  // [MAX_CHUNK, 2048] BF16
    Slice sc_df_ctx_norm;  // [MAX_CHUNK, 2048] BF16
    Slice sc_df_ctx_kv;    // [MAX_CHUNK, 1024] BF16
    Slice sc_df_ctx_v;     // [MAX_CHUNK, 1024] BF16
    Slice sc_df_ing_src, sc_df_ing_slot, sc_df_ing_pos;
    Slice sc_df_toks;      // [MAX_VERIFY_B] I32
    Slice sc_df_res;       // [MAX_VERIFY_B, 2048] BF16
    Slice sc_df_norm;      // [MAX_VERIFY_B, 2048] BF16
    Slice sc_df_cproj;     // [MAX_VERIFY_B, 512] BF16
    Slice sc_df_cout;      // [MAX_VERIFY_B, 2048] BF16
    Slice sc_df_branch;    // [MAX_VERIFY_B, 2048] BF16
    Slice sc_df_qkv, sc_df_gu, sc_df_q, sc_df_q_rot, sc_df_k, sc_df_k_rot, sc_df_v, sc_df_aout, sc_df_mlp, sc_df_mlp_u;
    Slice sc_df_pred_h, sc_df_pos_ids, sc_df_stream_slots, sc_df_ctx_ends, sc_df_ctx_starts;
    Slice sc_df_logits, sc_df_topk_pv, sc_df_topk_pi, sc_df_topk_val, sc_df_topk_id, sc_df_sel_h;

    ~Qwen36Engine() { destroy(); }

    void destroy() {
        if (!ctx_) return;
        for (auto& sn : prefix_cache_) {
            if (sn.gpu_buf) { mm_buf_free(ctx_, sn.gpu_buf); sn.gpu_buf = nullptr; }
        }
        prefix_cache_.clear();
        mm_residency_release(ctx_);
        s_arena_.reset();
        kv_arena_.reset();
        w_arena_.reset();
        auto dp = [&](MMPipeline*& p) { if (p) { mm_pipeline_destroy(p); p = nullptr; } };
        dp(p_first_touch); dp(p_embed_mlx4); dp(p_mm_scatter); dp(p_rms_norm);
        dp(p_gemv_mlx4); dp(p_gemv_mlx4_2r); dp(p_gemv_mlx4_b1); dp(p_gemv_mlx8);
        dp(p_gemm_mlx4_m8); dp(p_gemm_mlx4_m32); dp(p_gemm_mlx4_m64); dp(p_gemm_mlx4_m128); dp(p_gemm_mlx4_m128_8sg); dp(p_gemm_mlx4_m128_sb8); dp(p_gemm_mlx4_m128_bk128_1b); dp(p_gemm_mlx4_m128_bk128_db); dp(p_gemm_mlx4_m128_bk128_lds136); dp(p_gemm_mlx4_m128n128_8sg);
        dp(p_gemm_mlx4_bn32_m8); dp(p_gemm_mlx4_bn32_m16); dp(p_gemm_mlx4_bn32_m32); dp(p_gemm_mlx4_bn32_m64);
        dp(p_gemm_mlx4_sk_m8); dp(p_gemm_mlx4_sk_m16); dp(p_gemm_mlx4_sk_m32); dp(p_gemm_mlx4_sk_m64); dp(p_gemm_mlx4_sk_m128); dp(p_splitk_reduce);
        dp(p_gemm_mlx8_m32); dp(p_gemm_mlx8_m128); dp(p_gemm_mlx8_sk_m8); dp(p_gemm_mlx8_sk_m16); dp(p_gemm_mlx8_sk_m32); dp(p_gemm_mlx8_sk_m64); dp(p_gemm_mlx8_sk_m128);
        dp(p_gdn_conv); dp(p_gdn_conv_pf); dp(p_gdn_conv_tail); dp(p_gdn_gb); dp(p_gdn_rec); dp(p_gdn_rec_4dv); dp(p_gdn_wy_s1); dp(p_gdn_wy_s2); dp(p_gdn_wy_s2_dv64); dp(p_gdn_wy_s1_c64); dp(p_gdn_wy_s2_c64); dp(p_gdn_save_x); dp(p_gdn_conv_commit); dp(p_gdn_ng);
        dp(p_fa_prep); dp(p_fa_prep_mrope); dp(p_fa_dec); dp(p_fa_pf_nax); dp(p_fa_pf_nax_q64); dp(p_fa_pf_gqa32_bk64); dp(p_fa_pf_gqa32_bk128); dp(p_fa_pf_gqa32_bk128_8sg); dp(p_fa_pf_gqa32_bk128_2b);
        dp(p_moe_router); dp(p_moe_router_dedup); dp(p_moe_up_b1); dp(p_moe_dn_b1);
        dp(p_moe_dedup_build); dp(p_moe_up_dedup); dp(p_moe_dn_dedup); dp(p_moe_comb_sh);
        dp(p_moe_pf_sort); dp(p_moe_pf_gather); dp(p_moe_pf_up_nax); dp(p_moe_pf_up_small); dp(p_moe_pf_swiglu); dp(p_moe_pf_dn_nax); dp(p_moe_pf_dn_small); dp(p_moe_pf_combine);
        dp(p_mtp_norm_cat); dp(p_argmax_s1); dp(p_argmax_s2); dp(p_topk_s1); dp(p_topk_s2); dp(p_draft_lm); dp(p_draft_arg2);
        dp(p_bf16_mb); dp(p_bf16_nax_m32); dp(p_bf16_nax_sk_m8); dp(p_bf16_nax_sk_m32); dp(p_df_sdpa_blk); dp(p_df_sdpa_bat_blk); dp(p_draft_lm_h4_mb); dp(p_q4_mb); dp(p_q4_gu_mb); dp(p_q4_nax_m8); dp(p_q4_nax_m16); dp(p_q4_nax_m32); dp(p_q4_nax_m64); dp(p_q4_nax_sk_m8); dp(p_q4_nax_sk_m16); dp(p_q4_nax_sk_m32); dp(p_silu_split_gu); dp(p_df_qkv_prep); dp(p_df_concat8_gath); dp(p_df_k_scatter); dp(p_df_v_scatter); dp(p_df_kv_ring); dp(p_df_kv_scatter);
        dp(p_topk16_s1); dp(p_topk16_s2); dp(p_df_concat8); dp(p_df_conv_prep); dp(p_df_conv_fin);
        dp(p_df_qk_prep); dp(p_df_v_ring); dp(p_df_sdpa); dp(p_df_qk_batch); dp(p_df_sdpa_batch); dp(p_df_gather_pred); dp(p_silu_pair); dp(p_draft_lm_nax_m8); dp(p_draft_lm_nax_m32); dp(p_draft_lm_nax_m64); dp(p_draft_arg2_batch);
        if (at_) { mm_argtable_destroy(at_); at_ = nullptr; }
        mm_destroy(ctx_);
        ctx_ = nullptr;
    }

    bool init(const std::string& model_dir, const std::string& shader_path,
              const std::string& dflash_dir = "", uint32_t max_ctx = 262144, uint32_t max_slots = 0) {
        mm_set_qos_interactive();
        max_ctx_ = max_ctx;
        if (const char* env_k = std::getenv("QWEN36_MTP_K")) {
            int k = std::atoi(env_k);
            if (k <= 0) { use_mtp_ = false; mtp_k_ = 0; }
            else { use_mtp_ = true; mtp_k_ = std::min<uint32_t>((uint32_t)k, 7u); }
        }
        // Auto-detect Apple Ultra (80-core) vs Max/Pro (<=40-core): SK=8 saturates 80 cores on N<=2048 & SK=4 covers N=4096
        bool is_ultra = false;
        {
            char brand[128] = {};
            size_t blen = sizeof(brand);
            if (sysctlbyname("machdep.cpu.brand_string", brand, &blen, nullptr, 0) == 0 && std::strstr(brand, "Ultra")) {
                is_ultra = true;
                sk_nmax_ = 4096u;
                sk_val_ = 8u;
                q4_sk_ = 8u;
                bayes_prune_mode_ = 2;
                pf_chunk_ = 8192u;
            }
        }
        uint64_t mem_bytes = 0;
        { size_t mlen = sizeof(mem_bytes); sysctlbyname("hw.memsize", &mem_bytes, &mlen, nullptr, 0); }
        if (max_slots > 0u) {
            max_slots_ = std::clamp<uint32_t>(max_slots, 1u, MAX_SLOTS_CAP);
        } else if (const char* es = std::getenv("QWEN36_SLOTS")) {
            max_slots_ = std::clamp<uint32_t>((uint32_t)std::atoi(es), 1u, MAX_SLOTS_CAP);
        } else {
            max_slots_ = (mem_bytes >= (96ull << 30)) ? 32u : 4u;
        }
        max_verify_b_ = std::min<uint32_t>(MAX_VERIFY_B_CAP, std::max<uint32_t>(64u, max_slots_ * 6u));
        max_df_b_     = max_slots_ * Qwen36Config::DF_BLOCK;
        df_k_max_     = max_verify_b_;
        if (const char* e = std::getenv("QWEN36_MOE_DEDUP_MAX")) moe_dedup_max_ = (uint32_t)std::atoi(e);
        if (const char* e = std::getenv("QWEN36_NAX_M8_MIN")) nax_m8_min_ = (uint32_t)std::atoi(e);
        if (const char* e = std::getenv("QWEN36_SK_NMAX")) sk_nmax_ = (uint32_t)std::atoi(e);
        if (const char* e = std::getenv("QWEN36_SK_VAL")) sk_val_ = std::clamp<uint32_t>((uint32_t)std::atoi(e), 1u, 8u);
        if (const char* e = std::getenv("QWEN36_Q4_SK")) q4_sk_ = std::clamp<uint32_t>((uint32_t)std::atoi(e), 1u, 8u);
        if (const char* dv = std::getenv("QWEN36_DRAFT_V")) draft_v_head_ = (uint32_t)std::atoi(dv);
        if (const char* dt = std::getenv("QWEN36_DFLASH_TAU")) dflash_tau_ = (float)std::atof(dt);
        if (const char* pv = std::getenv("QWEN36_DF_PRUNE_V")) df_prune_v_ = (uint32_t)std::atoi(pv);
        if (const char* cb = std::getenv("QWEN36_C4_VERIFY_B")) c4_verify_b_ = (uint32_t)std::atoi(cb);
        if (const char* cm = std::getenv("QWEN36_C4_MTP_K")) c4_mtp_k_ = (uint32_t)std::atoi(cm);
        if (const char* bp = std::getenv("QWEN36_BAYES_PRUNE")) bayes_prune_mode_ = std::atoi(bp);
        if (const char* c4b = std::getenv("QWEN36_C4_BAYES")) c4_bayes_prune_ = std::atoi(c4b);
        if (const char* hb = std::getenv("QWEN36_HETERO_BATCH")) hetero_batch_ = std::atoi(hb);
        if (const char* tb = std::getenv("QWEN36_MAX_TREE_BR")) max_tree_br_ = std::atoi(tb);
        if (const char* tp = std::getenv("QWEN36_TREE_PEN_MS")) tree_pen_ms_ = std::atof(tp);
        t_ver_bt_cal_ = 0u;
        for (uint32_t bt = 0; bt <= MAX_VERIFY_B_CAP; ++bt) {
            if (bt <= 8u) t_ver_bt_ema_[bt] = t_ver_ema_[bt];
            else if (is_ultra) {
                // Move 37 R9 M5 Ultra verified piecewise curve (dedup B<=32 + 8-SG BM=8..128 MoE & BM=64/128 dense B>=33!)
                if (bt <= 32u)       t_ver_bt_ema_[bt] = 10.50 + 0.240 * (double)bt;
                else if (bt <= 128u) t_ver_bt_ema_[bt] = 18.20 + 0.105 * (double)(bt - 32u);
                else                 t_ver_bt_ema_[bt] = 28.30 + 0.175 * (double)(bt - 128u);
            }
            else t_ver_bt_ema_[bt] = (bt <= 64u) ? (6.90 + 0.49 * (double)bt) : (38.26 + 0.44 * (double)(bt - 64u));
        }
        for (uint32_t ns = 1; ns <= MAX_SLOTS_CAP; ++ns) {
            t_ver_b_cal_[ns] = false;
            t_df_b_ema_[ns] = 1.50 + 0.22 * (double)ns;
            for (uint32_t bs = 1; bs <= 8; ++bs) {
                uint32_t bt = std::min<uint32_t>(MAX_VERIFY_B_CAP, ns * bs);
                t_ver_b_ema_[ns][bs] = t_ver_bt_ema_[bt];
            }
        }
        if (const char* fq = std::getenv("QWEN36_FA_MODE")) fa_pf_mode_ = std::atoi(fq);
        if (const char* m8 = std::getenv("QWEN36_M128_MODE")) m128_mode_ = std::atoi(m8);
        if (const char* wc = std::getenv("QWEN36_WY_C64")) use_wy_c64_ = (std::atoi(wc) != 0);
        if (const char* wd = std::getenv("QWEN36_WY_DV64")) use_wy_dv64_ = (std::atoi(wd) != 0);
        if (const char* mf = std::getenv("QWEN36_MOE_FUSED_UP")) use_moe_fused_up_ = (std::atoi(mf) != 0);
        if (const char* dm = std::getenv("QWEN36_DENSE_M64")) use_dense_m64_ = (std::atoi(dm) != 0);
        lazy_gdn_ = !is_ultra; // UltraFusion dual-die: keep GDN+DF state GPU-first-touched in s_arena_!
        if (const char* lg = std::getenv("QWEN36_LAZY_GDN")) lazy_gdn_ = (std::atoi(lg) != 0);
        if (const char* ng = std::getenv("QWEN36_NGRAM")) use_ngram_ = (std::atoi(ng) != 0);
        if (const char* tm = std::getenv("QWEN36_TOPK_MODE")) topk_mode_ = std::atoi(tm);
        if (const char* pc = std::getenv("QWEN36_PF_CHUNK")) pf_chunk_ = std::clamp<uint32_t>((uint32_t)std::atoi(pc), 1024u, MAX_CHUNK);
        if (const char* dd = std::getenv("QWEN36_DISABLE_DFLASH")) {
            if (std::atoi(dd) != 0) use_dflash_ = false;
        }

        ctx_ = mm_init(shader_path.c_str());
        if (!ctx_) return false;
        at_ = mm_argtable_create(ctx_, 16);
        if (!at_) return false;

        auto mk = [&](const char* name) -> MMPipeline* {
            MMPipeline* p = mm_pipeline_create(ctx_, name);
            if (!p) fprintf(stderr, "[engine] Failed to create pipeline: %s\n", name);
            return p;
        };
        p_first_touch     = mk("first_touch_stripe");
        p_embed_mlx4      = mk("embed_gather_mlx4");
        p_mm_scatter      = mk("scatter_mm_embeds_bf16");
        p_rms_norm        = mk("rms_norm_bf16");
        p_gemv_mlx4       = mk("gemv_mlx4_mb");
        p_gemv_mlx4_2r    = mk("gemv_mlx4_mb_2r");
        p_gemv_mlx4_b1    = mk("gemv_mlx4_b1_g64");
        p_gemv_mlx8       = mk("gemv_mlx8_mb");
        p_gemm_mlx4_m8    = mk("gemm_mlx4_nax_m8");
        p_gemm_mlx4_m32   = mk("gemm_mlx4_nax_m32");
        p_gemm_mlx4_m64   = mk("gemm_mlx4_nax_m64");
        p_gemm_mlx4_m128  = mk("gemm_mlx4_nax_m128");
        p_gemm_mlx4_m128_8sg = mk("gemm_mlx4_nax_m128_8sg");
        p_gemm_mlx4_m128_sb8 = mk("gemm_mlx4_nax_m128_sb8");
        p_gemm_mlx4_m128_bk128_1b = mk("gemm_mlx4_nax_m128_bk128_1b");
        p_gemm_mlx4_m128_bk128_db = mk("gemm_mlx4_nax_m128_bk128_db");
        p_gemm_mlx4_m128_bk128_lds136 = mk("gemm_mlx4_nax_m128_bk128_lds136");
        p_gemm_mlx4_m128n128_8sg = mk("gemm_mlx4_nax_m128n128_8sg");
        p_gemm_mlx4_bn32_m8  = mk("gemm_mlx4_nax_bn32_m8");
        p_gemm_mlx4_bn32_m16 = mk("gemm_mlx4_nax_bn32_m16");
        p_gemm_mlx4_bn32_m32 = mk("gemm_mlx4_nax_bn32_m32");
        p_gemm_mlx4_bn32_m64 = mk("gemm_mlx4_nax_bn32_m64");
        p_gemm_mlx4_sk_m8    = mk("gemm_mlx4_nax_sk_m8");
        p_gemm_mlx4_sk_m16   = mk("gemm_mlx4_nax_sk_m16");
        p_gemm_mlx4_sk_m32   = mk("gemm_mlx4_nax_sk_m32");
        p_gemm_mlx4_sk_m64   = mk("gemm_mlx4_nax_sk_m64");
        p_gemm_mlx4_sk_m128  = mk("gemm_mlx4_nax_sk_m128");
        p_splitk_reduce      = mk("splitk_reduce_f32");
        p_gemm_mlx8_m32   = mk("gemm_mlx8_nax_m32");
        p_gemm_mlx8_m128  = mk("gemm_mlx8_nax_m128");
        p_gemm_mlx8_sk_m8 = mk("gemm_mlx8_nax_sk_m8");
        p_gemm_mlx8_sk_m16= mk("gemm_mlx8_nax_sk_m16");
        p_gemm_mlx8_sk_m32= mk("gemm_mlx8_nax_sk_m32");
        p_gemm_mlx8_sk_m64= mk("gemm_mlx8_nax_sk_m64");
        p_gemm_mlx8_sk_m128= mk("gemm_mlx8_nax_sk_m128");
        p_gdn_conv        = mk("gdn_conv_silu_qk_norm");
        p_gdn_conv_pf     = mk("gdn_conv_silu_qk_norm_pf");
        p_gdn_conv_tail   = mk("gdn_conv_write_tail");
        p_gdn_gb          = mk("gdn_precompute_gb");
        p_gdn_rec         = mk("gdn_recurrence_f32");
        p_gdn_rec_4dv     = mk("gdn_recurrence_f32_4dv");
        p_gdn_wy_s1       = mk("gdn_wy_stage1_c32_r10");
        p_gdn_wy_s2       = mk("gdn_wy_stage2_c32_r10");
        p_gdn_wy_s2_dv64  = mk("gdn_wy_stage2_c32_dv64");
        p_gdn_wy_s1_c64   = mk("gdn_wy_stage1_c64");
        p_gdn_wy_s2_c64   = mk("gdn_wy_stage2_c64");
        p_gdn_save_x      = mk("gdn_save_conv_x");
        p_gdn_conv_commit = mk("gdn_conv_commit_prefix");
        p_gdn_ng          = mk("gdn_norm_gate");
        p_fa_prep         = mk("fa_qkv_norm_rope_kv_write");
        p_fa_prep_mrope   = mk("fa_qkv_norm_rope_kv_write_mrope");
        p_fa_dec          = mk("fa_gqa_decode_sdpa_gate");
        p_fa_pf_nax       = mk("fa_gqa_prefill_nax_gate");
        p_fa_pf_nax_q64   = mk("fa_gqa_prefill_nax_q64_gate");
        p_fa_pf_gqa32_bk64  = mk("fa_gqa_prefill_nax_gqa32_bk64");
        p_fa_pf_gqa32_bk128 = mk("fa_gqa_prefill_nax_gqa32_bk128");
        p_fa_pf_gqa32_bk128_8sg = mk("fa_gqa_prefill_nax_gqa32_bk128_8sg");
        p_fa_pf_gqa32_bk128_2b = mk("fa_gqa_prefill_nax_gqa32_bk128_2b");
        p_moe_router      = mk("moe_router_topk_sh_act");
        p_moe_router_dedup= mk("moe_router_and_dedup");
        p_moe_up_b1       = mk("moe_up_swiglu_mlx4_b1");
        p_moe_dn_b1       = mk("moe_dn_combine_mlx4_b1");
        p_moe_dedup_build = mk("moe_build_dedup");
        p_moe_up_dedup    = mk("moe_up_swiglu_mlx4_dedup");
        p_moe_dn_dedup    = mk("moe_dn_mlx4_dedup");
        p_moe_comb_sh     = mk("moe_combine_shared_mlx4");
        p_moe_pf_sort     = mk("moe_pf_sort");
        p_moe_pf_gather   = mk("moe_pf_gather_x");
        p_moe_pf_up_nax   = mk("moe_pf_up_nax_lds136");
        p_moe_pf_up_small = mk("moe_pf_up_nax_lds136");
        p_moe_pf_swiglu   = mk("moe_pf_swiglu_bf16");
        p_moe_pf_dn_nax   = mk("moe_pf_dn_nax_lds136");
        p_moe_pf_dn_small = mk("moe_pf_dn_nax_lds136");
        p_moe_pf_combine  = mk("moe_pf_combine_res");
        p_mtp_norm_cat    = mk("mtp_norm_concat_mlx4");
        p_argmax_s1       = mk("argmax_f32_stage1");
        p_argmax_s2       = mk("argmax_f32_stage2");
        p_topk_s1         = mk("topk_f32_stage1");
        p_topk_s2         = mk("topk_f32_stage2");
        p_draft_lm        = mk("draft_lm_head_mlx4_b1");
        p_draft_arg2      = mk("draft_argmax_stage2");
        p_bf16_mb         = mk("gemv_bf16_mb");
        p_bf16_nax_m32    = mk("gemm_bf16_nax_m32");
        p_bf16_nax_sk_m8  = mk("gemm_bf16_nax_sk_m8");
        p_bf16_nax_sk_m32 = mk("gemm_bf16_nax_sk_m32");
        p_q4_mb           = mk("gemv_q4_mb");
        p_q4_gu_mb        = mk("gemv_q4_gate_up_silu_mb");
        p_q4_nax_m8       = mk("gemm_q4_nax_m8");
        p_q4_nax_m16      = mk("gemm_q4_nax_m16");
        p_q4_nax_m32      = mk("gemm_q4_nax_m32");
        p_q4_nax_m64      = mk("gemm_q4_nax_m64");
        p_q4_nax_sk_m8    = mk("gemm_q4_nax_sk_m8");
        p_q4_nax_sk_m16   = mk("gemm_q4_nax_sk_m16");
        p_q4_nax_sk_m32   = mk("gemm_q4_nax_sk_m32");
        p_silu_split_gu   = mk("silu_split_gu_bf16");
        p_df_qkv_prep     = mk("dflash2_qkv_norm_rope");
        p_df_concat8_gath = mk("dflash_concat8_gather_bf16");
        p_df_k_scatter    = mk("dflash2_k_norm_rope_scatter");
        p_df_v_scatter    = mk("dflash2_v_write_ring_scatter");
        p_df_kv_ring      = mk("dflash2_kv_prep_ring");
        p_df_kv_scatter   = mk("dflash2_kv_prep_scatter");
        p_topk16_s1       = mk("topk16_f32_stage1");
        p_topk16_s2       = mk("topk16_f32_stage2");
        p_df_concat8      = mk("dflash_concat8_bf16");
        p_df_conv_prep    = mk("dflash2_conv_prepare");
        p_df_conv_fin     = mk("dflash2_conv_finish_add_norm");
        p_df_qk_prep      = mk("dflash2_qk_norm_rope");
        p_df_v_ring       = mk("dflash2_v_write_ring");
        p_df_sdpa         = mk("dflash2_noncausal_sdpa");
        p_df_sdpa_blk     = mk("dflash2_noncausal_sdpa_r4");
        p_df_qk_batch     = mk("dflash2_qk_norm_rope_batch");
        p_df_sdpa_batch   = mk("dflash2_noncausal_sdpa_batch");
        p_df_sdpa_bat_blk = mk("dflash2_noncausal_sdpa_batch_r4");
        p_df_gather_pred  = mk("dflash2_gather_pred_rows");
        p_silu_pair       = mk("silu_pair_bf16");

        p_draft_lm_nax_m8 = mk("draft_lm_nax_m8");
        p_draft_lm_nax_m32= mk("draft_lm_nax_m32");
        p_draft_lm_nax_m64= mk("draft_lm_nax_m64");
        p_draft_lm_h4_mb  = mk("draft_lm_mlx4_h4_mb");
        p_draft_arg2_batch= mk("draft_argmax_scatter_batch");
        if (!p_first_touch || !p_embed_mlx4 || !p_mm_scatter || !p_fa_prep || !p_fa_prep_mrope || !p_gemv_mlx4 || !p_df_sdpa_batch || !p_topk16_s2 || !p_topk_s2) return false;

        w_arena_ = std::make_unique<MetalArena>(ctx_, 4ull << 30, (size_t)(19.25 * 1073741824.0));
        std::string eff_df_dir = use_dflash_ ? dflash_dir : "";
        if (!load_qwen36_weights(model_dir, eff_df_dir, *w_arena_, W_, p_first_touch)) return false;
        if (!W_.mtp.present) use_mtp_ = false;
        if (!W_.dflash.loaded) use_dflash_ = false;

        // Elastic head-major FA KV pool: [FA_KV_HEADS=2, kv_pool_tokens_, 256] BF16 per K/V layer!
        // At max_slots=32, max_ctx=262144: 32 sub-slots x 32768 = 1,048,576 tokens = 20.00 GiB virtual
        // (0.00 GiB cold RSS — identical to 32K baseline!) supporting 32x32K, 16x64K, 8x128K, or 4x262K!
        kv_sub_ctx_ = (max_ctx_ >= 32768u) ? 32768u : std::max<uint32_t>(1024u, max_ctx_);
        max_subs_per_slot_ = std::max<uint32_t>(1u, (max_ctx_ + kv_sub_ctx_ - 1u) / kv_sub_ctx_);
        kv_num_sub_ = std::max<uint32_t>(max_slots_, max_subs_per_slot_);
        if (const char* ekv = std::getenv("QWEN36_KV_POOL_TOKENS")) {
            uint32_t req_toks = (uint32_t)std::atoi(ekv);
            if (req_toks >= max_ctx_) {
                kv_num_sub_ = std::max<uint32_t>(max_subs_per_slot_, (req_toks + kv_sub_ctx_ - 1u) / kv_sub_ctx_);
            }
        }
        kv_pool_tokens_ = kv_num_sub_ * kv_sub_ctx_;
        kv_sub_owner_.assign(kv_num_sub_, -1);
        for (uint32_t s = 0; s < MAX_SLOTS_CAP; ++s) {
            slot_kv_sub_start_[s] = 0u;
            slot_kv_sub_cnt_[s]   = 0u;
            slot_kv_base_[s]      = 0u;
            slot_kv_cap_[s]       = 0u;
            slot_rope_delta_[s]   = 0;
        }

        bool alloc_mtp_kv = (use_mtp_ && W_.mtp.present && (!use_dflash_ || c4_mtp_k_ > 0u));
        size_t kv_layer_bytes = (size_t)Qwen36Config::FA_KV_HEADS * (size_t)kv_pool_tokens_ * (size_t)Qwen36Config::FA_HEAD_DIM * 2ull;
        size_t conv_bytes = (size_t)(2u * max_slots_) * 3ull * Qwen36Config::GDN_CONV_DIM * 2ull;
        size_t ssm_bytes  = (size_t)(2u * max_slots_) * Qwen36Config::GDN_V_HEADS * 128ull * 128ull * 4ull;
        size_t df_kv_bytes = (size_t)max_slots_ * DF_RING * Qwen36Config::DF_KV_HEADS * Qwen36Config::DF_HEAD_DIM * 2ull;
        // Move 37 R9: Keep giant FA KV lazy in kv_arena_, while on UltraFusion (is_ultra) allocate GDN+DF state
        // in eager GPU-first-touched s_arena_ so CPU memset in slot_reset() NEVER pins GDN layers onto Die 0!
        size_t gdn_df_bytes = (size_t)Qwen36Config::NUM_GDN_LAYERS * (conv_bytes + ssm_bytes)
                            + (W_.dflash.loaded ? (size_t)(2u * Qwen36Config::DF_LAYERS) * df_kv_bytes : 0ull);
        size_t est_kv = (size_t)(2u * Qwen36Config::NUM_FA_LAYERS + (alloc_mtp_kv ? 2u : 0u)) * kv_layer_bytes
                      + (lazy_gdn_ ? gdn_df_bytes : 0ull);
        size_t kv_slab_sz = (est_kv > (8ull << 30)) ? (8ull << 30) : (4ull << 30);
        kv_arena_ = std::make_unique<MetalArena>(ctx_, kv_slab_sz, est_kv);

        size_t est_scratch = (size_t)Qwen36Config::NUM_GDN_LAYERS * (size_t)max_verify_b_ * 65536ull
                           + (size_t)(1.50 * 1073741824.0) + (size_t)max_verify_b_ * Qwen36Config::VOCAB_SIZE * 4ull
                           + (lazy_gdn_ ? 0ull : gdn_df_bytes);
        size_t sc_slab_sz = (est_scratch > (4ull << 30)) ? (4ull << 30) : (2ull << 30);
        s_arena_ = std::make_unique<MetalArena>(ctx_, sc_slab_sz, est_scratch);
        MetalArena* gdn_arena = lazy_gdn_ ? kv_arena_.get() : s_arena_.get();
        for (uint32_t i = 0; i < Qwen36Config::NUM_FA_LAYERS; ++i) {
            kv_fa_k[i] = kv_arena_->alloc(kv_layer_bytes);
            kv_fa_v[i] = kv_arena_->alloc(kv_layer_bytes);
        }
        if (alloc_mtp_kv) {
            kv_mtp_k = kv_arena_->alloc(kv_layer_bytes);
            kv_mtp_v = kv_arena_->alloc(kv_layer_bytes);
        }

        for (uint32_t i = 0; i < Qwen36Config::NUM_GDN_LAYERS; ++i) {
            gdn_conv[i]   = gdn_arena->alloc(conv_bytes);
            gdn_ssm[i]    = gdn_arena->alloc(ssm_bytes);
            ver_gdn_x[i]  = s_arena_->alloc((size_t)max_verify_b_ * Qwen36Config::GDN_CONV_DIM * 2ull);
            ver_gdn_q[i]  = s_arena_->alloc((size_t)max_verify_b_ * Qwen36Config::GDN_Q_DIM * 2ull);
            ver_gdn_k[i]  = s_arena_->alloc((size_t)max_verify_b_ * Qwen36Config::GDN_K_DIM * 2ull);
            ver_gdn_v[i]  = s_arena_->alloc((size_t)max_verify_b_ * Qwen36Config::GDN_V_DIM * 2ull);
            ver_gdn_gb[i] = s_arena_->alloc((size_t)max_verify_b_ * Qwen36Config::GDN_V_HEADS * 8ull);
        }
        for (uint32_t s = 0; s < max_slots_; ++s) {
            slot_h_last[s] = s_arena_->alloc(Qwen36Config::H * 2ull);
            slot_h_split[s] = s_arena_->alloc(Qwen36Config::H * 2ull);
            slot_mtp_ref_h[s] = s_arena_->alloc(4ull * Qwen36Config::H * 2ull);
        }

        // Scratch allocations
        sc_tok_ids    = s_arena_->alloc(MAX_CHUNK * 4ull);
        sc_slot_ids   = s_arena_->alloc(MAX_CHUNK * 4ull);
        sc_pos_ids    = s_arena_->alloc(MAX_CHUNK * 4ull);
        sc_mm_pos     = s_arena_->alloc(MAX_CHUNK * 4ull);
        sc_pos_3d     = s_arena_->alloc(MAX_CHUNK * 3ull * 4ull);
        sc_h          = s_arena_->alloc(MAX_CHUNK * Qwen36Config::H * 2ull);
        sc_norm       = s_arena_->alloc(MAX_CHUNK * Qwen36Config::H * 2ull);
        sc_qkvzba     = s_arena_->alloc(MAX_CHUNK * Qwen36Config::GDN_IN_ALL_DIM * 2ull);
        sc_gdn_q      = s_arena_->alloc(MAX_CHUNK * Qwen36Config::GDN_Q_DIM * 2ull);
        sc_gdn_k      = s_arena_->alloc(MAX_CHUNK * Qwen36Config::GDN_K_DIM * 2ull);
        sc_gdn_v      = s_arena_->alloc(MAX_CHUNK * Qwen36Config::GDN_V_DIM * 2ull);
        sc_gdn_gb     = s_arena_->alloc(MAX_CHUNK * Qwen36Config::GDN_V_HEADS * 8ull);
        sc_gdn_y      = s_arena_->alloc(MAX_CHUNK * Qwen36Config::GDN_V_DIM * 2ull);
        sc_attn_out   = s_arena_->alloc(MAX_CHUNK * Qwen36Config::FA_O_IN_DIM * 2ull);
        sc_fa_q       = s_arena_->alloc(MAX_CHUNK * Qwen36Config::FA_O_IN_DIM * 2ull);
        sc_fa_gate    = s_arena_->alloc(MAX_CHUNK * Qwen36Config::FA_O_IN_DIM * 2ull);
        sc_router_raw = s_arena_->alloc(MAX_CHUNK * Qwen36Config::ROUTER_ALL_DIM * 2ull);
        sc_sh_gu      = s_arena_->alloc(MAX_CHUNK * Qwen36Config::SH_INTER * 2ull * 2ull);
        sc_sh_act     = s_arena_->alloc(MAX_CHUNK * Qwen36Config::SH_INTER * 2ull);
        sc_sh_gate    = s_arena_->alloc(MAX_CHUNK * 2ull);
        sc_sh_out     = s_arena_->alloc(MAX_CHUNK * Qwen36Config::H * 2ull);
        sc_moe_idx    = s_arena_->alloc(MAX_CHUNK * Qwen36Config::TOP_K * 4ull);
        sc_moe_sc     = s_arena_->alloc(MAX_CHUNK * Qwen36Config::TOP_K * 2ull);
        sc_moe_act    = s_arena_->alloc(MAX_CHUNK * Qwen36Config::TOP_K * Qwen36Config::MOE_INTER * 2ull);
        sc_moe_y      = s_arena_->alloc(MAX_CHUNK * Qwen36Config::TOP_K * Qwen36Config::H * 2ull);

        sc_u_exp    = s_arena_->alloc(256 * 4ull);
        sc_u_cnt    = s_arena_->alloc(256 * 4ull);
        sc_u_rows   = s_arena_->alloc(256 * 32 * 4ull);
        sc_u_slots  = s_arena_->alloc(256 * 32 * 4ull);
        sc_u_scores = s_arena_->alloc(256 * 32 * 2ull);
        sc_u_num    = s_arena_->alloc(16);
        sc_ind_up   = s_arena_->alloc(16);
        sc_ind_dn   = s_arena_->alloc(16);

        sc_sorted_tok = s_arena_->alloc(MAX_CHUNK * Qwen36Config::TOP_K * 4ull);
        sc_inv_pos    = s_arena_->alloc(MAX_CHUNK * Qwen36Config::TOP_K * 4ull);
        sc_tile_exp   = s_arena_->alloc(2048ull * 4ull);
        sc_tile_m0    = s_arena_->alloc(2048ull * 4ull);
        sc_tile_mc    = s_arena_->alloc(2048ull * 4ull);
        sc_x_packed   = s_arena_->alloc(MAX_CHUNK * Qwen36Config::TOP_K * Qwen36Config::H * 2ull);
        sc_mm_emb     = sc_x_packed; // Aliased onto sc_x_packed (0 extra RAM: scattered before Layer 0!)

        sc_mtp_in4096 = s_arena_->alloc(MAX_CHUNK * Qwen36Config::H * 2ull * 2ull);
        sc_mtp_h      = s_arena_->alloc(MAX_CHUNK * Qwen36Config::H * 2ull);
        sc_mtp_toks      = s_arena_->alloc(MAX_CHUNK * 4ull);
        sc_mtp_h_in      = s_arena_->alloc((size_t)max_slots_ * Qwen36Config::H * 2ull);
        sc_mtp_ref_h     = s_arena_->alloc((size_t)max_slots_ * 4ull * Qwen36Config::H * 2ull);
        sc_mtp_ref_toks  = s_arena_->alloc(256 * 4);
        sc_mtp_ref_slots = s_arena_->alloc(256 * 4);
        sc_mtp_ref_pos   = s_arena_->alloc(256 * 4);
        sc_mtp_btoks     = s_arena_->alloc(256 * 4);
        sc_mtp_bslots    = s_arena_->alloc(256 * 4);
        sc_mtp_bpos      = s_arena_->alloc(256 * 4);

        sc_logits     = s_arena_->alloc((size_t)max_verify_b_ * Qwen36Config::VOCAB_SIZE * 4ull);
        sc_blk_val    = s_arena_->alloc((size_t)max_verify_b_ * ARGMAX_BLOCKS * 4ull);
        sc_blk_idx    = s_arena_->alloc((size_t)max_verify_b_ * ARGMAX_BLOCKS * 4ull);
        sc_argmax_out = s_arena_->alloc((size_t)max_verify_b_ * 4ull);
        sc_sk_tmp     = s_arena_->alloc(8ull * 64ull * 4096ull * 4ull);

        // Wave 2 (oMLX PR #6203 inspired): GPU Top-K scratch aliased onto sc_x_packed (0 extra RAM!)
        sc_ver_topk_pv = sc_x_packed;
        sc_ver_topk_pi = sc_x_packed;
        sc_ver_topk_pi.offset   += (20ull << 20);
        sc_ver_topk_pi.cpu_ptr   = (uint8_t*)sc_x_packed.cpu_ptr + (20ull << 20);
        sc_ver_topk_pi.gpu_addr += (20ull << 20);
        sc_ver_topk_val = s_arena_->alloc((size_t)max_verify_b_ * 64ull * 4ull);
        sc_ver_topk_id  = s_arena_->alloc((size_t)max_verify_b_ * 64ull * 4ull);

        if (W_.dflash.loaded) {
            for (uint32_t l = 0; l < Qwen36Config::DF_LAYERS; ++l) {
                df_k_ring[l] = gdn_arena->alloc(df_kv_bytes);
                df_v_ring[l] = gdn_arena->alloc(df_kv_bytes);
            }
            for (uint32_t t = 0; t < Qwen36Config::DF_NUM_TAPS; ++t) {
                sc_df_cap_h[t] = s_arena_->alloc(DF_CAP_CAP * Qwen36Config::H * 2ull);
            }
            sc_df_concat   = sc_x_packed; // Aliased onto sc_x_packed (256 MiB saved: disjoint from MoE!)
            sc_df_ctx_proj = s_arena_->alloc(DF_CAP_CAP * Qwen36Config::H * 2ull);
            sc_df_ctx_norm = s_arena_->alloc(DF_CAP_CAP * Qwen36Config::H * 2ull);
            sc_df_ctx_kv   = s_arena_->alloc(DF_CAP_CAP * (2u * Qwen36Config::DF_KV_DIM) * 2ull);
            sc_df_ctx_v    = s_arena_->alloc(DF_CAP_CAP * Qwen36Config::DF_KV_DIM * 2ull);
            sc_df_ing_src  = s_arena_->alloc((size_t)DF_CAP_CAP * 4ull);
            sc_df_ing_slot = s_arena_->alloc((size_t)DF_CAP_CAP * 4ull);
            sc_df_ing_pos  = s_arena_->alloc((size_t)DF_CAP_CAP * 4ull);
            sc_df_toks     = s_arena_->alloc((size_t)max_df_b_ * 4ull);
            sc_df_res      = s_arena_->alloc((size_t)max_df_b_ * Qwen36Config::H * 2ull);
            sc_df_norm     = s_arena_->alloc((size_t)max_df_b_ * Qwen36Config::H * 2ull);
            sc_df_cproj    = s_arena_->alloc((size_t)max_df_b_ * Qwen36Config::DF_CONV_PROJ * 2ull);
            sc_df_cout     = s_arena_->alloc((size_t)max_df_b_ * Qwen36Config::H * 2ull);
            sc_df_branch   = s_arena_->alloc((size_t)max_df_b_ * Qwen36Config::H * 2ull);
            sc_df_qkv      = s_arena_->alloc((size_t)max_df_b_ * (Qwen36Config::DF_Q_DIM + 2u * Qwen36Config::DF_KV_DIM) * 2ull);
            sc_df_gu       = s_arena_->alloc((size_t)max_df_b_ * (2u * Qwen36Config::DF_INTER) * 2ull);
            sc_df_q        = s_arena_->alloc((size_t)max_df_b_ * Qwen36Config::DF_Q_DIM * 2ull);
            sc_df_q_rot    = s_arena_->alloc((size_t)max_df_b_ * Qwen36Config::DF_Q_DIM * 2ull);
            sc_df_k        = s_arena_->alloc((size_t)max_df_b_ * Qwen36Config::DF_KV_DIM * 2ull);
            sc_df_k_rot    = s_arena_->alloc((size_t)max_df_b_ * Qwen36Config::DF_KV_DIM * 2ull);
            sc_df_v        = s_arena_->alloc((size_t)max_df_b_ * Qwen36Config::DF_KV_DIM * 2ull);
            sc_df_aout     = s_arena_->alloc((size_t)max_df_b_ * Qwen36Config::DF_Q_DIM * 2ull);
            sc_df_mlp      = s_arena_->alloc((size_t)max_df_b_ * Qwen36Config::DF_INTER * 2ull);
            sc_df_mlp_u    = s_arena_->alloc((size_t)max_df_b_ * Qwen36Config::DF_INTER * 2ull);
            sc_df_pred_h   = s_arena_->alloc((size_t)df_k_max_ * Qwen36Config::H * 2ull);
            sc_df_pos_ids  = s_arena_->alloc((size_t)max_df_b_ * 4ull);
            sc_df_stream_slots = s_arena_->alloc((size_t)max_slots_ * 4ull);
            sc_df_ctx_ends     = s_arena_->alloc((size_t)max_slots_ * 4ull);
            sc_df_ctx_starts   = s_arena_->alloc((size_t)max_slots_ * 4ull);
            uint32_t chunks = (Qwen36Config::VOCAB_SIZE + 1023u) / 1024u;
            sc_df_logits   = sc_logits; // Aliased onto sc_logits (91 MiB saved: disjoint from verify!)
            sc_df_topk_pv  = s_arena_->alloc((size_t)df_k_max_ * chunks * 16ull * 4ull);
            sc_df_topk_pi  = s_arena_->alloc((size_t)df_k_max_ * chunks * 16ull * 4ull);
            sc_df_topk_val = s_arena_->alloc((size_t)df_k_max_ * 16ull * 4ull);
            sc_df_topk_id  = s_arena_->alloc((size_t)df_k_max_ * 16ull * 4ull);
            sc_df_sel_h    = s_arena_->alloc((size_t)df_k_max_ * Qwen36Config::DF_SEL_RANK * 2ull);
        }

        s_arena_->commit_and_first_touch(p_first_touch);
        fprintf(stderr, "[engine] Initialized Qwen3.6-35B-A3B Metal 4.1 (max_ctx=%u, slots=%u, ver_b=%u, spec=%s, tau=%.2f, scratch=%.2f GiB, kv_lazy=%.2f GiB [%ux%u=%u tok elastic], vl_mrope=ON)\n",
                max_ctx_, max_slots_, max_verify_b_,
                use_dflash_ ? "DFlash2-B8" : (use_mtp_ ? "MTP" : "OFF"),
                dflash_tau_, s_arena_->total_allocated_bytes() / 1073741824.0,
                kv_arena_->total_allocated_bytes() / 1073741824.0,
                kv_num_sub_, kv_sub_ctx_, kv_pool_tokens_);
        return true;
    }

    // ---- Elastic Contiguous Sub-Slot Allocator for Head-Major [2, kv_pool_tokens_, 256] FA KV Pool ----
    uint32_t sub_slots_needed(uint32_t tokens) const {
        if (tokens == 0u) return 1u;
        uint32_t clamped = std::min(tokens, max_ctx_);
        return std::clamp<uint32_t>((clamped + kv_sub_ctx_ - 1u) / kv_sub_ctx_, 1u, max_subs_per_slot_);
    }

    uint32_t free_sub_slots() const {
        uint32_t cnt = 0u;
        for (int32_t o : kv_sub_owner_) if (o < 0) ++cnt;
        return cnt;
    }

    int32_t find_free_sub_run(uint32_t need) const {
        if (need == 0u || need > kv_num_sub_) return -1;
        if (need == 1u) {
            for (uint32_t i = 0; i < kv_num_sub_; ++i) {
                if (kv_sub_owner_[i] < 0) return (int32_t)i;
            }
            return -1;
        }
        // Multi-sub-slot requests allocate from high end downward (preferring aligned runs) so short 1-sub
        // requests pack cleanly at [0, 1, 2, ...] without fragmenting the upper 262K region!
        for (int pass = 0; pass < 2; ++pass) {
            for (int32_t st = (int32_t)(kv_num_sub_ - need); st >= 0; --st) {
                if (pass == 0 && ((uint32_t)st % need) != 0u) continue;
                bool ok = true;
                for (uint32_t j = 0; j < need; ++j) {
                    if (kv_sub_owner_[(uint32_t)st + j] >= 0) { ok = false; break; }
                }
                if (ok) return st;
            }
        }
        return -1;
    }

    bool can_alloc_slot_kv(uint32_t min_tokens) const {
        return find_free_sub_run(sub_slots_needed(min_tokens)) >= 0;
    }

    void release_slot_kv(uint32_t slot) {
        if (slot >= MAX_SLOTS_CAP) return;
        for (uint32_t i = 0; i < kv_num_sub_; ++i) {
            if (kv_sub_owner_[i] == (int32_t)slot) kv_sub_owner_[i] = -1;
        }
        slot_kv_sub_start_[slot] = 0u;
        slot_kv_sub_cnt_[slot]   = 0u;
        slot_kv_base_[slot]      = 0u;
        slot_kv_cap_[slot]       = 0u;
        slot_rope_delta_[slot]   = 0;
        slots_[slot].is_multimodal = false;
        slots_[slot].rope_delta    = 0;
    }

    bool alloc_slot_kv(uint32_t slot, uint32_t min_tokens) {
        if (slot >= max_slots_) return false;
        release_slot_kv(slot);
        uint32_t need = sub_slots_needed(min_tokens);
        int32_t st = find_free_sub_run(need);
        if (st < 0) return false;
        for (uint32_t j = 0; j < need; ++j) kv_sub_owner_[(uint32_t)st + j] = (int32_t)slot;
        slot_kv_sub_start_[slot] = (uint32_t)st;
        slot_kv_sub_cnt_[slot]   = need;
        slot_kv_base_[slot]      = (uint32_t)st * kv_sub_ctx_;
        slot_kv_cap_[slot]       = std::min(max_ctx_, need * kv_sub_ctx_);
        return true;
    }

    // Dynamically grow a decoding slot's contiguous FA KV span (0-copy right-extend or GPU-blit relocate!)
    bool ensure_slot_kv_room(uint32_t slot, uint32_t target_tokens) {
        if (slot >= max_slots_ || target_tokens > max_ctx_) return false;
        if (slot_kv_sub_cnt_[slot] == 0u) return alloc_slot_kv(slot, target_tokens);
        if (target_tokens <= slot_kv_cap_[slot]) return true;

        uint32_t old_st   = slot_kv_sub_start_[slot];
        uint32_t old_cnt  = slot_kv_sub_cnt_[slot];
        uint32_t min_need = sub_slots_needed(target_tokens);
        uint32_t pref_need = std::min(max_subs_per_slot_, std::max(min_need, old_cnt * 2u));

        for (uint32_t want : {pref_need, min_need}) {
            if (want <= old_cnt) continue;
            // Fast path 1: 0-copy in-place right-extension!
            if (old_st + want <= kv_num_sub_) {
                bool right_free = true;
                for (uint32_t j = old_cnt; j < want; ++j) {
                    if (kv_sub_owner_[old_st + j] >= 0) { right_free = false; break; }
                }
                if (right_free) {
                    for (uint32_t j = old_cnt; j < want; ++j) kv_sub_owner_[old_st + j] = (int32_t)slot;
                    slot_kv_sub_cnt_[slot] = want;
                    slot_kv_cap_[slot]     = std::min(max_ctx_, want * kv_sub_ctx_);
                    return true;
                }
            }
            // Fast path 2: Disjoint GPU-blit relocation (or disjoint left-extend when extra >= old_cnt!)
            int32_t dst_st = find_free_sub_run(want);
            bool left_ext = false;
            if (dst_st < 0) {
                uint32_t extra = want - old_cnt;
                if (extra >= old_cnt && old_st >= extra) {
                    bool lf = true;
                    for (uint32_t j = 0; j < extra; ++j) {
                        if (kv_sub_owner_[old_st - extra + j] >= 0) { lf = false; break; }
                    }
                    if (lf) { dst_st = (int32_t)(old_st - extra); left_ext = true; }
                }
            }
            if (dst_st >= 0) {
                flush_all_pending_cmd();
                uint32_t cur_len = slots_[slot].pos;
                uint32_t new_base = (uint32_t)dst_st * kv_sub_ctx_;
                if (cur_len > 0u) {
                    size_t copy_bytes = (size_t)cur_len * Qwen36Config::FA_HEAD_DIM * 2ull;
                    mm_cmd_begin(ctx_);
                    mm_enc_begin(ctx_);
                    for (uint32_t fi = 0; fi < Qwen36Config::NUM_FA_LAYERS; ++fi) {
                        for (uint32_t h = 0; h < Qwen36Config::FA_KV_HEADS; ++h) {
                            size_t src_off = ((size_t)h * kv_pool_tokens_ + slot_kv_base_[slot]) * Qwen36Config::FA_HEAD_DIM * 2ull;
                            size_t dst_off = ((size_t)h * kv_pool_tokens_ + new_base) * Qwen36Config::FA_HEAD_DIM * 2ull;
                            mm_enc_copy_buf(ctx_, kv_fa_k[fi].buf, kv_fa_k[fi].offset + src_off,
                                            kv_fa_k[fi].buf, kv_fa_k[fi].offset + dst_off, copy_bytes);
                            mm_enc_copy_buf(ctx_, kv_fa_v[fi].buf, kv_fa_v[fi].offset + src_off,
                                            kv_fa_v[fi].buf, kv_fa_v[fi].offset + dst_off, copy_bytes);
                        }
                    }
                    if (kv_mtp_k.buf && slots_[slot].mtp_primed && slots_[slot].mtp_pos > 0u) {
                        size_t mtp_bytes = (size_t)slots_[slot].mtp_pos * Qwen36Config::FA_HEAD_DIM * 2ull;
                        for (uint32_t h = 0; h < Qwen36Config::FA_KV_HEADS; ++h) {
                            size_t src_off = ((size_t)h * kv_pool_tokens_ + slot_kv_base_[slot]) * Qwen36Config::FA_HEAD_DIM * 2ull;
                            size_t dst_off = ((size_t)h * kv_pool_tokens_ + new_base) * Qwen36Config::FA_HEAD_DIM * 2ull;
                            mm_enc_copy_buf(ctx_, kv_mtp_k.buf, kv_mtp_k.offset + src_off,
                                            kv_mtp_k.buf, kv_mtp_k.offset + dst_off, mtp_bytes);
                            mm_enc_copy_buf(ctx_, kv_mtp_v.buf, kv_mtp_v.offset + src_off,
                                            kv_mtp_v.buf, kv_mtp_v.offset + dst_off, mtp_bytes);
                        }
                    }
                    mm_enc_end(ctx_);
                    mm_cmd_submit_and_wait(ctx_, nullptr);
                }
                if (!left_ext) {
                    for (uint32_t j = 0; j < old_cnt; ++j) kv_sub_owner_[old_st + j] = -1;
                }
                for (uint32_t j = 0; j < want; ++j) kv_sub_owner_[(uint32_t)dst_st + j] = (int32_t)slot;
                slot_kv_sub_start_[slot] = (uint32_t)dst_st;
                slot_kv_sub_cnt_[slot]   = want;
                slot_kv_base_[slot]      = new_base;
                slot_kv_cap_[slot]       = std::min(max_ctx_, want * kv_sub_ctx_);
                return true;
            }
        }
        return false;
    }

    // ---- Low-level dispatch helpers ----
    void enc_embed(uint64_t tok_ids_addr, uint64_t out_addr, uint32_t B) {
        struct { uint32_t B, H; } p{B, Qwen36Config::H};
        mm_enc_set_pipeline(ctx_, p_embed_mlx4);
        mm_argtable_set_addr(at_, 0, tok_ids_addr);
        mm_argtable_set_addr(at_, 1, W_.embed_tokens.w.gpu_addr);
        mm_argtable_set_addr(at_, 2, W_.embed_tokens.s.gpu_addr);
        mm_argtable_set_addr(at_, 3, W_.embed_tokens.b.gpu_addr);
        mm_argtable_set_addr(at_, 4, out_addr);
        mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &p, sizeof(p)));
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
        mm_enc_barrier(ctx_);
    }

    void enc_mm_scatter(uint32_t n_mm, uint32_t B) {
        if (n_mm == 0u) return;
        struct { uint32_t N_mm, H, B; } p{n_mm, Qwen36Config::H, B};
        mm_enc_set_pipeline(ctx_, p_mm_scatter);
        mm_argtable_set_addr(at_, 0, sc_mm_pos.gpu_addr);
        mm_argtable_set_addr(at_, 1, sc_mm_emb.gpu_addr);
        mm_argtable_set_addr(at_, 2, sc_h.gpu_addr);
        mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &p, sizeof(p)));
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, n_mm, 1, 1, 256, 1, 1);
        mm_enc_barrier(ctx_);
    }

    void enc_rmsnorm(uint64_t x_addr, uint64_t w_addr, uint64_t y_addr, uint32_t B, uint32_t D = Qwen36Config::H) {
        struct { uint32_t B, D; float eps; } p{B, D, Qwen36Config::RMS_EPS};
        mm_enc_set_pipeline(ctx_, p_rms_norm);
        mm_argtable_set_addr(at_, 0, x_addr);
        mm_argtable_set_addr(at_, 1, w_addr);
        mm_argtable_set_addr(at_, 2, y_addr);
        mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &p, sizeof(p)));
        mm_enc_set_argtable(ctx_, at_);
        uint32_t grid_x = (D == 2048u && B >= 256u) ? ((B + 3u) >> 2) : B;
        mm_enc_dispatch_tg(ctx_, grid_x, 1, 1, 256, 1, 1);
        mm_enc_barrier(ctx_);
    }

    static inline void neon_bf16_mul_vec(const uint16_t* a, const uint16_t* b, float* out, uint32_t n) {
        uint32_t i = 0;
        #if defined(__aarch64__)
        for (; i + 3u < n; i += 4u) {
            float32x4_t fa = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(a + i), 16));
            float32x4_t fb = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(b + i), 16));
            vst1q_f32(out + i, vmulq_f32(fa, fb));
        }
        #endif
        for (; i < n; ++i) out[i] = bf16_bits_to_f32(a[i]) * bf16_bits_to_f32(b[i]);
    }
    static inline float neon_f32_bf16_dot(const float* q, const uint16_t* b, uint32_t n) {
        uint32_t i = 0;
        float acc = 0.0f;
        #if defined(__aarch64__)
        float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
        for (; i + 7u < n; i += 8u) {
            float32x4_t b0 = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(b + i), 16));
            float32x4_t b1 = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(b + i + 4u), 16));
            s0 = vfmaq_f32(s0, vld1q_f32(q + i), b0);
            s1 = vfmaq_f32(s1, vld1q_f32(q + i + 4u), b1);
        }
        acc = vaddvq_f32(vaddq_f32(s0, s1));
        #endif
        for (; i < n; ++i) acc += q[i] * bf16_bits_to_f32(b[i]);
        return acc;
    }

    static inline void ensure_worker_qos() {
        static thread_local bool pinned = false;
        if (!pinned) { mm_set_qos_interactive(); pinned = true; }
    }

    void enc_bf16_linear(uint64_t X_addr, uint64_t W_addr, uint64_t aux_addr, uint64_t Y_addr,
                         uint32_t M, uint32_t N, uint32_t K, uint32_t flags, bool barrier = true) {
        if (M >= 5u && M <= 32u && N <= 1024u && K >= 1024u && (K % 64u == 0u)) {
            const uint32_t SK = (N <= 512u) ? 4u : 2u;
            struct { uint32_t M, N, K, sk; } skp{M, N, K, SK};
            mm_enc_set_pipeline(ctx_, (M <= 8u) ? p_bf16_nax_sk_m8 : p_bf16_nax_sk_m32);
            mm_argtable_set_addr(at_, 0, X_addr);
            mm_argtable_set_addr(at_, 1, W_addr);
            mm_argtable_set_addr(at_, 2, sc_sk_tmp.gpu_addr);
            mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &skp, sizeof(skp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (N + 15u) >> 4, SK, 1, 128, 1, 1);
            mm_enc_barrier(ctx_);

            struct { uint32_t total, sk, flags; } rp{M * N, SK, flags};
            mm_enc_set_pipeline(ctx_, p_splitk_reduce);
            mm_argtable_set_addr(at_, 0, sc_sk_tmp.gpu_addr);
            mm_argtable_set_addr(at_, 1, aux_addr ? aux_addr : Y_addr);
            mm_argtable_set_addr(at_, 2, Y_addr);
            mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &rp, sizeof(rp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_threads(ctx_, (rp.total + 3u) >> 2, 1, 1, 256, 1, 1);
            if (barrier) mm_enc_barrier(ctx_);
            return;
        }
        if (M <= 8) {
            struct { uint32_t B, N, K, flags; } p{M, N, K, flags};
            mm_enc_set_pipeline(ctx_, p_bf16_mb);
            mm_argtable_set_addr(at_, 0, X_addr);
            mm_argtable_set_addr(at_, 1, W_addr);
            mm_argtable_set_addr(at_, 2, aux_addr ? aux_addr : Y_addr);
            mm_argtable_set_addr(at_, 3, Y_addr);
            mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (N + 7u) >> 3, (M + 7u) >> 3, 1, 128, 1, 1);
        } else {
            struct { int32_t M, N, K; uint32_t flags; } p{(int32_t)M, (int32_t)N, (int32_t)K, flags};
            mm_enc_set_pipeline(ctx_, p_bf16_nax_m32);
            mm_argtable_set_addr(at_, 0, X_addr);
            mm_argtable_set_addr(at_, 1, W_addr);
            mm_argtable_set_addr(at_, 2, aux_addr ? aux_addr : Y_addr);
            mm_argtable_set_addr(at_, 3, Y_addr);
            mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (N + 63u) >> 6, (M + 31u) >> 5, 1, 128, 1, 1);
        }
        if (barrier) mm_enc_barrier(ctx_);
    }

    void enc_q4_linear(uint64_t X_addr, const Q4Linear& L, uint64_t aux_addr, uint64_t Y_addr,
                       uint32_t M, uint32_t flags, bool barrier = true) {
        if (M >= 5 && M <= 32 && L.N <= 4096u && L.K >= 4096u && (L.K % 128u == 0u)) {
            const uint32_t SK = (L.N <= 2048u) ? q4_sk_ : 4u;
            struct { uint32_t M, N, K, sk; } skp{M, L.N, L.K, SK};
            MMPipeline* psk = (M <= 8) ? p_q4_nax_sk_m8 : ((M <= 16) ? p_q4_nax_sk_m16 : p_q4_nax_sk_m32);
            mm_enc_set_pipeline(ctx_, psk);
            mm_argtable_set_addr(at_, 0, X_addr);
            mm_argtable_set_addr(at_, 1, L.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, L.s.gpu_addr);
            mm_argtable_set_addr(at_, 3, sc_sk_tmp.gpu_addr);
            mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &skp, sizeof(skp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (L.N + 31u) >> 5, SK, 1, 128, 1, 1);
            mm_enc_barrier(ctx_);

            struct { uint32_t total, sk, flags; } rp{M * L.N, SK, flags};
            mm_enc_set_pipeline(ctx_, p_splitk_reduce);
            mm_argtable_set_addr(at_, 0, sc_sk_tmp.gpu_addr);
            mm_argtable_set_addr(at_, 1, aux_addr ? aux_addr : Y_addr);
            mm_argtable_set_addr(at_, 2, Y_addr);
            mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &rp, sizeof(rp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_threads(ctx_, (rp.total + 3u) >> 2, 1, 1, 256, 1, 1);
            if (barrier) mm_enc_barrier(ctx_);
            return;
        }
        struct { uint32_t M, N, K, flags; } p{M, L.N, L.K, flags};
        mm_argtable_set_addr(at_, 0, X_addr);
        mm_argtable_set_addr(at_, 1, L.w.gpu_addr);
        mm_argtable_set_addr(at_, 2, L.s.gpu_addr);
        mm_argtable_set_addr(at_, 3, aux_addr ? aux_addr : Y_addr);
        mm_argtable_set_addr(at_, 4, Y_addr);
        mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &p, sizeof(p)));
        mm_enc_set_argtable(ctx_, at_);
        if (M <= 4) {
            mm_enc_set_pipeline(ctx_, p_q4_mb);
            mm_enc_dispatch_tg(ctx_, (L.N + 3u) >> 2, (M + 7u) >> 3, 1, 128, 1, 1);
        } else if (M <= 8) {
            mm_enc_set_pipeline(ctx_, p_q4_nax_m8);
            mm_enc_dispatch_tg(ctx_, (L.N + 31u) >> 5, 1, 1, 128, 1, 1);
        } else if (M <= 16) {
            mm_enc_set_pipeline(ctx_, p_q4_nax_m16);
            mm_enc_dispatch_tg(ctx_, (L.N + 31u) >> 5, 1, 1, 128, 1, 1);
        } else if (M <= 32) {
            mm_enc_set_pipeline(ctx_, p_q4_nax_m32);
            mm_enc_dispatch_tg(ctx_, (L.N + 31u) >> 5, 1, 1, 128, 1, 1);
        } else {
            mm_enc_set_pipeline(ctx_, p_q4_nax_m64);
            mm_enc_dispatch_tg(ctx_, (L.N + 31u) >> 5, (M + 63u) >> 6, 1, 128, 1, 1);
        }
        if (barrier) mm_enc_barrier(ctx_);
    }

    void enc_q4_gu_silu(uint64_t X_addr, const Q4Linear& wgu, const Q4Linear& wg, const Q4Linear& wu, uint64_t Y_addr, uint32_t M) {
        if (M >= 5 && M <= max_df_b_) {
            enc_q4_linear(X_addr, wgu, 0, sc_df_gu.gpu_addr, M, 1u, true);
            struct { uint32_t M, N; } sp{M, wg.N};
            mm_enc_set_pipeline(ctx_, p_silu_split_gu);
            mm_argtable_set_addr(at_, 0, sc_df_gu.gpu_addr);
            mm_argtable_set_addr(at_, 1, Y_addr);
            mm_argtable_set_addr(at_, 2, mm_push_constants(ctx_, &sp, sizeof(sp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_threads(ctx_, wg.N >> 2, M, 1, 64, 1, 1);
            mm_enc_barrier(ctx_);
        } else {
            struct { uint32_t M, N, K, flags; } p{M, wg.N, wg.K, 1u};
            mm_enc_set_pipeline(ctx_, p_q4_gu_mb);
            mm_argtable_set_addr(at_, 0, X_addr);
            mm_argtable_set_addr(at_, 1, wg.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, wg.s.gpu_addr);
            mm_argtable_set_addr(at_, 3, wu.w.gpu_addr);
            mm_argtable_set_addr(at_, 4, wu.s.gpu_addr);
            mm_argtable_set_addr(at_, 5, Y_addr);
            mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &p, sizeof(p)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (wg.N + 3u) >> 2, (M + 7u) >> 3, 1, 128, 1, 1);
            mm_enc_barrier(ctx_);
        }
    }

    void enc_linear(const MlxLinear& L, uint64_t X_addr, uint64_t aux_addr, uint64_t Y_addr,
                    uint32_t M, uint32_t flags, bool barrier = true) {
        uint32_t sk8_max = use_dense_m64_ ? 128u : 32u;
        if (L.bits == 8 && M >= 9u && M <= sk8_max && L.N <= 1024u && L.K >= 1024u && (L.K % 64u == 0u)) {
            const uint32_t SK = sk_val_;
            struct { uint32_t M, N, K, sk; } skp{M, L.N, L.K, SK};
            MMPipeline* psk = (M <= 8u) ? p_gemm_mlx8_sk_m8 : ((M <= 16u) ? p_gemm_mlx8_sk_m16 : ((M <= 32u) ? p_gemm_mlx8_sk_m32 : ((M <= 64u) ? p_gemm_mlx8_sk_m64 : p_gemm_mlx8_sk_m128)));
            mm_enc_set_pipeline(ctx_, psk);
            mm_argtable_set_addr(at_, 0, X_addr);
            mm_argtable_set_addr(at_, 1, L.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, L.s.gpu_addr);
            mm_argtable_set_addr(at_, 3, L.b.gpu_addr);
            mm_argtable_set_addr(at_, 4, sc_sk_tmp.gpu_addr);
            mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &skp, sizeof(skp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (L.N + 15u) >> 4, SK, 1, 128, 1, 1);
            mm_enc_barrier(ctx_);

            struct { uint32_t total, sk, flags; } rp{M * L.N, SK, flags};
            mm_enc_set_pipeline(ctx_, p_splitk_reduce);
            mm_argtable_set_addr(at_, 0, sc_sk_tmp.gpu_addr);
            mm_argtable_set_addr(at_, 1, aux_addr ? aux_addr : Y_addr);
            mm_argtable_set_addr(at_, 2, Y_addr);
            mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &rp, sizeof(rp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_threads(ctx_, (rp.total + 3u) >> 2, 1, 1, 256, 1, 1);
            if (barrier) mm_enc_barrier(ctx_);
            return;
        }
        uint32_t sk4_max = use_dense_m64_ ? ((L.N <= 2048u) ? 128u : 64u) : 32u;
        if (L.bits == 4 && M >= nax_m8_min_ && M <= sk4_max && (L.K % 128u == 0u) && L.N <= sk_nmax_ && L.K >= 2048u) {
            const uint32_t SK = (L.N <= 2048u) ? ((M <= 32u) ? sk_val_ : 4u) : ((M <= 32u) ? 4u : 2u);
            struct { uint32_t M, N, K, sk; } skp{M, L.N, L.K, SK};
            MMPipeline* psk = (M <= 8u) ? p_gemm_mlx4_sk_m8 : ((M <= 16u) ? p_gemm_mlx4_sk_m16 : ((M <= 32u) ? p_gemm_mlx4_sk_m32 : ((M <= 64u) ? p_gemm_mlx4_sk_m64 : p_gemm_mlx4_sk_m128)));
            mm_enc_set_pipeline(ctx_, psk);
            mm_argtable_set_addr(at_, 0, X_addr);
            mm_argtable_set_addr(at_, 1, L.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, L.s.gpu_addr);
            mm_argtable_set_addr(at_, 3, L.b.gpu_addr);
            mm_argtable_set_addr(at_, 4, sc_sk_tmp.gpu_addr);
            mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &skp, sizeof(skp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (L.N + 31u) >> 5, SK, 1, 128, 1, 1);
            mm_enc_barrier(ctx_);

            struct { uint32_t total, sk, flags; } rp{M * L.N, SK, flags};
            mm_enc_set_pipeline(ctx_, p_splitk_reduce);
            mm_argtable_set_addr(at_, 0, sc_sk_tmp.gpu_addr);
            mm_argtable_set_addr(at_, 1, aux_addr ? aux_addr : Y_addr);
            mm_argtable_set_addr(at_, 2, Y_addr);
            mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &rp, sizeof(rp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_threads(ctx_, (rp.total + 3u) >> 2, 1, 1, 256, 1, 1);
            if (barrier) mm_enc_barrier(ctx_);
            return;
        }

        struct { uint32_t M, N, K, flags; } p{M, L.N, L.K, flags};
        mm_argtable_set_addr(at_, 0, X_addr);
        mm_argtable_set_addr(at_, 1, L.w.gpu_addr);
        mm_argtable_set_addr(at_, 2, L.s.gpu_addr);
        mm_argtable_set_addr(at_, 3, L.b.gpu_addr);
        mm_argtable_set_addr(at_, 4, aux_addr ? aux_addr : Y_addr);
        mm_argtable_set_addr(at_, 5, Y_addr);
        mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &p, sizeof(p)));
        mm_enc_set_argtable(ctx_, at_);

        if (M == 1 && L.bits == 4 && (L.K % 512u == 0u)) {
            mm_enc_set_pipeline(ctx_, p_gemv_mlx4_b1);
            mm_enc_dispatch_tg(ctx_, (L.N + 15u) >> 4, 1, 1, 128, 1, 1);
        } else if (L.bits == 4 && M < nax_m8_min_ && M <= 4) {
            mm_enc_set_pipeline(ctx_, p_gemv_mlx4_2r);
            mm_enc_dispatch_tg(ctx_, (L.N + 7u) >> 3, 1, 1, 128, 1, 1);
        } else if (L.bits == 4 && M >= nax_m8_min_ && M <= (use_dense_m64_ ? 64u : 32u) && (L.K % 128u == 0u) && !(M > 16u && L.N >= 32768u)) {
            MMPipeline* pb = (M <= 8u) ? p_gemm_mlx4_bn32_m8 : ((M <= 16u) ? p_gemm_mlx4_bn32_m16 : ((M <= 32u) ? p_gemm_mlx4_bn32_m32 : p_gemm_mlx4_bn32_m64));
            mm_enc_set_pipeline(ctx_, pb);
            mm_enc_dispatch_tg(ctx_, (L.N + 31u) >> 5, 1, 1, 128, 1, 1);
        } else if (use_dense_m64_ && L.bits == 4 && M > 32u && M <= 256u && L.N < 32768u && (L.K % 128u == 0u)) {
            mm_enc_set_pipeline(ctx_, p_gemm_mlx4_bn32_m64);
            mm_enc_dispatch_tg(ctx_, (L.N + 31u) >> 5, (M + 63u) >> 6, 1, 128, 1, 1);
        } else if (use_dense_m64_ && L.bits == 4 && L.N >= 32768u && ((M > 32u && M <= 64u) || (M > 128u && M <= 192u))) {
            mm_enc_set_pipeline(ctx_, p_gemm_mlx4_m64);
            mm_enc_dispatch_tg(ctx_, (L.N + 63u) >> 6, (M + 63u) >> 6, 1, 128, 1, 1);
        } else if (use_dense_m64_ && L.bits == 4 && L.N >= 32768u && M > 64u && M <= 256u) {
            mm_enc_set_pipeline(ctx_, p_gemm_mlx4_m128_sb8);
            mm_enc_dispatch_tg(ctx_, (L.N + 63u) >> 6, (M + 127u) >> 7, 1, 256, 1, 1);
        } else if (M <= 8) {
            mm_enc_set_pipeline(ctx_, (L.bits == 8) ? p_gemv_mlx8 : p_gemv_mlx4);
            mm_enc_dispatch_tg(ctx_, (L.N + 3u) >> 2, (M + 7u) >> 3, 1, 128, 1, 1);
        } else if (L.bits == 8 && M >= 96) {
            mm_enc_set_pipeline(ctx_, p_gemm_mlx8_m128);
            mm_enc_dispatch_tg(ctx_, (L.N + 63u) >> 6, (M + 127u) >> 7, 1, 128, 1, 1);
        } else if (L.bits == 8) {
            mm_enc_set_pipeline(ctx_, p_gemm_mlx8_m32);
            mm_enc_dispatch_tg(ctx_, (L.N + 63u) >> 6, (M + 31u) >> 5, 1, 128, 1, 1);
        } else if (M >= 96u && (((L.N + 63u) >> 6) * ((M + 127u) >> 7) >= 80u)) {
            if (m128_mode_ == 6 && (L.K % 128u == 0u) && p_gemm_mlx4_m128_bk128_lds136) {
                mm_enc_set_pipeline(ctx_, p_gemm_mlx4_m128_bk128_lds136);
                mm_enc_dispatch_tg(ctx_, (L.N + 63u) >> 6, (M + 127u) >> 7, 1, 256, 1, 1);
            } else if (m128_mode_ == 5) {
                mm_enc_set_pipeline(ctx_, p_gemm_mlx4_m128_sb8);
                mm_enc_dispatch_tg(ctx_, (L.N + 63u) >> 6, (M + 127u) >> 7, 1, 256, 1, 1);
            } else if (m128_mode_ == 4 && (L.K % 128u == 0u)) {
                mm_enc_set_pipeline(ctx_, p_gemm_mlx4_m128_bk128_db);
                mm_enc_dispatch_tg(ctx_, (L.N + 63u) >> 6, (M + 127u) >> 7, 1, 256, 1, 1);
            } else if (m128_mode_ == 3 && (L.K % 128u == 0u)) {
                mm_enc_set_pipeline(ctx_, p_gemm_mlx4_m128_bk128_1b);
                mm_enc_dispatch_tg(ctx_, (L.N + 63u) >> 6, (M + 127u) >> 7, 1, 256, 1, 1);
            } else if (m128_mode_ == 2 && L.N >= 2048u) {
                mm_enc_set_pipeline(ctx_, p_gemm_mlx4_m128n128_8sg);
                mm_enc_dispatch_tg(ctx_, (L.N + 127u) >> 7, (M + 127u) >> 7, 1, 256, 1, 1);
            } else if (m128_mode_ >= 1) {
                mm_enc_set_pipeline(ctx_, p_gemm_mlx4_m128_8sg);
                mm_enc_dispatch_tg(ctx_, (L.N + 63u) >> 6, (M + 127u) >> 7, 1, 256, 1, 1);
            } else {
                mm_enc_set_pipeline(ctx_, p_gemm_mlx4_m128);
                mm_enc_dispatch_tg(ctx_, (L.N + 63u) >> 6, (M + 127u) >> 7, 1, 128, 1, 1);
            }
        } else {
            mm_enc_set_pipeline(ctx_, p_gemm_mlx4_m32);
            mm_enc_dispatch_tg(ctx_, (L.N + 63u) >> 6, (M + 31u) >> 5, 1, 128, 1, 1);
        }
        if (barrier) mm_enc_barrier(ctx_);
    }

    void enc_argmax(uint64_t logits_addr, uint32_t B) {
        struct { uint32_t B, V, blocks; } p{B, Qwen36Config::VOCAB_SIZE, ARGMAX_BLOCKS};
        uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
        mm_enc_set_pipeline(ctx_, p_argmax_s1);
        mm_argtable_set_addr(at_, 0, logits_addr);
        mm_argtable_set_addr(at_, 1, sc_blk_val.gpu_addr);
        mm_argtable_set_addr(at_, 2, sc_blk_idx.gpu_addr);
        mm_argtable_set_addr(at_, 3, pa);
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, ARGMAX_BLOCKS, B, 1, 256, 1, 1);
        mm_enc_barrier(ctx_);

        mm_enc_set_pipeline(ctx_, p_argmax_s2);
        mm_argtable_set_addr(at_, 0, sc_blk_val.gpu_addr);
        mm_argtable_set_addr(at_, 1, sc_blk_idx.gpu_addr);
        mm_argtable_set_addr(at_, 2, sc_argmax_out.gpu_addr);
        mm_argtable_set_addr(at_, 3, pa);
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
        mm_enc_barrier(ctx_);
    }

    void enc_topk(uint64_t logits_addr, uint32_t B, uint32_t K) {
        uint32_t chunks = (Qwen36Config::VOCAB_SIZE + 1023u) / 1024u;
        struct { uint32_t B, V, chunks, K; } p{B, Qwen36Config::VOCAB_SIZE, chunks, K};
        uint64_t pa = mm_push_constants(ctx_, &p, sizeof(p));
        mm_enc_set_pipeline(ctx_, p_topk_s1);
        mm_argtable_set_addr(at_, 0, logits_addr);
        mm_argtable_set_addr(at_, 1, sc_ver_topk_pv.gpu_addr);
        mm_argtable_set_addr(at_, 2, sc_ver_topk_pi.gpu_addr);
        mm_argtable_set_addr(at_, 3, pa);
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, chunks, B, 1, 256, 1, 1);
        mm_enc_barrier(ctx_);

        mm_enc_set_pipeline(ctx_, p_topk_s2);
        mm_argtable_set_addr(at_, 0, sc_ver_topk_pv.gpu_addr);
        mm_argtable_set_addr(at_, 1, sc_ver_topk_pi.gpu_addr);
        mm_argtable_set_addr(at_, 2, sc_ver_topk_val.gpu_addr);
        mm_argtable_set_addr(at_, 3, sc_ver_topk_id.gpu_addr);
        mm_argtable_set_addr(at_, 4, sc_argmax_out.gpu_addr);
        mm_argtable_set_addr(at_, 5, pa);
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
        mm_enc_barrier(ctx_);
    }

    void enc_moe_block(const MoeWeights& mw, uint64_t norm_addr, uint64_t h_addr, uint32_t B) {
        if (B >= 9u && B <= (use_dense_m64_ ? 64u : 32u) && mw.router_all.bits == 8 && mw.sh_gate_up.bits == 4 && sk_nmax_ >= 1024u) {
            // Overlap BOTH Split-K dispatches before ONE barrier, then BOTH reductions before ONE barrier!
            const uint32_t SK_r = sk_val_;
            const uint32_t SK_s = (B <= 32u) ? sk_val_ : 4u;
            uint64_t tmp_r = sc_sk_tmp.gpu_addr;
            uint64_t tmp_s = sc_sk_tmp.gpu_addr + (2ull << 20); // router_all max = 8*64*257*4 = 526 KB << 2 MB!
            {
                struct { uint32_t M, N, K, sk; } skp{B, mw.router_all.N, mw.router_all.K, SK_r};
                MMPipeline* psk = (B <= 8u) ? p_gemm_mlx8_sk_m8 : ((B <= 16u) ? p_gemm_mlx8_sk_m16 : ((B <= 32u) ? p_gemm_mlx8_sk_m32 : p_gemm_mlx8_sk_m64));
                mm_enc_set_pipeline(ctx_, psk);
                mm_argtable_set_addr(at_, 0, norm_addr);
                mm_argtable_set_addr(at_, 1, mw.router_all.w.gpu_addr);
                mm_argtable_set_addr(at_, 2, mw.router_all.s.gpu_addr);
                mm_argtable_set_addr(at_, 3, mw.router_all.b.gpu_addr);
                mm_argtable_set_addr(at_, 4, tmp_r);
                mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &skp, sizeof(skp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, (mw.router_all.N + 15u) >> 4, SK_r, 1, 128, 1, 1);
            }
            {
                struct { uint32_t M, N, K, sk; } skp{B, mw.sh_gate_up.N, mw.sh_gate_up.K, SK_s};
                MMPipeline* psk = (B <= 8u) ? p_gemm_mlx4_sk_m8 : ((B <= 16u) ? p_gemm_mlx4_sk_m16 : ((B <= 32u) ? p_gemm_mlx4_sk_m32 : p_gemm_mlx4_sk_m64));
                mm_enc_set_pipeline(ctx_, psk);
                mm_argtable_set_addr(at_, 0, norm_addr);
                mm_argtable_set_addr(at_, 1, mw.sh_gate_up.w.gpu_addr);
                mm_argtable_set_addr(at_, 2, mw.sh_gate_up.s.gpu_addr);
                mm_argtable_set_addr(at_, 3, mw.sh_gate_up.b.gpu_addr);
                mm_argtable_set_addr(at_, 4, tmp_s);
                mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &skp, sizeof(skp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, (mw.sh_gate_up.N + 31u) >> 5, SK_s, 1, 128, 1, 1);
            }
            mm_enc_barrier(ctx_);
            {
                struct { uint32_t total, sk, flags; } rp{B * mw.router_all.N, SK_r, 1u};
                mm_enc_set_pipeline(ctx_, p_splitk_reduce);
                mm_argtable_set_addr(at_, 0, tmp_r);
                mm_argtable_set_addr(at_, 1, sc_router_raw.gpu_addr);
                mm_argtable_set_addr(at_, 2, sc_router_raw.gpu_addr);
                mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &rp, sizeof(rp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_threads(ctx_, (rp.total + 3u) >> 2, 1, 1, 256, 1, 1);
            }
            {
                struct { uint32_t total, sk, flags; } rp{B * mw.sh_gate_up.N, SK_s, 1u};
                mm_enc_set_pipeline(ctx_, p_splitk_reduce);
                mm_argtable_set_addr(at_, 0, tmp_s);
                mm_argtable_set_addr(at_, 1, sc_sh_gu.gpu_addr);
                mm_argtable_set_addr(at_, 2, sc_sh_gu.gpu_addr);
                mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &rp, sizeof(rp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_threads(ctx_, (rp.total + 3u) >> 2, 1, 1, 256, 1, 1);
            }
            mm_enc_barrier(ctx_);
        } else {
            enc_linear(mw.router_all, norm_addr, 0, sc_router_raw.gpu_addr, B, 1u, false);
            enc_linear(mw.sh_gate_up, norm_addr, 0, sc_sh_gu.gpu_addr, B, 1u, true);
        }

        if (B == 1 || B > moe_dedup_max_) {
            struct { uint32_t R, stride_router; } rp{B, Qwen36Config::ROUTER_ALL_DIM};
            mm_enc_set_pipeline(ctx_, p_moe_router);
            mm_argtable_set_addr(at_, 0, sc_router_raw.gpu_addr);
            mm_argtable_set_addr(at_, 1, sc_sh_gu.gpu_addr);
            mm_argtable_set_addr(at_, 2, sc_moe_idx.gpu_addr);
            mm_argtable_set_addr(at_, 3, sc_moe_sc.gpu_addr);
            mm_argtable_set_addr(at_, 4, sc_sh_act.gpu_addr);
            mm_argtable_set_addr(at_, 5, sc_sh_gate.gpu_addr);
            mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &rp, sizeof(rp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }

        if (B == 1) {
            struct { uint32_t R, H, N, topk; } mp{1, Qwen36Config::H, Qwen36Config::MOE_INTER, Qwen36Config::TOP_K};
            uint64_t mpa = mm_push_constants(ctx_, &mp, sizeof(mp));
            mm_enc_set_pipeline(ctx_, p_moe_up_b1);
            mm_argtable_set_addr(at_, 0, norm_addr);
            mm_argtable_set_addr(at_, 1, mw.sw_gate.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, mw.sw_gate.s.gpu_addr);
            mm_argtable_set_addr(at_, 3, mw.sw_gate.b.gpu_addr);
            mm_argtable_set_addr(at_, 4, mw.sw_up.w.gpu_addr);
            mm_argtable_set_addr(at_, 5, mw.sw_up.s.gpu_addr);
            mm_argtable_set_addr(at_, 6, mw.sw_up.b.gpu_addr);
            mm_argtable_set_addr(at_, 7, sc_moe_idx.gpu_addr);
            mm_argtable_set_addr(at_, 8, sc_moe_act.gpu_addr);
            mm_argtable_set_addr(at_, 9, mpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, Qwen36Config::TOP_K * (Qwen36Config::MOE_INTER >> 3), 1, 1, 128, 1, 1);
            mm_enc_barrier(ctx_);

            mm_enc_set_pipeline(ctx_, p_moe_dn_b1);
            mm_argtable_set_addr(at_, 0, sc_moe_act.gpu_addr);
            mm_argtable_set_addr(at_, 1, mw.sw_down.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, mw.sw_down.s.gpu_addr);
            mm_argtable_set_addr(at_, 3, mw.sw_down.b.gpu_addr);
            mm_argtable_set_addr(at_, 4, sc_moe_idx.gpu_addr);
            mm_argtable_set_addr(at_, 5, sc_moe_sc.gpu_addr);
            mm_argtable_set_addr(at_, 6, sc_sh_act.gpu_addr);
            mm_argtable_set_addr(at_, 7, mw.sh_down.w.gpu_addr);
            mm_argtable_set_addr(at_, 8, mw.sh_down.s.gpu_addr);
            mm_argtable_set_addr(at_, 9, mw.sh_down.b.gpu_addr);
            mm_argtable_set_addr(at_, 10, sc_sh_gate.gpu_addr);
            mm_argtable_set_addr(at_, 11, h_addr);
            mm_argtable_set_addr(at_, 12, mpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, Qwen36Config::H >> 3, (B + 7u) >> 3, 1, 128, 1, 1);
            mm_enc_barrier(ctx_);
        } else if (B <= moe_dedup_max_) {
            struct { uint32_t R, stride_router, topk, up_t, dn_t; } rdp{B, Qwen36Config::ROUTER_ALL_DIM, Qwen36Config::TOP_K, Qwen36Config::MOE_INTER >> 3, Qwen36Config::H >> 4};
            mm_enc_set_pipeline(ctx_, p_moe_router_dedup);
            mm_argtable_set_addr(at_, 0, sc_router_raw.gpu_addr);
            mm_argtable_set_addr(at_, 1, sc_sh_gu.gpu_addr);
            mm_argtable_set_addr(at_, 2, sc_sh_act.gpu_addr);
            mm_argtable_set_addr(at_, 3, sc_sh_gate.gpu_addr);
            mm_argtable_set_addr(at_, 4, sc_u_exp.gpu_addr);
            mm_argtable_set_addr(at_, 5, sc_u_cnt.gpu_addr);
            mm_argtable_set_addr(at_, 6, sc_u_rows.gpu_addr);
            mm_argtable_set_addr(at_, 7, sc_u_slots.gpu_addr);
            mm_argtable_set_addr(at_, 8, sc_u_scores.gpu_addr);
            mm_argtable_set_addr(at_, 9, sc_ind_up.gpu_addr);
            mm_argtable_set_addr(at_, 10, sc_ind_dn.gpu_addr);
            mm_argtable_set_addr(at_, 11, sc_u_num.gpu_addr);
            mm_argtable_set_addr(at_, 12, mm_push_constants(ctx_, &rdp, sizeof(rdp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, 1, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);

            struct { uint32_t R, H, N, topk; } mp{B, Qwen36Config::H, Qwen36Config::MOE_INTER, Qwen36Config::TOP_K};
            uint64_t mpa = mm_push_constants(ctx_, &mp, sizeof(mp));

            mm_enc_set_pipeline(ctx_, p_moe_up_dedup);
            mm_argtable_set_addr(at_, 0, norm_addr);
            mm_argtable_set_addr(at_, 1, mw.sw_gate.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, mw.sw_gate.s.gpu_addr);
            mm_argtable_set_addr(at_, 3, mw.sw_gate.b.gpu_addr);
            mm_argtable_set_addr(at_, 4, mw.sw_up.w.gpu_addr);
            mm_argtable_set_addr(at_, 5, mw.sw_up.s.gpu_addr);
            mm_argtable_set_addr(at_, 6, mw.sw_up.b.gpu_addr);
            mm_argtable_set_addr(at_, 7, sc_u_exp.gpu_addr);
            mm_argtable_set_addr(at_, 8, sc_u_cnt.gpu_addr);
            mm_argtable_set_addr(at_, 9, sc_u_rows.gpu_addr);
            mm_argtable_set_addr(at_, 10, sc_u_slots.gpu_addr);
            mm_argtable_set_addr(at_, 11, sc_u_num.gpu_addr);
            mm_argtable_set_addr(at_, 12, sc_moe_act.gpu_addr);
            mm_argtable_set_addr(at_, 13, mpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg_indirect(ctx_, sc_ind_up.gpu_addr, 128, 1, 1);
            mm_enc_barrier(ctx_);

            mm_enc_set_pipeline(ctx_, p_moe_dn_dedup);
            mm_argtable_set_addr(at_, 0, sc_moe_act.gpu_addr);
            mm_argtable_set_addr(at_, 1, mw.sw_down.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, mw.sw_down.s.gpu_addr);
            mm_argtable_set_addr(at_, 3, mw.sw_down.b.gpu_addr);
            mm_argtable_set_addr(at_, 4, sc_u_exp.gpu_addr);
            mm_argtable_set_addr(at_, 5, sc_u_cnt.gpu_addr);
            mm_argtable_set_addr(at_, 6, sc_u_slots.gpu_addr);
            mm_argtable_set_addr(at_, 7, sc_u_scores.gpu_addr);
            mm_argtable_set_addr(at_, 8, sc_u_num.gpu_addr);
            mm_argtable_set_addr(at_, 9, sc_moe_y.gpu_addr);
            mm_argtable_set_addr(at_, 10, mpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg_indirect(ctx_, sc_ind_dn.gpu_addr, 128, 1, 1);
            mm_enc_barrier(ctx_);

            mm_enc_set_pipeline(ctx_, p_moe_comb_sh);
            mm_argtable_set_addr(at_, 0, sc_moe_y.gpu_addr);
            mm_argtable_set_addr(at_, 1, sc_sh_act.gpu_addr);
            mm_argtable_set_addr(at_, 2, mw.sh_down.w.gpu_addr);
            mm_argtable_set_addr(at_, 3, mw.sh_down.s.gpu_addr);
            mm_argtable_set_addr(at_, 4, mw.sh_down.b.gpu_addr);
            mm_argtable_set_addr(at_, 5, sc_sh_gate.gpu_addr);
            mm_argtable_set_addr(at_, 6, h_addr);
            mm_argtable_set_addr(at_, 7, mpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, Qwen36Config::H >> 3, (B + 7u) >> 3, 1, 128, 1, 1);
            mm_enc_barrier(ctx_);
        } else {
            struct { uint32_t R, topk; } sp{B, Qwen36Config::TOP_K};
            mm_enc_set_pipeline(ctx_, p_moe_pf_sort);
            mm_argtable_set_addr(at_, 0, sc_moe_idx.gpu_addr);
            mm_argtable_set_addr(at_, 1, sc_sorted_tok.gpu_addr);
            mm_argtable_set_addr(at_, 2, sc_inv_pos.gpu_addr);
            mm_argtable_set_addr(at_, 3, sc_tile_exp.gpu_addr);
            mm_argtable_set_addr(at_, 4, sc_tile_m0.gpu_addr);
            mm_argtable_set_addr(at_, 5, sc_tile_mc.gpu_addr);
            mm_argtable_set_addr(at_, 6, sc_ind_up.gpu_addr);
            mm_argtable_set_addr(at_, 7, sc_ind_dn.gpu_addr);
            mm_argtable_set_addr(at_, 8, mm_push_constants(ctx_, &sp, sizeof(sp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, 1, 1, 1, 256, 1, 1);

            enc_linear(mw.sh_down, sc_sh_act.gpu_addr, 0, sc_sh_out.gpu_addr, B, 1u, true);

            uint32_t total_gath = B * Qwen36Config::TOP_K;
            mm_enc_set_pipeline(ctx_, p_moe_pf_gather);
            mm_argtable_set_addr(at_, 0, norm_addr);
            mm_argtable_set_addr(at_, 1, sc_sorted_tok.gpu_addr);
            mm_argtable_set_addr(at_, 2, sc_x_packed.gpu_addr);
            mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &total_gath, sizeof(total_gath)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (total_gath + 3u) >> 2, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);

            // Move 37 R9: 16KB BK=64 8-SG BM=8/16/32/64/128 for B <= 512 (97.3% DRAM roofline at B=128!), 32KB BK=128 uint4 for B > 512
            mm_enc_set_pipeline(ctx_, (B <= 512u) ? p_moe_pf_up_small : p_moe_pf_up_nax);
            mm_argtable_set_addr(at_, 0, sc_x_packed.gpu_addr);
            mm_argtable_set_addr(at_, 1, mw.sw_gate.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, mw.sw_gate.s.gpu_addr);
            mm_argtable_set_addr(at_, 3, mw.sw_gate.b.gpu_addr);
            mm_argtable_set_addr(at_, 4, mw.sw_up.w.gpu_addr);
            mm_argtable_set_addr(at_, 5, mw.sw_up.s.gpu_addr);
            mm_argtable_set_addr(at_, 6, mw.sw_up.b.gpu_addr);
            mm_argtable_set_addr(at_, 7, sc_tile_exp.gpu_addr);
            mm_argtable_set_addr(at_, 8, sc_tile_m0.gpu_addr);
            mm_argtable_set_addr(at_, 9, sc_tile_mc.gpu_addr);
            mm_argtable_set_addr(at_, 10, sc_moe_act.gpu_addr);
            mm_argtable_set_addr(at_, 11, sc_moe_y.gpu_addr); // act_up aliased onto sc_moe_y!
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg_indirect(ctx_, sc_ind_up.gpu_addr, 256, 1, 1);
            mm_enc_barrier(ctx_);

            mm_enc_set_pipeline(ctx_, p_moe_pf_swiglu);
            mm_argtable_set_addr(at_, 0, sc_moe_act.gpu_addr);
            mm_argtable_set_addr(at_, 1, sc_moe_y.gpu_addr);
            mm_argtable_set_addr(at_, 2, mm_push_constants(ctx_, &total_gath, sizeof(total_gath)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (total_gath + 3u) >> 2, 1, 1, 128, 1, 1);
            mm_enc_barrier(ctx_);

            mm_enc_set_pipeline(ctx_, (B <= 512u) ? p_moe_pf_dn_small : p_moe_pf_dn_nax);
            mm_argtable_set_addr(at_, 0, sc_moe_act.gpu_addr);
            mm_argtable_set_addr(at_, 1, mw.sw_down.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, mw.sw_down.s.gpu_addr);
            mm_argtable_set_addr(at_, 3, mw.sw_down.b.gpu_addr);
            mm_argtable_set_addr(at_, 4, sc_tile_exp.gpu_addr);
            mm_argtable_set_addr(at_, 5, sc_tile_m0.gpu_addr);
            mm_argtable_set_addr(at_, 6, sc_tile_mc.gpu_addr);
            mm_argtable_set_addr(at_, 7, sc_moe_y.gpu_addr);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg_indirect(ctx_, sc_ind_dn.gpu_addr, 256, 1, 1);
            mm_enc_barrier(ctx_);

            mm_enc_set_pipeline(ctx_, p_moe_pf_combine);
            mm_argtable_set_addr(at_, 0, sc_moe_y.gpu_addr);
            mm_argtable_set_addr(at_, 1, sc_inv_pos.gpu_addr);
            mm_argtable_set_addr(at_, 2, sc_moe_sc.gpu_addr);
            mm_argtable_set_addr(at_, 3, sc_sh_out.gpu_addr);
            mm_argtable_set_addr(at_, 4, sc_sh_gate.gpu_addr);
            mm_argtable_set_addr(at_, 5, h_addr);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }
    }

    void enc_fa_layer(const FullAttnWeights& fa, const Slice& k_cache, const Slice& v_cache,
                      uint64_t norm_addr, uint64_t h_addr, uint32_t B,
                      bool is_prefill, uint32_t start_pos, uint32_t slot,
                      uint64_t pos_ids_override = 0, uint64_t slot_ids_override = 0,
                      uint32_t tree_base_pos = 0u, uint32_t tree_mask_lo = 0u, uint32_t tree_mask_hi = 0u,
                      uint64_t pos_3d_addr = 0ull) {
        enc_linear(fa.qkv_proj, norm_addr, 0, sc_qkvzba.gpu_addr, B, 1u, true);

        {
            uint32_t q_mode = !is_prefill ? 0u : (fa_pf_mode_ > 0 ? 2u : 1u);
            struct {
                uint32_t B, q_heads, kv_heads, head_dim, qkv_dim, kv_pool_tokens, q_head_major, tree_base_pos;
                float rope_theta, eps;
                uint32_t _pad0, _pad1;
                uint32_t slot_kv_base[MAX_SLOTS_CAP];
                int32_t  slot_rope_delta[MAX_SLOTS_CAP];
            } fp{};
            fp.B              = B;
            fp.q_heads        = Qwen36Config::FA_Q_HEADS;
            fp.kv_heads       = Qwen36Config::FA_KV_HEADS;
            fp.head_dim       = Qwen36Config::FA_HEAD_DIM;
            fp.qkv_dim        = Qwen36Config::FA_QKV_DIM;
            fp.kv_pool_tokens = kv_pool_tokens_;
            fp.q_head_major   = q_mode;
            fp.tree_base_pos  = tree_base_pos;
            fp.rope_theta     = Qwen36Config::ROPE_THETA;
            fp.eps            = Qwen36Config::RMS_EPS;
            std::memcpy(fp.slot_kv_base, slot_kv_base_, sizeof(fp.slot_kv_base));
            std::memcpy(fp.slot_rope_delta, slot_rope_delta_, sizeof(fp.slot_rope_delta));

            mm_enc_set_pipeline(ctx_, pos_3d_addr ? p_fa_prep_mrope : p_fa_prep);
            mm_argtable_set_addr(at_, 0, sc_qkvzba.gpu_addr);
            mm_argtable_set_addr(at_, 1, fa.q_norm.gpu_addr);
            mm_argtable_set_addr(at_, 2, fa.k_norm.gpu_addr);
            mm_argtable_set_addr(at_, 3, slot_ids_override ? slot_ids_override : sc_slot_ids.gpu_addr);
            mm_argtable_set_addr(at_, 4, pos_ids_override ? pos_ids_override : sc_pos_ids.gpu_addr);
            mm_argtable_set_addr(at_, 5, sc_fa_q.gpu_addr);
            mm_argtable_set_addr(at_, 6, sc_fa_gate.gpu_addr);
            mm_argtable_set_addr(at_, 7, k_cache.gpu_addr);
            mm_argtable_set_addr(at_, 8, v_cache.gpu_addr);
            mm_argtable_set_addr(at_, 9, mm_push_constants(ctx_, &fp, sizeof(fp)));
            if (pos_3d_addr) mm_argtable_set_addr(at_, 10, pos_3d_addr);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, Qwen36Config::FA_Q_HEADS + Qwen36Config::FA_KV_HEADS, B, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }

        {
            struct {
                uint32_t B, start_pos, slot, q_heads, kv_heads, kv_pool_tokens, kv_base;
                float scale;
                uint32_t tree_base_pos, tree_mask_lo, tree_mask_hi, _pad0;
                uint32_t slot_kv_base[MAX_SLOTS_CAP];
            } ap{};
            ap.B              = B;
            ap.start_pos      = start_pos;
            ap.slot           = slot;
            ap.q_heads        = Qwen36Config::FA_Q_HEADS;
            ap.kv_heads       = Qwen36Config::FA_KV_HEADS;
            ap.kv_pool_tokens = kv_pool_tokens_;
            ap.kv_base        = (slot < MAX_SLOTS_CAP) ? slot_kv_base_[slot] : 0u;
            ap.scale          = 0.0625f;
            ap.tree_base_pos  = tree_base_pos;
            ap.tree_mask_lo   = tree_mask_lo;
            ap.tree_mask_hi   = tree_mask_hi;
            std::memcpy(ap.slot_kv_base, slot_kv_base_, sizeof(ap.slot_kv_base));
            if (is_prefill) {
                if (fa_pf_mode_ == 4) {
                    mm_enc_set_pipeline(ctx_, p_fa_pf_gqa32_bk128_8sg);
                    mm_argtable_set_addr(at_, 0, sc_fa_q.gpu_addr);
                    mm_argtable_set_addr(at_, 1, sc_fa_gate.gpu_addr);
                    mm_argtable_set_addr(at_, 2, k_cache.gpu_addr);
                    mm_argtable_set_addr(at_, 3, v_cache.gpu_addr);
                    mm_argtable_set_addr(at_, 4, sc_attn_out.gpu_addr);
                    mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &ap, sizeof(ap)));
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, Qwen36Config::FA_KV_HEADS, (B + 3u) >> 2, 1, 256, 1, 1);
                } else if (fa_pf_mode_ == 5 || fa_pf_mode_ == 3) {
                    mm_enc_set_pipeline(ctx_, (fa_pf_mode_ == 5) ? p_fa_pf_gqa32_bk128_2b : p_fa_pf_gqa32_bk128);
                    mm_argtable_set_addr(at_, 0, sc_fa_q.gpu_addr);
                    mm_argtable_set_addr(at_, 1, sc_fa_gate.gpu_addr);
                    mm_argtable_set_addr(at_, 2, k_cache.gpu_addr);
                    mm_argtable_set_addr(at_, 3, v_cache.gpu_addr);
                    mm_argtable_set_addr(at_, 4, sc_attn_out.gpu_addr);
                    mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &ap, sizeof(ap)));
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, Qwen36Config::FA_KV_HEADS, (B + 3u) >> 2, 1, 128, 1, 1);
                } else if (fa_pf_mode_ == 2) {
                    mm_enc_set_pipeline(ctx_, p_fa_pf_gqa32_bk64);
                    mm_argtable_set_addr(at_, 0, sc_fa_q.gpu_addr);
                    mm_argtable_set_addr(at_, 1, sc_fa_gate.gpu_addr);
                    mm_argtable_set_addr(at_, 2, k_cache.gpu_addr);
                    mm_argtable_set_addr(at_, 3, v_cache.gpu_addr);
                    mm_argtable_set_addr(at_, 4, sc_attn_out.gpu_addr);
                    mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &ap, sizeof(ap)));
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, Qwen36Config::FA_KV_HEADS, (B + 3u) >> 2, 1, 128, 1, 1);
                } else if (fa_pf_mode_ == 1) {
                    mm_enc_set_pipeline(ctx_, p_fa_pf_nax_q64);
                    mm_argtable_set_addr(at_, 0, sc_fa_q.gpu_addr);
                    mm_argtable_set_addr(at_, 1, sc_fa_gate.gpu_addr);
                    mm_argtable_set_addr(at_, 2, k_cache.gpu_addr);
                    mm_argtable_set_addr(at_, 3, v_cache.gpu_addr);
                    mm_argtable_set_addr(at_, 4, sc_attn_out.gpu_addr);
                    mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &ap, sizeof(ap)));
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, Qwen36Config::FA_KV_HEADS, (B + 7u) >> 3, 1, 256, 1, 1);
                } else {
                    mm_enc_set_pipeline(ctx_, p_fa_pf_nax);
                    mm_argtable_set_addr(at_, 0, sc_fa_q.gpu_addr);
                    mm_argtable_set_addr(at_, 1, sc_fa_gate.gpu_addr);
                    mm_argtable_set_addr(at_, 2, k_cache.gpu_addr);
                    mm_argtable_set_addr(at_, 3, v_cache.gpu_addr);
                    mm_argtable_set_addr(at_, 4, sc_attn_out.gpu_addr);
                    mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &ap, sizeof(ap)));
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, Qwen36Config::FA_Q_HEADS, (B + 31u) >> 5, 1, 128, 1, 1);
                }
            } else {
                mm_enc_set_pipeline(ctx_, p_fa_dec);
                mm_argtable_set_addr(at_, 0, sc_fa_q.gpu_addr);
                mm_argtable_set_addr(at_, 1, sc_fa_gate.gpu_addr);
                mm_argtable_set_addr(at_, 2, k_cache.gpu_addr);
                mm_argtable_set_addr(at_, 3, v_cache.gpu_addr);
                mm_argtable_set_addr(at_, 4, slot_ids_override ? slot_ids_override : sc_slot_ids.gpu_addr);
                mm_argtable_set_addr(at_, 5, pos_ids_override ? pos_ids_override : sc_pos_ids.gpu_addr);
                mm_argtable_set_addr(at_, 6, sc_attn_out.gpu_addr);
                mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &ap, sizeof(ap)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, Qwen36Config::FA_Q_HEADS, B, 1, 256, 1, 1);
            }
            mm_enc_barrier(ctx_);
        }

        enc_linear(fa.o_proj, sc_attn_out.gpu_addr, h_addr, h_addr, B, 3u, true);
    }

    void enc_forward_40layers(
        uint32_t B, uint32_t toks_per_slot, uint32_t slot, uint32_t start_pos,
        bool is_prefill, uint32_t in_buf_mask, uint32_t out_buf_mask,
        bool save_ver_gdn, bool capture_df_taps, bool compute_logits, uint32_t logits_row_off, uint32_t logits_B,
        uint32_t tree_base_pos = 0u, uint32_t tree_mask_lo = 0u, uint32_t tree_mask_hi = 0u,
        uint32_t fork_depth = 0u, uint32_t b1_start = 0u,
        uint32_t df_cap_src_off = 0u, uint32_t df_cap_dst_off = 0u, uint32_t df_cap_cnt = 0u,
        uint32_t topk_req = 0u, uint32_t gdn_snap_pos = 0u,
        uint32_t hetero_n_streams = 0u, uint64_t hetero_segs_addr = 0ull,
        uint32_t mm_scatter_cnt = 0u, uint64_t pos_3d_addr = 0ull
    ) {
        enc_embed(sc_tok_ids.gpu_addr, sc_h.gpu_addr, B);
        if (mm_scatter_cnt > 0u) enc_mm_scatter(mm_scatter_cnt, B);

        for (uint32_t l = 0; l < Qwen36Config::NUM_LAYERS; ++l) {
            const auto& lw = W_.layers[l];
            enc_rmsnorm(sc_h.gpu_addr, lw.attn_norm.gpu_addr, sc_norm.gpu_addr, B);

            if (!lw.is_full) {
                int gi = Qwen36Config::gdn_idx((int)l);
                enc_linear(lw.gdn.in_proj_all, sc_norm.gpu_addr, 0, sc_qkvzba.gpu_addr, B, 1u, true);

                const bool is_hetero = (hetero_n_streams > 0u && hetero_segs_addr != 0ull);
                const uint32_t gdn_num_streams = is_hetero ? hetero_n_streams : (B / toks_per_slot);
                struct {
                    uint32_t B, toks_per_slot, slot, row_off, in_buf_mask, out_buf_mask, max_slots;
                    uint32_t conv_dim, stride_all, conv_stride, ssm_stride;
                    float eps;
                    uint32_t fork_depth, b1_start, row_map_lo, row_map_hi;
                } gp{B, is_hetero ? 0u : toks_per_slot, slot, 0u, in_buf_mask, out_buf_mask, max_slots_,
                     Qwen36Config::GDN_CONV_DIM, Qwen36Config::GDN_IN_ALL_DIM,
                     3u * Qwen36Config::GDN_CONV_DIM, Qwen36Config::GDN_V_HEADS * 128u * 128u,
                     Qwen36Config::RMS_EPS, (is_prefill ? gdn_snap_pos : fork_depth), is_hetero ? 0u : b1_start,
                     is_hetero ? (uint32_t)(hetero_segs_addr & 0xFFFFFFFFull) : 0u,
                     is_hetero ? (uint32_t)(hetero_segs_addr >> 32) : 0u};
                uint64_t gpa = mm_push_constants(ctx_, &gp, sizeof(gp));

                uint64_t q_addr  = save_ver_gdn ? ver_gdn_q[gi].gpu_addr  : sc_gdn_q.gpu_addr;
                uint64_t k_addr  = save_ver_gdn ? ver_gdn_k[gi].gpu_addr  : sc_gdn_k.gpu_addr;
                uint64_t v_addr  = save_ver_gdn ? ver_gdn_v[gi].gpu_addr  : sc_gdn_v.gpu_addr;
                uint64_t gb_addr = save_ver_gdn ? ver_gdn_gb[gi].gpu_addr : sc_gdn_gb.gpu_addr;

                bool use_par_conv = (is_prefill && B >= 32u && toks_per_slot == B && !save_ver_gdn);
                if (use_par_conv) {
                    mm_enc_set_pipeline(ctx_, p_gdn_conv_pf);
                    mm_argtable_set_addr(at_, 0, sc_qkvzba.gpu_addr);
                    mm_argtable_set_addr(at_, 1, gdn_conv[gi].gpu_addr);
                    mm_argtable_set_addr(at_, 2, lw.gdn.conv_w.gpu_addr);
                    mm_argtable_set_addr(at_, 3, q_addr);
                    mm_argtable_set_addr(at_, 4, k_addr);
                    mm_argtable_set_addr(at_, 5, v_addr);
                    mm_argtable_set_addr(at_, 6, gpa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, 16, (B + 31u) >> 5, 1, 128, 1, 1);
                } else {
                    mm_enc_set_pipeline(ctx_, p_gdn_conv);
                    mm_argtable_set_addr(at_, 0, sc_qkvzba.gpu_addr);
                    mm_argtable_set_addr(at_, 1, gdn_conv[gi].gpu_addr);
                    mm_argtable_set_addr(at_, 2, gdn_conv[gi].gpu_addr);
                    mm_argtable_set_addr(at_, 3, lw.gdn.conv_w.gpu_addr);
                    mm_argtable_set_addr(at_, 4, sc_slot_ids.gpu_addr);
                    mm_argtable_set_addr(at_, 5, q_addr);
                    mm_argtable_set_addr(at_, 6, k_addr);
                    mm_argtable_set_addr(at_, 7, v_addr);
                    mm_argtable_set_addr(at_, 8, save_ver_gdn ? ver_gdn_x[gi].gpu_addr : 0ull);
                    mm_argtable_set_addr(at_, 9, gpa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, 64, gdn_num_streams, 1, 128, 1, 1);
                }

                mm_enc_set_pipeline(ctx_, p_gdn_gb);
                mm_argtable_set_addr(at_, 0, sc_qkvzba.gpu_addr);
                mm_argtable_set_addr(at_, 1, lw.gdn.A_log.gpu_addr);
                mm_argtable_set_addr(at_, 2, lw.gdn.dt_bias.gpu_addr);
                mm_argtable_set_addr(at_, 3, gb_addr);
                mm_argtable_set_addr(at_, 4, gpa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, (B >= 64u) ? ((B + 7u) >> 3) : B, 1, 1, 32, 1, 1);
                mm_enc_barrier(ctx_);

                if (use_par_conv) {
                    mm_enc_set_pipeline(ctx_, p_gdn_conv_tail);
                    mm_argtable_set_addr(at_, 0, sc_qkvzba.gpu_addr);
                    mm_argtable_set_addr(at_, 1, gdn_conv[gi].gpu_addr);
                    mm_argtable_set_addr(at_, 2, gpa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, 64, 1, 1, 128, 1, 1);
                }

                if (is_prefill && B >= 64u && toks_per_slot == B && !save_ver_gdn) {
                    bool c64 = (use_wy_c64_ && B >= 128u);
                    uint32_t nc = c64 ? ((B + 63u) >> 6) : ((B + 31u) >> 5);
                    struct { uint32_t B, nc, slot, im, om, ms, ss, snap_chunk; } wyp{
                        B, nc, slot, in_buf_mask, out_buf_mask, max_slots_, Qwen36Config::GDN_V_HEADS * 128u * 128u,
                        (c64 ? 0u : (gdn_snap_pos >> 5))};
                    uint64_t wypa = mm_push_constants(ctx_, &wyp, sizeof(wyp));
                    uint64_t wy_seg = (uint64_t)MAX_CHUNK * Qwen36Config::GDN_V_HEADS * 128ull * 2ull; // 128 MiB at MAX_CHUNK=16384
                    uint64_t wy_w  = sc_x_packed.gpu_addr;
                    uint64_t wy_u  = sc_x_packed.gpu_addr + wy_seg;
                    uint64_t wy_qs = sc_x_packed.gpu_addr + 2ull * wy_seg;
                    uint64_t wy_ks = sc_x_packed.gpu_addr + 3ull * wy_seg;
                    uint64_t wy_p  = sc_moe_y.gpu_addr;
                    uint64_t wy_ge = sc_moe_y.gpu_addr + (64ull << 20);

                    mm_enc_set_pipeline(ctx_, c64 ? p_gdn_wy_s1_c64 : p_gdn_wy_s1);
                    mm_argtable_set_addr(at_, 0, q_addr);
                    mm_argtable_set_addr(at_, 1, k_addr);
                    mm_argtable_set_addr(at_, 2, v_addr);
                    mm_argtable_set_addr(at_, 3, gb_addr);
                    mm_argtable_set_addr(at_, 4, wy_w);
                    mm_argtable_set_addr(at_, 5, wy_u);
                    mm_argtable_set_addr(at_, 6, wy_qs);
                    mm_argtable_set_addr(at_, 7, wy_ks);
                    mm_argtable_set_addr(at_, 8, wy_p);
                    mm_argtable_set_addr(at_, 9, wy_ge);
                    mm_argtable_set_addr(at_, 10, wypa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, Qwen36Config::GDN_V_HEADS, nc, 1, 128, 1, 1);
                    mm_enc_barrier(ctx_);

                    bool dv64 = (!c64 && use_wy_dv64_ && p_gdn_wy_s2_dv64 != nullptr);
                    mm_enc_set_pipeline(ctx_, c64 ? p_gdn_wy_s2_c64 : (dv64 ? p_gdn_wy_s2_dv64 : p_gdn_wy_s2));
                    mm_argtable_set_addr(at_, 0, wy_w);
                    mm_argtable_set_addr(at_, 1, wy_u);
                    mm_argtable_set_addr(at_, 2, wy_qs);
                    mm_argtable_set_addr(at_, 3, wy_ks);
                    mm_argtable_set_addr(at_, 4, wy_p);
                    mm_argtable_set_addr(at_, 5, wy_ge);
                    mm_argtable_set_addr(at_, 6, gdn_ssm[gi].gpu_addr);
                    mm_argtable_set_addr(at_, 7, gdn_ssm[gi].gpu_addr);
                    mm_argtable_set_addr(at_, 8, sc_gdn_y.gpu_addr);
                    mm_argtable_set_addr(at_, 9, wypa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, Qwen36Config::GDN_V_HEADS, dv64 ? 2u : 4u, 1, dv64 ? 256u : 128u, 1, 1);
                    mm_enc_barrier(ctx_);
                } else {
                    bool use_4dv = ((toks_per_slot >= 6u || B >= 16u) && b1_start == 0u);
                    mm_enc_set_pipeline(ctx_, use_4dv ? p_gdn_rec_4dv : p_gdn_rec);
                    mm_argtable_set_addr(at_, 0, q_addr);
                    mm_argtable_set_addr(at_, 1, k_addr);
                    mm_argtable_set_addr(at_, 2, v_addr);
                    mm_argtable_set_addr(at_, 3, gb_addr);
                    mm_argtable_set_addr(at_, 4, gdn_ssm[gi].gpu_addr);
                    mm_argtable_set_addr(at_, 5, gdn_ssm[gi].gpu_addr);
                    mm_argtable_set_addr(at_, 6, sc_slot_ids.gpu_addr);
                    mm_argtable_set_addr(at_, 7, sc_gdn_y.gpu_addr);
                    mm_argtable_set_addr(at_, 8, gpa);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, Qwen36Config::GDN_V_HEADS, use_4dv ? 8u : 32u, gdn_num_streams, 128, 1, 1);
                    mm_enc_barrier(ctx_);
                }

                mm_enc_set_pipeline(ctx_, p_gdn_ng);
                mm_argtable_set_addr(at_, 0, sc_gdn_y.gpu_addr);
                mm_argtable_set_addr(at_, 1, sc_qkvzba.gpu_addr);
                mm_argtable_set_addr(at_, 2, lw.gdn.norm_w.gpu_addr);
                mm_argtable_set_addr(at_, 3, sc_attn_out.gpu_addr);
                mm_argtable_set_addr(at_, 4, gpa);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, Qwen36Config::GDN_V_HEADS >> 2, B, 1, 128, 1, 1);
                mm_enc_barrier(ctx_);

                enc_linear(lw.gdn.out_proj, sc_attn_out.gpu_addr, sc_h.gpu_addr, sc_h.gpu_addr, B, 3u, true);
            } else {
                int fi = Qwen36Config::fa_idx((int)l);
                enc_fa_layer(lw.fa, kv_fa_k[fi], kv_fa_v[fi], sc_norm.gpu_addr, sc_h.gpu_addr, B,
                             is_prefill, start_pos, slot, 0, 0, tree_base_pos, tree_mask_lo, tree_mask_hi, pos_3d_addr);
            }

            enc_rmsnorm(sc_h.gpu_addr, lw.ffn_norm.gpu_addr, sc_norm.gpu_addr, B);
            enc_moe_block(lw.moe, sc_norm.gpu_addr, sc_h.gpu_addr, B);

            if (capture_df_taps && W_.dflash.loaded) {
                uint32_t cap_n = df_cap_cnt ? df_cap_cnt : B;
                for (uint32_t t = 0; t < Qwen36Config::DF_NUM_TAPS; ++t) {
                    if (Qwen36Config::DF_TAPS[t] == (int)l) {
                        mm_enc_copy_buf(ctx_, sc_h.buf, sc_h.offset + (size_t)df_cap_src_off * Qwen36Config::H * 2ull,
                                        sc_df_cap_h[t].buf, sc_df_cap_h[t].offset + (size_t)df_cap_dst_off * Qwen36Config::H * 2ull,
                                        (size_t)cap_n * Qwen36Config::H * 2ull);
                        mm_enc_barrier(ctx_);
                    }
                }
            }
        }

        if (compute_logits) {
            uint64_t h_off = sc_h.gpu_addr + (uint64_t)logits_row_off * Qwen36Config::H * 2ull;
            enc_rmsnorm(h_off, W_.final_norm.gpu_addr, sc_norm.gpu_addr, logits_B);
            enc_linear(W_.lm_head, sc_norm.gpu_addr, 0, sc_logits.gpu_addr, logits_B, 0u, true);
            if (topk_req >= 1u && topk_req <= 64u) {
                enc_topk(sc_logits.gpu_addr, logits_B, topk_req);
                last_topk_k_ = topk_req;
            } else {
                enc_argmax(sc_logits.gpu_addr, logits_B);
                last_topk_k_ = 0u;
            }
        }
    }

    struct PrefillSeg { uint32_t slot, row_off, len; };

    void enc_forward_40layers_batched(
        const PrefillSeg* segs, uint32_t n_segs, uint32_t B_tot,
        bool capture_df_taps, uint32_t topk_req, bool need_argmax
    ) {
        enc_embed(sc_tok_ids.gpu_addr, sc_h.gpu_addr, B_tot);

        for (uint32_t l = 0; l < Qwen36Config::NUM_LAYERS; ++l) {
            const auto& lw = W_.layers[l];
            enc_rmsnorm(sc_h.gpu_addr, lw.attn_norm.gpu_addr, sc_norm.gpu_addr, B_tot);

            if (!lw.is_full) {
                int gi = Qwen36Config::gdn_idx((int)l);
                enc_linear(lw.gdn.in_proj_all, sc_norm.gpu_addr, 0, sc_qkvzba.gpu_addr, B_tot, 1u, true);

                struct GdnP {
                    uint32_t B, toks_per_slot, slot, row_off, in_buf_mask, out_buf_mask, max_slots;
                    uint32_t conv_dim, stride_all, conv_stride, ssm_stride;
                    float eps;
                    uint32_t fork_depth, b1_start, row_map_lo, row_map_hi;
                };
                GdnP gp_all{B_tot, B_tot, 0u, 0u, 0u, 0u, max_slots_,
                            Qwen36Config::GDN_CONV_DIM, Qwen36Config::GDN_IN_ALL_DIM,
                            3u * Qwen36Config::GDN_CONV_DIM, Qwen36Config::GDN_V_HEADS * 128u * 128u,
                            Qwen36Config::RMS_EPS, 0u, 0u, 0u, 0u};
                uint64_t gpa_all = mm_push_constants(ctx_, &gp_all, sizeof(gp_all));

                mm_enc_set_pipeline(ctx_, p_gdn_gb);
                mm_argtable_set_addr(at_, 0, sc_qkvzba.gpu_addr);
                mm_argtable_set_addr(at_, 1, lw.gdn.A_log.gpu_addr);
                mm_argtable_set_addr(at_, 2, lw.gdn.dt_bias.gpu_addr);
                mm_argtable_set_addr(at_, 3, sc_gdn_gb.gpu_addr);
                mm_argtable_set_addr(at_, 4, gpa_all);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, (B_tot >= 64u) ? ((B_tot + 7u) >> 3) : B_tot, 1, 1, 32, 1, 1);

                uint64_t seg_gpa[MAX_SLOTS_CAP];
                bool seg_par_conv[MAX_SLOTS_CAP];
                for (uint32_t k = 0; k < n_segs; ++k) {
                    GdnP gp_k = gp_all;
                    gp_k.B = segs[k].len;
                    gp_k.toks_per_slot = segs[k].len;
                    gp_k.slot = segs[k].slot;
                    gp_k.row_off = segs[k].row_off;
                    seg_gpa[k] = mm_push_constants(ctx_, &gp_k, sizeof(gp_k));
                    seg_par_conv[k] = (segs[k].len >= 32u);
                    if (seg_par_conv[k]) {
                        uint64_t ro = (uint64_t)segs[k].row_off;
                        mm_enc_set_pipeline(ctx_, p_gdn_conv_pf);
                        mm_argtable_set_addr(at_, 0, sc_qkvzba.gpu_addr + ro * Qwen36Config::GDN_IN_ALL_DIM * 2ull);
                        mm_argtable_set_addr(at_, 1, gdn_conv[gi].gpu_addr);
                        mm_argtable_set_addr(at_, 2, lw.gdn.conv_w.gpu_addr);
                        mm_argtable_set_addr(at_, 3, sc_gdn_q.gpu_addr + ro * 2048ull * 2ull);
                        mm_argtable_set_addr(at_, 4, sc_gdn_k.gpu_addr + ro * 2048ull * 2ull);
                        mm_argtable_set_addr(at_, 5, sc_gdn_v.gpu_addr + ro * 4096ull * 2ull);
                        mm_argtable_set_addr(at_, 6, seg_gpa[k]);
                        mm_enc_set_argtable(ctx_, at_);
                        mm_enc_dispatch_tg(ctx_, 16, (segs[k].len + 31u) >> 5, 1, 128, 1, 1);
                    } else {
                        mm_enc_set_pipeline(ctx_, p_gdn_conv);
                        mm_argtable_set_addr(at_, 0, sc_qkvzba.gpu_addr);
                        mm_argtable_set_addr(at_, 1, gdn_conv[gi].gpu_addr);
                        mm_argtable_set_addr(at_, 2, gdn_conv[gi].gpu_addr);
                        mm_argtable_set_addr(at_, 3, lw.gdn.conv_w.gpu_addr);
                        mm_argtable_set_addr(at_, 4, sc_slot_ids.gpu_addr);
                        mm_argtable_set_addr(at_, 5, sc_gdn_q.gpu_addr);
                        mm_argtable_set_addr(at_, 6, sc_gdn_k.gpu_addr);
                        mm_argtable_set_addr(at_, 7, sc_gdn_v.gpu_addr);
                        mm_argtable_set_addr(at_, 8, 0ull);
                        mm_argtable_set_addr(at_, 9, seg_gpa[k]);
                        mm_enc_set_argtable(ctx_, at_);
                        mm_enc_dispatch_tg(ctx_, 64, 1, 1, 128, 1, 1);
                    }
                }
                mm_enc_barrier(ctx_);

                for (uint32_t k = 0; k < n_segs; ++k) {
                    if (seg_par_conv[k]) {
                        uint64_t ro = (uint64_t)segs[k].row_off;
                        mm_enc_set_pipeline(ctx_, p_gdn_conv_tail);
                        mm_argtable_set_addr(at_, 0, sc_qkvzba.gpu_addr + ro * Qwen36Config::GDN_IN_ALL_DIM * 2ull);
                        mm_argtable_set_addr(at_, 1, gdn_conv[gi].gpu_addr);
                        mm_argtable_set_addr(at_, 2, seg_gpa[k]);
                        mm_enc_set_argtable(ctx_, at_);
                        mm_enc_dispatch_tg(ctx_, 64, 1, 1, 128, 1, 1);
                    }
                    mm_enc_set_pipeline(ctx_, p_gdn_rec_4dv);
                    mm_argtable_set_addr(at_, 0, sc_gdn_q.gpu_addr);
                    mm_argtable_set_addr(at_, 1, sc_gdn_k.gpu_addr);
                    mm_argtable_set_addr(at_, 2, sc_gdn_v.gpu_addr);
                    mm_argtable_set_addr(at_, 3, sc_gdn_gb.gpu_addr);
                    mm_argtable_set_addr(at_, 4, gdn_ssm[gi].gpu_addr);
                    mm_argtable_set_addr(at_, 5, gdn_ssm[gi].gpu_addr);
                    mm_argtable_set_addr(at_, 6, sc_slot_ids.gpu_addr);
                    mm_argtable_set_addr(at_, 7, sc_gdn_y.gpu_addr);
                    mm_argtable_set_addr(at_, 8, seg_gpa[k]);
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, Qwen36Config::GDN_V_HEADS, 8u, 1, 128, 1, 1);
                }
                mm_enc_barrier(ctx_);

                mm_enc_set_pipeline(ctx_, p_gdn_ng);
                mm_argtable_set_addr(at_, 0, sc_gdn_y.gpu_addr);
                mm_argtable_set_addr(at_, 1, sc_qkvzba.gpu_addr);
                mm_argtable_set_addr(at_, 2, lw.gdn.norm_w.gpu_addr);
                mm_argtable_set_addr(at_, 3, sc_attn_out.gpu_addr);
                mm_argtable_set_addr(at_, 4, gpa_all);
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, Qwen36Config::GDN_V_HEADS >> 2, B_tot, 1, 128, 1, 1);
                mm_enc_barrier(ctx_);

                enc_linear(lw.gdn.out_proj, sc_attn_out.gpu_addr, sc_h.gpu_addr, sc_h.gpu_addr, B_tot, 3u, true);
            } else {
                int fi = Qwen36Config::fa_idx((int)l);
                enc_fa_layer(lw.fa, kv_fa_k[fi], kv_fa_v[fi], sc_norm.gpu_addr, sc_h.gpu_addr, B_tot,
                             false, 0u, 0u, 0, 0, 0u, 0u, 0u);
            }

            enc_rmsnorm(sc_h.gpu_addr, lw.ffn_norm.gpu_addr, sc_norm.gpu_addr, B_tot);
            enc_moe_block(lw.moe, sc_norm.gpu_addr, sc_h.gpu_addr, B_tot);

            if (capture_df_taps && W_.dflash.loaded) {
                for (uint32_t t = 0; t < Qwen36Config::DF_NUM_TAPS; ++t) {
                    if (Qwen36Config::DF_TAPS[t] == (int)l) {
                        mm_enc_copy_buf(ctx_, sc_h.buf, sc_h.offset,
                                        sc_df_cap_h[t].buf, sc_df_cap_h[t].offset,
                                        (size_t)B_tot * Qwen36Config::H * 2ull);
                        mm_enc_barrier(ctx_);
                    }
                }
            }
        }

        // Gather each segment last-row hidden state into sc_attn_out[0..n_segs-1]
        for (uint32_t k = 0; k < n_segs; ++k) {
            mm_enc_copy_buf(ctx_, sc_h.buf,
                            sc_h.offset + (size_t)(segs[k].row_off + segs[k].len - 1u) * Qwen36Config::H * 2ull,
                            sc_attn_out.buf, sc_attn_out.offset + (size_t)k * Qwen36Config::H * 2ull,
                            Qwen36Config::H * 2ull);
        }
        mm_enc_barrier(ctx_);
        enc_rmsnorm(sc_attn_out.gpu_addr, W_.final_norm.gpu_addr, sc_norm.gpu_addr, n_segs);
        enc_linear(W_.lm_head, sc_norm.gpu_addr, 0, sc_logits.gpu_addr, n_segs, 0u, true);
        if (topk_req >= 1u && topk_req <= 64u) {
            enc_topk(sc_logits.gpu_addr, n_segs, topk_req);
            last_topk_k_ = topk_req;
        } else {
            last_topk_k_ = 0u;
        }
        if (need_argmax || last_topk_k_ == 0u) {
            enc_argmax(sc_logits.gpu_addr, n_segs);
        }
    }

    void enc_gdn_commit_prefix(uint32_t slot, uint32_t n_commit, uint32_t row_off,
                               bool use_map = false, uint32_t map_lo = 0u, uint32_t map_hi = 0u,
                               bool barrier = true, bool prefer_4dv = false) {
        uint32_t mask = slots_[slot].gdn_buf ? (1u << slot) : 0u;
        struct {
            uint32_t B, toks_per_slot, slot, row_off, in_buf_mask, out_buf_mask, max_slots;
            uint32_t conv_dim, stride_all, conv_stride, ssm_stride;
            float eps;
            uint32_t fork_depth, b1_start, row_map_lo, row_map_hi;
        } gp{n_commit, n_commit, slot, row_off, mask, mask, max_slots_,
             Qwen36Config::GDN_CONV_DIM, Qwen36Config::GDN_IN_ALL_DIM,
             3u * Qwen36Config::GDN_CONV_DIM, Qwen36Config::GDN_V_HEADS * 128u * 128u,
             Qwen36Config::RMS_EPS, 0u, use_map ? 0xFFFFFFFFu : 0u, map_lo, map_hi};
        uint64_t gpa = mm_push_constants(ctx_, &gp, sizeof(gp));
        for (uint32_t gi = 0; gi < Qwen36Config::NUM_GDN_LAYERS; ++gi) {
            mm_enc_set_pipeline(ctx_, p_gdn_conv_commit);
            mm_argtable_set_addr(at_, 0, ver_gdn_x[gi].gpu_addr);
            mm_argtable_set_addr(at_, 1, gdn_conv[gi].gpu_addr);
            mm_argtable_set_addr(at_, 2, gpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, 64, 1, 1, 128, 1, 1);

            bool use_4dv = (!use_map && prefer_4dv);
            mm_enc_set_pipeline(ctx_, use_4dv ? p_gdn_rec_4dv : p_gdn_rec);
            mm_argtable_set_addr(at_, 0, ver_gdn_q[gi].gpu_addr);
            mm_argtable_set_addr(at_, 1, ver_gdn_k[gi].gpu_addr);
            mm_argtable_set_addr(at_, 2, ver_gdn_v[gi].gpu_addr);
            mm_argtable_set_addr(at_, 3, ver_gdn_gb[gi].gpu_addr);
            mm_argtable_set_addr(at_, 4, gdn_ssm[gi].gpu_addr);
            mm_argtable_set_addr(at_, 5, gdn_ssm[gi].gpu_addr);
            mm_argtable_set_addr(at_, 6, sc_slot_ids.gpu_addr);
            mm_argtable_set_addr(at_, 7, 0ull);
            mm_argtable_set_addr(at_, 8, gpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, Qwen36Config::GDN_V_HEADS, use_4dv ? 8u : 32u, 1, 128, 1, 1);
        }
        if (barrier) mm_enc_barrier(ctx_);
    }

    // ---- DFlash2 Ingest & Draft Helpers (Q4_0 + Parallel K/V + Batched Multi-Slot Ingest!) ----
    void enc_dflash_ingest(uint32_t slot, uint32_t row_off, uint32_t count, uint32_t start_pos) {
        if (count == 0 || !W_.dflash.loaded) return;
        constexpr uint32_t H = Qwen36Config::H;
        const auto& DF = W_.dflash;
        {
            struct { uint32_t B, H; } cp{count, H};
            mm_enc_set_pipeline(ctx_, p_df_concat8);
            for (uint32_t t = 0; t < Qwen36Config::DF_NUM_TAPS; ++t)
                mm_argtable_set_addr(at_, t, sc_df_cap_h[t].gpu_addr + (uint64_t)row_off * H * 2ull);
            mm_argtable_set_addr(at_, 8, sc_df_concat.gpu_addr);
            mm_argtable_set_addr(at_, 9, mm_push_constants(ctx_, &cp, sizeof(cp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, count, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }
        enc_q4_linear(sc_df_concat.gpu_addr, DF.fc_w, 0, sc_df_ctx_proj.gpu_addr, count, 1u, true);
        enc_rmsnorm(sc_df_ctx_proj.gpu_addr, DF.hidden_norm.gpu_addr, sc_df_ctx_norm.gpu_addr, count, H);

        uint64_t df_kv_stride = (uint64_t)DF_RING * Qwen36Config::DF_KV_HEADS * Qwen36Config::DF_HEAD_DIM;
        struct { uint32_t B, n_heads, start_pos, write_kv, ring_cap; float eps, rope_theta; } hp{
            count, Qwen36Config::DF_KV_HEADS, start_pos, 1u, DF_RING, Qwen36Config::RMS_EPS, Qwen36Config::ROPE_THETA};
        uint64_t hpa = mm_push_constants(ctx_, &hp, sizeof(hp));
        for (uint32_t l = 0; l < Qwen36Config::DF_LAYERS; ++l) {
            const auto& DL = DF.layers[l];
            uint64_t k_ring = df_k_ring[l].gpu_addr + (uint64_t)slot * df_kv_stride * 2ull;
            uint64_t v_ring = df_v_ring[l].gpu_addr + (uint64_t)slot * df_kv_stride * 2ull;
            enc_q4_linear(sc_df_ctx_norm.gpu_addr, DL.kv_proj, 0, sc_df_ctx_kv.gpu_addr, count, 1u, true);
            mm_enc_set_pipeline(ctx_, p_df_kv_ring);
            mm_argtable_set_addr(at_, 0, sc_df_ctx_kv.gpu_addr);
            mm_argtable_set_addr(at_, 1, DL.k_norm.gpu_addr);
            mm_argtable_set_addr(at_, 2, k_ring);
            mm_argtable_set_addr(at_, 3, v_ring);
            mm_argtable_set_addr(at_, 4, hpa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, 16u, count, 1, 128, 1, 1);
            mm_enc_barrier(ctx_);
        }
    }

    void enc_fa_tree_copy(uint32_t slot, uint32_t src_pos, uint32_t dst_pos, uint32_t cnt) {
        if (cnt == 0u || src_pos == dst_pos) return;
        size_t head_stride_b = (size_t)kv_pool_tokens_ * Qwen36Config::FA_HEAD_DIM * 2ull;
        size_t row_b = (size_t)Qwen36Config::FA_HEAD_DIM * 2ull;
        size_t base_b = (size_t)slot_kv_base_[slot] * row_b;
        size_t copy_b = (size_t)cnt * row_b;
        // Stage through sc_qkvzba scratch to be 100% overlap-safe across all 10 FA layers!
        size_t stg_off = 0;
        for (uint32_t fi = 0; fi < Qwen36Config::NUM_FA_LAYERS; ++fi) {
            for (uint32_t h = 0; h < Qwen36Config::FA_KV_HEADS; ++h) {
                size_t sb = h * head_stride_b + base_b + (size_t)src_pos * row_b;
                mm_enc_copy_buf(ctx_, kv_fa_k[fi].buf, kv_fa_k[fi].offset + sb, sc_qkvzba.buf, sc_qkvzba.offset + stg_off, copy_b);
                stg_off += copy_b;
                mm_enc_copy_buf(ctx_, kv_fa_v[fi].buf, kv_fa_v[fi].offset + sb, sc_qkvzba.buf, sc_qkvzba.offset + stg_off, copy_b);
                stg_off += copy_b;
            }
        }
        mm_enc_barrier(ctx_);
        stg_off = 0;
        for (uint32_t fi = 0; fi < Qwen36Config::NUM_FA_LAYERS; ++fi) {
            for (uint32_t h = 0; h < Qwen36Config::FA_KV_HEADS; ++h) {
                size_t db = h * head_stride_b + base_b + (size_t)dst_pos * row_b;
                mm_enc_copy_buf(ctx_, sc_qkvzba.buf, sc_qkvzba.offset + stg_off, kv_fa_k[fi].buf, kv_fa_k[fi].offset + db, copy_b);
                stg_off += copy_b;
                mm_enc_copy_buf(ctx_, sc_qkvzba.buf, sc_qkvzba.offset + stg_off, kv_fa_v[fi].buf, kv_fa_v[fi].offset + db, copy_b);
                stg_off += copy_b;
            }
        }
        mm_enc_barrier(ctx_);
    }

    void enc_flush_all_pending() {
        uint32_t n_df_slots = 0, tot_df = 0, single_slot = 0;
        bool any_df_map = false;
        uint32_t n_rb_slots = 0;
        for (uint32_t s = 0; s < max_slots_; ++s) if (slots_[s].pending_gdn_commit > 0) ++n_rb_slots;
        bool any_gdn_rb = false;
        for (uint32_t s = 0; s < max_slots_; ++s) {
            if (slots_[s].pending_fa_copy_cnt > 0) {
                enc_fa_tree_copy(s, slots_[s].pending_fa_src_pos, slots_[s].pending_fa_dst_pos, slots_[s].pending_fa_copy_cnt);
                slots_[s].pending_fa_copy_cnt = 0;
            }
            if (slots_[s].pending_gdn_commit > 0) {
                enc_gdn_commit_prefix(s, slots_[s].pending_gdn_commit, slots_[s].pending_gdn_row_off,
                                      slots_[s].pending_gdn_use_map, slots_[s].pending_gdn_map_lo, slots_[s].pending_gdn_map_hi,
                                      false, (n_rb_slots >= 4u));
                slots_[s].pending_gdn_commit = 0;
                slots_[s].pending_gdn_use_map = false;
                any_gdn_rb = true;
            }
            if (slots_[s].pending_df_cnt > 0 && W_.dflash.loaded) {
                n_df_slots++;
                tot_df += slots_[s].pending_df_cnt;
                single_slot = s;
                if (slots_[s].pending_df_use_map) any_df_map = true;
            }
        }
        if (any_gdn_rb) mm_enc_barrier(ctx_);
        if (tot_df == 0 || !W_.dflash.loaded) return;
        if (n_df_slots == 1 && !any_df_map) {
            enc_dflash_ingest(single_slot, slots_[single_slot].pending_df_row_off,
                              slots_[single_slot].pending_df_cnt, slots_[single_slot].pending_df_pos);
            slots_[single_slot].pending_df_cnt = 0;
            return;
        }
        uint32_t* p_src  = (uint32_t*)sc_df_ing_src.cpu_ptr;
        uint32_t* p_slot = (uint32_t*)sc_df_ing_slot.cpu_ptr;
        uint32_t* p_pos  = (uint32_t*)sc_df_ing_pos.cpu_ptr;
        uint32_t idx = 0;
        for (uint32_t s = 0; s < max_slots_; ++s) {
            uint32_t cnt = slots_[s].pending_df_cnt;
            if (cnt == 0) continue;
            for (uint32_t j = 0; j < cnt; ++j) {
                p_src[idx]  = slots_[s].pending_df_use_map ? slots_[s].pending_df_rows[j] : (slots_[s].pending_df_row_off + j);
                p_slot[idx] = s;
                p_pos[idx]  = slots_[s].pending_df_pos + j;
                ++idx;
            }
            slots_[s].pending_df_cnt = 0;
            slots_[s].pending_df_use_map = false;
        }
        constexpr uint32_t H = Qwen36Config::H;
        const auto& DF = W_.dflash;
        {
            struct { uint32_t B, H; } cp{tot_df, H};
            mm_enc_set_pipeline(ctx_, p_df_concat8_gath);
            for (uint32_t t = 0; t < Qwen36Config::DF_NUM_TAPS; ++t)
                mm_argtable_set_addr(at_, t, sc_df_cap_h[t].gpu_addr);
            mm_argtable_set_addr(at_, 8, sc_df_ing_src.gpu_addr);
            mm_argtable_set_addr(at_, 9, sc_df_concat.gpu_addr);
            mm_argtable_set_addr(at_, 10, mm_push_constants(ctx_, &cp, sizeof(cp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, tot_df, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }
        enc_q4_linear(sc_df_concat.gpu_addr, DF.fc_w, 0, sc_df_ctx_proj.gpu_addr, tot_df, 1u, true);
        enc_rmsnorm(sc_df_ctx_proj.gpu_addr, DF.hidden_norm.gpu_addr, sc_df_ctx_norm.gpu_addr, tot_df, H);

        uint32_t df_kv_stride = DF_RING * Qwen36Config::DF_KV_HEADS * Qwen36Config::DF_HEAD_DIM;
        struct { uint32_t B, n_heads, ring_cap, kv_stride; float eps, rope_theta; } sp{
            tot_df, Qwen36Config::DF_KV_HEADS, DF_RING, df_kv_stride, Qwen36Config::RMS_EPS, Qwen36Config::ROPE_THETA};
        uint64_t spa = mm_push_constants(ctx_, &sp, sizeof(sp));
        for (uint32_t l = 0; l < Qwen36Config::DF_LAYERS; ++l) {
            const auto& DL = DF.layers[l];
            enc_q4_linear(sc_df_ctx_norm.gpu_addr, DL.kv_proj, 0, sc_df_ctx_kv.gpu_addr, tot_df, 1u, true);
            mm_enc_set_pipeline(ctx_, p_df_kv_scatter);
            mm_argtable_set_addr(at_, 0, sc_df_ctx_kv.gpu_addr);
            mm_argtable_set_addr(at_, 1, DL.k_norm.gpu_addr);
            mm_argtable_set_addr(at_, 2, sc_df_ing_slot.gpu_addr);
            mm_argtable_set_addr(at_, 3, sc_df_ing_pos.gpu_addr);
            mm_argtable_set_addr(at_, 4, df_k_ring[l].gpu_addr);
            mm_argtable_set_addr(at_, 5, df_v_ring[l].gpu_addr);
            mm_argtable_set_addr(at_, 6, spa);
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, 16u, tot_df, 1, 128, 1, 1);
            mm_enc_barrier(ctx_);
        }
    }

    void flush_slot_pending(uint32_t slot) {
        auto& sm = slots_[slot];
        if (sm.pending_fa_copy_cnt == 0 && sm.pending_gdn_commit == 0 && sm.pending_df_cnt == 0 && sm.pending_mtp_cnt == 0) return;
        if (sm.pending_mtp_cnt > 0) {
            int32_t* rt = (int32_t*)sc_mtp_ref_toks.cpu_ptr;
            int32_t* rs = (int32_t*)sc_mtp_ref_slots.cpu_ptr;
            uint32_t* rp = (uint32_t*)sc_mtp_ref_pos.cpu_ptr;
            for (uint32_t i = 0; i < sm.pending_mtp_cnt; ++i) {
                rt[i] = sm.pending_mtp_toks[i]; rs[i] = (int32_t)slot; rp[i] = sm.pending_mtp_pos[i];
            }
            std::memcpy(sc_mtp_ref_h.cpu_ptr, slot_mtp_ref_h[slot].cpu_ptr, (size_t)sm.pending_mtp_cnt * Qwen36Config::H * 2ull);
        }
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        if (sm.pending_fa_copy_cnt > 0) {
            enc_fa_tree_copy(slot, sm.pending_fa_src_pos, sm.pending_fa_dst_pos, sm.pending_fa_copy_cnt);
            sm.pending_fa_copy_cnt = 0;
        }
        if (sm.pending_gdn_commit > 0) {
            enc_gdn_commit_prefix(slot, sm.pending_gdn_commit, sm.pending_gdn_row_off,
                                  sm.pending_gdn_use_map, sm.pending_gdn_map_lo, sm.pending_gdn_map_hi);
            sm.pending_gdn_commit = 0;
            sm.pending_gdn_use_map = false;
        }
        if (sm.pending_df_cnt > 0 && W_.dflash.loaded) {
            if (!sm.pending_df_use_map) {
                enc_dflash_ingest(slot, sm.pending_df_row_off, sm.pending_df_cnt, sm.pending_df_pos);
                sm.pending_df_cnt = 0;
            } else {
                uint32_t tot_df = sm.pending_df_cnt;
                uint32_t* p_src  = (uint32_t*)sc_df_ing_src.cpu_ptr;
                uint32_t* p_slot = (uint32_t*)sc_df_ing_slot.cpu_ptr;
                uint32_t* p_pos  = (uint32_t*)sc_df_ing_pos.cpu_ptr;
                for (uint32_t j = 0; j < tot_df; ++j) {
                    p_src[j] = sm.pending_df_rows[j];
                    p_slot[j] = slot;
                    p_pos[j] = sm.pending_df_pos + j;
                }
                sm.pending_df_cnt = 0;
                sm.pending_df_use_map = false;
                constexpr uint32_t H = Qwen36Config::H;
                const auto& DF = W_.dflash;
                {
                    struct { uint32_t B, H; } cp{tot_df, H};
                    mm_enc_set_pipeline(ctx_, p_df_concat8_gath);
                    for (uint32_t t = 0; t < Qwen36Config::DF_NUM_TAPS; ++t)
                        mm_argtable_set_addr(at_, t, sc_df_cap_h[t].gpu_addr);
                    mm_argtable_set_addr(at_, 8, sc_df_ing_src.gpu_addr);
                    mm_argtable_set_addr(at_, 9, sc_df_concat.gpu_addr);
                    mm_argtable_set_addr(at_, 10, mm_push_constants(ctx_, &cp, sizeof(cp)));
                    mm_enc_set_argtable(ctx_, at_);
                    mm_enc_dispatch_tg(ctx_, tot_df, 1, 1, 256, 1, 1);
                    mm_enc_barrier(ctx_);
                }
                enc_q4_linear(sc_df_concat.gpu_addr, DF.fc_w, 0, sc_df_ctx_proj.gpu_addr, tot_df, 1u, true);
                enc_rmsnorm(sc_df_ctx_proj.gpu_addr, DF.hidden_norm.gpu_addr, sc_df_ctx_norm.gpu_addr, tot_df, H);
                uint32_t df_kv_stride = DF_RING * Qwen36Config::DF_KV_HEADS * Qwen36Config::DF_HEAD_DIM;
                struct { uint32_t B, n_heads, ring_cap, kv_stride; float eps, rope_theta; } sp{
                    tot_df, Qwen36Config::DF_KV_HEADS, DF_RING, df_kv_stride, Qwen36Config::RMS_EPS, Qwen36Config::ROPE_THETA};
                uint64_t spa = mm_push_constants(ctx_, &sp, sizeof(sp));
                for (uint32_t l = 0; l < Qwen36Config::DF_LAYERS; ++l) {
                    const auto& DL = DF.layers[l];
                    enc_q4_linear(sc_df_ctx_norm.gpu_addr, DL.k_proj, 0, sc_df_ctx_kv.gpu_addr, tot_df, 1u, false);
                    enc_q4_linear(sc_df_ctx_norm.gpu_addr, DL.v_proj, 0, sc_df_ctx_v.gpu_addr,  tot_df, 1u, true);
                    mm_enc_set_pipeline(ctx_, p_df_k_scatter);
                    mm_argtable_set_addr(at_, 0, sc_df_ctx_kv.gpu_addr); mm_argtable_set_addr(at_, 1, DL.k_norm.gpu_addr);
                    mm_argtable_set_addr(at_, 2, sc_df_ing_slot.gpu_addr); mm_argtable_set_addr(at_, 3, sc_df_ing_pos.gpu_addr);
                    mm_argtable_set_addr(at_, 4, df_k_ring[l].gpu_addr); mm_argtable_set_addr(at_, 5, spa);
                    mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, Qwen36Config::DF_KV_HEADS, tot_df, 1, 128, 1, 1);
                    mm_enc_set_pipeline(ctx_, p_df_v_scatter);
                    mm_argtable_set_addr(at_, 0, sc_df_ctx_v.gpu_addr); mm_argtable_set_addr(at_, 1, sc_df_ing_slot.gpu_addr);
                    mm_argtable_set_addr(at_, 2, sc_df_ing_pos.gpu_addr); mm_argtable_set_addr(at_, 3, df_v_ring[l].gpu_addr);
                    mm_argtable_set_addr(at_, 4, spa);
                    mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, Qwen36Config::DF_KV_HEADS, tot_df, 1, 128, 1, 1);
                    mm_enc_barrier(ctx_);
                }
            }
        }
        if (sm.pending_mtp_cnt > 0) {
            enc_mtp_step(sc_mtp_ref_h.gpu_addr, sm.pending_mtp_cnt, false, sm.pending_mtp_pos[0], slot, false,
                         sc_mtp_ref_toks.gpu_addr, sc_mtp_ref_pos.gpu_addr, false, 0, sc_mtp_ref_slots.gpu_addr);
            sm.pending_mtp_cnt = 0;
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
    }

    void dflash2_draft_block(uint32_t slot, int32_t anchor_tok, uint32_t start_pos) {
        constexpr uint32_t BS = Qwen36Config::DF_BLOCK;
        constexpr uint32_t K  = BS - 1u;
        constexpr uint32_t H  = Qwen36Config::H;
        const auto& DF = W_.dflash;
        uint64_t df_kv_stride = (uint64_t)DF_RING * Qwen36Config::DF_KV_HEADS * Qwen36Config::DF_HEAD_DIM;

        int32_t* dtok = (int32_t*)sc_df_toks.cpu_ptr;
        dtok[0] = anchor_tok;
        for (uint32_t i = 1; i < BS; ++i) dtok[i] = Qwen36Config::DF_MASK_TOKEN;

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        enc_flush_all_pending();
        enc_embed(sc_df_toks.gpu_addr, sc_df_res.gpu_addr, BS);

        struct DraftConvP { uint32_t B, H, group_size, num_groups, block_size, side, has_norm; float eps; };
        for (uint32_t l = 0; l < Qwen36Config::DF_LAYERS; ++l) {
            const auto& DL = DF.layers[l];
            uint64_t k_ring = df_k_ring[l].gpu_addr + (uint64_t)slot * df_kv_stride * 2ull;
            uint64_t v_ring = df_v_ring[l].gpu_addr + (uint64_t)slot * df_kv_stride * 2ull;

            if (l == 0) {
                enc_rmsnorm(sc_df_res.gpu_addr, DL.input_norm.gpu_addr, sc_df_norm.gpu_addr, BS, H);
            } else {
                const auto& PL = DF.layers[l - 1];
                DraftConvP cp{BS, H, Qwen36Config::DF_CONV_GROUP, Qwen36Config::DF_CONV_GROUPS, BS, 1u, 1u, Qwen36Config::RMS_EPS};
                mm_enc_set_pipeline(ctx_, p_df_conv_fin);
                mm_argtable_set_addr(at_, 0, sc_df_branch.gpu_addr); mm_argtable_set_addr(at_, 1, sc_df_cproj.gpu_addr);
                mm_argtable_set_addr(at_, 2, PL.mlp_conv_base.gpu_addr); mm_argtable_set_addr(at_, 3, sc_df_res.gpu_addr);
                mm_argtable_set_addr(at_, 4, DL.input_norm.gpu_addr); mm_argtable_set_addr(at_, 5, sc_df_res.gpu_addr);
                mm_argtable_set_addr(at_, 6, sc_df_norm.gpu_addr); mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &cp, sizeof(cp)));
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, BS, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }

            enc_bf16_linear(sc_df_norm.gpu_addr, DL.attn_conv_proj.gpu_addr, 0, sc_df_cproj.gpu_addr, BS, Qwen36Config::DF_CONV_PROJ, H, 1u, true);
            {
                DraftConvP cp{BS, H, Qwen36Config::DF_CONV_GROUP, Qwen36Config::DF_CONV_GROUPS, BS, 0u, 0u, Qwen36Config::RMS_EPS};
                mm_enc_set_pipeline(ctx_, p_df_conv_prep);
                mm_argtable_set_addr(at_, 0, sc_df_norm.gpu_addr); mm_argtable_set_addr(at_, 1, sc_df_cproj.gpu_addr);
                mm_argtable_set_addr(at_, 2, DL.attn_conv_base.gpu_addr); mm_argtable_set_addr(at_, 3, sc_df_cout.gpu_addr);
                mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &cp, sizeof(cp)));
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, BS, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }

            enc_q4_linear(sc_df_cout.gpu_addr, DL.qkv_proj, 0, sc_df_qkv.gpu_addr, BS, 1u, true);
            {
                struct { uint32_t B, start_pos, use_pos_arr; float eps, rope_theta; } qkvp{
                    BS, start_pos, 0u, Qwen36Config::RMS_EPS, Qwen36Config::ROPE_THETA};
                mm_enc_set_pipeline(ctx_, p_df_qkv_prep);
                mm_argtable_set_addr(at_, 0, sc_df_qkv.gpu_addr); mm_argtable_set_addr(at_, 1, DL.q_norm.gpu_addr);
                mm_argtable_set_addr(at_, 2, DL.k_norm.gpu_addr); mm_argtable_set_addr(at_, 3, sc_df_pos_ids.gpu_addr);
                mm_argtable_set_addr(at_, 4, sc_df_q_rot.gpu_addr); mm_argtable_set_addr(at_, 5, sc_df_k_rot.gpu_addr);
                mm_argtable_set_addr(at_, 6, sc_df_v.gpu_addr); mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &qkvp, sizeof(qkvp)));
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, 48, BS, 1, 128, 1, 1);
                mm_enc_barrier(ctx_);
            }
            {
                uint32_t eff_win = std::min<uint32_t>(Qwen36Config::DF_WINDOW,
                    (start_pos >= slots_[slot].df_start) ? (start_pos - slots_[slot].df_start + BS) : BS);
                struct { uint32_t q_len, ctx_end, window, ring_cap; float scale; } ap{
                    BS, start_pos, eff_win, DF_RING, 1.0f / std::sqrt(128.0f)};
                mm_enc_set_pipeline(ctx_, p_df_sdpa_blk);
                mm_argtable_set_addr(at_, 0, sc_df_q_rot.gpu_addr); mm_argtable_set_addr(at_, 1, k_ring);
                mm_argtable_set_addr(at_, 2, v_ring); mm_argtable_set_addr(at_, 3, sc_df_k_rot.gpu_addr);
                mm_argtable_set_addr(at_, 4, sc_df_v.gpu_addr); mm_argtable_set_addr(at_, 5, sc_df_aout.gpu_addr);
                mm_argtable_set_addr(at_, 6, mm_push_constants(ctx_, &ap, sizeof(ap)));
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, Qwen36Config::DF_Q_HEADS, 2, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }

            enc_q4_linear(sc_df_aout.gpu_addr, DL.o_proj, 0, sc_df_branch.gpu_addr, BS, 1u, true);
            {
                DraftConvP cp{BS, H, Qwen36Config::DF_CONV_GROUP, Qwen36Config::DF_CONV_GROUPS, BS, 1u, 1u, Qwen36Config::RMS_EPS};
                mm_enc_set_pipeline(ctx_, p_df_conv_fin);
                mm_argtable_set_addr(at_, 0, sc_df_branch.gpu_addr); mm_argtable_set_addr(at_, 1, sc_df_cproj.gpu_addr);
                mm_argtable_set_addr(at_, 2, DL.attn_conv_base.gpu_addr); mm_argtable_set_addr(at_, 3, sc_df_res.gpu_addr);
                mm_argtable_set_addr(at_, 4, DL.post_norm.gpu_addr); mm_argtable_set_addr(at_, 5, sc_df_res.gpu_addr);
                mm_argtable_set_addr(at_, 6, sc_df_norm.gpu_addr); mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &cp, sizeof(cp)));
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, BS, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }

            enc_bf16_linear(sc_df_norm.gpu_addr, DL.mlp_conv_proj.gpu_addr, 0, sc_df_cproj.gpu_addr, BS, Qwen36Config::DF_CONV_PROJ, H, 1u, true);
            {
                DraftConvP cp{BS, H, Qwen36Config::DF_CONV_GROUP, Qwen36Config::DF_CONV_GROUPS, BS, 0u, 0u, Qwen36Config::RMS_EPS};
                mm_enc_set_pipeline(ctx_, p_df_conv_prep);
                mm_argtable_set_addr(at_, 0, sc_df_norm.gpu_addr); mm_argtable_set_addr(at_, 1, sc_df_cproj.gpu_addr);
                mm_argtable_set_addr(at_, 2, DL.mlp_conv_base.gpu_addr); mm_argtable_set_addr(at_, 3, sc_df_cout.gpu_addr);
                mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &cp, sizeof(cp)));
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, BS, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }
            enc_q4_gu_silu(sc_df_cout.gpu_addr, DL.gate_up_proj, DL.gate_proj, DL.up_proj, sc_df_mlp.gpu_addr, BS);
            enc_q4_linear(sc_df_mlp.gpu_addr, DL.down_proj, 0, sc_df_branch.gpu_addr, BS, 1u, true);
        }

        {
            const auto& LL = DF.layers[Qwen36Config::DF_LAYERS - 1];
            DraftConvP cp{BS, H, Qwen36Config::DF_CONV_GROUP, Qwen36Config::DF_CONV_GROUPS, BS, 1u, 1u, Qwen36Config::RMS_EPS};
            mm_enc_set_pipeline(ctx_, p_df_conv_fin);
            mm_argtable_set_addr(at_, 0, sc_df_branch.gpu_addr); mm_argtable_set_addr(at_, 1, sc_df_cproj.gpu_addr);
            mm_argtable_set_addr(at_, 2, LL.mlp_conv_base.gpu_addr); mm_argtable_set_addr(at_, 3, sc_df_res.gpu_addr);
            mm_argtable_set_addr(at_, 4, DF.final_norm.gpu_addr); mm_argtable_set_addr(at_, 5, sc_df_res.gpu_addr);
            mm_argtable_set_addr(at_, 6, sc_df_norm.gpu_addr); mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &cp, sizeof(cp)));
            mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, BS, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }

        uint64_t pred_h = sc_df_norm.gpu_addr + (uint64_t)H * 2ull;
        bool pruned = (df_prune_v_ > 0 && df_prune_v_ < Qwen36Config::VOCAB_SIZE - 320u);
        uint32_t v_eff = pruned ? (df_prune_v_ + 320u) : Qwen36Config::VOCAB_SIZE;
        if (pruned) {
            struct { uint32_t M, V_head, V_tail, V_tail_off, K; } plp{K, df_prune_v_, 320u, Qwen36Config::VOCAB_SIZE - 320u, H};
            mm_enc_set_pipeline(ctx_, p_draft_lm_nax_m8);
            mm_argtable_set_addr(at_, 0, pred_h);
            mm_argtable_set_addr(at_, 1, W_.lm_head.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, W_.lm_head.s.gpu_addr);
            mm_argtable_set_addr(at_, 3, W_.lm_head.b.gpu_addr);
            mm_argtable_set_addr(at_, 4, sc_df_logits.gpu_addr);
            mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &plp, sizeof(plp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (v_eff + 31u) >> 5, 1, 1, 128, 1, 1);
        } else {
            enc_linear(W_.lm_head, pred_h, 0, sc_df_logits.gpu_addr, K, 0u, false);
        }
        enc_bf16_linear(pred_h, DF.sel_hidden_proj.gpu_addr, 0, sc_df_sel_h.gpu_addr, K, Qwen36Config::DF_SEL_RANK, H, 1u, true);

        {
            uint32_t chunks = (v_eff + 1023u) / 1024u;
            struct { uint32_t B, V, chunks; } tp{K, v_eff, chunks};
            uint64_t tpa = mm_push_constants(ctx_, &tp, sizeof(tp));
            mm_enc_set_pipeline(ctx_, p_topk16_s1);
            mm_argtable_set_addr(at_, 0, sc_df_logits.gpu_addr); mm_argtable_set_addr(at_, 1, sc_df_topk_pv.gpu_addr);
            mm_argtable_set_addr(at_, 2, sc_df_topk_pi.gpu_addr); mm_argtable_set_addr(at_, 3, tpa);
            mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, chunks, K, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);

            mm_enc_set_pipeline(ctx_, p_topk16_s2);
            mm_argtable_set_addr(at_, 0, sc_df_topk_pv.gpu_addr); mm_argtable_set_addr(at_, 1, sc_df_topk_pi.gpu_addr);
            mm_argtable_set_addr(at_, 2, sc_df_topk_val.gpu_addr); mm_argtable_set_addr(at_, 3, sc_df_topk_id.gpu_addr);
            mm_argtable_set_addr(at_, 4, tpa);
            mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, K, 1, 1, 256, 1, 1);
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
        if (pruned) {
            int32_t* ids = (int32_t*)sc_df_topk_id.cpu_ptr;
            uint32_t v_tail_off = Qwen36Config::VOCAB_SIZE - 320u;
            for (uint32_t i = 0; i < K * 16u; ++i) {
                if ((uint32_t)ids[i] >= df_prune_v_) ids[i] = (int32_t)(v_tail_off + ((uint32_t)ids[i] - df_prune_v_));
            }
        }
    }

    void dflash2_draft_batch(const int32_t* slots, const int32_t* anchor_toks,
                             const uint32_t* starts, uint32_t B_streams,
                             uint32_t K_pred = Qwen36Config::DF_BLOCK - 1u) {
        constexpr uint32_t BS = Qwen36Config::DF_BLOCK;
        uint32_t K = std::clamp<uint32_t>(K_pred, 1u, BS - 1u);
        constexpr uint32_t H  = Qwen36Config::H;
        const auto& DF = W_.dflash;
        uint32_t B_tot = B_streams * BS;
        uint32_t K_tot = B_streams * K;
        uint32_t df_kv_stride = DF_RING * Qwen36Config::DF_KV_HEADS * Qwen36Config::DF_HEAD_DIM;

        int32_t* dtok = (int32_t*)sc_df_toks.cpu_ptr;
        uint32_t* pos_p = (uint32_t*)sc_df_pos_ids.cpu_ptr;
        int32_t* sl_p   = (int32_t*)sc_df_stream_slots.cpu_ptr;
        uint32_t* ce_p  = (uint32_t*)sc_df_ctx_ends.cpu_ptr;
        uint32_t* cs_p  = (uint32_t*)sc_df_ctx_starts.cpu_ptr;
        for (uint32_t s = 0; s < B_streams; ++s) {
            sl_p[s] = slots[s]; ce_p[s] = starts[s]; cs_p[s] = slots_[slots[s]].df_start;
            dtok[s * BS] = anchor_toks[s];
            pos_p[s * BS] = starts[s];
            for (uint32_t i = 1; i < BS; ++i) {
                dtok[s * BS + i] = Qwen36Config::DF_MASK_TOKEN;
                pos_p[s * BS + i] = starts[s] + i;
            }
        }

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        enc_flush_all_pending();
        enc_embed(sc_df_toks.gpu_addr, sc_df_res.gpu_addr, B_tot);

        struct DraftConvP { uint32_t B, H, group_size, num_groups, block_size, side, has_norm; float eps; };
        for (uint32_t l = 0; l < Qwen36Config::DF_LAYERS; ++l) {
            const auto& DL = DF.layers[l];
            if (l == 0) {
                enc_rmsnorm(sc_df_res.gpu_addr, DL.input_norm.gpu_addr, sc_df_norm.gpu_addr, B_tot, H);
            } else {
                const auto& PL = DF.layers[l - 1];
                DraftConvP cp{B_tot, H, Qwen36Config::DF_CONV_GROUP, Qwen36Config::DF_CONV_GROUPS, BS, 1u, 1u, Qwen36Config::RMS_EPS};
                mm_enc_set_pipeline(ctx_, p_df_conv_fin);
                mm_argtable_set_addr(at_, 0, sc_df_branch.gpu_addr); mm_argtable_set_addr(at_, 1, sc_df_cproj.gpu_addr);
                mm_argtable_set_addr(at_, 2, PL.mlp_conv_base.gpu_addr); mm_argtable_set_addr(at_, 3, sc_df_res.gpu_addr);
                mm_argtable_set_addr(at_, 4, DL.input_norm.gpu_addr); mm_argtable_set_addr(at_, 5, sc_df_res.gpu_addr);
                mm_argtable_set_addr(at_, 6, sc_df_norm.gpu_addr); mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &cp, sizeof(cp)));
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, B_tot, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }

            enc_bf16_linear(sc_df_norm.gpu_addr, DL.attn_conv_proj.gpu_addr, 0, sc_df_cproj.gpu_addr, B_tot, Qwen36Config::DF_CONV_PROJ, H, 1u, true);
            {
                DraftConvP cp{B_tot, H, Qwen36Config::DF_CONV_GROUP, Qwen36Config::DF_CONV_GROUPS, BS, 0u, 0u, Qwen36Config::RMS_EPS};
                mm_enc_set_pipeline(ctx_, p_df_conv_prep);
                mm_argtable_set_addr(at_, 0, sc_df_norm.gpu_addr); mm_argtable_set_addr(at_, 1, sc_df_cproj.gpu_addr);
                mm_argtable_set_addr(at_, 2, DL.attn_conv_base.gpu_addr); mm_argtable_set_addr(at_, 3, sc_df_cout.gpu_addr);
                mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &cp, sizeof(cp)));
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, B_tot, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }

            enc_q4_linear(sc_df_cout.gpu_addr, DL.qkv_proj, 0, sc_df_qkv.gpu_addr, B_tot, 1u, true);
            {
                struct { uint32_t B, start_pos, use_pos_arr; float eps, rope_theta; } qkvp{
                    B_tot, 0u, 1u, Qwen36Config::RMS_EPS, Qwen36Config::ROPE_THETA};
                mm_enc_set_pipeline(ctx_, p_df_qkv_prep);
                mm_argtable_set_addr(at_, 0, sc_df_qkv.gpu_addr); mm_argtable_set_addr(at_, 1, DL.q_norm.gpu_addr);
                mm_argtable_set_addr(at_, 2, DL.k_norm.gpu_addr); mm_argtable_set_addr(at_, 3, sc_df_pos_ids.gpu_addr);
                mm_argtable_set_addr(at_, 4, sc_df_q_rot.gpu_addr); mm_argtable_set_addr(at_, 5, sc_df_k_rot.gpu_addr);
                mm_argtable_set_addr(at_, 6, sc_df_v.gpu_addr); mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &qkvp, sizeof(qkvp)));
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, 48, B_tot, 1, 128, 1, 1);
                mm_enc_barrier(ctx_);
            }
            {
                struct { uint32_t B_streams, block_size, window, ring_cap, kv_stride; float scale; } ap{
                    B_streams, BS, Qwen36Config::DF_WINDOW, DF_RING, df_kv_stride, 1.0f / std::sqrt(128.0f)};
                mm_enc_set_pipeline(ctx_, p_df_sdpa_bat_blk);
                mm_argtable_set_addr(at_, 0, sc_df_q_rot.gpu_addr); mm_argtable_set_addr(at_, 1, df_k_ring[l].gpu_addr);
                mm_argtable_set_addr(at_, 2, df_v_ring[l].gpu_addr); mm_argtable_set_addr(at_, 3, sc_df_k_rot.gpu_addr);
                mm_argtable_set_addr(at_, 4, sc_df_v.gpu_addr); mm_argtable_set_addr(at_, 5, sc_df_stream_slots.gpu_addr);
                mm_argtable_set_addr(at_, 6, sc_df_ctx_ends.gpu_addr); mm_argtable_set_addr(at_, 7, sc_df_ctx_starts.gpu_addr);
                mm_argtable_set_addr(at_, 8, sc_df_aout.gpu_addr); mm_argtable_set_addr(at_, 9, mm_push_constants(ctx_, &ap, sizeof(ap)));
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, Qwen36Config::DF_Q_HEADS, B_streams * 2u, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }

            enc_q4_linear(sc_df_aout.gpu_addr, DL.o_proj, 0, sc_df_branch.gpu_addr, B_tot, 1u, true);
            {
                DraftConvP cp{B_tot, H, Qwen36Config::DF_CONV_GROUP, Qwen36Config::DF_CONV_GROUPS, BS, 1u, 1u, Qwen36Config::RMS_EPS};
                mm_enc_set_pipeline(ctx_, p_df_conv_fin);
                mm_argtable_set_addr(at_, 0, sc_df_branch.gpu_addr); mm_argtable_set_addr(at_, 1, sc_df_cproj.gpu_addr);
                mm_argtable_set_addr(at_, 2, DL.attn_conv_base.gpu_addr); mm_argtable_set_addr(at_, 3, sc_df_res.gpu_addr);
                mm_argtable_set_addr(at_, 4, DL.post_norm.gpu_addr); mm_argtable_set_addr(at_, 5, sc_df_res.gpu_addr);
                mm_argtable_set_addr(at_, 6, sc_df_norm.gpu_addr); mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &cp, sizeof(cp)));
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, B_tot, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }

            enc_bf16_linear(sc_df_norm.gpu_addr, DL.mlp_conv_proj.gpu_addr, 0, sc_df_cproj.gpu_addr, B_tot, Qwen36Config::DF_CONV_PROJ, H, 1u, true);
            {
                DraftConvP cp{B_tot, H, Qwen36Config::DF_CONV_GROUP, Qwen36Config::DF_CONV_GROUPS, BS, 0u, 0u, Qwen36Config::RMS_EPS};
                mm_enc_set_pipeline(ctx_, p_df_conv_prep);
                mm_argtable_set_addr(at_, 0, sc_df_norm.gpu_addr); mm_argtable_set_addr(at_, 1, sc_df_cproj.gpu_addr);
                mm_argtable_set_addr(at_, 2, DL.mlp_conv_base.gpu_addr); mm_argtable_set_addr(at_, 3, sc_df_cout.gpu_addr);
                mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &cp, sizeof(cp)));
                mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, B_tot, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            }
            enc_q4_gu_silu(sc_df_cout.gpu_addr, DL.gate_up_proj, DL.gate_proj, DL.up_proj, sc_df_mlp.gpu_addr, B_tot);
            enc_q4_linear(sc_df_mlp.gpu_addr, DL.down_proj, 0, sc_df_branch.gpu_addr, B_tot, 1u, true);
        }

        {
            const auto& LL = DF.layers[Qwen36Config::DF_LAYERS - 1];
            DraftConvP cp{B_tot, H, Qwen36Config::DF_CONV_GROUP, Qwen36Config::DF_CONV_GROUPS, BS, 1u, 1u, Qwen36Config::RMS_EPS};
            mm_enc_set_pipeline(ctx_, p_df_conv_fin);
            mm_argtable_set_addr(at_, 0, sc_df_branch.gpu_addr); mm_argtable_set_addr(at_, 1, sc_df_cproj.gpu_addr);
            mm_argtable_set_addr(at_, 2, LL.mlp_conv_base.gpu_addr); mm_argtable_set_addr(at_, 3, sc_df_res.gpu_addr);
            mm_argtable_set_addr(at_, 4, DF.final_norm.gpu_addr); mm_argtable_set_addr(at_, 5, sc_df_res.gpu_addr);
            mm_argtable_set_addr(at_, 6, sc_df_norm.gpu_addr); mm_argtable_set_addr(at_, 7, mm_push_constants(ctx_, &cp, sizeof(cp)));
            mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, B_tot, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }

        {
            struct { uint32_t B_streams, H, K_pred; } gp{B_streams, H, K};
            mm_enc_set_pipeline(ctx_, p_df_gather_pred);
            mm_argtable_set_addr(at_, 0, sc_df_norm.gpu_addr);
            mm_argtable_set_addr(at_, 1, sc_df_pred_h.gpu_addr);
            mm_argtable_set_addr(at_, 2, mm_push_constants(ctx_, &gp, sizeof(gp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, K_tot, 1, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);
        }

        bool pruned = (df_prune_v_ > 0 && df_prune_v_ < Qwen36Config::VOCAB_SIZE - 320u);
        uint32_t v_eff = pruned ? (df_prune_v_ + 320u) : Qwen36Config::VOCAB_SIZE;
        if (pruned) {
            struct { uint32_t M, V_head, V_tail, V_tail_off, K; } plp{K_tot, df_prune_v_, 320u, Qwen36Config::VOCAB_SIZE - 320u, H};
            MMPipeline* dlm_p = (K_tot <= 8) ? p_draft_lm_nax_m8 : ((K_tot <= 32) ? p_draft_lm_nax_m32 : p_draft_lm_nax_m64);
            uint32_t dlm_gy = (K_tot <= 8) ? 1u : ((K_tot <= 32) ? 1u : ((K_tot + 63u) >> 6));
            mm_enc_set_pipeline(ctx_, dlm_p);
            mm_argtable_set_addr(at_, 0, sc_df_pred_h.gpu_addr);
            mm_argtable_set_addr(at_, 1, W_.lm_head.w.gpu_addr);
            mm_argtable_set_addr(at_, 2, W_.lm_head.s.gpu_addr);
            mm_argtable_set_addr(at_, 3, W_.lm_head.b.gpu_addr);
            mm_argtable_set_addr(at_, 4, sc_df_logits.gpu_addr);
            mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &plp, sizeof(plp)));
            mm_enc_set_argtable(ctx_, at_);
            mm_enc_dispatch_tg(ctx_, (v_eff + 31u) >> 5, dlm_gy, 1, 128, 1, 1);
        } else {
            enc_linear(W_.lm_head, sc_df_pred_h.gpu_addr, 0, sc_df_logits.gpu_addr, K_tot, 0u, false);
        }
        enc_bf16_linear(sc_df_pred_h.gpu_addr, DF.sel_hidden_proj.gpu_addr, 0, sc_df_sel_h.gpu_addr, K_tot, Qwen36Config::DF_SEL_RANK, H, 1u, true);

        {
            uint32_t chunks = (v_eff + 1023u) / 1024u;
            struct { uint32_t B, V, chunks; } tp{K_tot, v_eff, chunks};
            uint64_t tpa = mm_push_constants(ctx_, &tp, sizeof(tp));
            mm_enc_set_pipeline(ctx_, p_topk16_s1);
            mm_argtable_set_addr(at_, 0, sc_df_logits.gpu_addr); mm_argtable_set_addr(at_, 1, sc_df_topk_pv.gpu_addr);
            mm_argtable_set_addr(at_, 2, sc_df_topk_pi.gpu_addr); mm_argtable_set_addr(at_, 3, tpa);
            mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, chunks, K_tot, 1, 256, 1, 1);
            mm_enc_barrier(ctx_);

            mm_enc_set_pipeline(ctx_, p_topk16_s2);
            mm_argtable_set_addr(at_, 0, sc_df_topk_pv.gpu_addr); mm_argtable_set_addr(at_, 1, sc_df_topk_pi.gpu_addr);
            mm_argtable_set_addr(at_, 2, sc_df_topk_val.gpu_addr); mm_argtable_set_addr(at_, 3, sc_df_topk_id.gpu_addr);
            mm_argtable_set_addr(at_, 4, tpa);
            mm_enc_set_argtable(ctx_, at_); mm_enc_dispatch_tg(ctx_, K_tot, 1, 1, 256, 1, 1);
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
        if (pruned) {
            int32_t* ids = (int32_t*)sc_df_topk_id.cpu_ptr;
            uint32_t v_tail_off = Qwen36Config::VOCAB_SIZE - 320u;
            for (uint32_t i = 0; i < K_tot * 16u; ++i) {
                if ((uint32_t)ids[i] >= df_prune_v_) ids[i] = (int32_t)(v_tail_off + ((uint32_t)ids[i] - df_prune_v_));
            }
        }
    }

    // ---- MTP step helper ----
    void enc_mtp_step(uint64_t h_in_addr, uint32_t B, bool is_prefill, uint32_t start_pos, uint32_t slot,
                      bool compute_logits, uint64_t tok_ids_override = 0, uint64_t pos_ids_override = 0,
                      bool use_pruned_greedy = false, uint32_t draft_out_idx = 0,
                      uint64_t slot_ids_override = 0, uint32_t batch_stride_a = 0, uint32_t batch_off_a = 0,
                      uint64_t batch_out_b_addr = 0) {
        struct { uint32_t R, H; float eps; } mp{B, Qwen36Config::H, Qwen36Config::RMS_EPS};
        mm_enc_set_pipeline(ctx_, p_mtp_norm_cat);
        mm_argtable_set_addr(at_, 0, tok_ids_override ? tok_ids_override : sc_mtp_toks.gpu_addr);
        mm_argtable_set_addr(at_, 1, W_.embed_tokens.w.gpu_addr);
        mm_argtable_set_addr(at_, 2, W_.embed_tokens.s.gpu_addr);
        mm_argtable_set_addr(at_, 3, W_.embed_tokens.b.gpu_addr);
        mm_argtable_set_addr(at_, 4, h_in_addr);
        mm_argtable_set_addr(at_, 5, W_.mtp.pre_fc_norm_emb.gpu_addr);
        mm_argtable_set_addr(at_, 6, W_.mtp.pre_fc_norm_hid.gpu_addr);
        mm_argtable_set_addr(at_, 7, sc_mtp_in4096.gpu_addr);
        mm_argtable_set_addr(at_, 8, mm_push_constants(ctx_, &mp, sizeof(mp)));
        mm_enc_set_argtable(ctx_, at_);
        mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
        mm_enc_barrier(ctx_);

        enc_linear(W_.mtp.fc, sc_mtp_in4096.gpu_addr, 0, sc_mtp_h.gpu_addr, B, 1u, true);

        const auto& ml = W_.mtp.layer0;
        enc_rmsnorm(sc_mtp_h.gpu_addr, ml.attn_norm.gpu_addr, sc_norm.gpu_addr, B);
        enc_fa_layer(ml.fa, kv_mtp_k, kv_mtp_v, sc_norm.gpu_addr, sc_mtp_h.gpu_addr, B, is_prefill, start_pos, slot, pos_ids_override, slot_ids_override);
        enc_rmsnorm(sc_mtp_h.gpu_addr, ml.ffn_norm.gpu_addr, sc_norm.gpu_addr, B);
        enc_moe_block(ml.moe, sc_norm.gpu_addr, sc_mtp_h.gpu_addr, B);

        if (compute_logits) {
            enc_rmsnorm(sc_mtp_h.gpu_addr, W_.mtp.norm.gpu_addr, sc_norm.gpu_addr, B);
            if (use_pruned_greedy && B == 1 && draft_v_head_ > 0 && draft_v_head_ < Qwen36Config::VOCAB_SIZE - 320u) {
                uint32_t v_head = draft_v_head_, v_tail = 320u, v_tail_off = Qwen36Config::VOCAB_SIZE - v_tail;
                uint32_t v_tot = v_head + v_tail;
                struct { uint32_t V_head, V_tail, V_tail_off, K; } dlp{v_head, v_tail, v_tail_off, Qwen36Config::H};
                mm_enc_set_pipeline(ctx_, p_draft_lm);
                mm_argtable_set_addr(at_, 0, sc_norm.gpu_addr);
                mm_argtable_set_addr(at_, 1, W_.lm_head.w.gpu_addr);
                mm_argtable_set_addr(at_, 2, W_.lm_head.s.gpu_addr);
                mm_argtable_set_addr(at_, 3, W_.lm_head.b.gpu_addr);
                mm_argtable_set_addr(at_, 4, sc_logits.gpu_addr);
                mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &dlp, sizeof(dlp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, (v_tot + 7u) >> 3, 1, 1, 128, 1, 1);
                mm_enc_barrier(ctx_);

                struct { uint32_t B, V, blocks; } ap{1u, v_tot, ARGMAX_BLOCKS};
                mm_enc_set_pipeline(ctx_, p_argmax_s1);
                mm_argtable_set_addr(at_, 0, sc_logits.gpu_addr);
                mm_argtable_set_addr(at_, 1, sc_blk_val.gpu_addr);
                mm_argtable_set_addr(at_, 2, sc_blk_idx.gpu_addr);
                mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &ap, sizeof(ap)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, ARGMAX_BLOCKS, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);

                struct { uint32_t V_head, V_tail, V_tail_off, blocks, out_idx; } d2p{v_head, v_tail, v_tail_off, ARGMAX_BLOCKS, draft_out_idx};
                mm_enc_set_pipeline(ctx_, p_draft_arg2);
                mm_argtable_set_addr(at_, 0, sc_blk_val.gpu_addr);
                mm_argtable_set_addr(at_, 1, sc_blk_idx.gpu_addr);
                mm_argtable_set_addr(at_, 2, sc_tok_ids.gpu_addr);
                mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &d2p, sizeof(d2p)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, 1, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            } else if (use_pruned_greedy && B > 1 && batch_stride_a > 0) {
                uint32_t v_head = (draft_v_head_ > 0 && draft_v_head_ < Qwen36Config::VOCAB_SIZE - 320u) ? draft_v_head_ : 65536u;
                uint32_t v_tail = 320u, v_tail_off = Qwen36Config::VOCAB_SIZE - v_tail;
                uint32_t v_tot = v_head + v_tail;
                struct { uint32_t M, V_head, V_tail, V_tail_off, K; } plp{B, v_head, v_tail, v_tail_off, Qwen36Config::H};
                mm_enc_set_pipeline(ctx_, p_draft_lm_nax_m8);
                mm_argtable_set_addr(at_, 0, sc_norm.gpu_addr);
                mm_argtable_set_addr(at_, 1, W_.lm_head.w.gpu_addr);
                mm_argtable_set_addr(at_, 2, W_.lm_head.s.gpu_addr);
                mm_argtable_set_addr(at_, 3, W_.lm_head.b.gpu_addr);
                mm_argtable_set_addr(at_, 4, sc_logits.gpu_addr);
                mm_argtable_set_addr(at_, 5, mm_push_constants(ctx_, &plp, sizeof(plp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, (v_tot + 31u) >> 5, 1, 1, 128, 1, 1);
                mm_enc_barrier(ctx_);

                struct { uint32_t B, V, blocks; } ap{B, v_tot, ARGMAX_BLOCKS};
                mm_enc_set_pipeline(ctx_, p_argmax_s1);
                mm_argtable_set_addr(at_, 0, sc_logits.gpu_addr);
                mm_argtable_set_addr(at_, 1, sc_blk_val.gpu_addr);
                mm_argtable_set_addr(at_, 2, sc_blk_idx.gpu_addr);
                mm_argtable_set_addr(at_, 3, mm_push_constants(ctx_, &ap, sizeof(ap)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, ARGMAX_BLOCKS, B, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);

                struct { uint32_t B, V_head, V_tail, V_tail_off, blocks, stride_a, off_a; } bp{
                    B, v_head, v_tail, v_tail_off, ARGMAX_BLOCKS, batch_stride_a, batch_off_a};
                mm_enc_set_pipeline(ctx_, p_draft_arg2_batch);
                mm_argtable_set_addr(at_, 0, sc_blk_val.gpu_addr);
                mm_argtable_set_addr(at_, 1, sc_blk_idx.gpu_addr);
                mm_argtable_set_addr(at_, 2, sc_tok_ids.gpu_addr);
                mm_argtable_set_addr(at_, 3, batch_out_b_addr);
                mm_argtable_set_addr(at_, 4, mm_push_constants(ctx_, &bp, sizeof(bp)));
                mm_enc_set_argtable(ctx_, at_);
                mm_enc_dispatch_tg(ctx_, B, 1, 1, 256, 1, 1);
                mm_enc_barrier(ctx_);
            } else {
                enc_linear(W_.lm_head, sc_norm.gpu_addr, 0, sc_logits.gpu_addr, B, 0u, true);
                enc_argmax(sc_logits.gpu_addr, B);
            }
        }
    }

    // ---- Sampling helpers (exact lossless for T=0 AND T>0, 4-wide SIMD max + zero-alloc reuse!) ----
    static FilteredDist build_filtered_dist(const float* logits, uint32_t V, float temp, int32_t top_k, float top_p, int32_t known_argmax = -1) {
        FilteredDist d;
        float mx = -1e30f;
        if (known_argmax >= 0 && (uint32_t)known_argmax < V) {
            mx = logits[known_argmax];
        } else {
            uint32_t i = 0;
            #if defined(__aarch64__)
            float32x4_t vm0 = vdupq_n_f32(-1e30f), vm1 = vm0, vm2 = vm0, vm3 = vm0;
            for (; i + 15u < V; i += 16u) {
                vm0 = vmaxq_f32(vm0, vld1q_f32(logits + i));
                vm1 = vmaxq_f32(vm1, vld1q_f32(logits + i + 4u));
                vm2 = vmaxq_f32(vm2, vld1q_f32(logits + i + 8u));
                vm3 = vmaxq_f32(vm3, vld1q_f32(logits + i + 12u));
            }
            mx = vmaxvq_f32(vmaxq_f32(vmaxq_f32(vm0, vm1), vmaxq_f32(vm2, vm3)));
            #endif
            for (; i < V; ++i) if (logits[i] > mx) mx = logits[i];
        }
        float eff_t = std::max(temp, 1e-4f);
        float inv_t = 1.0f / eff_t;
        float cut = mx - 18.0f * eff_t;
        static thread_local std::vector<std::pair<float, int32_t>> cand;
        cand.clear();
        uint32_t j = 0;
        #if defined(__aarch64__)
        float32x4_t vcut = vdupq_n_f32(cut);
        for (; j + 15u < V; j += 16u) {
            uint32x4_t m0 = vcgeq_f32(vld1q_f32(logits + j),       vcut);
            uint32x4_t m1 = vcgeq_f32(vld1q_f32(logits + j + 4u),  vcut);
            uint32x4_t m2 = vcgeq_f32(vld1q_f32(logits + j + 8u),  vcut);
            uint32x4_t m3 = vcgeq_f32(vld1q_f32(logits + j + 12u), vcut);
            uint32x4_t any = vorrq_u32(vorrq_u32(m0, m1), vorrq_u32(m2, m3));
            if (vmaxvq_u32(any)) {
                for (uint32_t k = 0; k < 16u; ++k) {
                    float v = logits[j + k];
                    if (v >= cut) cand.emplace_back(v, (int32_t)(j + k));
                }
            }
        }
        #endif
        for (; j < V; ++j) {
            float v = logits[j];
            if (v >= cut) cand.emplace_back(v, (int32_t)j);
        }
        if (top_k > 0 && (int32_t)cand.size() > top_k) {
            std::partial_sort(cand.begin(), cand.begin() + top_k, cand.end(),
                              [](const auto& a, const auto& b) { return a.first > b.first; });
            cand.resize((size_t)top_k);
        } else {
            std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        }
        double sum = 0.0;
        d.items.resize(cand.size());
        for (size_t j = 0; j < cand.size(); ++j) {
            float e = std::exp((cand[j].first - mx) * inv_t);
            d.items[j] = {cand[j].second, e};
            sum += e;
        }
        float inv_s = (float)(1.0 / sum);
        for (auto& kv : d.items) kv.second *= inv_s;
        if (top_p > 0.0f && top_p < 1.0f) {
            double acc = 0.0;
            size_t keep = d.items.size();
            for (size_t j = 0; j < d.items.size(); ++j) {
                acc += d.items[j].second;
                if (acc >= top_p) { keep = j + 1; break; }
            }
            d.items.resize(keep);
            double s2 = 0.0;
            for (const auto& kv : d.items) s2 += kv.second;
            float inv2 = (float)(1.0 / s2);
            for (auto& kv : d.items) kv.second *= inv2;
        }
        return d;
    }

    static float dist_prob(const FilteredDist& d, int32_t tok) {
        for (const auto& kv : d.items) if (kv.first == tok) return kv.second;
        return 0.0f;
    }

    static int32_t sample_dist(const FilteredDist& d, SamplingParams& sp) {
        double u = sp.rand01(), acc = 0.0;
        for (const auto& kv : d.items) {
            acc += kv.second;
            if (u <= acc) return kv.first;
        }
        return d.items.back().first;
    }

    static FilteredDist build_residual_dist(const FilteredDist& p, const FilteredDist& q) {
        FilteredDist r;
        r.items.reserve(p.items.size());
        double sum = 0.0;
        for (const auto& kv : p.items) {
            float diff = kv.second - dist_prob(q, kv.first);
            if (diff > 0.0f) { r.items.emplace_back(kv.first, diff); sum += diff; }
        }
        if (sum <= 0.0) return p;
        float inv = (float)(1.0 / sum);
        for (auto& kv : r.items) kv.second *= inv;
        return r;
    }

    static int32_t sample_residual(const FilteredDist& p, const FilteredDist& q, SamplingParams& sp) {
        std::vector<std::pair<int32_t, float>> res;
        res.reserve(p.items.size());
        double sum = 0.0;
        for (const auto& kv : p.items) {
            float diff = kv.second - dist_prob(q, kv.first);
            if (diff > 0.0f) { res.emplace_back(kv.first, diff); sum += diff; }
        }
        if (sum <= 0.0) return sample_dist(p, sp);
        double u = sp.rand01() * sum, acc = 0.0;
        for (const auto& kv : res) {
            acc += kv.second;
            if (u <= acc) return kv.first;
        }
        return res.back().first;
    }

    static FilteredDist build_filtered_dist_from_topk(const float* vals, const int32_t* ids, uint32_t K, float temp, float top_p) {
        FilteredDist d;
        if (K == 0u) return d;
        float mx = vals[0];
        float eff_t = std::max(temp, 1e-4f);
        float inv_t = 1.0f / eff_t;
        float cut = mx - 18.0f * eff_t;
        d.items.reserve(K);
        double sum = 0.0;
        for (uint32_t j = 0u; j < K; ++j) {
            float v = vals[j];
            if (v < cut && j > 0u) break;
            float e = std::exp((v - mx) * inv_t);
            d.items.emplace_back(ids[j], e);
            sum += e;
        }
        float inv_s = (float)(1.0 / sum);
        for (auto& kv : d.items) kv.second *= inv_s;
        if (top_p > 0.0f && top_p < 1.0f) {
            double acc = 0.0;
            size_t keep = d.items.size();
            for (size_t j = 0; j < d.items.size(); ++j) {
                acc += d.items[j].second;
                if (acc >= top_p) { keep = j + 1; break; }
            }
            d.items.resize(keep);
            double s2 = 0.0;
            for (const auto& kv : d.items) s2 += kv.second;
            float inv2 = (float)(1.0 / s2);
            for (auto& kv : d.items) kv.second *= inv2;
        }
        return d;
    }

    FilteredDist build_row_dist(uint32_t row, const SamplingParams& sp) const {
        if (last_topk_k_ > 0u && sp.top_k >= 1 && (uint32_t)sp.top_k <= last_topk_k_) {
            const float* tv = (const float*)sc_ver_topk_val.cpu_ptr + (uint64_t)row * last_topk_k_;
            const int32_t* ti = (const int32_t*)sc_ver_topk_id.cpu_ptr + (uint64_t)row * last_topk_k_;
            return build_filtered_dist_from_topk(tv, ti, (uint32_t)sp.top_k, sp.temperature, sp.top_p);
        }
        const float* lg = (const float*)sc_logits.cpu_ptr + (uint64_t)row * Qwen36Config::VOCAB_SIZE;
        return build_filtered_dist(lg, Qwen36Config::VOCAB_SIZE, sp.temperature, sp.top_k, sp.top_p,
                                   ((const int32_t*)sc_argmax_out.cpu_ptr)[row]);
    }

    int32_t sample_row(uint32_t row, SamplingParams& sp) {
        if (sp.temperature <= 1e-5f) return ((const int32_t*)sc_argmax_out.cpu_ptr)[row];
        auto d = build_row_dist(row, sp);
        return sample_dist(d, sp);
    }

    // ---- Slot & Prefix Cache Management ----
    void slot_reset(uint32_t slot, bool zero_gdn = true) {
        slots_[slot].pos = 0;
        slots_[slot].mtp_pos = 0;
        slots_[slot].df_len = 0;
        slots_[slot].df_start = 0;
        slots_[slot].pending_mtp_cnt = 0;
        slots_[slot].gdn_buf = 0;
        slots_[slot].pending_gdn_commit = 0;
        slots_[slot].pending_gdn_use_map = false;
        slots_[slot].pending_fa_copy_cnt = 0;
        slots_[slot].pending_df_cnt = 0;
        slots_[slot].pending_df_use_map = false;
        slots_[slot].pending_split_pt = 0;
        slots_[slot].pending_split_gdn_buf = 0;
        slots_[slot].active = false;
        slots_[slot].mtp_primed = false;
        slots_[slot].is_multimodal = false;
        slots_[slot].rope_delta = 0;
        slot_rope_delta_[slot] = 0;
        slots_[slot].prompt_tokens.clear();
        slots_[slot].token_hist.clear();
        slots_[slot].ngram_streak = 0;
        slots_[slot].ngram_cooldown = 0;
        if (zero_gdn) {
            for (uint32_t gi = 0; gi < Qwen36Config::NUM_GDN_LAYERS; ++gi) {
                size_t conv_s = 3ull * Qwen36Config::GDN_CONV_DIM * 2ull;
                size_t ssm_s  = Qwen36Config::GDN_V_HEADS * 128ull * 128ull * 4ull;
                std::memset((uint8_t*)gdn_conv[gi].cpu_ptr + slot * conv_s, 0, conv_s);
                std::memset((uint8_t*)gdn_conv[gi].cpu_ptr + (slot + max_slots_) * conv_s, 0, conv_s);
                std::memset((uint8_t*)gdn_ssm[gi].cpu_ptr + slot * ssm_s, 0, ssm_s);
                std::memset((uint8_t*)gdn_ssm[gi].cpu_ptr + (slot + max_slots_) * ssm_s, 0, ssm_s);
            }
        }
    }

    void slot_release(uint32_t slot) {
        if (slot < max_slots_) {
            flush_slot_pending(slot);
            slots_[slot].active = false;
            release_slot_kv(slot);
        }
    }

    void slot_save_prefix(uint32_t slot, bool with_logits = true, uint32_t snap_len = 0, bool use_split_state = false) {
        if (slot >= max_slots_ || slots_[slot].is_multimodal) return;
        if (!use_split_state && snap_len == 0u && slots_[slot].pending_split_pt > 0u) {
            uint32_t sp_len = slots_[slot].pending_split_pt;
            slots_[slot].pending_split_pt = 0u;
            slot_save_prefix(slot, false, sp_len, true);
        }
        uint32_t n_tok = snap_len ? snap_len : slots_[slot].pos;
        if (n_tok < 128 || slots_[slot].prompt_tokens.size() < n_tok) return;
        if (!use_split_state) flush_slot_pending(slot);
        const auto& toks = slots_[slot].prompt_tokens;
        for (auto& ex : prefix_cache_) {
            if (ex.pos == n_tok && ex.tokens.size() == n_tok &&
                std::memcmp(ex.tokens.data(), toks.data(), n_tok * sizeof(int32_t)) == 0 &&
                (!with_logits || !ex.last_logits.empty())) {
                ex.lru_tick = ++prefix_lru_;
                return;
            }
        }
        PrefixSnapshot snap;
        snap.tokens.assign(toks.begin(), toks.begin() + n_tok);
        snap.pos = n_tok;
        snap.mtp_pos = slots_[slot].mtp_pos;
        snap.mtp_primed = slots_[slot].mtp_primed;
        snap.lru_tick = ++prefix_lru_;
        bool save_df = (!use_split_state && W_.dflash.loaded && slots_[slot].df_len == n_tok);
        if (save_df) {
            snap.df_len = n_tok;
            snap.df_start = slots_[slot].df_start;
        }

        // Compute exact GPU buffer layout (single compact GPU DMA buffer -> 1-2ms save & restore!)
        auto align256 = [](size_t x) -> size_t { return (x + 255ull) & ~255ull; };
        size_t off = 0;
        size_t fa_hb = (size_t)n_tok * Qwen36Config::FA_HEAD_DIM * 2ull;
        size_t fa_kv_sz = fa_hb * Qwen36Config::FA_KV_HEADS;
        for (uint32_t fi = 0; fi < Qwen36Config::NUM_FA_LAYERS; ++fi) {
            snap.off_fa_k[fi] = off; off = align256(off + fa_kv_sz);
            snap.off_fa_v[fi] = off; off = align256(off + fa_kv_sz);
        }
        size_t mtp_hb = (size_t)snap.mtp_pos * Qwen36Config::FA_HEAD_DIM * 2ull;
        size_t mtp_kv_sz = mtp_hb * Qwen36Config::FA_KV_HEADS;
        if (snap.mtp_primed && snap.mtp_pos > 0 && kv_mtp_k.buf) {
            snap.off_mtp_k = off; off = align256(off + mtp_kv_sz);
            snap.off_mtp_v = off; off = align256(off + mtp_kv_sz);
        }
        size_t conv_s = 3ull * Qwen36Config::GDN_CONV_DIM * 2ull;
        size_t ssm_s  = Qwen36Config::GDN_V_HEADS * 128ull * 128ull * 4ull;
        for (uint32_t gi = 0; gi < Qwen36Config::NUM_GDN_LAYERS; ++gi) {
            snap.off_gdn_conv[gi] = off; off = align256(off + conv_s);
            snap.off_gdn_ssm[gi]  = off; off = align256(off + ssm_s);
        }
        size_t h_sz = Qwen36Config::H * 2ull;
        snap.off_h_last = off; off = align256(off + h_sz);
        size_t df_s_b = (size_t)DF_RING * Qwen36Config::DF_KV_HEADS * Qwen36Config::DF_HEAD_DIM * 2ull;
        if (save_df) {
            for (uint32_t l = 0; l < Qwen36Config::DF_LAYERS; ++l) {
                snap.off_df_k[l] = off; off = align256(off + df_s_b);
                snap.off_df_v[l] = off; off = align256(off + df_s_b);
            }
        }
        if (off > MAX_PREFIX_BYTES) return;

        // Evict LRU before allocating new GPU snapshot to strictly bound peak RSS (<= 4 snaps & <= 8 GiB)!
        auto cur_prefix_bytes = [&]() -> size_t {
            size_t tot = 0;
            for (const auto& sn : prefix_cache_) tot += sn.gpu_bytes;
            return tot;
        };
        while (!prefix_cache_.empty() &&
               (prefix_cache_.size() >= MAX_PREFIX_SNAPS || cur_prefix_bytes() + off > MAX_PREFIX_BYTES)) {
            auto victim = std::min_element(prefix_cache_.begin(), prefix_cache_.end(),
                                           [](const auto& a, const auto& b) { return a.lru_tick < b.lru_tick; });
            if (victim->gpu_buf) { mm_buf_free(ctx_, victim->gpu_buf); victim->gpu_buf = nullptr; }
            prefix_cache_.erase(victim);
        }
        snap.gpu_buf = mm_buf_alloc(ctx_, off);
        if (!snap.gpu_buf) return;
        snap.gpu_bytes = off;
        mm_residency_commit(ctx_);

        size_t head_stride_b = (size_t)kv_pool_tokens_ * Qwen36Config::FA_HEAD_DIM * 2ull;
        size_t base_b        = (size_t)slot_kv_base_[slot] * Qwen36Config::FA_HEAD_DIM * 2ull;
        uint32_t gbuf = use_split_state ? slots_[slot].pending_split_gdn_buf : slots_[slot].gdn_buf;
        uint32_t gslot = slot + (gbuf ? max_slots_ : 0u);

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        for (uint32_t fi = 0; fi < Qwen36Config::NUM_FA_LAYERS; ++fi) {
            for (uint32_t h = 0; h < Qwen36Config::FA_KV_HEADS; ++h) {
                size_t src_off = h * head_stride_b + base_b;
                mm_enc_copy_buf(ctx_, kv_fa_k[fi].buf, kv_fa_k[fi].offset + src_off,
                                snap.gpu_buf, snap.off_fa_k[fi] + h * fa_hb, fa_hb);
                mm_enc_copy_buf(ctx_, kv_fa_v[fi].buf, kv_fa_v[fi].offset + src_off,
                                snap.gpu_buf, snap.off_fa_v[fi] + h * fa_hb, fa_hb);
            }
        }
        if (snap.mtp_primed && snap.mtp_pos > 0 && kv_mtp_k.buf) {
            for (uint32_t h = 0; h < Qwen36Config::FA_KV_HEADS; ++h) {
                size_t src_off = h * head_stride_b + base_b;
                mm_enc_copy_buf(ctx_, kv_mtp_k.buf, kv_mtp_k.offset + src_off,
                                snap.gpu_buf, snap.off_mtp_k + h * mtp_hb, mtp_hb);
                mm_enc_copy_buf(ctx_, kv_mtp_v.buf, kv_mtp_v.offset + src_off,
                                snap.gpu_buf, snap.off_mtp_v + h * mtp_hb, mtp_hb);
            }
        }
        for (uint32_t gi = 0; gi < Qwen36Config::NUM_GDN_LAYERS; ++gi) {
            mm_enc_copy_buf(ctx_, gdn_conv[gi].buf, gdn_conv[gi].offset + gslot * conv_s,
                            snap.gpu_buf, snap.off_gdn_conv[gi], conv_s);
            mm_enc_copy_buf(ctx_, gdn_ssm[gi].buf, gdn_ssm[gi].offset + gslot * ssm_s,
                            snap.gpu_buf, snap.off_gdn_ssm[gi], ssm_s);
        }
        const Slice& h_src = use_split_state ? slot_h_split[slot] : slot_h_last[slot];
        mm_enc_copy_buf(ctx_, h_src.buf, h_src.offset,
                        snap.gpu_buf, snap.off_h_last, h_sz);
        if (save_df) {
            for (uint32_t l = 0; l < Qwen36Config::DF_LAYERS; ++l) {
                mm_enc_copy_buf(ctx_, df_k_ring[l].buf, df_k_ring[l].offset + slot * df_s_b,
                                snap.gpu_buf, snap.off_df_k[l], df_s_b);
                mm_enc_copy_buf(ctx_, df_v_ring[l].buf, df_v_ring[l].offset + slot * df_s_b,
                                snap.gpu_buf, snap.off_df_v[l], df_s_b);
            }
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);

        if (with_logits) {
            snap.last_logits.resize(Qwen36Config::VOCAB_SIZE);
            std::memcpy(snap.last_logits.data(), sc_logits.cpu_ptr, (size_t)Qwen36Config::VOCAB_SIZE * sizeof(float));
            snap.first_argmax = ((const int32_t*)sc_argmax_out.cpu_ptr)[0];
        }
        prefix_cache_.push_back(std::move(snap));
    }

    uint32_t try_restore_prefix(uint32_t slot, const int32_t* toks, uint32_t n_toks, bool* exact_hit = nullptr) {
        if (exact_hit) *exact_hit = false;
        int best_i = -1;
        uint32_t best_len = 0;
        for (size_t i = 0; i < prefix_cache_.size(); ++i) {
            const auto& sn = prefix_cache_[i];
            if (!sn.gpu_buf) continue;
            bool ok_len = (sn.pos < n_toks) || (sn.pos == n_toks && !sn.last_logits.empty());
            if (ok_len && sn.pos <= slot_kv_cap_[slot] && sn.pos > best_len) {
                if (std::memcmp(sn.tokens.data(), toks, sn.pos * sizeof(int32_t)) == 0) {
                    best_len = sn.pos; best_i = (int)i;
                }
            }
        }
        if (best_i < 0) return 0;

        auto& snap = prefix_cache_[best_i];
        snap.lru_tick = ++prefix_lru_;
        size_t head_stride_b = (size_t)kv_pool_tokens_ * Qwen36Config::FA_HEAD_DIM * 2ull;
        size_t base_b        = (size_t)slot_kv_base_[slot] * Qwen36Config::FA_HEAD_DIM * 2ull;
        size_t fa_hb = (size_t)snap.pos * Qwen36Config::FA_HEAD_DIM * 2ull;
        size_t mtp_hb = (size_t)snap.mtp_pos * Qwen36Config::FA_HEAD_DIM * 2ull;
        size_t conv_s = 3ull * Qwen36Config::GDN_CONV_DIM * 2ull;
        size_t ssm_s  = Qwen36Config::GDN_V_HEADS * 128ull * 128ull * 4ull;
        size_t h_sz   = Qwen36Config::H * 2ull;
        size_t df_s_b = (size_t)DF_RING * Qwen36Config::DF_KV_HEADS * Qwen36Config::DF_HEAD_DIM * 2ull;

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        for (uint32_t fi = 0; fi < Qwen36Config::NUM_FA_LAYERS; ++fi) {
            for (uint32_t h = 0; h < Qwen36Config::FA_KV_HEADS; ++h) {
                size_t dst_off = h * head_stride_b + base_b;
                mm_enc_copy_buf(ctx_, snap.gpu_buf, snap.off_fa_k[fi] + h * fa_hb,
                                kv_fa_k[fi].buf, kv_fa_k[fi].offset + dst_off, fa_hb);
                mm_enc_copy_buf(ctx_, snap.gpu_buf, snap.off_fa_v[fi] + h * fa_hb,
                                kv_fa_v[fi].buf, kv_fa_v[fi].offset + dst_off, fa_hb);
            }
        }
        if (snap.mtp_primed && snap.mtp_pos > 0 && kv_mtp_k.buf) {
            for (uint32_t h = 0; h < Qwen36Config::FA_KV_HEADS; ++h) {
                size_t dst_off = h * head_stride_b + base_b;
                mm_enc_copy_buf(ctx_, snap.gpu_buf, snap.off_mtp_k + h * mtp_hb,
                                kv_mtp_k.buf, kv_mtp_k.offset + dst_off, mtp_hb);
                mm_enc_copy_buf(ctx_, snap.gpu_buf, snap.off_mtp_v + h * mtp_hb,
                                kv_mtp_v.buf, kv_mtp_v.offset + dst_off, mtp_hb);
            }
        }
        for (uint32_t gi = 0; gi < Qwen36Config::NUM_GDN_LAYERS; ++gi) {
            mm_enc_copy_buf(ctx_, snap.gpu_buf, snap.off_gdn_conv[gi],
                            gdn_conv[gi].buf, gdn_conv[gi].offset + slot * conv_s, conv_s);
            mm_enc_copy_buf(ctx_, snap.gpu_buf, snap.off_gdn_ssm[gi],
                            gdn_ssm[gi].buf, gdn_ssm[gi].offset + slot * ssm_s, ssm_s);
        }
        mm_enc_copy_buf(ctx_, snap.gpu_buf, snap.off_h_last,
                        slot_h_last[slot].buf, slot_h_last[slot].offset, h_sz);
        if (W_.dflash.loaded && snap.df_len > 0) {
            for (uint32_t l = 0; l < Qwen36Config::DF_LAYERS; ++l) {
                mm_enc_copy_buf(ctx_, snap.gpu_buf, snap.off_df_k[l],
                                df_k_ring[l].buf, df_k_ring[l].offset + slot * df_s_b, df_s_b);
                mm_enc_copy_buf(ctx_, snap.gpu_buf, snap.off_df_v[l],
                                df_v_ring[l].buf, df_v_ring[l].offset + slot * df_s_b, df_s_b);
            }
            slots_[slot].df_len = snap.pos;
            slots_[slot].df_start = snap.df_start;
        }
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);

        slots_[slot].pos = snap.pos;
        slots_[slot].mtp_pos = snap.mtp_pos;
        slots_[slot].mtp_primed = snap.mtp_primed;
        slots_[slot].gdn_buf = 0;
        if (snap.pos == n_toks && !snap.last_logits.empty()) {
            std::memcpy(sc_logits.cpu_ptr, snap.last_logits.data(), (size_t)Qwen36Config::VOCAB_SIZE * sizeof(float));
            ((int32_t*)sc_argmax_out.cpu_ptr)[0] = snap.first_argmax;
            last_topk_k_ = 0u;
            if (exact_hit) *exact_hit = true;
        }
        return snap.pos;
    }

    // ---- Batched Pending Flush + Prefix Probe + Multi-Slot Batched Short-Prompt Prefill ----
    void flush_all_pending_cmd() {
        bool any = false;
        for (uint32_t s = 0; s < max_slots_; ++s) {
            if (slots_[s].pending_fa_copy_cnt > 0 || slots_[s].pending_gdn_commit > 0 || slots_[s].pending_df_cnt > 0) {
                any = true; break;
            }
        }
        if (!any) return;
        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        enc_flush_all_pending();
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);
    }

    bool has_prefix_hit(const int32_t* toks, uint32_t n_toks) const {
        if (n_toks < 64u) return false;
        for (const auto& snap : prefix_cache_) {
            if (snap.pos == 0 || snap.tokens.size() < snap.pos || snap.pos > n_toks) continue;
            if (std::memcmp(snap.tokens.data(), toks, snap.pos * sizeof(int32_t)) == 0) return true;
        }
        return false;
    }

    int slot_prefill_batch(
        const uint32_t* slot_ids, const int32_t* const* toks_arr, const uint32_t* lens, uint32_t n_slots,
        const float* temps, const int32_t* top_ks, const float* top_ps, const uint64_t* seeds,
        int32_t* first_toks_out, double* pf_ms_out
    ) {
        if (n_slots < 2u || n_slots > max_slots_) return -1;
        uint32_t B_tot = 0u;
        PrefillSeg segs[MAX_SLOTS_CAP];
        for (uint32_t k = 0; k < n_slots; ++k) {
            if (slot_ids[k] >= max_slots_ || lens[k] == 0u || lens[k] > DF_PF_WIN || lens[k] >= max_ctx_) return -1;
            segs[k] = {slot_ids[k], B_tot, lens[k]};
            B_tot += lens[k];
        }
        if (B_tot == 0u || B_tot > DF_CAP_CAP) return -1;
        ensure_worker_qos();
        auto t0 = std::chrono::steady_clock::now();

        flush_all_pending_cmd();

        int32_t* ti = (int32_t*)sc_tok_ids.cpu_ptr;
        int32_t* si = (int32_t*)sc_slot_ids.cpu_ptr;
        uint32_t* pi = (uint32_t*)sc_pos_ids.cpu_ptr;

        bool any_greedy = false;
        int32_t shared_topk = -1;
        bool topk_uniform = true;
        for (uint32_t k = 0; k < n_slots; ++k) {
            uint32_t s = slot_ids[k];
            if (!alloc_slot_kv(s, std::min<uint32_t>(max_ctx_, lens[k] + 4096u))) {
                for (uint32_t j = 0; j < k; ++j) release_slot_kv(slot_ids[j]);
                return -1;
            }
            slot_reset(s, true);
            slots_[s].active = true;
            slots_[s].sp.temperature = temps[k];
            slots_[s].sp.top_k = top_ks[k];
            slots_[s].sp.top_p = top_ps[k];
            slots_[s].sp.rng_state = seeds[k] ? seeds[k] : 0x9E3779B97F4A7C15ull;
            slots_[s].prompt_tokens.assign(toks_arr[k], toks_arr[k] + lens[k]);
            slots_[s].df_start = 0u;
            slots_[s].df_len = lens[k];
            for (uint32_t i = 0; i < lens[k]; ++i) {
                uint32_t r = segs[k].row_off + i;
                ti[r] = toks_arr[k][i];
                si[r] = (int32_t)s;
                pi[r] = i;
            }
            if (temps[k] <= 1e-5f) {
                any_greedy = true;
            } else {
                if (top_ks[k] < 1 || top_ks[k] > 64) {
                    topk_uniform = false;
                } else if (shared_topk < 0) {
                    shared_topk = top_ks[k];
                } else if (shared_topk != top_ks[k]) {
                    topk_uniform = false;
                }
            }
        }
        uint32_t pf_topk = (topk_uniform && shared_topk >= 1) ? (uint32_t)shared_topk : 0u;
        bool need_argmax = any_greedy || (pf_topk == 0u);
        bool cap_df = (use_dflash_ && W_.dflash.loaded);

        mm_cmd_begin(ctx_);
        mm_enc_begin(ctx_);
        enc_forward_40layers_batched(segs, n_slots, B_tot, cap_df, pf_topk, need_argmax);
        mm_enc_end(ctx_);
        mm_cmd_submit_and_wait(ctx_, nullptr);

        for (uint32_t k = 0; k < n_slots; ++k) {
            uint32_t s = slot_ids[k];
            std::memcpy(slot_h_last[s].cpu_ptr,
                        (const uint8_t*)sc_attn_out.cpu_ptr + (size_t)k * Qwen36Config::H * 2ull,
                        Qwen36Config::H * 2ull);
            slots_[s].pos = lens[k];
            if (cap_df) {
                slots_[s].pending_df_row_off = segs[k].row_off;
                slots_[s].pending_df_pos = 0u;
                slots_[s].pending_df_cnt = lens[k];
                slots_[s].pending_df_use_map = false;
            }
            int32_t ftok = sample_row(k, slots_[s].sp);
            slots_[s].last_tok = ftok;
            slots_[s].token_hist = slots_[s].prompt_tokens;
            slots_[s].token_hist.push_back(ftok);
            if (first_toks_out) first_toks_out[k] = ftok;
        }
        if (pf_ms_out) *pf_ms_out = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }

    // ---- Prefill ----
    int slot_prefill(
        uint32_t slot, const int32_t* toks, uint32_t n_toks,
        float temperature, int32_t top_k, float top_p, uint64_t seed,
        uint32_t* cached_out, double* pf_ms_out, int32_t* first_tok_out,
        uint32_t init_need_tokens = 0u, const std::atomic<bool>* cancel_flag = nullptr
    ) {
        if (slot >= max_slots_ || n_toks == 0 || n_toks >= max_ctx_) return -1;
        ensure_worker_qos();
        auto t0 = std::chrono::steady_clock::now();

        // Flush any deferred DFlash taps from other slots in ONE batched pass before reusing sc_df_cap_h!
        bool any_other_df = false;
        for (uint32_t s = 0; s < max_slots_; ++s) {
            if (s != slot && slots_[s].pending_df_cnt > 0) { any_other_df = true; break; }
        }
        if (any_other_df) flush_all_pending_cmd();

        uint32_t need = (init_need_tokens > 0u)
                            ? std::min<uint32_t>(max_ctx_, std::max<uint32_t>(init_need_tokens, n_toks + 1u))
                            : std::min<uint32_t>(max_ctx_, n_toks + 4096u);
        if (!alloc_slot_kv(slot, need)) {
            fprintf(stderr, "[engine] ERROR: elastic FA KV pool exhausted for slot %u (need=%u)\n", slot, need);
            return -1;
        }

        slot_reset(slot, false);
        bool exact_hit = false;
        uint32_t cached = try_restore_prefix(slot, toks, n_toks, &exact_hit);
        if (cached == 0u) slot_reset(slot, true);
        if (cached_out) *cached_out = cached;

        slots_[slot].active = true;
        slots_[slot].sp.temperature = temperature;
        slots_[slot].sp.top_k = top_k;
        slots_[slot].sp.top_p = top_p;
        slots_[slot].sp.rng_state = seed ? seed : 0x9E3779B97F4A7C15ull;
        slots_[slot].prompt_tokens.assign(toks, toks + n_toks);

        uint32_t pos = cached;
        bool want_mtp = (use_mtp_ && W_.mtp.present && kv_mtp_k.buf && (!use_dflash_ || (c4_mtp_k_ > 0u && n_toks <= 2048u)));
        if (cached > 0 && !exact_hit && want_mtp && slots_[slot].mtp_primed) {
            ((int32_t*)sc_mtp_toks.cpu_ptr)[0] = toks[cached];
            ((int32_t*)sc_slot_ids.cpu_ptr)[0] = (int32_t)slot;
            ((uint32_t*)sc_pos_ids.cpu_ptr)[0] = cached - 1;
            mm_cmd_begin(ctx_);
            mm_enc_begin(ctx_);
            enc_mtp_step(slot_h_last[slot].gpu_addr, 1, false, cached - 1, slot, false);
            mm_enc_end(ctx_);
            mm_cmd_submit_and_wait(ctx_, nullptr);
            slots_[slot].mtp_pos = cached;
        }

        // Detect system / turn boundary (prefer 2nd-to-last <|im_end|>=248046 for shared-system prompts;
        // fall back to last <|im_end|> when there is no earlier boundary >=128 so Turn-1 -> Turn-2 caches ~100%!)
        uint32_t split_pt = 0u;
        if (!exact_hit && n_toks >= 256u && n_toks <= 65536u) {
            uint32_t seen_im_end = 0u;
            uint32_t first_im_end = 0u;
            for (uint32_t i = n_toks - 1u; i >= 128u; --i) {
                if (toks[i] == 248046) {
                    ++seen_im_end;
                    if (seen_im_end == 1u) first_im_end = i + 1u;
                    else if (seen_im_end == 2u) { split_pt = i + 1u; break; }
                }
            }
            if (split_pt == 0u && first_im_end >= 128u && first_im_end < n_toks) {
                split_pt = first_im_end;
            }
        }
        uint32_t last_chunk_snap = (!exact_hit && split_pt == 0u && n_toks > MAX_CHUNK + 64u && n_toks <= 65536u)
                                       ? (((n_toks - 1u) / MAX_CHUNK) * MAX_CHUNK)
                                       : 0u;

        // Move 37 R5: Accumulate ONLY the last DF_PF_WIN=512 rows into sc_df_cap_h[0..511] & defer ALL DFlash2 ingest until AFTER first token!
        uint32_t df_start_needed = (n_toks > DF_PF_WIN) ? (n_toks - DF_PF_WIN) : 0u;
        if (cached == 0u) {
            slots_[slot].df_start = df_start_needed;
        } else if (slots_[slot].df_len < cached || df_start_needed > cached) {
            slots_[slot].df_start = std::max(cached, df_start_needed);
        }
        uint32_t df_cap_base = std::max(cached, df_start_needed);
        uint32_t df_cap_accum = 0u;
        uint32_t last_B = 1u;
        bool flip_after_split = false;

        while (pos < n_toks) {
            if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
                return -2;
            }
            uint32_t rem_pf = n_toks - pos;
            uint32_t eff_pf_chunk = (pos >= 131072u) ? std::min<uint32_t>(pf_chunk_, 4096u) : pf_chunk_;
            uint32_t B = (rem_pf <= std::min<uint32_t>(MAX_CHUNK, eff_pf_chunk + 1024u))
                             ? rem_pf
                             : std::min<uint32_t>(eff_pf_chunk, rem_pf);
            uint32_t inline_sp_local = 0u;
            if (split_pt > pos && split_pt < pos + B) {
                uint32_t sp_loc = ((split_pt - pos) / 32u) * 32u;
                if (B >= 64u && !want_mtp && sp_loc >= 32u && (pos + sp_loc) >= 128u) {
                    // Move 37 R6.3: Inline 32-aligned split_pt checkpoint inside GDN WY+conv (ZERO tail chunk!)
                    inline_sp_local = sp_loc;
                } else {
                    B = split_pt - pos;
                }
            }
            if (last_chunk_snap > pos && last_chunk_snap < pos + B) B = last_chunk_snap - pos;
            last_B = B;
            bool is_last = (pos + B == n_toks);
            bool need_df = (use_dflash_ && W_.dflash.loaded && (pos + B > df_cap_base));
            uint32_t ing_off = (need_df && pos < df_cap_base) ? (df_cap_base - pos) : 0u;
            uint32_t ing_cnt = need_df ? (B - ing_off) : 0u;

            int32_t* ti = (int32_t*)sc_tok_ids.cpu_ptr;
            int32_t* si = (int32_t*)sc_slot_ids.cpu_ptr;
            uint32_t* pi = (uint32_t*)sc_pos_ids.cpu_ptr;
            for (uint32_t i = 0; i < B; ++i) {
                ti[i] = toks[pos + i]; si[i] = (int32_t)slot; pi[i] = pos + i;
            }

            uint32_t in_mask = slots_[slot].gdn_buf ? (1u << slot) : 0u;
            uint32_t out_gdn_buf = flip_after_split ? (slots_[slot].gdn_buf ^ 1u) : slots_[slot].gdn_buf;
            uint32_t out_mask = out_gdn_buf ? (1u << slot) : 0u;
            mm_cmd_begin(ctx_);
            mm_enc_begin(ctx_);
            uint32_t pf_topk = (is_last && temperature > 1e-5f && top_k >= 1 && top_k <= 64) ? (uint32_t)top_k : 0u;
            enc_forward_40layers(B, B, slot, pos, (B > 1), in_mask, out_mask, false, need_df, is_last, B - 1, 1,
                                 0u, 0u, 0u, 0u, 0u, ing_off, df_cap_accum, ing_cnt, pf_topk, inline_sp_local);

            if (need_df) {
                df_cap_accum += ing_cnt;
                slots_[slot].df_len = pos + B;
            }
            if (want_mtp) {
                uint32_t mtp_b = is_last ? (B > 1 ? B - 1 : 0) : B;
                if (mtp_b > 0) {
                    int32_t* mt = (int32_t*)sc_mtp_toks.cpu_ptr;
                    for (uint32_t i = 0; i < mtp_b; ++i) mt[i] = toks[pos + i + 1];
                    enc_mtp_step(sc_h.gpu_addr, mtp_b, (mtp_b > 1), pos, slot, false);
                    slots_[slot].mtp_pos = pos + mtp_b;
                    slots_[slot].mtp_primed = true;
                }
            }
            bool hit_split = ((pos + B == split_pt || pos + B == last_chunk_snap) && pos + B < n_toks);
            if (inline_sp_local > 0u) {
                mm_enc_copy_buf(ctx_, sc_h.buf, sc_h.offset + (size_t)(inline_sp_local - 1u) * Qwen36Config::H * 2ull,
                                slot_h_split[slot].buf, slot_h_split[slot].offset, Qwen36Config::H * 2ull);
            } else if (hit_split) {
                mm_enc_copy_buf(ctx_, sc_h.buf, sc_h.offset + (size_t)(B - 1) * Qwen36Config::H * 2ull,
                                slot_h_split[slot].buf, slot_h_split[slot].offset, Qwen36Config::H * 2ull);
            }
            mm_enc_end(ctx_);
            mm_cmd_submit_and_wait(ctx_, nullptr);
            slots_[slot].gdn_buf = out_gdn_buf;
            flip_after_split = false;
            if (inline_sp_local > 0u) {
                slots_[slot].pending_split_pt = pos + inline_sp_local;
                slots_[slot].pending_split_gdn_buf = out_gdn_buf ^ 1u;
            } else if (hit_split) {
                slots_[slot].pending_split_pt = pos + B;
                slots_[slot].pending_split_gdn_buf = slots_[slot].gdn_buf;
                flip_after_split = true;
            }
            pos += B;
        }
        if (df_cap_accum > 0u) {
            slots_[slot].pending_df_row_off = 0u;
            slots_[slot].pending_df_pos = df_cap_base;
            slots_[slot].pending_df_cnt = df_cap_accum;
        }

        if (!exact_hit) {
            std::memcpy(slot_h_last[slot].cpu_ptr,
                        (const uint8_t*)sc_h.cpu_ptr + (size_t)(last_B - 1) * Qwen36Config::H * 2ull,
                        Qwen36Config::H * 2ull);
        }

        slots_[slot].pos = n_toks;
        if (want_mtp && n_toks == 1) { slots_[slot].mtp_pos = 0; slots_[slot].mtp_primed = true; }

        int32_t first_tok = sample_row(0, slots_[slot].sp);
        slots_[slot].last_tok = first_tok;
        slots_[slot].token_hist = slots_[slot].prompt_tokens;
        slots_[slot].token_hist.push_back(first_tok);
        if (first_tok_out) *first_tok_out = first_tok;
        if (pf_ms_out) *pf_ms_out = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }

    // ---- Qwen3.6-VL Multimodal Prefill: GPU BF16 Embed Scatter + Exact 3D Interleaved M-RoPE ([11,11,10])! ----
    // Completely bypasses text-only prefix KV cache and sets slot_rope_delta_[slot] = mrope_delta so all
    // subsequent decode steps (DFlash2, N-Gram, AR) run 100% exact with ZERO decode-loop overhead!
    int slot_prefill_multimodal(
        uint32_t slot,
        const int32_t* input_ids, uint32_t n_toks,
        const int32_t* mm_positions, const uint16_t* mm_embeds_bf16, uint32_t num_mm_tokens,
        const int32_t* position_ids_3d, bool has_pos_3d, int32_t mrope_delta,
        float temperature, int32_t top_k, float top_p, uint64_t seed,
        double* pf_ms_out, int32_t* first_tok_out,
        uint32_t init_need_tokens = 0u, const std::atomic<bool>* cancel_flag = nullptr
    ) {
        if (slot >= max_slots_ || !input_ids || n_toks == 0u || n_toks >= max_ctx_) return -1;
        ensure_worker_qos();
        auto t0 = std::chrono::steady_clock::now();

        // Flush any deferred DFlash taps/commits from other slots before touching shared scratch!
        flush_all_pending_cmd();

        uint32_t need = (init_need_tokens > 0u)
                            ? std::min<uint32_t>(max_ctx_, std::max<uint32_t>(init_need_tokens, n_toks + 1u))
                            : std::min<uint32_t>(max_ctx_, n_toks + 4096u);
        if (!alloc_slot_kv(slot, need)) {
            fprintf(stderr, "[engine] ERROR: elastic FA KV pool exhausted for multimodal slot %u (need=%u)\n", slot, need);
            return -1;
        }

        slot_reset(slot, true);
        slots_[slot].active = true;
        slots_[slot].is_multimodal = true;
        slots_[slot].rope_delta = has_pos_3d ? mrope_delta : 0;
        slot_rope_delta_[slot] = slots_[slot].rope_delta;
        slots_[slot].mtp_primed = false;
        slots_[slot].sp.temperature = temperature;
        slots_[slot].sp.top_k = top_k;
        slots_[slot].sp.top_p = top_p;
        slots_[slot].sp.rng_state = seed ? seed : 0x9E3779B97F4A7C15ull;
        slots_[slot].prompt_tokens.assign(input_ids, input_ids + n_toks);

        // Sort (seq_pos, mm_idx) defensively so chunked streaming is O(1) per visual token
        std::vector<std::pair<uint32_t, uint32_t>> mm_order;
        if (num_mm_tokens > 0u && mm_positions && mm_embeds_bf16) {
            mm_order.reserve(num_mm_tokens);
            bool sorted = true;
            int32_t prev_p = -1;
            for (uint32_t i = 0; i < num_mm_tokens; ++i) {
                int32_t p = mm_positions[i];
                if (p >= 0 && (uint32_t)p < n_toks) {
                    if (p < prev_p) sorted = false;
                    prev_p = p;
                    mm_order.emplace_back((uint32_t)p, i);
                }
            }
            if (!sorted) {
                std::sort(mm_order.begin(), mm_order.end(),
                          [](const auto& a, const auto& b) { return a.first < b.first; });
            }
        }

        uint32_t df_start_needed = (n_toks > DF_PF_WIN) ? (n_toks - DF_PF_WIN) : 0u;
        slots_[slot].df_start = df_start_needed;
        uint32_t df_cap_base = df_start_needed;
        uint32_t df_cap_accum = 0u;
        uint32_t last_B = 1u;
        size_t mm_cur = 0u;
        uint32_t pos = 0u;
        constexpr size_t row_bytes = (size_t)Qwen36Config::H * sizeof(uint16_t);

        while (pos < n_toks) {
            if (cancel_flag && cancel_flag->load(std::memory_order_relaxed)) {
                return -2;
            }
            uint32_t rem_pf = n_toks - pos;
            uint32_t eff_pf_chunk = (pos >= 131072u) ? std::min<uint32_t>(pf_chunk_, 4096u) : pf_chunk_;
            uint32_t B = (rem_pf <= std::min<uint32_t>(MAX_CHUNK, eff_pf_chunk + 1024u))
                             ? rem_pf
                             : std::min<uint32_t>(eff_pf_chunk, rem_pf);
            last_B = B;
            bool is_last = (pos + B == n_toks);
            bool need_df = (use_dflash_ && W_.dflash.loaded && (pos + B > df_cap_base));
            uint32_t ing_off = (need_df && pos < df_cap_base) ? (df_cap_base - pos) : 0u;
            uint32_t ing_cnt = need_df ? (B - ing_off) : 0u;

            int32_t* ti = (int32_t*)sc_tok_ids.cpu_ptr;
            int32_t* si = (int32_t*)sc_slot_ids.cpu_ptr;
            uint32_t* pi = (uint32_t*)sc_pos_ids.cpu_ptr;
            for (uint32_t i = 0; i < B; ++i) {
                ti[i] = input_ids[pos + i];
                si[i] = (int32_t)slot;
                pi[i] = pos + i;
            }

            // Stage multimodal soft embeddings falling inside [pos, pos + B)
            while (mm_cur < mm_order.size() && mm_order[mm_cur].first < pos) ++mm_cur;
            uint32_t chunk_mm_cnt = 0u;
            int32_t* mm_pos_dst = (int32_t*)sc_mm_pos.cpu_ptr;
            uint16_t* mm_emb_dst = (uint16_t*)sc_mm_emb.cpu_ptr;
            while (mm_cur < mm_order.size() && mm_order[mm_cur].first < pos + B) {
                mm_pos_dst[chunk_mm_cnt] = (int32_t)(mm_order[mm_cur].first - pos);
                std::memcpy(mm_emb_dst + (size_t)chunk_mm_cnt * Qwen36Config::H,
                            mm_embeds_bf16 + (size_t)mm_order[mm_cur].second * Qwen36Config::H,
                            row_bytes);
                ++chunk_mm_cnt;
                ++mm_cur;
            }

            // Pack [B, 3] (T, H, W) 3D M-RoPE positions for this chunk
            uint64_t pos_3d_addr = 0ull;
            if (has_pos_3d && position_ids_3d) {
                int32_t* p3d_dst = (int32_t*)sc_pos_3d.cpu_ptr;
                const int32_t* t_row = position_ids_3d;
                const int32_t* h_row = position_ids_3d + (size_t)n_toks;
                const int32_t* w_row = position_ids_3d + 2ull * (size_t)n_toks;
                for (uint32_t i = 0; i < B; ++i) {
                    uint32_t g = pos + i;
                    p3d_dst[i * 3u + 0u] = t_row[g];
                    p3d_dst[i * 3u + 1u] = h_row[g];
                    p3d_dst[i * 3u + 2u] = w_row[g];
                }
                pos_3d_addr = sc_pos_3d.gpu_addr;
            }

            uint32_t mask = slots_[slot].gdn_buf ? (1u << slot) : 0u;
            uint32_t pf_topk = (is_last && temperature > 1e-5f && top_k >= 1 && top_k <= 64) ? (uint32_t)top_k : 0u;
            mm_cmd_begin(ctx_);
            mm_enc_begin(ctx_);
            enc_forward_40layers(B, B, slot, pos, (B > 1), mask, mask, false, need_df, is_last, B - 1, 1,
                                 0u, 0u, 0u, 0u, 0u, ing_off, df_cap_accum, ing_cnt, pf_topk, 0u,
                                 0u, 0ull, chunk_mm_cnt, pos_3d_addr);
            if (need_df) {
                df_cap_accum += ing_cnt;
                slots_[slot].df_len = pos + B;
            }
            mm_enc_end(ctx_);
            mm_cmd_submit_and_wait(ctx_, nullptr);
            pos += B;
        }
        if (df_cap_accum > 0u) {
            slots_[slot].pending_df_row_off = 0u;
            slots_[slot].pending_df_pos = df_cap_base;
            slots_[slot].pending_df_cnt = df_cap_accum;
        }

        std::memcpy(slot_h_last[slot].cpu_ptr,
                    (const uint8_t*)sc_h.cpu_ptr + (size_t)(last_B - 1) * Qwen36Config::H * 2ull,
                    Qwen36Config::H * 2ull);

        slots_[slot].pos = n_toks;
        int32_t first_tok = sample_row(0, slots_[slot].sp);
        slots_[slot].last_tok = first_tok;
        slots_[slot].token_hist = slots_[slot].prompt_tokens;
        slots_[slot].token_hist.push_back(first_tok);
        if (first_tok_out) *first_tok_out = first_tok;
        if (pf_ms_out) *pf_ms_out = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return 0;
    }

    // Zero-cost escalating 8-gram exact prompt-lookup (T=0 greedy only; returns matched draft length 0..max_k)
    static uint32_t lookup_ngram_8(const std::vector<int32_t>& hist, uint32_t max_k, int32_t* dst) {
        constexpr size_t NGRAM = 8;
        const size_t n = hist.size();
        if (n < NGRAM * 2u + 1u || max_k < 4u) return 0u;
        const int32_t* h = hist.data();
        const int32_t t0 = h[n - 1], t1 = h[n - 2], t2 = h[n - 3], t3 = h[n - 4];
        const int32_t t4 = h[n - 5], t5 = h[n - 6], t6 = h[n - 7], t7 = h[n - 8];
        for (size_t i = n - NGRAM - 1u; i >= NGRAM; --i) {
            if (h[i - 1] == t0 && h[i - 2] == t1 && h[i - 3] == t2 && h[i - 4] == t3 &&
                h[i - 5] == t4 && h[i - 6] == t5 && h[i - 7] == t6 && h[i - 8] == t7) {
                uint32_t avail = (uint32_t)std::min<size_t>(max_k, n - i);
                if (avail < 4u) continue;
                std::memcpy(dst, h + i, avail * sizeof(int32_t));
                return avail;
            }
        }
        return 0u;
    }

    // ---- Single-user Decode Step (Escalating 8-Gram Lookup -> DFlash2 Block-8 -> MTP -> AR) ----
    int step_c1(uint32_t slot, int32_t rem_tokens, int32_t* out_toks, int32_t* out_cnt, int32_t max_emit_cap = 8) {
        if (slot >= max_slots_ || !slots_[slot].active || rem_tokens <= 0) return -1;
        ensure_worker_qos();
        auto& sm = slots_[slot];

        // 0. Zero-Cost Escalating 8-Gram Prompt-Lookup Hybrid (strictly greedy T=0, 100% bit-exact AR parity!)
        if (sm.ngram_cooldown > 0u) --sm.ngram_cooldown;
        if (use_ngram_ && sm.ngram_cooldown == 0u && sm.sp.temperature <= 1e-5f && rem_tokens > 8 && max_emit_cap >= 16) {
            uint32_t target_k = (sm.ngram_streak >= 2u && max_emit_cap >= 64 && max_verify_b_ >= 64u) ? 63u : ((sm.ngram_streak >= 1u && max_emit_cap >= 32) ? 31u : 15u);
            uint32_t max_k = std::min<uint32_t>(target_k, std::min<uint32_t>((uint32_t)rem_tokens - 1u, (uint32_t)max_emit_cap - 1u));
            max_k = std::min<uint32_t>(max_k, max_verify_b_ - 1u);
            if (sm.pos + max_k + 3u < max_ctx_ && max_k >= 8u && ensure_slot_kv_room(slot, sm.pos + max_k + 3u)) {
                int32_t ng_toks[64];
                ng_toks[0] = sm.last_tok;
                uint32_t nk = lookup_ngram_8(sm.token_hist, max_k, ng_toks + 1u);
                if (nk >= 8u) {
                    uint32_t start = sm.pos;
                    uint32_t eff_B = nk + 1u;
                    int32_t* ti = (int32_t*)sc_tok_ids.cpu_ptr;
                    int32_t* si = (int32_t*)sc_slot_ids.cpu_ptr;
                    uint32_t* pi = (uint32_t*)sc_pos_ids.cpu_ptr;
                    for (uint32_t i = 0; i < eff_B; ++i) {
                        ti[i] = ng_toks[i]; si[i] = (int32_t)slot; pi[i] = start + i;
                    }
                    uint32_t in_mask  = sm.gdn_buf ? (1u << slot) : 0u;
                    uint32_t out_mask = sm.gdn_buf ? 0u : (1u << slot);
                    bool cap_df = (use_dflash_ && W_.dflash.loaded && sm.df_len == sm.pos);
                    mm_cmd_begin(ctx_);
                    mm_enc_begin(ctx_);
                    if (sm.pending_fa_copy_cnt > 0 || sm.pending_gdn_commit > 0 || sm.pending_df_cnt > 0) {
                        enc_flush_all_pending();
                    }
                    enc_forward_40layers(eff_B, eff_B, slot, start, false, in_mask, out_mask, true, cap_df, true, 0, eff_B,
                                         0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u);
                    mm_enc_end(ctx_);
                    mm_cmd_submit_and_wait(ctx_, nullptr);

                    const int32_t* targ = (const int32_t*)sc_argmax_out.cpu_ptr;
                    uint32_t acc = 0;
                    while (acc < nk && ng_toks[1u + acc] == targ[acc]) {
                        out_toks[acc] = ng_toks[1u + acc];
                        ++acc;
                    }
                    int32_t bonus = targ[acc];
                    out_toks[acc] = bonus;
                    uint32_t n_emit = acc + 1u;
                    if (n_emit == eff_B) {
                        sm.gdn_buf ^= 1u;
                        sm.pending_gdn_commit = 0;
                        sm.pending_gdn_use_map = false;
                    } else {
                        sm.pending_gdn_commit = n_emit;
                        sm.pending_gdn_row_off = 0;
                        sm.pending_gdn_use_map = false;
                    }
                    if (cap_df) {
                        sm.pending_df_row_off = 0u;
                        sm.pending_df_pos = start;
                        sm.pending_df_cnt = n_emit;
                        sm.pending_df_use_map = false;
                        sm.df_len = start + n_emit;
                    }
                    std::memcpy(slot_h_last[slot].cpu_ptr,
                                (const uint8_t*)sc_h.cpu_ptr + (size_t)(n_emit - 1u) * Qwen36Config::H * 2ull,
                                Qwen36Config::H * 2ull);
                    sm.pos = start + n_emit;
                    sm.last_tok = bonus;
                    sm.token_hist.insert(sm.token_hist.end(), out_toks, out_toks + n_emit);
                    sm.ngram_streak = (acc >= 12u) ? (sm.ngram_streak + 1u) : 0u;
                    if (acc < 6u) sm.ngram_cooldown = 24u;
                    spec_stats_.cycles += 1;
                    spec_stats_.proposed += nk;
                    spec_stats_.accepted += acc;
                    spec_stats_.emitted += n_emit;
                    *out_cnt = (int32_t)n_emit;
                    return 0;
                }
            }
        }
        sm.ngram_streak = 0;

        // 1. DFlash2 Block-8 Parallel Speculative Decode!
        if (use_dflash_ && W_.dflash.loaded && sm.df_len == sm.pos &&
            sm.pos + Qwen36Config::DF_BLOCK + 2 < max_ctx_ && rem_tokens > 1 &&
            ensure_slot_kv_room(slot, sm.pos + Qwen36Config::DF_BLOCK + 2u)) {
            constexpr uint32_t BS   = Qwen36Config::DF_BLOCK;
            constexpr uint32_t K    = BS - 1u;
            constexpr uint32_t TOPK = Qwen36Config::DF_SEL_TOPK;
            constexpr uint32_t RANK = Qwen36Config::DF_SEL_RANK;
            uint32_t start = sm.pos;

            bool had_rb = (sm.pending_gdn_commit > 0u);
            auto t_df0 = std::chrono::steady_clock::now();
            dflash2_draft_block(slot, sm.last_tok, start);
            double dt_df = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_df0).count();
            if (!had_rb) {
                if (dt_df < 15.0) t_df_ema_ = 0.85 * t_df_ema_ + 0.15 * dt_df;
            } else {
                double rb_est = std::clamp(dt_df - t_df_ema_, 0.10, 2.50);
                t_rb_ema_ = 0.85 * t_rb_ema_ + 0.15 * rb_est;
            }

            const float* tk_vals    = (const float*)sc_df_topk_val.cpu_ptr;
            const int32_t* tk_ids   = (const int32_t*)sc_df_topk_id.cpu_ptr;
            const uint16_t* g_all   = (const uint16_t*)sc_df_sel_h.cpu_ptr;
            const uint16_t* pred_cb = (const uint16_t*)W_.dflash.sel_pred_cb.cpu_ptr;
            const uint16_t* succ_cb = (const uint16_t*)W_.dflash.sel_succ_cb.cpu_ptr;

            int32_t block_toks[BS];
            block_toks[0] = sm.last_tok;
            int32_t prev_tok = sm.last_tok;
            bool stochastic = (sm.sp.temperature > 1e-5f);
            std::vector<FilteredDist> q_dists(K);

            uint32_t max_k = std::min<uint32_t>(K, (uint32_t)rem_tokens - 1u);
            uint32_t eff_K = max_k;
            double p_raw[K];
            double p_hat[K];
            // Move 37 R3 Wave 4: Track 2nd-best candidate at fork_d in {0, 1} for zero-extra-pass 2-branch tree!
            int32_t alt_tok[2] = {-1, -1};
            double  alt_p_raw[2] = {0.0, 0.0};
            FilteredDist q_alt_dist[2];

            auto score_slot = [&](uint32_t sk, int32_t ptok, double scores[TOPK], int32_t cids[TOPK],
                                  uint32_t& best_c, double& best_sc) {
                float q_vec[RANK];
                const uint16_t* p_row = pred_cb + (size_t)ptok * RANK;
                const uint16_t* g_row = g_all + (size_t)sk * RANK;
                neon_bf16_mul_vec(p_row, g_row, q_vec, RANK);
                best_c = 0; best_sc = -1e30;
                for (uint32_t c = 0; c < TOPK; ++c) {
                    int32_t cid = tk_ids[sk * TOPK + c];
                    cids[c] = cid;
                    const uint16_t* s_row = succ_cb + (size_t)cid * RANK;
                    float dv = neon_f32_bf16_dot(q_vec, s_row, RANK);
                    double sc = (double)tk_vals[sk * TOPK + c] + (double)dv;
                    scores[c] = sc;
                    if (sc > best_sc) { best_sc = sc; best_c = c; }
                }
            };

            for (uint32_t sk = 0; sk < max_k; ++sk) {
                double scores[TOPK];
                int32_t cids[TOPK];
                uint32_t best_c = 0;
                double best_sc = -1e30;
                score_slot(sk, prev_tok, scores, cids, best_c, best_sc);

                if (!stochastic) {
                    double sum_e = 0.0;
                    uint32_t sec_c = (best_c == 0u) ? 1u : 0u;
                    double sec_sc = -1e30;
                    for (uint32_t c = 0; c < TOPK; ++c) {
                        sum_e += std::exp(scores[c] - best_sc);
                        if (c != best_c && scores[c] > sec_sc) { sec_sc = scores[c]; sec_c = c; }
                    }
                    p_raw[sk] = 1.0 / sum_e;
                    if (sk < 2u) {
                        alt_tok[sk] = cids[sec_c];
                        alt_p_raw[sk] = std::exp(sec_sc - best_sc) / sum_e;
                    }
                    block_toks[1u + sk] = cids[best_c];
                    prev_tok = cids[best_c];
                } else {
                    double inv_t = 1.0 / std::max((double)sm.sp.temperature, 1e-4);
                    double sum_p = 0.0;
                    q_dists[sk].items.resize(TOPK);
                    for (uint32_t c = 0; c < TOPK; ++c) {
                        double pr = std::exp((scores[c] - best_sc) * inv_t);
                        q_dists[sk].items[c] = {cids[c], (float)pr};
                        sum_p += pr;
                    }
                    float inv_s = (float)(1.0 / sum_p);
                    double sum_q2 = 0.0;
                    for (auto& kv : q_dists[sk].items) {
                        kv.second *= inv_s;
                        sum_q2 += (double)kv.second * (double)kv.second;
                    }
                    double u = sm.sp.rand01(), acc_p = 0.0;
                    uint32_t pick = TOPK - 1u;
                    for (uint32_t c = 0; c < TOPK; ++c) {
                        acc_p += q_dists[sk].items[c].second;
                        if (u < acc_p) { pick = c; break; }
                    }
                    block_toks[1u + sk] = cids[pick];
                    prev_tok = cids[pick];
                    p_raw[sk] = std::clamp(std::sqrt(sum_q2), 0.12, 0.995);
                    if (sk < 2u) {
                        // Build q_alt_dist[sk] = q_dists[sk] with picked candidate removed and renormalized!
                        q_alt_dist[sk].items.clear();
                        q_alt_dist[sk].items.reserve(TOPK - 1u);
                        double rem_p = 0.0;
                        for (uint32_t c = 0; c < TOPK; ++c) {
                            if (c == pick) continue;
                            q_alt_dist[sk].items.push_back(q_dists[sk].items[c]);
                            rem_p += q_dists[sk].items[c].second;
                        }
                        if (rem_p > 1e-6) {
                            float inv_r = (float)(1.0 / rem_p);
                            double sum_a2 = 0.0;
                            for (auto& kv : q_alt_dist[sk].items) {
                                kv.second *= inv_r;
                                sum_a2 += (double)kv.second * (double)kv.second;
                            }
                            uint32_t pick2 = 0u;
                            float best_a = -1.0f;
                            for (uint32_t c = 0; c < q_alt_dist[sk].items.size(); ++c) {
                                if (q_alt_dist[sk].items[c].second > best_a) { best_a = q_alt_dist[sk].items[c].second; pick2 = c; }
                            }
                            alt_tok[sk] = q_alt_dist[sk].items[pick2].first;
                            alt_p_raw[sk] = std::clamp(std::sqrt(sum_a2) * rem_p, 0.02, 0.85);
                        }
                    }
                }
            }

            const bool use_bayes = (bayes_prune_mode_ == 1) || (bayes_prune_mode_ == 2 && stochastic);
            double cal = stochastic ? cal_alpha_s_ : cal_alpha_g_;
            for (uint32_t sk = 0; sk < max_k; ++sk)
                p_hat[sk] = std::clamp(cal * p_raw[sk], 0.02, 0.995);

            double best_rate = -1.0;
            uint32_t best_k = 1u;
            if (use_bayes) {
                double prod = 1.0, e_emit = 1.0;
                for (uint32_t k = 1u; k <= max_k; ++k) {
                    prod *= p_hat[k - 1u];
                    e_emit += prod;
                    double exp_t = t_df_ema_ + t_ver_ema_[k + 1u] + (1.0 - prod) * t_rb_ema_;
                    double rate = e_emit / exp_t;
                    if (rate > best_rate) { best_rate = rate; best_k = k; }
                }
                eff_K = best_k;
            } else {
                double cum_c = 1.0;
                for (uint32_t sk = 0; sk < max_k; ++sk) {
                    cum_c *= p_raw[sk];
                    if (dflash_tau_ > 0.0f && sk >= 1u && cum_c < (double)dflash_tau_) {
                        eff_K = sk;
                        break;
                    }
                }
                double prod = 1.0, e_emit = 1.0;
                for (uint32_t k = 1u; k <= eff_K; ++k) { prod *= p_hat[k - 1u]; e_emit += prod; }
                best_rate = e_emit / (t_df_ema_ + t_ver_ema_[eff_K + 1u] + (1.0 - prod) * t_rb_ema_);
            }

            // Adaptive 2-Branch Speculative Tree Selection (zero extra DFlash2 GPU pass, total B <= 8!)
            bool use_tree = false;
            uint32_t tree_fd = 0u, tree_L0 = eff_K, tree_L1 = 0u;
            int32_t b1_toks[2][4];
            double  b1_p_hat[2][4];
            FilteredDist b1_q_dists[2][4];
            uint32_t b1_max_ext[2] = {0u, 0u};

            const bool allow_tree = (max_tree_br_ >= 2) || (max_tree_br_ == 0 && stochastic);
            if (allow_tree && max_k >= 2u && start > 0u) {
                double e_lin[8];
                e_lin[0] = 1.0;
                {
                    double pr = 1.0;
                    for (uint32_t k = 1u; k <= max_k; ++k) { pr *= p_hat[k - 1u]; e_lin[k] = e_lin[k - 1u] + pr; }
                }
                for (uint32_t fd = 0u; fd < 2u && fd < max_k; ++fd) {
                    if (alt_tok[fd] < 0) continue;
                    // Only worth rolling out Branch 1 if top-1 isn't already near-certain
                    if (p_hat[fd] > 0.88) continue;
                    uint32_t m_ext = std::min<uint32_t>(3u, max_k - fd);
                    b1_max_ext[fd] = m_ext;
                    b1_toks[fd][0] = alt_tok[fd];
                    double p_alt_cond = std::clamp((cal * alt_p_raw[fd]) / std::max(0.05, 1.0 - p_hat[fd]), 0.02, 0.90);
                    b1_p_hat[fd][0] = p_alt_cond;
                    int32_t cur_pt = alt_tok[fd];
                    for (uint32_t j = 1u; j < m_ext; ++j) {
                        uint32_t sk = fd + j;
                        double scores[TOPK]; int32_t cids[TOPK];
                        uint32_t bc = 0; double bsc = -1e30;
                        score_slot(sk, cur_pt, scores, cids, bc, bsc);
                        if (!stochastic) {
                            double se = 0.0;
                            for (uint32_t c = 0; c < TOPK; ++c) se += std::exp(scores[c] - bsc);
                            b1_toks[fd][j] = cids[bc];
                            b1_p_hat[fd][j] = std::clamp(cal * (1.0 / se), 0.02, 0.995);
                            cur_pt = cids[bc];
                        } else {
                            double inv_t = 1.0 / std::max((double)sm.sp.temperature, 1e-4);
                            double sp_sum = 0.0;
                            b1_q_dists[fd][j].items.resize(TOPK);
                            for (uint32_t c = 0; c < TOPK; ++c) {
                                double pr = std::exp((scores[c] - bsc) * inv_t);
                                b1_q_dists[fd][j].items[c] = {cids[c], (float)pr};
                                sp_sum += pr;
                            }
                            float inv_s = (float)(1.0 / sp_sum);
                            double sq2 = 0.0;
                            for (auto& kv : b1_q_dists[fd][j].items) { kv.second *= inv_s; sq2 += (double)kv.second * (double)kv.second; }
                            double u = sm.sp.rand01(), ap = 0.0;
                            uint32_t pk = TOPK - 1u;
                            for (uint32_t c = 0; c < TOPK; ++c) { ap += b1_q_dists[fd][j].items[c].second; if (u < ap) { pk = c; break; } }
                            b1_toks[fd][j] = cids[pk];
                            b1_p_hat[fd][j] = std::clamp(cal * std::clamp(std::sqrt(sq2), 0.12, 0.995), 0.02, 0.995);
                            cur_pt = cids[pk];
                        }
                    }
                    double p_reach = (fd == 0u) ? 1.0 : p_hat[0];
                    double p_enter_b1 = p_reach * (1.0 - p_hat[fd]) * p_alt_cond;
                    double e_suf = 0.0, s_prod = 1.0;
                    for (uint32_t l1 = 1u; l1 <= m_ext; ++l1) {
                        if (l1 == 1u) { e_suf = 1.0; s_prod = 1.0; }
                        else { s_prod *= b1_p_hat[fd][l1 - 1u]; e_suf += s_prod; }
                        uint32_t max_l0 = std::min<uint32_t>(max_k, 7u - l1);
                        for (uint32_t l0 = fd + 1u; l0 <= max_l0; ++l0) {
                            uint32_t b_tot = 1u + l0 + l1;
                            double e_tree = e_lin[l0] + p_enter_b1 * e_suf;
                            double exp_t = t_df_ema_ + t_ver_ema_[b_tot] + tree_pen_ms_ + t_rb_ema_;
                            double rate = e_tree / exp_t;
                            if (rate > best_rate) {
                                best_rate = rate;
                                use_tree = true;
                                tree_fd = fd;
                                tree_L0 = l0;
                                tree_L1 = l1;
                            }
                        }
                    }
                }
            }

            uint32_t eff_B = use_tree ? (1u + tree_L0 + tree_L1) : (eff_K + 1u);
            uint32_t b1_start = use_tree ? (1u + tree_L0) : 0u;
            uint32_t tree_base_pos = use_tree ? start : 0u;
            uint32_t tree_mask_lo = 0u, tree_mask_hi = 0u;

            // Target Verify (eff_B tokens in ONE batched forward pass, capturing 8 DFlash taps + ping-pong GDN!)
            int32_t* ti = (int32_t*)sc_tok_ids.cpu_ptr;
            int32_t* si = (int32_t*)sc_slot_ids.cpu_ptr;
            uint32_t* pi = (uint32_t*)sc_pos_ids.cpu_ptr;
            if (!use_tree) {
                for (uint32_t i = 0; i < eff_B; ++i) {
                    ti[i] = block_toks[i]; si[i] = (int32_t)slot; pi[i] = start + i;
                }
            } else {
                for (uint32_t i = 0; i <= tree_L0; ++i) {
                    ti[i] = block_toks[i]; si[i] = (int32_t)slot; pi[i] = start + i;
                    uint32_t m = (1u << (i + 1u)) - 1u;
                    if (i < 4u) tree_mask_lo |= (m << (i * 8u));
                    else        tree_mask_hi |= (m << ((i - 4u) * 8u));
                }
                uint32_t pref_mask = (1u << (tree_fd + 1u)) - 1u;
                for (uint32_t j = 0; j < tree_L1; ++j) {
                    uint32_t idx = b1_start + j;
                    ti[idx] = b1_toks[tree_fd][j];
                    si[idx] = (int32_t)slot;
                    pi[idx] = start + tree_fd + 1u + j;
                    uint32_t m = pref_mask | (((1u << (j + 1u)) - 1u) << b1_start);
                    if (idx < 4u) tree_mask_lo |= (m << (idx * 8u));
                    else          tree_mask_hi |= (m << ((idx - 4u) * 8u));
                }
            }
            uint32_t in_mask  = sm.gdn_buf ? (1u << slot) : 0u;
            uint32_t out_mask = sm.gdn_buf ? 0u : (1u << slot);

            uint32_t ver_topk = (topk_mode_ == 0 && stochastic && sm.sp.top_k >= 1 && sm.sp.top_k <= 64) ? (uint32_t)sm.sp.top_k : 0u;
            auto t_v0 = std::chrono::steady_clock::now();
            mm_cmd_begin(ctx_);
            mm_enc_begin(ctx_);
            enc_forward_40layers(eff_B, eff_B, slot, start, false, in_mask, out_mask, true, true, true, 0, eff_B,
                                 tree_base_pos, tree_mask_lo, tree_mask_hi, tree_fd, b1_start, 0u, 0u, 0u, ver_topk);
            mm_enc_end(ctx_);
            mm_cmd_submit_and_wait(ctx_, nullptr);
            double dt_ver = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_v0).count();
            if (!use_tree && eff_B >= 2u && eff_B <= 8u && dt_ver < 40.0) {
                if (t_ver_cal_ == 0u) {
                    t_ver_cal_ = 1u; // Skip cycle 0 cold JIT / lazy page-fault spike!
                } else if (t_ver_cal_ == 1u) {
                    double ratio = std::clamp(dt_ver / t_ver_ema_[eff_B], 0.40, 1.80);
                    for (uint32_t b = 1u; b <= 8u; ++b) t_ver_ema_[b] *= ratio;
                    t_ver_cal_ = 2u;
                } else if (dt_ver < t_ver_ema_[eff_B] * 2.5) {
                    t_ver_ema_[eff_B] = 0.85 * t_ver_ema_[eff_B] + 0.15 * dt_ver;
                }
                for (uint32_t b = 2u; b <= 8u; ++b)
                    if (t_ver_ema_[b] < t_ver_ema_[b - 1u] + 0.15) t_ver_ema_[b] = t_ver_ema_[b - 1u] + 0.15;
            }

            uint32_t acc = 0;
            uint32_t b0_acc = 0;
            int32_t bonus = 0;
            bool won_b1 = false;
            uint32_t check_K = use_tree ? tree_L0 : eff_K;

            if (!stochastic) {
                const int32_t* targ = (const int32_t*)sc_argmax_out.cpu_ptr;
                while (acc < check_K && block_toks[1u + acc] == targ[acc]) {
                    out_toks[acc] = block_toks[1u + acc];
                    ++acc;
                }
                b0_acc = acc;
                if (use_tree && acc == tree_fd && targ[tree_fd] == b1_toks[tree_fd][0]) {
                    won_b1 = true;
                    out_toks[acc++] = b1_toks[tree_fd][0];
                    uint32_t j = 0;
                    while (j + 1u < tree_L1 && b1_toks[tree_fd][j + 1u] == targ[b1_start + j]) {
                        out_toks[acc++] = b1_toks[tree_fd][j + 1u];
                        ++j;
                    }
                    bonus = targ[b1_start + j];
                    out_toks[acc] = bonus;
                } else {
                    bonus = targ[acc];
                    out_toks[acc] = bonus;
                }
            } else {
                bool rejected = false;
                for (uint32_t i = 0; i < check_K; ++i) {
                    auto p_dist = build_row_dist(i, sm.sp);
                    int32_t dt = block_toks[1u + i];
                    float pv = dist_prob(p_dist, dt);
                    float qv = dist_prob(q_dists[i], dt);
                    float ratio = (qv > 0.0f) ? std::min(1.0f, pv / qv) : 0.0f;
                    if (sm.sp.rand01() <= ratio) {
                        out_toks[acc++] = dt;
                    } else {
                        b0_acc = acc;
                        if (use_tree && i == tree_fd && !q_alt_dist[tree_fd].items.empty()) {
                            // Exact 2-candidate sequential Leviathan-Chen (100% mathematically lossless!)
                            auto p_res = build_residual_dist(p_dist, q_dists[i]);
                            int32_t dt2 = b1_toks[tree_fd][0];
                            float pv2 = dist_prob(p_res, dt2);
                            float qv2 = dist_prob(q_alt_dist[tree_fd], dt2);
                            float ratio2 = (qv2 > 0.0f) ? std::min(1.0f, pv2 / qv2) : 0.0f;
                            if (sm.sp.rand01() <= ratio2) {
                                won_b1 = true;
                                out_toks[acc++] = dt2;
                                bool b1_rej = false;
                                for (uint32_t j = 0; j + 1u < tree_L1; ++j) {
                                    auto p2 = build_row_dist(b1_start + j, sm.sp);
                                    int32_t bt = b1_toks[tree_fd][j + 1u];
                                    float pb = dist_prob(p2, bt);
                                    float qb = dist_prob(b1_q_dists[tree_fd][j + 1u], bt);
                                    float rb = (qb > 0.0f) ? std::min(1.0f, pb / qb) : 0.0f;
                                    if (sm.sp.rand01() <= rb) { out_toks[acc++] = bt; }
                                    else { bonus = sample_residual(p2, b1_q_dists[tree_fd][j + 1u], sm.sp); out_toks[acc] = bonus; b1_rej = true; break; }
                                }
                                if (!b1_rej) {
                                    auto p_end = build_row_dist(b1_start + tree_L1 - 1u, sm.sp);
                                    bonus = sample_dist(p_end, sm.sp);
                                    out_toks[acc] = bonus;
                                }
                            } else {
                                bonus = sample_residual(p_res, q_alt_dist[tree_fd], sm.sp);
                                out_toks[acc] = bonus;
                            }
                        } else {
                            bonus = sample_residual(p_dist, q_dists[i], sm.sp);
                            out_toks[acc] = bonus;
                        }
                        rejected = true;
                        break;
                    }
                }
                if (!rejected) {
                    b0_acc = acc;
                    auto p_last = build_row_dist(check_K, sm.sp);
                    bonus = sample_dist(p_last, sm.sp);
                    out_toks[acc] = bonus;
                }
            }

            if (use_bayes && check_K > 0u) {
                uint32_t m_obs = std::min(check_K, b0_acc + 1u);
                double err = 0.0;
                for (uint32_t j = 0; j < m_obs; ++j) err += ((j < b0_acc) ? 1.0 : 0.0) - p_hat[j];
                double& cal_ref = stochastic ? cal_alpha_s_ : cal_alpha_g_;
                cal_ref = std::clamp(cal_ref + 0.015 * (err / (double)m_obs), 0.60, 1.35);
            }

            uint32_t n_emit = acc + 1u;
            if (!use_tree && n_emit == eff_B) {
                sm.gdn_buf ^= 1u;
                sm.pending_gdn_commit = 0;
                sm.pending_gdn_use_map = false;
                sm.pending_fa_copy_cnt = 0;
                sm.pending_df_use_map = false;
                sm.pending_df_row_off = 0;
            } else if (!won_b1) {
                sm.pending_gdn_commit = n_emit;
                sm.pending_gdn_row_off = 0;
                sm.pending_gdn_use_map = false;
                sm.pending_fa_copy_cnt = 0;
                sm.pending_df_use_map = false;
                sm.pending_df_row_off = 0;
            } else {
                // Branch 1 won! Map rows [0..tree_fd, b1_start..b1_start+(n_emit - tree_fd - 2)]
                uint32_t map_lo = 0u, map_hi = 0u;
                uint32_t n_pref = tree_fd + 1u;
                for (uint32_t j = 0; j < n_emit; ++j) {
                    uint32_t r_idx = (j < n_pref) ? j : (b1_start + (j - n_pref));
                    sm.pending_df_rows[j] = r_idx;
                    if (j < 4u) map_lo |= (r_idx << (j * 8u));
                    else        map_hi |= (r_idx << ((j - 4u) * 8u));
                }
                sm.pending_gdn_commit = n_emit;
                sm.pending_gdn_row_off = 0;
                sm.pending_gdn_use_map = true;
                sm.pending_gdn_map_lo = map_lo;
                sm.pending_gdn_map_hi = map_hi;
                sm.pending_df_use_map = true;
                sm.pending_df_row_off = 0;
                sm.pending_fa_copy_cnt = (n_emit > n_pref) ? (n_emit - n_pref) : 0u;
                sm.pending_fa_src_pos = start + b1_start;
                sm.pending_fa_dst_pos = start + n_pref;
            }
            sm.pos = start + n_emit;
            sm.pending_df_pos = start;
            sm.pending_df_cnt = n_emit;
            sm.df_len = start + n_emit;
            sm.last_tok = bonus;
            sm.token_hist.insert(sm.token_hist.end(), out_toks, out_toks + n_emit);

            spec_stats_.cycles += 1;
            spec_stats_.proposed += (use_tree ? (tree_L0 + tree_L1) : eff_K);
            spec_stats_.accepted += acc;
            spec_stats_.emitted += n_emit;
            *out_cnt = (int32_t)n_emit;
            return 0;
        }

        // 2. Fallback to Built-in MTP or AR B=1!
        flush_slot_pending(slot);
        uint32_t K = (!use_dflash_ && use_mtp_ && W_.mtp.present && kv_mtp_k.buf && sm.mtp_primed &&
                      sm.mtp_pos + 1 == sm.pos && sm.pos + mtp_k_ + 2 < max_ctx_ && rem_tokens > 1 &&
                      ensure_slot_kv_room(slot, sm.pos + mtp_k_ + 2u))
                         ? std::min<uint32_t>(mtp_k_, (uint32_t)rem_tokens - 1) : 0u;

        if (K == 0) {
            if (sm.pos >= max_ctx_ || !ensure_slot_kv_room(slot, sm.pos + 1u)) return -1;
            ((int32_t*)sc_tok_ids.cpu_ptr)[0] = sm.last_tok;
            ((int32_t*)sc_slot_ids.cpu_ptr)[0] = (int32_t)slot;
            ((uint32_t*)sc_pos_ids.cpu_ptr)[0] = sm.pos;
            uint32_t mask = sm.gdn_buf ? (1u << slot) : 0u;
            mm_cmd_begin(ctx_);
            mm_enc_begin(ctx_);
            enc_forward_40layers(1, 1, slot, sm.pos, false, mask, mask, false, false, true, 0, 1);
            mm_enc_end(ctx_);
            mm_cmd_submit_and_wait(ctx_, nullptr);
            sm.pos += 1;
            int32_t nxt = sample_row(0, sm.sp);
            sm.last_tok = nxt;
            out_toks[0] = nxt;
            *out_cnt = 1;
            return 0;
        }

        // Built-in 4-bit MTP cycle (single-CB greedy!)
        uint32_t B = K + 1;
        int32_t draft_toks[8];
        draft_toks[0] = sm.last_tok;
        bool stochastic = (sm.sp.temperature > 1e-5f);
        std::vector<FilteredDist> draft_dists(K);
        uint32_t in_mask  = sm.gdn_buf ? (1u << slot) : 0u;
        uint32_t out_mask = sm.gdn_buf ? 0u : (1u << slot);

        if (!stochastic) {
            int32_t* ti = (int32_t*)sc_tok_ids.cpu_ptr;
            int32_t* si = (int32_t*)sc_slot_ids.cpu_ptr;
            uint32_t* pi = (uint32_t*)sc_pos_ids.cpu_ptr;
            ti[0] = sm.last_tok;
            for (uint32_t i = 0; i < B; ++i) { si[i] = (int32_t)slot; pi[i] = sm.pos + i; }
            for (uint32_t d = 0; d < K; ++d) pi[16u + d] = sm.mtp_pos + d;
            mm_cmd_begin(ctx_);
            mm_enc_begin(ctx_);
            uint64_t cur_h = slot_h_last[slot].gpu_addr;
            for (uint32_t d = 0; d < K; ++d) {
                enc_mtp_step(cur_h, 1, false, sm.mtp_pos + d, slot, true,
                             sc_tok_ids.gpu_addr + (uint64_t)d * 4ull,
                             sc_pos_ids.gpu_addr + (uint64_t)(16u + d) * 4ull, true, d + 1u);
                cur_h = sc_mtp_h.gpu_addr;
            }
            enc_forward_40layers(B, B, slot, sm.pos, false, in_mask, out_mask, true, false, true, 0, B);
            mm_enc_end(ctx_);
            mm_cmd_submit_and_wait(ctx_, nullptr);
            for (uint32_t i = 0; i < B; ++i) draft_toks[i] = ti[i];
        } else {
            uint64_t cur_h = slot_h_last[slot].gpu_addr;
            for (uint32_t d = 0; d < K; ++d) {
                ((int32_t*)sc_mtp_toks.cpu_ptr)[0] = draft_toks[d];
                ((int32_t*)sc_slot_ids.cpu_ptr)[0] = (int32_t)slot;
                ((uint32_t*)sc_pos_ids.cpu_ptr)[0] = sm.mtp_pos + d;
                mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
                enc_mtp_step(cur_h, 1, false, sm.mtp_pos + d, slot, true);
                mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);
                draft_dists[d] = build_filtered_dist((const float*)sc_logits.cpu_ptr, Qwen36Config::VOCAB_SIZE, sm.sp.temperature, sm.sp.top_k, sm.sp.top_p);
                draft_toks[d + 1] = sample_dist(draft_dists[d], sm.sp);
                cur_h = sc_mtp_h.gpu_addr;
            }
            int32_t* ti = (int32_t*)sc_tok_ids.cpu_ptr;
            int32_t* si = (int32_t*)sc_slot_ids.cpu_ptr;
            uint32_t* pi = (uint32_t*)sc_pos_ids.cpu_ptr;
            for (uint32_t i = 0; i < B; ++i) { ti[i] = draft_toks[i]; si[i] = (int32_t)slot; pi[i] = sm.pos + i; }
            mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
            enc_forward_40layers(B, B, slot, sm.pos, false, in_mask, out_mask, true, false, true, 0, B);
            mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);
        }

        uint32_t n_acc = 0;
        int32_t bonus = 0;
        if (!stochastic) {
            const int32_t* targ = (const int32_t*)sc_argmax_out.cpu_ptr;
            while (n_acc < K && targ[n_acc] == draft_toks[n_acc + 1]) { out_toks[n_acc] = draft_toks[n_acc + 1]; ++n_acc; }
            bonus = targ[n_acc];
            out_toks[n_acc] = bonus;
        } else {
            bool rej = false;
            for (uint32_t d = 0; d < K; ++d) {
                const float* lg = (const float*)sc_logits.cpu_ptr + (uint64_t)d * Qwen36Config::VOCAB_SIZE;
                auto p_dist = build_filtered_dist(lg, Qwen36Config::VOCAB_SIZE, sm.sp.temperature, sm.sp.top_k, sm.sp.top_p);
                int32_t dt = draft_toks[d + 1];
                float pv = dist_prob(p_dist, dt), qv = dist_prob(draft_dists[d], dt);
                float ratio = (qv > 0.0f) ? std::min(1.0f, pv / qv) : 0.0f;
                if (sm.sp.rand01() <= ratio) out_toks[n_acc++] = dt;
                else { bonus = sample_residual(p_dist, draft_dists[d], sm.sp); out_toks[n_acc] = bonus; rej = true; break; }
            }
            if (!rej) { bonus = sample_row(K, sm.sp); out_toks[n_acc] = bonus; }
        }

        uint32_t n_emit = n_acc + 1;
        bool need_gdn = (n_emit < B), need_mtp = (n_emit > 1);
        if (!need_gdn) sm.gdn_buf ^= 1u;
        if (need_gdn || need_mtp) {
            if (need_mtp) {
                int32_t* mt = (int32_t*)sc_mtp_toks.cpu_ptr;
                int32_t* msi = (int32_t*)sc_slot_ids.cpu_ptr;
                uint32_t* mpi = (uint32_t*)sc_pos_ids.cpu_ptr;
                for (uint32_t i = 0; i < n_emit - 1; ++i) { mt[i] = out_toks[i]; msi[i] = (int32_t)slot; mpi[i] = sm.pos + i; }
            }
            mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
            if (need_gdn) enc_gdn_commit_prefix(slot, n_emit, 0);
            if (need_mtp) enc_mtp_step(sc_h.gpu_addr, n_emit - 1, false, sm.pos, slot, false);
            mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);
        }
        std::memcpy(slot_h_last[slot].cpu_ptr,
                    (const uint8_t*)sc_h.cpu_ptr + (size_t)(n_emit - 1) * Qwen36Config::H * 2ull,
                    Qwen36Config::H * 2ull);
        sm.pos += n_emit;
        sm.mtp_pos = sm.pos - 1;
        sm.last_tok = bonus;
        sm.token_hist.insert(sm.token_hist.end(), out_toks, out_toks + n_emit);
        spec_stats_.cycles += 1; spec_stats_.proposed += K; spec_stats_.accepted += n_acc; spec_stats_.emitted += n_emit;
        *out_cnt = (int32_t)n_emit;
        return 0;
    }

    // ---- Batched c2..c32 Concurrent Decode (Batched Lossless DFlash2 up to B=128 NAX, or Batched AR!) ----
    int step_batch(const int32_t* slot_list, int32_t n_slots, int32_t* out_toks, int32_t* out_cnts) {
        if (n_slots <= 0 || n_slots > (int32_t)max_slots_) return -1;
        ensure_worker_qos();
        uint32_t B_streams = (uint32_t)n_slots;

        bool can_mtp = (use_mtp_ && W_.mtp.present && kv_mtp_k.buf && c4_mtp_k_ >= 1u && c4_mtp_k_ <= 3u && B_streams <= 16u);
        for (uint32_t i = 0; i < B_streams && can_mtp; ++i) {
            uint32_t s = (uint32_t)slot_list[i];
            if (!slots_[s].mtp_primed || slots_[s].mtp_pos + 1u != slots_[s].pos ||
                slots_[s].sp.temperature > 1e-5f || slots_[s].pos + c4_mtp_k_ + 3u >= max_ctx_ ||
                !ensure_slot_kv_room(s, slots_[s].pos + c4_mtp_k_ + 3u)) {
                can_mtp = false;
            }
        }

        if (can_mtp) {
            uint32_t K = c4_mtp_k_;
            uint32_t BS = K + 1u;
            uint32_t B_tot = B_streams * BS;

            uint32_t B_ref = 0;
            int32_t* rtok = (int32_t*)sc_mtp_ref_toks.cpu_ptr;
            int32_t* rslt = (int32_t*)sc_mtp_ref_slots.cpu_ptr;
            uint32_t* rpos = (uint32_t*)sc_mtp_ref_pos.cpu_ptr;
            for (uint32_t i = 0; i < B_streams; ++i) {
                uint32_t s = (uint32_t)slot_list[i];
                uint32_t rc = slots_[s].pending_mtp_cnt;
                if (rc > 0) {
                    std::memcpy((uint8_t*)sc_mtp_ref_h.cpu_ptr + (size_t)B_ref * Qwen36Config::H * 2ull,
                                slot_mtp_ref_h[s].cpu_ptr, (size_t)rc * Qwen36Config::H * 2ull);
                    for (uint32_t j = 0; j < rc; ++j) {
                        rtok[B_ref + j] = slots_[s].pending_mtp_toks[j];
                        rslt[B_ref + j] = (int32_t)s;
                        rpos[B_ref + j] = slots_[s].pending_mtp_pos[j];
                    }
                    B_ref += rc;
                    slots_[s].pending_mtp_cnt = 0;
                }
            }

            int32_t* ti = (int32_t*)sc_tok_ids.cpu_ptr;
            int32_t* si = (int32_t*)sc_slot_ids.cpu_ptr;
            uint32_t* pi = (uint32_t*)sc_pos_ids.cpu_ptr;
            int32_t* btok = (int32_t*)sc_mtp_btoks.cpu_ptr;
            int32_t* bslt = (int32_t*)sc_mtp_bslots.cpu_ptr;
            uint32_t* bpos = (uint32_t*)sc_mtp_bpos.cpu_ptr;
            uint32_t in_mask = 0u;
            uint32_t starts[MAX_SLOTS_CAP];
            for (uint32_t i = 0; i < B_streams; ++i) {
                uint32_t s = (uint32_t)slot_list[i];
                starts[i] = slots_[s].pos;
                if (slots_[s].gdn_buf) in_mask |= (1u << s);
                std::memcpy((uint8_t*)sc_mtp_h_in.cpu_ptr + (size_t)i * Qwen36Config::H * 2ull,
                            slot_h_last[s].cpu_ptr, Qwen36Config::H * 2ull);
                ti[i * BS] = slots_[s].last_tok;
                btok[i] = slots_[s].last_tok;
                bslt[i] = (int32_t)s;
                for (uint32_t d = 0; d < K; ++d) bpos[d * B_streams + i] = slots_[s].mtp_pos + d;
                for (uint32_t k = 0; k < BS; ++k) {
                    si[i * BS + k] = (int32_t)s;
                    pi[i * BS + k] = starts[i] + k;
                }
            }
            uint32_t out_mask = (~in_mask) & slot_mask_all();

            mm_cmd_begin(ctx_);
            mm_enc_begin(ctx_);
            for (uint32_t i = 0; i < B_streams; ++i) {
                uint32_t s = (uint32_t)slot_list[i];
                if (slots_[s].pending_gdn_commit > 0) {
                    enc_gdn_commit_prefix(s, slots_[s].pending_gdn_commit, slots_[s].pending_gdn_row_off);
                    slots_[s].pending_gdn_commit = 0;
                }
            }
            if (B_ref > 0) {
                enc_mtp_step(sc_mtp_ref_h.gpu_addr, B_ref, false, 0, 0, false,
                             sc_mtp_ref_toks.gpu_addr, sc_mtp_ref_pos.gpu_addr, false, 0, sc_mtp_ref_slots.gpu_addr);
            }
            uint64_t cur_h = sc_mtp_h_in.gpu_addr;
            for (uint32_t d = 0; d < K; ++d) {
                enc_mtp_step(cur_h, B_streams, false, 0, 0, true,
                             sc_mtp_btoks.gpu_addr + (uint64_t)(d * B_streams) * 4ull,
                             sc_mtp_bpos.gpu_addr + (uint64_t)(d * B_streams) * 4ull,
                             true, 0, sc_mtp_bslots.gpu_addr,
                             BS, 1u + d,
                             sc_mtp_btoks.gpu_addr + (uint64_t)((d + 1u) * B_streams) * 4ull);
                cur_h = sc_mtp_h.gpu_addr;
            }
            enc_forward_40layers(B_tot, BS, 0, 0, false, in_mask, out_mask, true, false, true, 0, B_tot);
            mm_enc_end(ctx_);
            mm_cmd_submit_and_wait(ctx_, nullptr);

            const int32_t* targ = (const int32_t*)sc_argmax_out.cpu_ptr;
            for (uint32_t i = 0; i < B_streams; ++i) {
                uint32_t s = (uint32_t)slot_list[i];
                uint32_t base = i * BS;
                int32_t* out_s = out_toks + i * 8u;
                uint32_t acc = 0;
                while (acc < K && ti[base + 1u + acc] == targ[base + acc]) {
                    out_s[acc] = ti[base + 1u + acc];
                    ++acc;
                }
                int32_t bonus = targ[base + acc];
                out_s[acc] = bonus;
                uint32_t n_emit = acc + 1u;
                out_cnts[i] = (int32_t)n_emit;

                if (n_emit == BS) {
                    slots_[s].gdn_buf ^= 1u;
                    slots_[s].pending_gdn_commit = 0;
                } else {
                    slots_[s].pending_gdn_commit = n_emit;
                    slots_[s].pending_gdn_row_off = base;
                }
                std::memcpy(slot_h_last[s].cpu_ptr,
                            (const uint8_t*)sc_h.cpu_ptr + (size_t)(base + n_emit - 1u) * Qwen36Config::H * 2ull,
                            Qwen36Config::H * 2ull);
                if (n_emit > 1u) {
                    uint32_t rc = n_emit - 1u;
                    slots_[s].pending_mtp_cnt = rc;
                    std::memcpy(slot_mtp_ref_h[s].cpu_ptr,
                                (const uint8_t*)sc_h.cpu_ptr + (size_t)base * Qwen36Config::H * 2ull,
                                (size_t)rc * Qwen36Config::H * 2ull);
                    for (uint32_t j = 0; j < rc; ++j) {
                        slots_[s].pending_mtp_toks[j] = out_s[j];
                        slots_[s].pending_mtp_pos[j] = starts[i] + j;
                    }
                }
                slots_[s].pos = starts[i] + n_emit;
                slots_[s].mtp_pos = slots_[s].pos - 1u;
                slots_[s].last_tok = bonus;
                spec_stats_.cycles += 1; spec_stats_.proposed += K; spec_stats_.accepted += acc; spec_stats_.emitted += n_emit;
            }
            return 0;
        }

        bool can_df = (use_dflash_ && W_.dflash.loaded && c4_verify_b_ >= 2u && (max_verify_b_ / B_streams) >= 2u);
        for (uint32_t i = 0; i < B_streams && can_df; ++i) {
            uint32_t s = (uint32_t)slot_list[i];
            if (slots_[s].df_len != slots_[s].pos || slots_[s].pos + Qwen36Config::DF_BLOCK + 2 >= max_ctx_ ||
                !ensure_slot_kv_room(s, slots_[s].pos + Qwen36Config::DF_BLOCK + 2u)) can_df = false;
        }

        if (can_df) {
            constexpr uint32_t DF_BS = Qwen36Config::DF_BLOCK;
            constexpr uint32_t DF_K  = DF_BS - 1u;
            uint32_t bs_lim = max_verify_b_ / B_streams;
            if (B_streams > 16u) bs_lim = std::min<uint32_t>(bs_lim, 6u);
            uint32_t BS_cap = std::min<uint32_t>(DF_BS, std::min<uint32_t>(bs_lim, std::max<uint32_t>(2u, c4_verify_b_)));
            uint32_t K_cap  = BS_cap - 1u;
            constexpr uint32_t TOPK = Qwen36Config::DF_SEL_TOPK;
            constexpr uint32_t RANK = Qwen36Config::DF_SEL_RANK;

            int32_t anchors[MAX_SLOTS_CAP];
            uint32_t starts[MAX_SLOTS_CAP];
            for (uint32_t i = 0; i < B_streams; ++i) {
                uint32_t s = (uint32_t)slot_list[i];
                anchors[i] = slots_[s].last_tok;
                starts[i]  = slots_[s].pos;
            }

            auto t_df0 = std::chrono::steady_clock::now();
            dflash2_draft_batch(slot_list, anchors, starts, B_streams, K_cap);
            double dt_df = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_df0).count();
            t_df_b_ema_[B_streams] = 0.85 * t_df_b_ema_[B_streams] + 0.15 * dt_df;

            const float* tk_vals    = (const float*)sc_df_topk_val.cpu_ptr;
            const int32_t* tk_ids   = (const int32_t*)sc_df_topk_id.cpu_ptr;
            const uint16_t* g_all   = (const uint16_t*)sc_df_sel_h.cpu_ptr;
            const uint16_t* pred_cb = (const uint16_t*)W_.dflash.sel_pred_cb.cpu_ptr;
            const uint16_t* succ_cb = (const uint16_t*)W_.dflash.sel_succ_cb.cpu_ptr;

            int32_t cand_toks[MAX_SLOTS_CAP][DF_BS];
            double p_hat_b[MAX_SLOTS_CAP][DF_K];
            std::vector<std::vector<FilteredDist>> q_dists(B_streams, std::vector<FilteredDist>(K_cap));

            for (uint32_t i = 0; i < B_streams; ++i) {
                uint32_t s = (uint32_t)slot_list[i];
                cand_toks[i][0] = anchors[i];
                int32_t prev_tok = anchors[i];
                bool stochastic = (slots_[s].sp.temperature > 1e-5f);
                double cal = stochastic ? cal_alpha_s_ : cal_alpha_g_;
                for (uint32_t sk = 0; sk < K_cap; ++sk) {
                    uint32_t row = i * K_cap + sk;
                    float q_vec[RANK];
                    const uint16_t* p_row = pred_cb + (size_t)prev_tok * RANK;
                    const uint16_t* g_row = g_all + (size_t)row * RANK;
                    neon_bf16_mul_vec(p_row, g_row, q_vec, RANK);

                    double scores[TOPK];
                    int32_t cids[TOPK];
                    uint32_t best_c = 0;
                    double best_sc = -1e30;
                    for (uint32_t c = 0; c < TOPK; ++c) {
                        int32_t cid = tk_ids[row * TOPK + c];
                        cids[c] = cid;
                        const uint16_t* s_row = succ_cb + (size_t)cid * RANK;
                        float dv = neon_f32_bf16_dot(q_vec, s_row, RANK);
                        double sc = (double)tk_vals[row * TOPK + c] + (double)dv;
                        scores[c] = sc;
                        if (sc > best_sc) { best_sc = sc; best_c = c; }
                    }
                    double pr_raw = 0.5;
                    if (!stochastic) {
                        double sum_e = 0.0;
                        for (uint32_t c = 0; c < TOPK; ++c) sum_e += std::exp(scores[c] - best_sc);
                        pr_raw = 1.0 / sum_e;
                        cand_toks[i][1u + sk] = cids[best_c];
                        prev_tok = cids[best_c];
                    } else {
                        double inv_t = 1.0 / std::max((double)slots_[s].sp.temperature, 1e-4);
                        double sum_p = 0.0;
                        q_dists[i][sk].items.resize(TOPK);
                        for (uint32_t c = 0; c < TOPK; ++c) {
                            double pr = std::exp((scores[c] - best_sc) * inv_t);
                            q_dists[i][sk].items[c] = {cids[c], (float)pr};
                            sum_p += pr;
                        }
                        float inv_s = (float)(1.0 / sum_p);
                        double sum_q2 = 0.0;
                        for (auto& kv : q_dists[i][sk].items) {
                            kv.second *= inv_s;
                            sum_q2 += (double)kv.second * (double)kv.second;
                        }
                        double u = slots_[s].sp.rand01(), acc_p = 0.0;
                        uint32_t pick = TOPK - 1u;
                        for (uint32_t c = 0; c < TOPK; ++c) {
                            acc_p += q_dists[i][sk].items[c].second;
                            if (u < acc_p) { pick = c; break; }
                        }
                        cand_toks[i][1u + sk] = cids[pick];
                        prev_tok = cids[pick];
                        pr_raw = std::clamp(std::sqrt(sum_q2), 0.12, 0.995);
                    }
                    p_hat_b[i][sk] = std::clamp(cal * pr_raw, 0.02, 0.995);
                }
            }

            uint32_t bs_per_s[MAX_SLOTS_CAP];
            uint32_t row_off_s[MAX_SLOTS_CAP];
            uint32_t B_tot = 0u;
            bool use_hetero = (hetero_batch_ != 0 && c4_bayes_prune_ != 0 && B_streams >= 2u && BS_cap >= 3u);

            if (use_hetero) {
                // Move 37 R8: Heterogeneous Per-Stream Marginal-Gain Bayes Packing!
                // Because 256-expert MoE verify cost scales linearly with B_tot, pack per-stream lengths
                // bs_i in [1..BS_cap] greedily by descending marginal accept probability prod_{j<=k} p_hat[i][j].
                // 100% mathematically lossless (exact bit-for-bit c1==c4 @ T=0 & exact Leviathan-Chen @ T>0).
                struct MargCand { double gain; uint16_t stream; };
                MargCand cands[MAX_SLOTS_CAP * DF_K];
                uint32_t n_cand = 0u;
                for (uint32_t i = 0; i < B_streams; ++i) {
                    double prod = 1.0;
                    for (uint32_t j = 0; j < K_cap; ++j) {
                        prod *= p_hat_b[i][j];
                        cands[n_cand++] = {prod, (uint16_t)i};
                    }
                }
                std::sort(cands, cands + n_cand, [](const MargCand& a, const MargCand& b) {
                    return a.gain > b.gain;
                });

                uint32_t cur_bs[MAX_SLOTS_CAP];
                double cur_prod[MAX_SLOTS_CAP];
                for (uint32_t i = 0; i < B_streams; ++i) { cur_bs[i] = 1u; cur_prod[i] = 1.0; }
                double rb_per_s = (B_streams > 4u) ? (t_rb_ema_ * 0.25) : t_rb_ema_;
                double e_tot = (double)B_streams;
                double rb_exp = 0.0;
                double best_rate = e_tot / (t_df_b_ema_[B_streams] + t_ver_bt_ema_[B_streams]);
                uint32_t best_m = 0u;
                uint32_t max_m = std::min<uint32_t>(n_cand, max_verify_b_ - B_streams);
                for (uint32_t m = 1u; m <= max_m; ++m) {
                    uint32_t si_m = cands[m - 1u].stream;
                    double g_m = cands[m - 1u].gain;
                    double old_rb = (cur_bs[si_m] > 1u) ? ((1.0 - cur_prod[si_m]) * rb_per_s) : 0.0;
                    cur_bs[si_m] += 1u;
                    cur_prod[si_m] = g_m;
                    double new_rb = (1.0 - cur_prod[si_m]) * rb_per_s;
                    e_tot += g_m;
                    rb_exp += (new_rb - old_rb);
                    uint32_t bt = B_streams + m;
                    double rate = e_tot / (t_df_b_ema_[B_streams] + t_ver_bt_ema_[bt] + rb_exp);
                    if (rate > best_rate) { best_rate = rate; best_m = m; }
                }
                for (uint32_t i = 0; i < B_streams; ++i) bs_per_s[i] = 1u;
                for (uint32_t m = 0u; m < best_m; ++m) bs_per_s[cands[m].stream] += 1u;
                for (uint32_t i = 0; i < B_streams; ++i) {
                    row_off_s[i] = B_tot;
                    B_tot += bs_per_s[i];
                }
            } else {
                uint32_t BS = BS_cap;
                if (c4_bayes_prune_ != 0 && BS_cap > 3u) {
                    uint32_t min_bs = 3u;
                    double best_rate = -1.0;
                    uint32_t best_bs = min_bs;
                    for (uint32_t bs = min_bs; bs <= BS_cap; ++bs) {
                        uint32_t k_try = bs - 1u;
                        double e_tot = 0.0;
                        double rb_exp = 0.0;
                        double rb_per_s = (B_streams > 4u) ? (t_rb_ema_ * 0.25) : t_rb_ema_;
                        for (uint32_t i = 0; i < B_streams; ++i) {
                            double prod = 1.0, ei = 1.0;
                            for (uint32_t j = 0; j < k_try; ++j) { prod *= p_hat_b[i][j]; ei += prod; }
                            e_tot += ei;
                            rb_exp += (1.0 - prod) * rb_per_s;
                        }
                        double rate = e_tot / (t_df_b_ema_[B_streams] + t_ver_b_ema_[B_streams][bs] + rb_exp);
                        if (rate > best_rate) { best_rate = rate; best_bs = bs; }
                    }
                    BS = best_bs;
                }
                for (uint32_t i = 0; i < B_streams; ++i) {
                    bs_per_s[i] = BS;
                    row_off_s[i] = i * BS;
                }
                B_tot = B_streams * BS;
            }
            bool all_same_bs = true;
            for (uint32_t i = 1; i < B_streams; ++i) if (bs_per_s[i] != bs_per_s[0]) { all_same_bs = false; break; }

            int32_t block_toks[MAX_VERIFY_B_CAP];
            int32_t* si = (int32_t*)sc_slot_ids.cpu_ptr;
            uint32_t* pi = (uint32_t*)sc_pos_ids.cpu_ptr;
            uint32_t in_mask = 0u;
            uint32_t batch_topk_req = 0u;
            uint32_t seg_pairs[MAX_SLOTS_CAP * 2];
            uint32_t max_bs_cur = 1u;
            for (uint32_t i = 0; i < B_streams; ++i) {
                uint32_t s = (uint32_t)slot_list[i];
                uint32_t bsi = bs_per_s[i];
                uint32_t ro  = row_off_s[i];
                seg_pairs[i * 2u + 0u] = ro;
                seg_pairs[i * 2u + 1u] = bsi;
                if (bsi > max_bs_cur) max_bs_cur = bsi;
                if (slots_[s].gdn_buf) in_mask |= (1u << s);
                if (slots_[s].sp.temperature > 1e-5f && slots_[s].sp.top_k >= 1 && slots_[s].sp.top_k <= 64) {
                    batch_topk_req = std::max<uint32_t>(batch_topk_req, (uint32_t)slots_[s].sp.top_k);
                }
                for (uint32_t k = 0; k < bsi; ++k) {
                    block_toks[ro + k] = cand_toks[i][k];
                    si[ro + k] = (int32_t)s;
                    pi[ro + k] = starts[i] + k;
                }
            }
            std::memcpy(sc_tok_ids.cpu_ptr, block_toks, B_tot * sizeof(int32_t));
            uint32_t out_mask = (~in_mask) & slot_mask_all();

            auto t_v0 = std::chrono::steady_clock::now();
            mm_cmd_begin(ctx_);
            mm_enc_begin(ctx_);
            if (all_same_bs) {
                enc_forward_40layers(B_tot, bs_per_s[0], 0, 0, false, in_mask, out_mask, true, true, true, 0, B_tot,
                                     0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, batch_topk_req);
            } else {
                uint64_t segs_addr = mm_push_constants(ctx_, seg_pairs, B_streams * 2u * sizeof(uint32_t));
                enc_forward_40layers(B_tot, max_bs_cur, 0, 0, false, in_mask, out_mask, true, true, true, 0, B_tot,
                                     0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, batch_topk_req, 0u, B_streams, segs_addr);
            }
            mm_enc_end(ctx_);
            mm_cmd_submit_and_wait(ctx_, nullptr);
            double dt_ver = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_v0).count();
            if (B_tot >= 2u && B_tot <= MAX_VERIFY_B_CAP && dt_ver < 250.0) {
                if (t_ver_bt_cal_ == 0u) {
                    t_ver_bt_cal_ = 1u; // Skip cycle 0 cold page-fault spike!
                } else if (t_ver_bt_cal_ == 1u) {
                    double ratio = std::clamp(dt_ver / std::max(1.0, t_ver_bt_ema_[B_tot]), 0.45, 1.80);
                    for (uint32_t b = 1u; b <= MAX_VERIFY_B_CAP; ++b) t_ver_bt_ema_[b] *= ratio;
                    t_ver_bt_cal_ = 2u;
                } else if (dt_ver < t_ver_bt_ema_[B_tot] * 2.5) {
                    t_ver_bt_ema_[B_tot] = 0.85 * t_ver_bt_ema_[B_tot] + 0.15 * dt_ver;
                }
                // Smoothly propagate local EMA update to neighboring B_tot points and keep monotonic
                for (int d = -3; d <= 3; ++d) {
                    int nb = (int)B_tot + d;
                    if (d != 0 && nb >= 2 && nb <= (int)MAX_VERIFY_B_CAP) {
                        double w = 0.08 / (double)std::abs(d);
                        double pred = dt_ver + (double)d * (t_ver_bt_ema_[std::min<uint32_t>(MAX_VERIFY_B_CAP, B_tot + 1u)] - t_ver_bt_ema_[B_tot - 1u]) * 0.5;
                        if (pred > 1.0) t_ver_bt_ema_[nb] = (1.0 - w) * t_ver_bt_ema_[nb] + w * pred;
                    }
                }
                for (uint32_t b = 2u; b <= MAX_VERIFY_B_CAP; ++b)
                    if (t_ver_bt_ema_[b] < t_ver_bt_ema_[b - 1u] + 0.12)
                        t_ver_bt_ema_[b] = t_ver_bt_ema_[b - 1u] + 0.12;
            }
            if (all_same_bs && bs_per_s[0] >= 2u && bs_per_s[0] <= 8u) {
                uint32_t BS0 = bs_per_s[0];
                if (!t_ver_b_cal_[B_streams]) {
                    double ratio = std::clamp(dt_ver / t_ver_b_ema_[B_streams][BS0], 0.25, 4.0);
                    for (uint32_t b = 1u; b <= 8u; ++b) t_ver_b_ema_[B_streams][b] *= ratio;
                    t_ver_b_cal_[B_streams] = true;
                }
                t_ver_b_ema_[B_streams][BS0] = 0.85 * t_ver_b_ema_[B_streams][BS0] + 0.15 * dt_ver;
                for (uint32_t b = 2u; b <= 8u; ++b)
                    if (t_ver_b_ema_[B_streams][b] < t_ver_b_ema_[B_streams][b - 1u] + 0.25)
                        t_ver_b_ema_[B_streams][b] = t_ver_b_ema_[B_streams][b - 1u] + 0.25;
            }

            const int32_t* targ = (const int32_t*)sc_argmax_out.cpu_ptr;
            for (uint32_t i = 0; i < B_streams; ++i) {
                uint32_t s = (uint32_t)slot_list[i];
                uint32_t bsi = bs_per_s[i];
                uint32_t Ki  = bsi - 1u;
                uint32_t base = row_off_s[i];
                int32_t* out_s = out_toks + i * 8u;
                uint32_t acc = 0;
                int32_t bonus = 0;
                bool stochastic = (slots_[s].sp.temperature > 1e-5f);
                if (!stochastic) {
                    while (acc < Ki && block_toks[base + 1u + acc] == targ[base + acc]) {
                        out_s[acc] = block_toks[base + 1u + acc];
                        ++acc;
                    }
                    bonus = targ[base + acc];
                    out_s[acc] = bonus;
                } else {
                    bool rej = false;
                    for (uint32_t k = 0; k < Ki; ++k) {
                        auto p_dist = build_row_dist(base + k, slots_[s].sp);
                        int32_t dt = block_toks[base + 1u + k];
                        float pv = dist_prob(p_dist, dt), qv = dist_prob(q_dists[i][k], dt);
                        float ratio = (qv > 0.0f) ? std::min(1.0f, pv / qv) : 0.0f;
                        if (slots_[s].sp.rand01() <= ratio) out_s[acc++] = dt;
                        else { bonus = sample_residual(p_dist, q_dists[i][k], slots_[s].sp); out_s[acc] = bonus; rej = true; break; }
                    }
                    if (!rej) { bonus = sample_row(base + Ki, slots_[s].sp); out_s[acc] = bonus; }
                }
                if (bayes_prune_mode_ != 0 && Ki > 0u) {
                    uint32_t m_obs = std::min(Ki, acc + 1u);
                    double err = 0.0;
                    for (uint32_t j = 0; j < m_obs; ++j) err += ((j < acc) ? 1.0 : 0.0) - p_hat_b[i][j];
                    double& cal = stochastic ? cal_alpha_s_ : cal_alpha_g_;
                    cal = std::clamp(cal + 0.010 * (err / (double)m_obs), 0.60, 1.35);
                }
                uint32_t n_emit = acc + 1u;
                out_cnts[i] = (int32_t)n_emit;
                if (n_emit == bsi) {
                    slots_[s].gdn_buf ^= 1u;
                    slots_[s].pending_gdn_commit = 0;
                } else {
                    slots_[s].pending_gdn_commit = n_emit;
                    slots_[s].pending_gdn_row_off = base;
                }
                slots_[s].pos = starts[i] + n_emit;
                slots_[s].pending_df_row_off = base;
                slots_[s].pending_df_pos = starts[i];
                slots_[s].pending_df_cnt = n_emit;
                slots_[s].df_len = starts[i] + n_emit;
                slots_[s].last_tok = bonus;
                spec_stats_.cycles += 1; spec_stats_.proposed += Ki; spec_stats_.accepted += acc; spec_stats_.emitted += n_emit;
            }
            return 0;
        }

        // Fallback: Batched AR (1 token per active slot)
        for (uint32_t i = 0; i < B_streams; ++i) {
            uint32_t s = (uint32_t)slot_list[i];
            flush_slot_pending(s);
            if (slots_[s].pos >= max_ctx_ || !ensure_slot_kv_room(s, slots_[s].pos + 1u)) return -1;
        }
        int32_t* ti = (int32_t*)sc_tok_ids.cpu_ptr;
        int32_t* si = (int32_t*)sc_slot_ids.cpu_ptr;
        uint32_t* pi = (uint32_t*)sc_pos_ids.cpu_ptr;
        uint32_t buf_mask = 0u;
        uint32_t ar_topk_req = 0u;
        for (uint32_t i = 0; i < B_streams; ++i) {
            uint32_t s = (uint32_t)slot_list[i];
            ti[i] = slots_[s].last_tok; si[i] = (int32_t)s; pi[i] = slots_[s].pos;
            if (slots_[s].gdn_buf) buf_mask |= (1u << s);
            if (slots_[s].sp.temperature > 1e-5f && slots_[s].sp.top_k >= 1 && slots_[s].sp.top_k <= 64) {
                ar_topk_req = std::max<uint32_t>(ar_topk_req, (uint32_t)slots_[s].sp.top_k);
            }
        }
        mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
        enc_forward_40layers(B_streams, 1, 0, 0, false, buf_mask, buf_mask, false, false, true, 0, B_streams,
                             0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u, ar_topk_req);
        mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);
        for (uint32_t i = 0; i < B_streams; ++i) {
            uint32_t s = (uint32_t)slot_list[i];
            slots_[s].pos += 1; slots_[s].mtp_primed = false;
            int32_t nxt = sample_row(i, slots_[s].sp);
            slots_[s].last_tok = nxt;
            out_toks[i * 8] = nxt;
            out_cnts[i] = 1;
        }
        return 0;
    }

    void debug_prefill_trace(const int32_t* toks, uint32_t n_toks) {
        if (!alloc_slot_kv(0, std::min<uint32_t>(max_ctx_, n_toks + 128u))) return;
        slot_reset(0);
        int32_t* ti = (int32_t*)sc_tok_ids.cpu_ptr;
        int32_t* si = (int32_t*)sc_slot_ids.cpu_ptr;
        uint32_t* pi = (uint32_t*)sc_pos_ids.cpu_ptr;
        for (uint32_t i = 0; i < n_toks; ++i) { ti[i] = toks[i]; si[i] = 0; pi[i] = i; }
        mm_cmd_begin(ctx_); mm_enc_begin(ctx_);
        enc_forward_40layers(n_toks, n_toks, 0, 0, (n_toks > 1), 0u, 0u, false, false, true, n_toks - 1, 1);
        mm_enc_end(ctx_); mm_cmd_submit_and_wait(ctx_, nullptr);
        const float* lg = (const float*)sc_logits.cpu_ptr;
        std::vector<std::pair<float, int>> top;
        for (int v = 0; v < (int)Qwen36Config::VOCAB_SIZE; ++v) {
            if (top.size() < 5 || lg[v] > top.back().first) {
                top.emplace_back(lg[v], v);
                std::sort(top.begin(), top.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
                if (top.size() > 5) top.pop_back();
            }
        }
        printf("DEBUG top5: [");
        for (size_t i = 0; i < top.size(); ++i)
            printf("(%d, %.4f)%s", top[i].second, top[i].first, (i + 1 < top.size()) ? ", " : "");
        printf("]\n");
    }
};

} // namespace qwen36
