#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

#include "arena.hpp"
#include "metal_bridge.h"
#include "safetensors.hpp"

namespace qwen36 {

using ergo::MetalArena;
using ergo::SafetensorsIndex;
using ergo::Slice;
using ergo::TensorInfo;

struct Qwen36Config {
    static constexpr uint32_t NUM_LAYERS      = 40;
    static constexpr uint32_t NUM_GDN_LAYERS  = 30;
    static constexpr uint32_t NUM_FA_LAYERS   = 10;
    static constexpr uint32_t H               = 2048;
    static constexpr uint32_t VOCAB_SIZE      = 248320;
    static constexpr float    RMS_EPS         = 1e-6f;
    static constexpr float    ROPE_THETA      = 10000000.0f;
    static constexpr uint32_t Q_GROUP         = 64;

    // Gated DeltaNet (30 layers: l % 4 != 3)
    static constexpr uint32_t GDN_K_HEADS     = 16;
    static constexpr uint32_t GDN_V_HEADS     = 32;
    static constexpr uint32_t GDN_HEAD_DIM    = 128;
    static constexpr uint32_t GDN_Q_DIM       = 2048;  // 16 * 128
    static constexpr uint32_t GDN_K_DIM       = 2048;  // 16 * 128
    static constexpr uint32_t GDN_V_DIM       = 4096;  // 32 * 128
    static constexpr uint32_t GDN_CONV_DIM    = 8192;  // Q + K + V
    static constexpr uint32_t GDN_Z_DIM       = 4096;  // 32 * 128
    static constexpr uint32_t GDN_IN_ALL_DIM  = 12352; // qkv(8192) + z(4096) + b(32) + a(32)
    static constexpr uint32_t GDN_CONV_K      = 4;

    // Full Attention (10 layers: 3, 7, ..., 39)
    static constexpr uint32_t FA_Q_HEADS      = 16;
    static constexpr uint32_t FA_KV_HEADS     = 2;
    static constexpr uint32_t FA_HEAD_DIM     = 256;
    static constexpr uint32_t FA_ROPE_DIM     = 64;
    static constexpr uint32_t FA_Q_OUT_DIM    = 8192;  // 16 * 256 * 2 (Q + gate interleaved)
    static constexpr uint32_t FA_KV_DIM       = 512;   // 2 * 256
    static constexpr uint32_t FA_QKV_DIM      = 9216;  // 8192 + 512 + 512
    static constexpr uint32_t FA_O_IN_DIM     = 4096;  // 16 * 256

    // Sparse MoE (256 routed experts + 1 gated shared expert)
    static constexpr uint32_t NUM_EXPERTS     = 256;
    static constexpr uint32_t TOP_K           = 8;
    static constexpr uint32_t MOE_INTER       = 512;
    static constexpr uint32_t SH_INTER        = 512;
    static constexpr uint32_t ROUTER_ALL_DIM  = 257;   // gate(256) + shared_expert_gate(1)

    static constexpr int32_t  EOS_ID          = 248044;
    static constexpr int32_t  IM_END_ID       = 248046;

    // DFlash2 (incoai/Qwen3.6-35B-A3B-DFlash2)
    static constexpr uint32_t DF_LAYERS       = 6;
    static constexpr uint32_t DF_NUM_TAPS     = 8;
    static constexpr int      DF_TAPS[8]      = {1, 6, 11, 16, 22, 27, 32, 37};
    static constexpr uint32_t DF_BLOCK        = 8;
    static constexpr uint32_t DF_Q_HEADS      = 32;
    static constexpr uint32_t DF_KV_HEADS     = 8;
    static constexpr uint32_t DF_HEAD_DIM     = 128;
    static constexpr uint32_t DF_Q_DIM        = 4096;
    static constexpr uint32_t DF_KV_DIM       = 1024;
    static constexpr uint32_t DF_INTER        = 6144;
    static constexpr uint32_t DF_WINDOW       = 2048;
    static constexpr uint32_t DF_CONV_GROUP   = 16;
    static constexpr uint32_t DF_CONV_GROUPS  = 128;
    static constexpr uint32_t DF_CONV_PROJ    = 512;
    static constexpr uint32_t DF_SEL_RANK     = 256;
    static constexpr uint32_t DF_SEL_TOPK     = 16;
    static constexpr int32_t  DF_MASK_TOKEN   = 248077;

    static constexpr bool is_full_attn(int l) { return (l % 4) == 3; }
    static constexpr int  gdn_idx(int l)      { return l - (l / 4); }
    static constexpr int  fa_idx(int l)       { return l / 4; }
};

struct MlxLinear {
    Slice w; // packed U32 (Q4: [N, K/8] U32; Q8: [N, K/4] U32)
    Slice s; // BF16 scales [N, K/64]
    Slice b; // BF16 biases [N, K/64]
    uint32_t N = 0, K = 0;
    uint32_t bits = 4;
};

struct GdnWeights {
    MlxLinear in_proj_all; // [12352, 2048] Q4 = qkv(8192) + z(4096) + b(32) + a(32)
    Slice conv_w;          // [8192, 4] BF16
    Slice A_log;           // [32] F32
    Slice dt_bias;         // [32] BF16
    Slice norm_w;          // [128] F32 (1-centered)
    MlxLinear out_proj;    // [2048, 4096] Q4
};

struct FullAttnWeights {
    MlxLinear qkv_proj;    // [9216, 2048] Q4 = q(8192) + k(512) + v(512)
    Slice q_norm;          // [256] BF16 (1-centered)
    Slice k_norm;          // [256] BF16 (1-centered)
    MlxLinear o_proj;      // [2048, 4096] Q4
};

struct MoeWeights {
    MlxLinear router_all;  // [257, 2048] Q8 (main) or Q4 (MTP) = gate(256) + shared_expert_gate(1)
    MlxLinear sh_gate_up;  // [1024, 2048] Q4 = sh_gate(512) + sh_up(512)
    MlxLinear sh_down;     // [2048, 512] Q4
    MlxLinear sw_gate;     // [256 * 512, 2048] Q4
    MlxLinear sw_up;       // [256 * 512, 2048] Q4
    MlxLinear sw_down;     // [256 * 2048, 512] Q4
};

struct LayerWeights {
    bool is_full = false;
    Slice attn_norm;       // [2048] BF16 (1-centered)
    Slice ffn_norm;        // [2048] BF16 (1-centered)
    GdnWeights gdn;
    FullAttnWeights fa;
    MoeWeights moe;
};

struct MtpWeights {
    bool present = false;
    Slice pre_fc_norm_emb; // [2048] BF16 (1-centered)
    Slice pre_fc_norm_hid; // [2048] BF16 (1-centered)
    MlxLinear fc;          // [2048, 4096] Q4
    LayerWeights layer0;   // FullAttn + MoE (all Q4!)
    Slice norm;            // [2048] BF16 (1-centered)
};

struct Q4Linear {
    Slice w; // [N, K/2] uint8 (de-interleaved g32: lo=0..15, hi=16..31)
    Slice s; // [N, K/32] half
    uint32_t N = 0, K = 0;
};

struct DFlash2LayerWeights {
    Slice input_norm, post_norm;
    Slice attn_conv_base, attn_conv_proj;
    Slice mlp_conv_base, mlp_conv_proj;
    Slice q_norm, k_norm;
    Q4Linear qkv_proj, kv_proj, q_proj, k_proj, v_proj, o_proj;
    Q4Linear gate_up_proj, gate_proj, up_proj, down_proj;
};

struct DFlash2Weights {
    bool loaded = false;
    Q4Linear fc_w;         // [2048, 16384] Q4_0
    Slice hidden_norm;     // [2048] BF16
    Slice final_norm;      // [2048] BF16
    Slice sel_hidden_proj; // [256, 2048] BF16
    Slice sel_pred_cb;     // [248320, 256] BF16
    Slice sel_succ_cb;     // [248320, 256] BF16
    DFlash2LayerWeights layers[Qwen36Config::DF_LAYERS];
};

static inline uint16_t f32_to_fp16_bits(float f) {
    __fp16 h = (__fp16)f;
    uint16_t bits;
    std::memcpy(&bits, &h, 2);
    return bits;
}

static inline void quantize_bf16_to_q4(const uint16_t* src, uint8_t* dst_w, uint16_t* dst_s, uint32_t N, uint32_t K) {
    uint32_t kg = K >> 5;
    uint32_t kb = K >> 1;
    for (uint32_t r = 0; r < N; ++r) {
        const uint16_t* sr = src + (size_t)r * K;
        uint8_t* dw = dst_w + (size_t)r * kb;
        uint16_t* ds = dst_s + (size_t)r * kg;
#if defined(__aarch64__)
        const int32x4_t vmin = vdupq_n_s32(-8);
        const int32x4_t vmax = vdupq_n_s32(7);
        const int32x4_t v8   = vdupq_n_s32(8);
        for (uint32_t g = 0; g < kg; ++g) {
            const uint16_t* sg = sr + g * 32u;
            float32x4_t f0 = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(sg +  0), 16));
            float32x4_t f1 = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(sg +  4), 16));
            float32x4_t f2 = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(sg +  8), 16));
            float32x4_t f3 = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(sg + 12), 16));
            float32x4_t f4 = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(sg + 16), 16));
            float32x4_t f5 = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(sg + 20), 16));
            float32x4_t f6 = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(sg + 24), 16));
            float32x4_t f7 = vreinterpretq_f32_u32(vshll_n_u16(vld1_u16(sg + 28), 16));
            float32x4_t m01 = vmaxq_f32(vabsq_f32(f0), vabsq_f32(f1));
            float32x4_t m23 = vmaxq_f32(vabsq_f32(f2), vabsq_f32(f3));
            float32x4_t m45 = vmaxq_f32(vabsq_f32(f4), vabsq_f32(f5));
            float32x4_t m67 = vmaxq_f32(vabsq_f32(f6), vabsq_f32(f7));
            float amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m01, m23), vmaxq_f32(m45, m67)));
            float sc = (amax > 1e-8f) ? (amax / 7.0f) : 0.0f;
            float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            ds[g] = f32_to_fp16_bits(sc);
            float32x4_t vinv = vdupq_n_f32(inv);
            auto pack4 = [&](float32x4_t vlo, float32x4_t vhi, uint8_t* out4) {
                int32x4_t ql = vaddq_s32(vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vlo, vinv)), vmin), vmax), v8);
                int32x4_t qh = vaddq_s32(vminq_s32(vmaxq_s32(vcvtnq_s32_f32(vmulq_f32(vhi, vinv)), vmin), vmax), v8);
                uint32x4_t pk = vorrq_u32(vreinterpretq_u32_s32(ql), vshlq_n_u32(vreinterpretq_u32_s32(qh), 4));
                out4[0] = (uint8_t)vgetq_lane_u32(pk, 0);
                out4[1] = (uint8_t)vgetq_lane_u32(pk, 1);
                out4[2] = (uint8_t)vgetq_lane_u32(pk, 2);
                out4[3] = (uint8_t)vgetq_lane_u32(pk, 3);
            };
            uint8_t* out = dw + g * 16u;
            pack4(f0, f4, out +  0);
            pack4(f1, f5, out +  4);
            pack4(f2, f6, out +  8);
            pack4(f3, f7, out + 12);
        }
#else
        for (uint32_t g = 0; g < kg; ++g) {
            float vals[32];
            float amax = 0.0f;
            for (uint32_t j = 0; j < 32; ++j) {
                uint32_t bits = (uint32_t)sr[g * 32u + j] << 16;
                float v; std::memcpy(&v, &bits, 4);
                vals[j] = v;
                float av = std::fabs(v);
                if (av > amax) amax = av;
            }
            float sc = (amax > 1e-8f) ? (amax / 7.0f) : 0.0f;
            float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
            ds[g] = f32_to_fp16_bits(sc);
            uint8_t* out = dw + g * 16u;
            for (uint32_t j = 0; j < 16; ++j) {
                int qlo = (int)std::lrintf(vals[j] * inv);
                int qhi = (int)std::lrintf(vals[j + 16u] * inv);
                if (qlo > 7) qlo = 7; else if (qlo < -8) qlo = -8;
                if (qhi > 7) qhi = 7; else if (qhi < -8) qhi = -8;
                out[j] = (uint8_t)((qlo + 8) | ((qhi + 8) << 4));
            }
        }
#endif
    }
}

struct Qwen36Weights {
    MlxLinear embed_tokens; // [248320, 2048] Q4
    MlxLinear lm_head;      // [248320, 2048] Q4
    Slice final_norm;       // [2048] BF16 (1-centered)
    LayerWeights layers[Qwen36Config::NUM_LAYERS];
    MtpWeights mtp;
    DFlash2Weights dflash;
};

struct CopyTask {
    const TensorInfo* src = nullptr;
    void* dst = nullptr;
    bool bf16_to_f32 = false;
};

static inline float bf16_bits_to_f32(uint16_t u) {
    uint32_t bits = (uint32_t)u << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

static inline bool exec_copy_tasks(const std::vector<CopyTask>& tasks, int nthreads = 8) {
    if (tasks.empty()) return true;
    std::atomic<size_t> next_idx{0};
    std::atomic<bool> ok{true};
    int nt = std::min<int>(nthreads, (int)tasks.size());
    std::vector<std::thread> workers;
    workers.reserve(nt);
    for (int t = 0; t < nt; ++t) {
        workers.emplace_back([&]() {
            std::unordered_map<std::string, int> fds;
            while (ok.load(std::memory_order_relaxed)) {
                size_t i = next_idx.fetch_add(1, std::memory_order_relaxed);
                if (i >= tasks.size()) break;
                const auto& tk = tasks[i];
                int fd = -1;
                auto it = fds.find(tk.src->file_path);
                if (it != fds.end()) fd = it->second;
                else {
                    fd = open(tk.src->file_path.c_str(), O_RDONLY);
                    if (fd < 0) {
                        fprintf(stderr, "[weights] open failed: %s\n", tk.src->file_path.c_str());
                        ok.store(false);
                        break;
                    }
                    fcntl(fd, F_RDAHEAD, 1);
                    fds[tk.src->file_path] = fd;
                }
                if (tk.bf16_to_f32) {
                    size_t cnt = tk.src->nbytes / 2;
                    std::vector<uint16_t> tmp(cnt);
                    size_t done = 0;
                    while (done < tk.src->nbytes) {
                        ssize_t r = pread(fd, (uint8_t*)tmp.data() + done, tk.src->nbytes - done,
                                          (off_t)(tk.src->file_offset + done));
                        if (r <= 0) { ok.store(false); break; }
                        done += (size_t)r;
                    }
                    float* out = (float*)tk.dst;
                    for (size_t k = 0; k < cnt; ++k) out[k] = bf16_bits_to_f32(tmp[k]);
                } else {
                    size_t done = 0;
                    while (done < tk.src->nbytes) {
                        ssize_t r = pread(fd, (uint8_t*)tk.dst + done, tk.src->nbytes - done,
                                          (off_t)(tk.src->file_offset + done));
                        if (r <= 0) { ok.store(false); break; }
                        done += (size_t)r;
                    }
                }
            }
            for (auto& kv : fds) close(kv.second);
        });
    }
    for (auto& w : workers) w.join();
    return ok.load();
}

static inline bool load_qwen36_weights(
    const std::string& model_dir,
    const std::string& dflash_dir,
    MetalArena& arena,
    Qwen36Weights& W,
    MMPipeline* first_touch_pso
) {
    auto t0 = std::chrono::steady_clock::now();
    SafetensorsIndex idx;
    if (!idx.load_directory(model_dir)) {
        fprintf(stderr, "[weights] Failed to scan safetensors in %s\n", model_dir.c_str());
        return false;
    }

    auto req = [&](const std::string& name) -> const TensorInfo* {
        auto it = idx.tensors.find(name); const TensorInfo* ti = (it != idx.tensors.end()) ? &it->second : nullptr;
        if (!ti) fprintf(stderr, "[weights] MISSING tensor: %s\n", name.c_str());
        return ti;
    };

    std::vector<CopyTask> tasks;
    tasks.reserve(1600);

    auto sched_bf16 = [&](const std::string& name, Slice& dst) -> bool {
        const TensorInfo* ti = req(name);
        if (!ti) return false;
        dst = arena.alloc(ti->nbytes);
        tasks.push_back({ti, dst.cpu_ptr, false});
        return true;
    };
    auto sched_bf16_to_f32 = [&](const std::string& name, Slice& dst) -> bool {
        const TensorInfo* ti = req(name);
        if (!ti) return false;
        dst = arena.alloc(ti->nbytes * 2ull);
        tasks.push_back({ti, dst.cpu_ptr, true});
        return true;
    };
    auto sched_mlx = [&](const std::string& prefix, uint32_t N, uint32_t K, uint32_t bits, MlxLinear& out) -> bool {
        const TensorInfo* tw = req(prefix + ".weight");
        const TensorInfo* ts = req(prefix + ".scales");
        const TensorInfo* tb = req(prefix + ".biases");
        if (!tw || !ts || !tb) return false;
        out.N = N; out.K = K; out.bits = bits;
        out.w = arena.alloc(tw->nbytes);
        out.s = arena.alloc(ts->nbytes);
        out.b = arena.alloc(tb->nbytes);
        tasks.push_back({tw, out.w.cpu_ptr, false});
        tasks.push_back({ts, out.s.cpu_ptr, false});
        tasks.push_back({tb, out.b.cpu_ptr, false});
        return true;
    };
    auto sched_mlx_concat = [&](const std::vector<std::string>& prefixes, uint32_t N_tot, uint32_t K, uint32_t bits, MlxLinear& out) -> bool {
        size_t w_tot = 0, s_tot = 0, b_tot = 0;
        std::vector<const TensorInfo*> tws, tss, tbs;
        for (const auto& p : prefixes) {
            const TensorInfo* tw = req(p + ".weight");
            const TensorInfo* ts = req(p + ".scales");
            const TensorInfo* tb = req(p + ".biases");
            if (!tw || !ts || !tb) return false;
            tws.push_back(tw); tss.push_back(ts); tbs.push_back(tb);
            w_tot += tw->nbytes; s_tot += ts->nbytes; b_tot += tb->nbytes;
        }
        out.N = N_tot; out.K = K; out.bits = bits;
        out.w = arena.alloc(w_tot);
        out.s = arena.alloc(s_tot);
        out.b = arena.alloc(b_tot);
        size_t wo = 0, so = 0, bo = 0;
        for (size_t i = 0; i < prefixes.size(); ++i) {
            tasks.push_back({tws[i], (uint8_t*)out.w.cpu_ptr + wo, false}); wo += tws[i]->nbytes;
            tasks.push_back({tss[i], (uint8_t*)out.s.cpu_ptr + so, false}); so += tss[i]->nbytes;
            tasks.push_back({tbs[i], (uint8_t*)out.b.cpu_ptr + bo, false}); bo += tbs[i]->nbytes;
        }
        return true;
    };

    const std::string P = "language_model.model.";
    if (!sched_mlx(P + "embed_tokens", Qwen36Config::VOCAB_SIZE, Qwen36Config::H, 4, W.embed_tokens)) return false;
    if (!sched_bf16(P + "norm.weight", W.final_norm)) return false;
    if (!sched_mlx("language_model.lm_head", Qwen36Config::VOCAB_SIZE, Qwen36Config::H, 4, W.lm_head)) return false;

    for (uint32_t l = 0; l < Qwen36Config::NUM_LAYERS; ++l) {
        auto& lw = W.layers[l];
        lw.is_full = Qwen36Config::is_full_attn((int)l);
        std::string lp = P + "layers." + std::to_string(l) + ".";
        if (!sched_bf16(lp + "input_layernorm.weight", lw.attn_norm)) return false;
        if (!sched_bf16(lp + "post_attention_layernorm.weight", lw.ffn_norm)) return false;

        if (!lw.is_full) {
            std::string gp = lp + "linear_attn.";
            if (!sched_mlx_concat({gp + "in_proj_qkv", gp + "in_proj_z", gp + "in_proj_b", gp + "in_proj_a"},
                                  Qwen36Config::GDN_IN_ALL_DIM, Qwen36Config::H, 4, lw.gdn.in_proj_all)) return false;
            if (!sched_bf16(gp + "conv1d.weight", lw.gdn.conv_w)) return false;
            if (!sched_bf16_to_f32(gp + "A_log", lw.gdn.A_log)) return false;
            if (!sched_bf16(gp + "dt_bias", lw.gdn.dt_bias)) return false;
            if (!sched_bf16_to_f32(gp + "norm.weight", lw.gdn.norm_w)) return false;
            if (!sched_mlx(gp + "out_proj", Qwen36Config::H, Qwen36Config::GDN_V_DIM, 4, lw.gdn.out_proj)) return false;
        } else {
            std::string fp = lp + "self_attn.";
            if (!sched_mlx_concat({fp + "q_proj", fp + "k_proj", fp + "v_proj"},
                                  Qwen36Config::FA_QKV_DIM, Qwen36Config::H, 4, lw.fa.qkv_proj)) return false;
            if (!sched_bf16(fp + "q_norm.weight", lw.fa.q_norm)) return false;
            if (!sched_bf16(fp + "k_norm.weight", lw.fa.k_norm)) return false;
            if (!sched_mlx(fp + "o_proj", Qwen36Config::H, Qwen36Config::FA_O_IN_DIM, 4, lw.fa.o_proj)) return false;
        }

        std::string mp = lp + "mlp.";
        if (!sched_mlx_concat({mp + "gate", mp + "shared_expert_gate"},
                              Qwen36Config::ROUTER_ALL_DIM, Qwen36Config::H, 8, lw.moe.router_all)) return false;
        if (!sched_mlx_concat({mp + "shared_expert.gate_proj", mp + "shared_expert.up_proj"},
                              Qwen36Config::SH_INTER * 2, Qwen36Config::H, 4, lw.moe.sh_gate_up)) return false;
        if (!sched_mlx(mp + "shared_expert.down_proj", Qwen36Config::H, Qwen36Config::SH_INTER, 4, lw.moe.sh_down)) return false;
        if (!sched_mlx(mp + "switch_mlp.gate_proj", Qwen36Config::NUM_EXPERTS * Qwen36Config::MOE_INTER, Qwen36Config::H, 4, lw.moe.sw_gate)) return false;
        if (!sched_mlx(mp + "switch_mlp.up_proj", Qwen36Config::NUM_EXPERTS * Qwen36Config::MOE_INTER, Qwen36Config::H, 4, lw.moe.sw_up)) return false;
        if (!sched_mlx(mp + "switch_mlp.down_proj", Qwen36Config::NUM_EXPERTS * Qwen36Config::H, Qwen36Config::MOE_INTER, 4, lw.moe.sw_down)) return false;
    }

    // Optional built-in 4-bit MTP weights in <model_dir>/mtp/weights.safetensors
    std::string mtp_dir = model_dir + "/mtp";
    struct stat st{};
    SafetensorsIndex mtp_idx;
    if (stat((mtp_dir + "/weights.safetensors").c_str(), &st) == 0 && mtp_idx.parse_shard_header(mtp_dir + "/weights.safetensors")) {
        auto mreq = [&](const std::string& name) -> const TensorInfo* {
            auto it = mtp_idx.tensors.find(name); const TensorInfo* ti = (it != mtp_idx.tensors.end()) ? &it->second : nullptr;
            if (!ti) fprintf(stderr, "[weights] MISSING MTP tensor: %s\n", name.c_str());
            return ti;
        };
        auto m_bf16 = [&](const std::string& name, Slice& dst) -> bool {
            const TensorInfo* ti = mreq(name);
            if (!ti) return false;
            dst = arena.alloc(ti->nbytes);
            tasks.push_back({ti, dst.cpu_ptr, false});
            return true;
        };
        auto m_mlx = [&](const std::string& prefix, uint32_t N, uint32_t K, uint32_t bits, MlxLinear& out) -> bool {
            const TensorInfo* tw = mreq(prefix + ".weight");
            const TensorInfo* ts = mreq(prefix + ".scales");
            const TensorInfo* tb = mreq(prefix + ".biases");
            if (!tw || !ts || !tb) return false;
            out.N = N; out.K = K; out.bits = bits;
            out.w = arena.alloc(tw->nbytes); out.s = arena.alloc(ts->nbytes); out.b = arena.alloc(tb->nbytes);
            tasks.push_back({tw, out.w.cpu_ptr, false});
            tasks.push_back({ts, out.s.cpu_ptr, false});
            tasks.push_back({tb, out.b.cpu_ptr, false});
            return true;
        };
        auto m_concat = [&](const std::vector<std::string>& prefixes, uint32_t N_tot, uint32_t K, uint32_t bits, MlxLinear& out) -> bool {
            size_t w_tot = 0, s_tot = 0, b_tot = 0;
            std::vector<const TensorInfo*> tws, tss, tbs;
            for (const auto& p : prefixes) {
                const TensorInfo* tw = mreq(p + ".weight");
                const TensorInfo* ts = mreq(p + ".scales");
                const TensorInfo* tb = mreq(p + ".biases");
                if (!tw || !ts || !tb) return false;
                tws.push_back(tw); tss.push_back(ts); tbs.push_back(tb);
                w_tot += tw->nbytes; s_tot += ts->nbytes; b_tot += tb->nbytes;
            }
            out.N = N_tot; out.K = K; out.bits = bits;
            out.w = arena.alloc(w_tot); out.s = arena.alloc(s_tot); out.b = arena.alloc(b_tot);
            size_t wo = 0, so = 0, bo = 0;
            for (size_t i = 0; i < prefixes.size(); ++i) {
                tasks.push_back({tws[i], (uint8_t*)out.w.cpu_ptr + wo, false}); wo += tws[i]->nbytes;
                tasks.push_back({tss[i], (uint8_t*)out.s.cpu_ptr + so, false}); so += tss[i]->nbytes;
                tasks.push_back({tbs[i], (uint8_t*)out.b.cpu_ptr + bo, false}); bo += tbs[i]->nbytes;
            }
            return true;
        };

        bool mok = true;
        mok = mok && m_bf16("mtp.pre_fc_norm_embedding.weight", W.mtp.pre_fc_norm_emb);
        mok = mok && m_bf16("mtp.pre_fc_norm_hidden.weight", W.mtp.pre_fc_norm_hid);
        mok = mok && m_mlx("mtp.fc", Qwen36Config::H, Qwen36Config::H * 2, 4, W.mtp.fc);
        mok = mok && m_bf16("mtp.norm.weight", W.mtp.norm);
        auto& ml = W.mtp.layer0;
        ml.is_full = true;
        mok = mok && m_bf16("mtp.layers.0.input_layernorm.weight", ml.attn_norm);
        mok = mok && m_bf16("mtp.layers.0.post_attention_layernorm.weight", ml.ffn_norm);
        mok = mok && m_concat({"mtp.layers.0.self_attn.q_proj", "mtp.layers.0.self_attn.k_proj", "mtp.layers.0.self_attn.v_proj"},
                              Qwen36Config::FA_QKV_DIM, Qwen36Config::H, 4, ml.fa.qkv_proj);
        mok = mok && m_bf16("mtp.layers.0.self_attn.q_norm.weight", ml.fa.q_norm);
        mok = mok && m_bf16("mtp.layers.0.self_attn.k_norm.weight", ml.fa.k_norm);
        mok = mok && m_mlx("mtp.layers.0.self_attn.o_proj", Qwen36Config::H, Qwen36Config::FA_O_IN_DIM, 4, ml.fa.o_proj);
        mok = mok && m_concat({"mtp.layers.0.mlp.gate", "mtp.layers.0.mlp.shared_expert_gate"},
                              Qwen36Config::ROUTER_ALL_DIM, Qwen36Config::H, 4, ml.moe.router_all);
        mok = mok && m_concat({"mtp.layers.0.mlp.shared_expert.gate_proj", "mtp.layers.0.mlp.shared_expert.up_proj"},
                              Qwen36Config::SH_INTER * 2, Qwen36Config::H, 4, ml.moe.sh_gate_up);
        mok = mok && m_mlx("mtp.layers.0.mlp.shared_expert.down_proj", Qwen36Config::H, Qwen36Config::SH_INTER, 4, ml.moe.sh_down);
        mok = mok && m_mlx("mtp.layers.0.mlp.switch_mlp.gate_proj", Qwen36Config::NUM_EXPERTS * Qwen36Config::MOE_INTER, Qwen36Config::H, 4, ml.moe.sw_gate);
        mok = mok && m_mlx("mtp.layers.0.mlp.switch_mlp.up_proj", Qwen36Config::NUM_EXPERTS * Qwen36Config::MOE_INTER, Qwen36Config::H, 4, ml.moe.sw_up);
        mok = mok && m_mlx("mtp.layers.0.mlp.switch_mlp.down_proj", Qwen36Config::NUM_EXPERTS * Qwen36Config::H, Qwen36Config::MOE_INTER, 4, ml.moe.sw_down);
        W.mtp.present = mok;
    }

    // Optional DFlash2 drafter (incoai/Qwen3.6-35B-A3B-DFlash2) — De-interleaved Q4_0 (g32)!
    struct Q4Job { std::string name; uint32_t N, K; Q4Linear* dst; };
    std::vector<Q4Job> qjobs;
    SafetensorsIndex df_idx;
    std::string df_file;
    if (!dflash_dir.empty() && df_idx.load_directory(dflash_dir)) {
        df_file = dflash_dir + "/model.safetensors";
        auto df_bf16 = [&](const std::string& name, size_t expected, Slice& dst) -> bool {
            auto it = df_idx.tensors.find(name);
            if (it == df_idx.tensors.end() || it->second.nbytes != expected) {
                fprintf(stderr, "[weights] DFlash2 missing/mismatch %s\n", name.c_str());
                return false;
            }
            dst = arena.alloc(expected);
            tasks.push_back({&it->second, dst.cpu_ptr, false});
            return true;
        };
        auto df_q4 = [&](const std::string& name, uint32_t N, uint32_t K, Q4Linear& dst) -> bool {
            if (df_idx.tensors.find(name) == df_idx.tensors.end()) return false;
            dst.N = N; dst.K = K;
            dst.w = arena.alloc((size_t)N * (K >> 1));
            dst.s = arena.alloc((size_t)N * (K >> 5) * 2ull);
            qjobs.push_back({name, N, K, &dst});
            return true;
        };
        auto slice_off = [](const Slice& base, size_t off, size_t sz) -> Slice {
            return Slice{base.buf, base.offset + off, sz, (uint8_t*)base.cpu_ptr + off, base.gpu_addr + off};
        };
        auto df_q4_sub = [&](const std::string& name, uint32_t row_off, uint32_t N, uint32_t K,
                             const Q4Linear& parent, Q4Linear& sub) -> bool {
            if (df_idx.tensors.find(name) == df_idx.tensors.end()) return false;
            sub.N = N; sub.K = K;
            sub.w = slice_off(parent.w, (size_t)row_off * (K >> 1), (size_t)N * (K >> 1));
            sub.s = slice_off(parent.s, (size_t)row_off * (K >> 5) * 2ull, (size_t)N * (K >> 5) * 2ull);
            qjobs.push_back({name, N, K, &sub});
            return true;
        };
        constexpr uint32_t H = Qwen36Config::H;
        constexpr uint32_t V = Qwen36Config::VOCAB_SIZE;
        bool ok = true;
        ok = ok && df_q4("fc.weight", H, Qwen36Config::DF_NUM_TAPS * H, W.dflash.fc_w);
        ok = ok && df_bf16("hidden_norm.weight", H * 2ull, W.dflash.hidden_norm);
        ok = ok && df_bf16("norm.weight", H * 2ull, W.dflash.final_norm);
        ok = ok && df_bf16("candidate_selector.hidden_projection.weight", (size_t)Qwen36Config::DF_SEL_RANK * H * 2ull, W.dflash.sel_hidden_proj);
        ok = ok && df_bf16("candidate_selector.predecessor_codebook", (size_t)V * Qwen36Config::DF_SEL_RANK * 2ull, W.dflash.sel_pred_cb);
        ok = ok && df_bf16("candidate_selector.successor_codebook",   (size_t)V * Qwen36Config::DF_SEL_RANK * 2ull, W.dflash.sel_succ_cb);
        for (uint32_t l = 0; l < Qwen36Config::DF_LAYERS && ok; ++l) {
            auto& DL = W.dflash.layers[l];
            std::string pfx = "layers." + std::to_string(l) + ".";
            ok = ok && df_bf16(pfx + "input_layernorm.weight", H * 2ull, DL.input_norm);
            ok = ok && df_bf16(pfx + "post_attention_layernorm.weight", H * 2ull, DL.post_norm);
            ok = ok && df_bf16(pfx + "attention_conv.base_kernel", 2ull * 2ull * H * 2ull, DL.attn_conv_base);
            ok = ok && df_bf16(pfx + "attention_conv.kernel_projection.weight", (size_t)Qwen36Config::DF_CONV_PROJ * H * 2ull, DL.attn_conv_proj);
            ok = ok && df_bf16(pfx + "mlp_conv.base_kernel", 2ull * 2ull * H * 2ull, DL.mlp_conv_base);
            ok = ok && df_bf16(pfx + "mlp_conv.kernel_projection.weight", (size_t)Qwen36Config::DF_CONV_PROJ * H * 2ull, DL.mlp_conv_proj);
            ok = ok && df_bf16(pfx + "self_attn.q_norm.weight", 128ull * 2ull, DL.q_norm);
            ok = ok && df_bf16(pfx + "self_attn.k_norm.weight", 128ull * 2ull, DL.k_norm);
            // Contiguous qkv_proj [6144, 2048] with zero-copy sub-slices q/k/v/kv!
            uint32_t qkv_n = Qwen36Config::DF_Q_DIM + 2u * Qwen36Config::DF_KV_DIM;
            DL.qkv_proj.N = qkv_n; DL.qkv_proj.K = H;
            DL.qkv_proj.w = arena.alloc((size_t)qkv_n * (H >> 1));
            DL.qkv_proj.s = arena.alloc((size_t)qkv_n * (H >> 5) * 2ull);
            ok = ok && df_q4_sub(pfx + "self_attn.q_proj.weight", 0u, Qwen36Config::DF_Q_DIM, H, DL.qkv_proj, DL.q_proj);
            ok = ok && df_q4_sub(pfx + "self_attn.k_proj.weight", Qwen36Config::DF_Q_DIM, Qwen36Config::DF_KV_DIM, H, DL.qkv_proj, DL.k_proj);
            ok = ok && df_q4_sub(pfx + "self_attn.v_proj.weight", Qwen36Config::DF_Q_DIM + Qwen36Config::DF_KV_DIM, Qwen36Config::DF_KV_DIM, H, DL.qkv_proj, DL.v_proj);
            DL.kv_proj.N = 2u * Qwen36Config::DF_KV_DIM; DL.kv_proj.K = H;
            DL.kv_proj.w = slice_off(DL.qkv_proj.w, (size_t)Qwen36Config::DF_Q_DIM * (H >> 1), (size_t)(2u * Qwen36Config::DF_KV_DIM) * (H >> 1));
            DL.kv_proj.s = slice_off(DL.qkv_proj.s, (size_t)Qwen36Config::DF_Q_DIM * (H >> 5) * 2ull, (size_t)(2u * Qwen36Config::DF_KV_DIM) * (H >> 5) * 2ull);
            ok = ok && df_q4(pfx + "self_attn.o_proj.weight", H, Qwen36Config::DF_Q_DIM, DL.o_proj);
            // Contiguous gate_up_proj [12288, 2048] with zero-copy sub-slices gate/up!
            uint32_t gu_n = 2u * Qwen36Config::DF_INTER;
            DL.gate_up_proj.N = gu_n; DL.gate_up_proj.K = H;
            DL.gate_up_proj.w = arena.alloc((size_t)gu_n * (H >> 1));
            DL.gate_up_proj.s = arena.alloc((size_t)gu_n * (H >> 5) * 2ull);
            ok = ok && df_q4_sub(pfx + "mlp.gate_proj.weight", 0u, Qwen36Config::DF_INTER, H, DL.gate_up_proj, DL.gate_proj);
            ok = ok && df_q4_sub(pfx + "mlp.up_proj.weight", Qwen36Config::DF_INTER, Qwen36Config::DF_INTER, H, DL.gate_up_proj, DL.up_proj);
            ok = ok && df_q4(pfx + "mlp.down_proj.weight", H, Qwen36Config::DF_INTER, DL.down_proj);
        }
        W.dflash.loaded = ok;
    }

    if (!exec_copy_tasks(tasks, 12)) return false;
    arena.commit_and_first_touch(nullptr);

    if (W.dflash.loaded && !qjobs.empty()) {
        std::atomic<size_t> qnext{0};
        unsigned nt = std::min<unsigned>(12, std::max<unsigned>(4, std::thread::hardware_concurrency()));
        std::vector<std::thread> qw;
        for (unsigned t = 0; t < nt; ++t) {
            qw.emplace_back([&]() {
                int fd = open(df_file.c_str(), O_RDONLY);
                std::vector<uint16_t> buf;
                while (true) {
                    size_t i = qnext.fetch_add(1, std::memory_order_relaxed);
                    if (i >= qjobs.size()) break;
                    const auto& qj = qjobs[i];
                    const auto& ti = df_idx.tensors.at(qj.name);
                    buf.resize(ti.nbytes >> 1);
                    size_t done = 0;
                    while (done < ti.nbytes) {
                        ssize_t r = pread(fd, (uint8_t*)buf.data() + done, ti.nbytes - done, (off_t)(ti.file_offset + done));
                        if (r <= 0) break;
                        done += (size_t)r;
                    }
                    quantize_bf16_to_q4(buf.data(), (uint8_t*)qj.dst->w.cpu_ptr, (uint16_t*)qj.dst->s.cpu_ptr, qj.N, qj.K);
                }
                if (fd >= 0) close(fd);
            });
        }
        for (auto& th : qw) th.join();
    }

    double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "[weights] Loaded Qwen3.6-35B-A3B-4bit (%.2f GiB, mtp=%s, dflash2=%s) in %.2fs\n",
            arena.total_allocated_bytes() / 1073741824.0,
            W.mtp.present ? "YES" : "NO", W.dflash.loaded ? "YES" : "NO", dt);
    return true;
}

} // namespace qwen36
