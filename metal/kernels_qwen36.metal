// ============================================================================
// kernels_qwen36.metal — Bare-Metal Metal 4.1 + NAX Kernels for Qwen3.6-35B-A3B
// Native MLX Affine Q4_g64 + Q8_g64, Hybrid GDN + FA, 256-Expert MoE, Built-in MTP
// ============================================================================
#include "common.metal"
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

using namespace metal;
using namespace mpp::tensor_ops;

// ============================================================================
// 1. Utility, Embedding (Q4 g64), and RMSNorm Kernels
// ============================================================================

struct FirstTouchParams {
    uint64_t num_u64;
    uint32_t num_pages;
    uint32_t num_tgs;
};

kernel void first_touch_stripe(
    device uint64_t* buf         [[buffer(0)]],
    constant FirstTouchParams& p [[buffer(1)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    uint tile = stripe_tile_id(tgid, p.num_tgs);
    uint page = tile * 256u + tid;
    if (page >= p.num_pages) return;
    uint64_t idx = (uint64_t)page * 2048ull;
    if (idx < p.num_u64) buf[idx] = 0ull;
}

// Direct MLX Q4 g64 Embedding Gather -> BF16 [B, H]
// Grid = (B), TG = (256) (each thread dequants 8 elements = 1 uint32 -> 256*8 = 2048!)
struct EmbedParams { uint32_t B, H; };
kernel void embed_gather_mlx4(
    device const int32_t* tok_ids [[buffer(0)]],
    device const uint32_t* W      [[buffer(1)]], // [V, H/8]
    device const bfloat* S        [[buffer(2)]], // [V, H/64]
    device const bfloat* B_bias   [[buffer(3)]], // [V, H/64]
    device bfloat* out            [[buffer(4)]], // [B, H]
    constant EmbedParams& p       [[buffer(5)]],
    uint tgid                     [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    if (tgid >= p.B) return;
    uint64_t tok = (uint64_t)(uint32_t)tok_ids[tgid];
    uint kw = p.H >> 3;
    uint kg = p.H >> 6;
    device const uint32_t* wr = W + tok * kw;
    device const bfloat* sr = S + tok * kg;
    device const bfloat* br = B_bias + tok * kg;
    device bfloat4* dst = (device bfloat4*)(out + (uint64_t)tgid * p.H);
    for (uint i = tid; i < kw; i += 256u) {
        uint g = i >> 3; // 8 uint32s = 64 elements per group
        float sc = (float)sr[g];
        float bi = (float)br[g];
        uchar4 bytes = as_type<uchar4>(wr[i]);
        float4 w0 = float4(half4(U4_PAIR_H[bytes.x], U4_PAIR_H[bytes.y]));
        float4 w1 = float4(half4(U4_PAIR_H[bytes.z], U4_PAIR_H[bytes.w]));
        dst[i * 2u + 0u] = bfloat4(fma(w0, sc, bi));
        dst[i * 2u + 1u] = bfloat4(fma(w1, sc, bi));
    }
}

// Multimodal BF16 visual embedding scatter into [B, H] hidden buffer (dispatched ONLY on VL chunks!)
// Grid = (N_mm), TG = (256)
struct MmScatterParams { uint32_t N_mm, H, B; };
kernel void scatter_mm_embeds_bf16(
    device const int32_t* mm_pos    [[buffer(0)]], // [N_mm] local row idx in [0, B)
    device const bfloat*  mm_embeds [[buffer(1)]], // [N_mm, H]
    device bfloat*        hidden    [[buffer(2)]], // [B, H]
    constant MmScatterParams& p     [[buffer(3)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    if (tgid >= p.N_mm) return;
    int32_t dst_row = mm_pos[tgid];
    if (dst_row < 0 || (uint)dst_row >= p.B) return;
    uint H4 = p.H >> 2;
    device const bfloat4* src = (device const bfloat4*)(mm_embeds + (uint64_t)tgid * p.H);
    device bfloat4*       dst = (device bfloat4*)(hidden + (uint64_t)(uint)dst_row * p.H);
    for (uint i = tid; i < H4; i += 256u) {
        dst[i] = src[i];
    }
}

struct RmsNormParams { uint32_t B, D; float eps; };
kernel void rms_norm_bf16(
    device const bfloat* x    [[buffer(0)]],
    device const bfloat* w    [[buffer(1)]],
    device bfloat* y          [[buffer(2)]],
    constant RmsNormParams& p [[buffer(3)]],
    uint tgid                 [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint sg                   [[simdgroup_index_in_threadgroup]],
    uint lane                 [[thread_index_in_simdgroup]]
) {
    // Move 37 R6.4: Register-cached v0/v1 (HALF x DRAM reads!) + double-buffered sbuf[2][8] (0 race!) + 4-rows/TG weight reuse!
    threadgroup float sbuf[2][8];
    if (p.D == 2048u) {
        device const bfloat4* wp = (device const bfloat4*)w;
        float4 w0 = float4(wp[tid]);
        float4 w1 = float4(wp[tid + 256u]);
        uint r_per_tg = (p.B >= 256u) ? 4u : 1u;
        uint r0 = tgid * r_per_tg;
        for (uint j = 0u; j < r_per_tg; ++j) {
            uint r = r0 + j;
            if (r >= p.B) break;
            device const bfloat4* xp = (device const bfloat4*)(x + (uint64_t)r * 2048u);
            device bfloat4* yp = (device bfloat4*)(y + (uint64_t)r * 2048u);
            float4 v0 = float4(xp[tid]);
            float4 v1 = float4(xp[tid + 256u]);
            float ss = dot(v0, v0) + dot(v1, v1);
            float total = block_sum<256>(ss, sbuf[j & 1u], lane, sg);
            float inv = metal::precise::rsqrt(total * (1.0f / 2048.0f) + p.eps);
            yp[tid]        = bfloat4((v0 * inv) * w0);
            yp[tid + 256u] = bfloat4((v1 * inv) * w1);
        }
        return;
    }
    if (tgid >= p.B) return;
    uint D4 = p.D >> 2;
    device const bfloat4* xp = (device const bfloat4*)(x + (uint64_t)tgid * p.D);
    device const bfloat4* wp = (device const bfloat4*)w;
    device bfloat4* yp = (device bfloat4*)(y + (uint64_t)tgid * p.D);
    float ss = 0.0f;
    for (uint i = tid; i < D4; i += 256u) {
        float4 v = float4(xp[i]);
        ss += dot(v, v);
    }
    float total = block_sum<256>(ss, sbuf[0], lane, sg);
    float inv = metal::precise::rsqrt(total / (float)p.D + p.eps);
    for (uint i = tid; i < D4; i += 256u) {
        float4 v = float4(xp[i]) * inv;
        yp[i] = bfloat4(v * float4(wp[i]));
    }
}

// ============================================================================
// 2. Native MLX Affine Q4_g64 & Q8_g64 GEMV (B=1..8)
//    Exact formula: w = float(q) * float(scale_bf16) + float(bias_bf16)
// ============================================================================

struct MlxParams { uint32_t M, N, K, flags; }; // flags: bit0=out_bf16, bit1=add_aux

template <uint NB>
inline void gemv_mlx4_mb_2r_h4(
    device const bfloat* X,
    device const uint32_t* wr0, device const bfloat* sr0, device const bfloat* br0,
    device const uint32_t* wr1, device const bfloat* sr1, device const bfloat* br1,
    device const bfloat* aux, device void* Y,
    uint b0, uint r0, uint r1, bool has_r1, constant MlxParams& p, uint lane
) {
    float a0[NB], a1[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { a0[i] = 0.0f; a1[i] = 0.0f; }

    for (uint k = lane * 16u; k < p.K; k += 512u) {
        uint g = k >> 6, ko = k >> 3;
        float sc0 = (float)sr0[g], bi0 = (float)br0[g];
        float sc1 = (float)sr1[g], bi1 = (float)br1[g];
        uint2 q0 = *(device const uint2*)(wr0 + ko);
        uint2 q1 = *(device const uint2*)(wr1 + ko);
        half4 w0e0 = half4(as_type<uchar4>(q0.x & 0x0F0F0F0Fu)), w0o0 = half4(as_type<uchar4>((q0.x >> 4) & 0x0F0F0F0Fu));
        half4 w0e1 = half4(as_type<uchar4>(q0.y & 0x0F0F0F0Fu)), w0o1 = half4(as_type<uchar4>((q0.y >> 4) & 0x0F0F0F0Fu));
        half4 w1e0 = half4(as_type<uchar4>(q1.x & 0x0F0F0F0Fu)), w1o0 = half4(as_type<uchar4>((q1.x >> 4) & 0x0F0F0F0Fu));
        half4 w1e1 = half4(as_type<uchar4>(q1.y & 0x0F0F0F0Fu)), w1o1 = half4(as_type<uchar4>((q1.y >> 4) & 0x0F0F0F0Fu));
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const ulong2* xp = (device const ulong2*)(X + (uint64_t)(b0 + i) * p.K + k);
            ulong2 x01 = xp[0], x23 = xp[1];
            half4 hx0 = half4(as_type<bfloat4>(x01.x)), hx1 = half4(as_type<bfloat4>(x01.y));
            half4 hx2 = half4(as_type<bfloat4>(x23.x)), hx3 = half4(as_type<bfloat4>(x23.y));
            half4 xe0 = half4(hx0.x, hx0.z, hx1.x, hx1.z), xo0 = half4(hx0.y, hx0.w, hx1.y, hx1.w);
            half4 xe1 = half4(hx2.x, hx2.z, hx3.x, hx3.z), xo1 = half4(hx2.y, hx2.w, hx3.y, hx3.w);
            half4 xs = (xe0 + xo0) + (xe1 + xo1);
            float sx = (float)(xs.x + xs.y) + (float)(xs.z + xs.w);
            float tv0 = ((float)dot(w0e0, xe0) + (float)dot(w0o0, xo0)) + ((float)dot(w0e1, xe1) + (float)dot(w0o1, xo1));
            float tv1 = ((float)dot(w1e0, xe0) + (float)dot(w1o0, xo0)) + ((float)dot(w1e1, xe1) + (float)dot(w1o1, xo1));
            a0[i] = fma(tv0, sc0, fma(sx, bi0, a0[i]));
            a1[i] = fma(tv1, sc1, fma(sx, bi1, a1[i]));
        }
    }
    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float s0 = simd_sum(a0[i]);
        float s1 = simd_sum(a1[i]);
        if (lane == 0u) {
            uint64_t idx0 = (uint64_t)(b0 + i) * p.N + r0;
            if (add_r) s0 += (float)aux[idx0];
            if (is_bf) ((device bfloat*)Y)[idx0] = (bfloat)s0;
            else       ((device float*)Y)[idx0]  = s0;
            if (has_r1) {
                uint64_t idx1 = (uint64_t)(b0 + i) * p.N + r1;
                if (add_r) s1 += (float)aux[idx1];
                if (is_bf) ((device bfloat*)Y)[idx1] = (bfloat)s1;
                else       ((device float*)Y)[idx1]  = s1;
            }
        }
    }
}

template <uint NB>
inline void gemv_mlx4_mb_1r(
    device const bfloat* X,
    device const uint32_t* wr, device const bfloat* sr, device const bfloat* br,
    device const bfloat* aux, device void* Y,
    uint b0, uint r, constant MlxParams& p, uint lane
) {
    float a[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) a[i] = 0.0f;

    for (uint k = lane * 16u; k < p.K; k += 512u) {
        uint g = k >> 6;
        float sc = (float)sr[g];
        float bi = (float)br[g];
        uint2 q = *(device const uint2*)(wr + (k >> 3));
        half4 we0 = half4(as_type<uchar4>(q.x & 0x0F0F0F0Fu));
        half4 wo0 = half4(as_type<uchar4>((q.x >> 4) & 0x0F0F0F0Fu));
        half4 we1 = half4(as_type<uchar4>(q.y & 0x0F0F0F0Fu));
        half4 wo1 = half4(as_type<uchar4>((q.y >> 4) & 0x0F0F0F0Fu));
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const ulong2* xp = (device const ulong2*)(X + (uint64_t)(b0 + i) * p.K + k);
            ulong2 x01 = xp[0], x23 = xp[1];
            half4 hx0 = half4(as_type<bfloat4>(x01.x)), hx1 = half4(as_type<bfloat4>(x01.y));
            half4 hx2 = half4(as_type<bfloat4>(x23.x)), hx3 = half4(as_type<bfloat4>(x23.y));
            half4 xe0 = half4(hx0.x, hx0.z, hx1.x, hx1.z), xo0 = half4(hx0.y, hx0.w, hx1.y, hx1.w);
            half4 xe1 = half4(hx2.x, hx2.z, hx3.x, hx3.z), xo1 = half4(hx2.y, hx2.w, hx3.y, hx3.w);
            float tv = ((float)dot(we0, xe0) + (float)dot(wo0, xo0)) + ((float)dot(we1, xe1) + (float)dot(wo1, xo1));
            half4 xs = (xe0 + xo0) + (xe1 + xo1);
            float sx = (float)(xs.x + xs.y) + (float)(xs.z + xs.w);
            a[i] = fma(tv, sc, fma(sx, bi, a[i]));
        }
    }
    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float s = simd_sum(a[i]);
        if (lane == 0u) {
            uint64_t idx = (uint64_t)(b0 + i) * p.N + r;
            if (add_r) s += (float)aux[idx];
            if (is_bf) ((device bfloat*)Y)[idx] = (bfloat)s;
            else       ((device float*)Y)[idx]  = s;
        }
    }
}

// Grid = (ceil(N/4), ceil(M/8)), TG = (128) (4 SGs = 4 rows/TG)
// High-BW B=1 MLX4 g64 GEMV: 4 rows/SG (16 rows/TG), half4 2x ALU -> 978 GB/s on M5 Ultra!
// Grid = (ceil(N/16), 1), TG = (128)
kernel void gemv_mlx4_b1_g64(
    device const bfloat* X     [[buffer(0)]],
    device const uint32_t* W   [[buffer(1)]],
    device const bfloat* S     [[buffer(2)]],
    device const bfloat* B     [[buffer(3)]],
    device const bfloat* aux   [[buffer(4)]],
    device void* Y             [[buffer(5)]],
    constant MlxParams& p      [[buffer(6)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 15u) >> 4;
    uint rb = stripe_tile_id(tgid, num_tiles) * 16u + sg * 4u;
    if (rb >= p.N) return;
    uint r0 = rb, r1 = min(rb + 1u, p.N - 1u), r2 = min(rb + 2u, p.N - 1u), r3 = min(rb + 3u, p.N - 1u);
    uint kw = p.K >> 3;
    uint kg = p.K >> 6;
    device const uint32_t* w0p = W + (uint64_t)r0 * kw, *w1p = W + (uint64_t)r1 * kw;
    device const uint32_t* w2p = W + (uint64_t)r2 * kw, *w3p = W + (uint64_t)r3 * kw;
    device const bfloat*   s0p = S + (uint64_t)r0 * kg, *s1p = S + (uint64_t)r1 * kg;
    device const bfloat*   s2p = S + (uint64_t)r2 * kg, *s3p = S + (uint64_t)r3 * kg;
    device const bfloat*   b0p = B + (uint64_t)r0 * kg, *b1p = B + (uint64_t)r1 * kg;
    device const bfloat*   b2p = B + (uint64_t)r2 * kg, *b3p = B + (uint64_t)r3 * kg;

    uint sub_g = lane >> 2; // 0..7 (4 lanes/group of 64 -> 16 elems/lane!)
    uint l_col = (sub_g << 6) + ((lane & 3u) << 4);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (uint kb = 0u; kb < p.K; kb += 512u) {
        uint col = kb + l_col;
        uint g = (kb >> 6) + sub_g;
        ulong2 xr0 = *(device const ulong2*)(X + col);
        ulong2 xr1 = *(device const ulong2*)(X + col + 8u);
        half4 x0 = half4(as_type<bfloat4>(xr0.x)), x1 = half4(as_type<bfloat4>(xr0.y));
        half4 x2 = half4(as_type<bfloat4>(xr1.x)), x3 = half4(as_type<bfloat4>(xr1.y));
        half4 xe0 = half4(x0.x, x0.z, x1.x, x1.z), xo0 = half4(x0.y, x0.w, x1.y, x1.w);
        half4 xe1 = half4(x2.x, x2.z, x3.x, x3.z), xo1 = half4(x2.y, x2.w, x3.y, x3.w);
        half4 xs = (xe0 + xo0) + (xe1 + xo1);
        float sx = (float)(xs.x + xs.y) + (float)(xs.z + xs.w);

        uint ko = col >> 3;
        uint2 q0 = *(device const uint2*)(w0p + ko);
        uint2 q1 = *(device const uint2*)(w1p + ko);
        uint2 q2 = *(device const uint2*)(w2p + ko);
        uint2 q3 = *(device const uint2*)(w3p + ko);

        float d0 = ((float)dot(half4(as_type<uchar4>(q0.x & 0x0F0F0F0Fu)), xe0) + (float)dot(half4(as_type<uchar4>((q0.x >> 4) & 0x0F0F0F0Fu)), xo0))
                 + ((float)dot(half4(as_type<uchar4>(q0.y & 0x0F0F0F0Fu)), xe1) + (float)dot(half4(as_type<uchar4>((q0.y >> 4) & 0x0F0F0F0Fu)), xo1));
        float d1 = ((float)dot(half4(as_type<uchar4>(q1.x & 0x0F0F0F0Fu)), xe0) + (float)dot(half4(as_type<uchar4>((q1.x >> 4) & 0x0F0F0F0Fu)), xo0))
                 + ((float)dot(half4(as_type<uchar4>(q1.y & 0x0F0F0F0Fu)), xe1) + (float)dot(half4(as_type<uchar4>((q1.y >> 4) & 0x0F0F0F0Fu)), xo1));
        float d2 = ((float)dot(half4(as_type<uchar4>(q2.x & 0x0F0F0F0Fu)), xe0) + (float)dot(half4(as_type<uchar4>((q2.x >> 4) & 0x0F0F0F0Fu)), xo0))
                 + ((float)dot(half4(as_type<uchar4>(q2.y & 0x0F0F0F0Fu)), xe1) + (float)dot(half4(as_type<uchar4>((q2.y >> 4) & 0x0F0F0F0Fu)), xo1));
        float d3 = ((float)dot(half4(as_type<uchar4>(q3.x & 0x0F0F0F0Fu)), xe0) + (float)dot(half4(as_type<uchar4>((q3.x >> 4) & 0x0F0F0F0Fu)), xo0))
                 + ((float)dot(half4(as_type<uchar4>(q3.y & 0x0F0F0F0Fu)), xe1) + (float)dot(half4(as_type<uchar4>((q3.y >> 4) & 0x0F0F0F0Fu)), xo1));

        a0 = fma(d0, (float)s0p[g], fma(sx, (float)b0p[g], a0));
        a1 = fma(d1, (float)s1p[g], fma(sx, (float)b1p[g], a1));
        a2 = fma(d2, (float)s2p[g], fma(sx, (float)b2p[g], a2));
        a3 = fma(d3, (float)s3p[g], fma(sx, (float)b3p[g], a3));
    }
    float o0 = simd_sum(a0), o1 = simd_sum(a1), o2 = simd_sum(a2), o3 = simd_sum(a3);
    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    if (lane == 0u) {
        if (add_r) { o0 += (float)aux[r0]; if (rb+1u<p.N) o1 += (float)aux[r1]; if (rb+2u<p.N) o2 += (float)aux[r2]; if (rb+3u<p.N) o3 += (float)aux[r3]; }
        if (is_bf) {
            ((device bfloat*)Y)[r0] = (bfloat)o0;
            if (rb+1u<p.N) ((device bfloat*)Y)[r1] = (bfloat)o1;
            if (rb+2u<p.N) ((device bfloat*)Y)[r2] = (bfloat)o2;
            if (rb+3u<p.N) ((device bfloat*)Y)[r3] = (bfloat)o3;
        } else {
            ((device float*)Y)[r0] = o0;
            if (rb+1u<p.N) ((device float*)Y)[r1] = o1;
            if (rb+2u<p.N) ((device float*)Y)[r2] = o2;
            if (rb+3u<p.N) ((device float*)Y)[r3] = o3;
        }
    }
}

// Grid = (ceil(N/8), ceil(M/4)), TG = (128): 2 rows/SG half4 zero-spill GEMV for M=1..4!
kernel void gemv_mlx4_mb_2r(
    device const bfloat* X     [[buffer(0)]],
    device const uint32_t* W   [[buffer(1)]],
    device const bfloat* S     [[buffer(2)]],
    device const bfloat* B     [[buffer(3)]],
    device const bfloat* aux   [[buffer(4)]],
    device void* Y             [[buffer(5)]],
    constant MlxParams& p      [[buffer(6)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint r0 = stripe_tile_id(tgid.x, num_tiles) * 8u + sg * 2u;
    uint b0 = tgid.y * 4u;
    if (r0 >= p.N || b0 >= p.M) return;
    bool has_r1 = (r0 + 1u < p.N);
    uint r1 = has_r1 ? (r0 + 1u) : r0;
    uint nb = min(4u, p.M - b0);
    uint kw = p.K >> 3;
    uint kg = p.K >> 6;
    device const uint32_t* wr0 = W + (uint64_t)r0 * kw, *wr1 = W + (uint64_t)r1 * kw;
    device const bfloat*   sr0 = S + (uint64_t)r0 * kg, *sr1 = S + (uint64_t)r1 * kg;
    device const bfloat*   br0 = B + (uint64_t)r0 * kg, *br1 = B + (uint64_t)r1 * kg;
    switch (nb) {
        case 1u: gemv_mlx4_mb_2r_h4<1u>(X, wr0, sr0, br0, wr1, sr1, br1, aux, Y, b0, r0, r1, has_r1, p, lane); break;
        case 2u: gemv_mlx4_mb_2r_h4<2u>(X, wr0, sr0, br0, wr1, sr1, br1, aux, Y, b0, r0, r1, has_r1, p, lane); break;
        case 3u: gemv_mlx4_mb_2r_h4<3u>(X, wr0, sr0, br0, wr1, sr1, br1, aux, Y, b0, r0, r1, has_r1, p, lane); break;
        default: gemv_mlx4_mb_2r_h4<4u>(X, wr0, sr0, br0, wr1, sr1, br1, aux, Y, b0, r0, r1, has_r1, p, lane); break;
    }
}

kernel void gemv_mlx4_mb(
    device const bfloat* X     [[buffer(0)]],
    device const uint32_t* W   [[buffer(1)]],
    device const bfloat* S     [[buffer(2)]],
    device const bfloat* B     [[buffer(3)]],
    device const bfloat* aux   [[buffer(4)]],
    device void* Y             [[buffer(5)]],
    constant MlxParams& p      [[buffer(6)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint r = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    uint b0 = tgid.y * 8u;
    if (r >= p.N || b0 >= p.M) return;
    uint nb = min(8u, p.M - b0);
    uint kw = p.K >> 3;
    uint kg = p.K >> 6;
    device const uint32_t* wr = W + (uint64_t)r * kw;
    device const bfloat*   sr = S + (uint64_t)r * kg;
    device const bfloat*   br = B + (uint64_t)r * kg;
    switch (nb) {
        case 1u: gemv_mlx4_mb_1r<1u>(X, wr, sr, br, aux, Y, b0, r, p, lane); break;
        case 2u: gemv_mlx4_mb_1r<2u>(X, wr, sr, br, aux, Y, b0, r, p, lane); break;
        case 3u: gemv_mlx4_mb_1r<3u>(X, wr, sr, br, aux, Y, b0, r, p, lane); break;
        case 4u: gemv_mlx4_mb_1r<4u>(X, wr, sr, br, aux, Y, b0, r, p, lane); break;
        case 5u: gemv_mlx4_mb_1r<5u>(X, wr, sr, br, aux, Y, b0, r, p, lane); break;
        case 6u: gemv_mlx4_mb_1r<6u>(X, wr, sr, br, aux, Y, b0, r, p, lane); break;
        case 7u: gemv_mlx4_mb_1r<7u>(X, wr, sr, br, aux, Y, b0, r, p, lane); break;
        default: gemv_mlx4_mb_1r<8u>(X, wr, sr, br, aux, Y, b0, r, p, lane); break;
    }
}

// MLX Affine Q8_g64 GEMV (B=1..8) — used for MoE router_all [257, 2048]!
template <uint NB>
inline void gemv_mlx8_mb_1r(
    device const bfloat* X,
    device const uchar* wr, device const bfloat* sr, device const bfloat* br,
    device const bfloat* aux, device void* Y,
    uint b0, uint r, constant MlxParams& p, uint lane
) {
    float a[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) a[i] = 0.0f;

    for (uint k = lane * 16u; k < p.K; k += 512u) {
        uint g = k >> 6;
        float sc = (float)sr[g];
        float bi = (float)br[g];
        uint4 q = *(device const uint4*)(wr + k);
        float4 w0 = float4(as_type<uchar4>(q.x));
        float4 w1 = float4(as_type<uchar4>(q.y));
        float4 w2 = float4(as_type<uchar4>(q.z));
        float4 w3 = float4(as_type<uchar4>(q.w));
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const ulong2* xp = (device const ulong2*)(X + (uint64_t)(b0 + i) * p.K + k);
            ulong2 x01 = xp[0], x23 = xp[1];
            float4 fx0 = float4(as_type<bfloat4>(x01.x));
            float4 fx1 = float4(as_type<bfloat4>(x01.y));
            float4 fx2 = float4(as_type<bfloat4>(x23.x));
            float4 fx3 = float4(as_type<bfloat4>(x23.y));
            float tv = dot(w0, fx0) + dot(w1, fx1) + dot(w2, fx2) + dot(w3, fx3);
            float4 xs = fx0 + fx1 + fx2 + fx3;
            float sx = (xs.x + xs.y) + (xs.z + xs.w);
            a[i] = fma(tv, sc, fma(sx, bi, a[i]));
        }
    }
    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float s = simd_sum(a[i]);
        if (lane == 0u) {
            uint64_t idx = (uint64_t)(b0 + i) * p.N + r;
            if (add_r) s += (float)aux[idx];
            if (is_bf) ((device bfloat*)Y)[idx] = (bfloat)s;
            else       ((device float*)Y)[idx]  = s;
        }
    }
}

kernel void gemv_mlx8_mb(
    device const bfloat* X   [[buffer(0)]],
    device const uchar* W    [[buffer(1)]],
    device const bfloat* S   [[buffer(2)]],
    device const bfloat* B   [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]],
    device void* Y           [[buffer(5)]],
    constant MlxParams& p    [[buffer(6)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint r = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    uint b0 = tgid.y * 8u;
    if (r >= p.N || b0 >= p.M) return;
    uint nb = min(8u, p.M - b0);
    uint kg = p.K >> 6;
    device const uchar*  wr = W + (uint64_t)r * p.K;
    device const bfloat* sr = S + (uint64_t)r * kg;
    device const bfloat* br = B + (uint64_t)r * kg;
    switch (nb) {
        case 1u: gemv_mlx8_mb_1r<1u>(X, wr, sr, br, aux, Y, b0, r, p, lane); break;
        case 2u: gemv_mlx8_mb_1r<2u>(X, wr, sr, br, aux, Y, b0, r, p, lane); break;
        case 3u: gemv_mlx8_mb_1r<3u>(X, wr, sr, br, aux, Y, b0, r, p, lane); break;
        case 4u: gemv_mlx8_mb_1r<4u>(X, wr, sr, br, aux, Y, b0, r, p, lane); break;
        case 5u: gemv_mlx8_mb_1r<5u>(X, wr, sr, br, aux, Y, b0, r, p, lane); break;
        case 6u: gemv_mlx8_mb_1r<6u>(X, wr, sr, br, aux, Y, b0, r, p, lane); break;
        case 7u: gemv_mlx8_mb_1r<7u>(X, wr, sr, br, aux, Y, b0, r, p, lane); break;
        default: gemv_mlx8_mb_1r<8u>(X, wr, sr, br, aux, Y, b0, r, p, lane); break;
    }
}

// ============================================================================
// 3. Double-Buffered On-The-Fly Dequant MLX4 / MLX8 -> Metal 4.1 NAX GEMM
// ============================================================================

template <int BM>
inline void gemm_mlx4_nax_impl(
    device bfloat* A, device const uint32_t* W, device const bfloat* S, device const bfloat* B_bias,
    device const bfloat* aux, device void* C, constant MlxParams& p,
    threadgroup bfloat* smW_pair, uint2 tgid, uint tid
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    uint m0 = tgid.y * (uint)BM;
    if (n0 >= p.N || m0 >= p.M) return;

    auto tA    = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW0 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW_pair, extents<int32_t, 64, 64>());
    auto tSmW1 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW_pair + 4096, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(BM, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kw = p.K >> 3;
    uint kg = p.K >> 6;
    uint r_loc = tid >> 1;          // 0..63
    uint c_off = (tid & 1u) * 32u;  // 0 or 32 (32 elements = 16 bytes = uint4!)
    uint r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);

    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW_pair + buf * 4096u + r_loc * 64u + c_off);
        if (valid_r) {
            uint g = k0 >> 6;
            float sc = (float)S[(uint64_t)r_glob * kg + g];
            float bi = (float)B_bias[(uint64_t)r_glob * kg + g];
            uint4 q = *(device const uint4*)(W + (uint64_t)r_glob * kw + ((k0 + c_off) >> 3));
            unpack_u4_8_to_bf4(q.x, sc, bi, dst + 0u);
            unpack_u4_8_to_bf4(q.y, sc, bi, dst + 2u);
            unpack_u4_8_to_bf4(q.z, sc, bi, dst + 4u);
            unpack_u4_8_to_bf4(q.w, sc, bi, dst + 6u);
        } else {
            for (uint i = 0u; i < 8u; ++i) dst[i] = bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        if (buf == 0u) op.run(mA, tSmW0, cC);
        else           op.run(mA, tSmW1, cC);
        buf ^= 1u;
    }

    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0];
            uint row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * p.N + col;
                float val = cC[i];
                if (add_r) val += (float)aux[off];
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)val;
                else       ((device float*)C)[off]  = val;
            }
        }
    }
}

kernel void gemm_mlx4_nax_m8(
    device bfloat* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant MlxParams& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat smW[8192];
    gemm_mlx4_nax_impl<8>(A, W, S, B_bias, aux, C, p, smW, tgid, tid);
}

kernel void gemm_mlx4_nax_m32(
    device bfloat* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant MlxParams& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat smW[8192];
    gemm_mlx4_nax_impl<32>(A, W, S, B_bias, aux, C, p, smW, tgid, tid);
}

kernel void gemm_mlx4_nax_m64(
    device bfloat* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant MlxParams& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat smW[8192];
    gemm_mlx4_nax_impl<64>(A, W, S, B_bias, aux, C, p, smW, tgid, tid);
}

// Move 37 R9: 8-SG Single-Buffered 8 KB BM=128/256, BN=64, BK=64 MLX4 NAX GEMM (4 TGs/core = 32 SGs/core!)
template <int BM>
inline void gemm_mlx4_nax_sb8_impl(
    device bfloat* A, device const uint32_t* W, device const bfloat* S, device const bfloat* B_bias,
    device const bfloat* aux, device void* C, constant MlxParams& p,
    threadgroup bfloat* smW, uint2 tgid, uint tid
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    uint m0 = tgid.y * (uint)BM;
    if (n0 >= p.N || m0 >= p.M) return;

    auto tA   = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(BM, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kw = p.K >> 3;
    uint kg = p.K >> 6;
    uint r_loc = tid >> 2;          // 0..63
    uint c_off = (tid & 3u) * 16u;  // 0, 16, 32, 48 -> uint2 (8B = 16 nibbles)
    uint r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);
    threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW + r_loc * 64u + c_off);

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        if (valid_r) {
            uint g = k0 >> 6;
            float sc = (float)S[(uint64_t)r_glob * kg + g];
            float bi = (float)B_bias[(uint64_t)r_glob * kg + g];
            uint2 q = *(device const uint2*)(W + (uint64_t)r_glob * kw + ((k0 + c_off) >> 3));
            unpack_u4_8_to_bf4(q.x, sc, bi, dst + 0u);
            unpack_u4_8_to_bf4(q.y, sc, bi, dst + 2u);
        } else {
            dst[0] = bfloat4(float4(0.0f)); dst[1] = bfloat4(float4(0.0f));
            dst[2] = bfloat4(float4(0.0f)); dst[3] = bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        op.run(mA, tSmW, cC);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0];
            uint row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * p.N + col;
                float val = cC[i];
                if (add_r) val += (float)aux[off];
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)val;
                else       ((device float*)C)[off]  = val;
            }
        }
    }
}

kernel void gemm_mlx4_nax_m128_sb8(
    device bfloat* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant MlxParams& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_mlx4_nax_sb8_impl<128>(A, W, S, B_bias, aux, C, p, smW, tgid, tid); }

// Move 37 R5: 8-SG 16KB Single-Buf BM=128, BN=64, BK=128 MLX4 NAX GEMM (full uint4 16B loads + 2x NAX K-dim!)
kernel void gemm_mlx4_nax_m128_bk128_1b(
    device bfloat* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant MlxParams& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    uint m0 = tgid.y * 128u;
    if (n0 >= p.N || m0 >= p.M) return;

    threadgroup bfloat smW[8192]; // 16 KB = 64 x 128
    auto tA   = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW = tensor<threadgroup bfloat, extents<int32_t, 128, 64>, tensor_inline>(smW, extents<int32_t, 128, 64>());

    constexpr auto desc = matmul2d_descriptor(128, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto cC = op.get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kw = p.K >> 3;
    uint kg = p.K >> 6;
    uint r_loc = tid >> 2;          // 0..63
    uint c_off = (tid & 3u) * 32u;  // 0, 32, 64, 96 -> full uint4 (16B = 32 nibbles!)
    uint r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);
    threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW + r_loc * 128u + c_off);

    for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
        if (valid_r) {
            uint g = (k0 + c_off) >> 6;
            float sc = (float)S[(uint64_t)r_glob * kg + g];
            float bi = (float)B_bias[(uint64_t)r_glob * kg + g];
            uint4 q = *(device const uint4*)(W + (uint64_t)r_glob * kw + ((k0 + c_off) >> 3));
            unpack_u4_8_to_bf4(q.x, sc, bi, dst + 0u);
            unpack_u4_8_to_bf4(q.y, sc, bi, dst + 2u);
            unpack_u4_8_to_bf4(q.z, sc, bi, dst + 4u);
            unpack_u4_8_to_bf4(q.w, sc, bi, dst + 6u);
        } else {
            for (uint i = 0u; i < 8u; ++i) dst[i] = bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        op.run(mA, tSmW, cC);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0];
            uint row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * p.N + col;
                float val = cC[i];
                if (add_r) val += (float)aux[off];
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)val;
                else       ((device float*)C)[off]  = val;
            }
        }
    }
}

// Move 37 R5: 8-SG 32KB Double-Buf BM=128, BN=64, BK=128 MLX4 NAX GEMM (16 barriers total, uint4 loads, 2x NAX K-dim!)
kernel void gemm_mlx4_nax_m128_bk128_db(
    device bfloat* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant MlxParams& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    uint m0 = tgid.y * 128u;
    if (n0 >= p.N || m0 >= p.M) return;

    threadgroup bfloat smW_pair[16384]; // 32 KB = 2 x (64 x 128)
    auto tA    = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW0 = tensor<threadgroup bfloat, extents<int32_t, 128, 64>, tensor_inline>(smW_pair, extents<int32_t, 128, 64>());
    auto tSmW1 = tensor<threadgroup bfloat, extents<int32_t, 128, 64>, tensor_inline>(smW_pair + 8192, extents<int32_t, 128, 64>());

    constexpr auto desc = matmul2d_descriptor(128, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto cC = op.get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kw = p.K >> 3;
    uint kg = p.K >> 6;
    uint r_loc = tid >> 2;
    uint c_off = (tid & 3u) * 32u;
    uint r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);

    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW_pair + buf * 8192u + r_loc * 128u + c_off);
        if (valid_r) {
            uint g = (k0 + c_off) >> 6;
            float sc = (float)S[(uint64_t)r_glob * kg + g];
            float bi = (float)B_bias[(uint64_t)r_glob * kg + g];
            uint4 qv = *(device const uint4*)(W + (uint64_t)r_glob * kw + ((k0 + c_off) >> 3));
            unpack_u4_8_to_bf4(qv.x, sc, bi, dst + 0u);
            unpack_u4_8_to_bf4(qv.y, sc, bi, dst + 2u);
            unpack_u4_8_to_bf4(qv.z, sc, bi, dst + 4u);
            unpack_u4_8_to_bf4(qv.w, sc, bi, dst + 6u);
        } else {
            for (uint i = 0u; i < 8u; ++i) dst[i] = bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        if (buf == 0u) op.run(mA, tSmW0, cC);
        else           op.run(mA, tSmW1, cC);
        buf ^= 1u;
    }

    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0];
            uint row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * p.N + col;
                float val = cC[i];
                if (add_r) val += (float)aux[off];
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)val;
                else       ((device float*)C)[off]  = val;
            }
        }
    }
}

// Move 37 R5: 8-SG Single-Buffered 16KB BM=128, BN=128, BK=64 MLX4 NAX GEMM (2x fewer A reads!)
kernel void gemm_mlx4_nax_m128n128_8sg(
    device bfloat* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant MlxParams& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    uint num_n = (p.N + 127u) >> 7;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 128u;
    uint m0 = tgid.y * 128u;
    if (n0 >= p.N || m0 >= p.M) return;

    threadgroup bfloat smW[8192]; // 16 KB = 128 x 64
    auto tA   = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW = tensor<threadgroup bfloat, extents<int32_t, 64, 128>, tensor_inline>(smW, extents<int32_t, 64, 128>());

    constexpr auto desc = matmul2d_descriptor(128, 128, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto cC = op.get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kw = p.K >> 3;
    uint kg = p.K >> 6;
    uint r_loc = tid >> 1;          // 0..127
    uint c_off = (tid & 1u) * 32u;  // 0 or 32 -> uint4 = 32 nibbles!
    uint r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);
    threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW + r_loc * 64u + c_off);

    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        if (valid_r) {
            uint g = k0 >> 6;
            float sc = (float)S[(uint64_t)r_glob * kg + g];
            float bi = (float)B_bias[(uint64_t)r_glob * kg + g];
            uint4 q = *(device const uint4*)(W + (uint64_t)r_glob * kw + ((k0 + c_off) >> 3));
            unpack_u4_8_to_bf4(q.x, sc, bi, dst + 0u);
            unpack_u4_8_to_bf4(q.y, sc, bi, dst + 2u);
            unpack_u4_8_to_bf4(q.z, sc, bi, dst + 4u);
            unpack_u4_8_to_bf4(q.w, sc, bi, dst + 6u);
        } else {
            for (uint i = 0u; i < 8u; ++i) dst[i] = bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        op.run(mA, tSmW, cC);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0];
            uint row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * p.N + col;
                float val = cC[i];
                if (add_r) val += (float)aux[off];
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)val;
                else       ((device float*)C)[off]  = val;
            }
        }
    }
}

// Move 37 R5: 8-SG Double-Buffered 16KB BM=128, BN=64, BK=64 MLX4 NAX GEMM (half register pressure, 256-thread Q4 unpack!)
kernel void gemm_mlx4_nax_m128_8sg(
    device bfloat* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant MlxParams& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    uint m0 = tgid.y * 128u;
    if (n0 >= p.N || m0 >= p.M) return;

    threadgroup bfloat smW_pair[8192];
    auto tA    = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW0 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW_pair, extents<int32_t, 64, 64>());
    auto tSmW1 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW_pair + 4096, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(128, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto cC = op.get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kw = p.K >> 3;
    uint kg = p.K >> 6;
    uint r_loc = tid >> 2;          // 0..63
    uint c_off = (tid & 3u) * 16u;  // 0, 16, 32, 48 -> 16 nibbles = uint2!
    uint r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);

    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW_pair + buf * 4096u + r_loc * 64u + c_off);
        if (valid_r) {
            uint g = k0 >> 6;
            float sc = (float)S[(uint64_t)r_glob * kg + g];
            float bi = (float)B_bias[(uint64_t)r_glob * kg + g];
            uint2 q = *(device const uint2*)(W + (uint64_t)r_glob * kw + ((k0 + c_off) >> 3));
            unpack_u4_8_to_bf4(q.x, sc, bi, dst + 0u);
            unpack_u4_8_to_bf4(q.y, sc, bi, dst + 2u);
        } else {
            dst[0] = bfloat4(float4(0.0f)); dst[1] = bfloat4(float4(0.0f));
            dst[2] = bfloat4(float4(0.0f)); dst[3] = bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        if (buf == 0u) op.run(mA, tSmW0, cC);
        else           op.run(mA, tSmW1, cC);
        buf ^= 1u;
    }

    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0];
            uint row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * p.N + col;
                float val = cC[i];
                if (add_r) val += (float)aux[off];
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)val;
                else       ((device float*)C)[off]  = val;
            }
        }
    }
}

kernel void gemm_mlx4_nax_m128(
    device bfloat* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant MlxParams& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    threadgroup bfloat smW[8192];
    gemm_mlx4_nax_impl<128>(A, W, S, B_bias, aux, C, p, smW, tgid, tid);
}

// Move 37 R3: 8 KB Single-Buffer Coalesced 128B-Burst BN=32 BK=128 MLX4 NAX (2x occupancy!)
// Eliminates B=5..32 dense linear cliffs across M5 Max (40C) and M5 Ultra (80C)!
template <int BM>
inline void gemm_mlx4_nax_bn32_impl(
    device bfloat* A, device const uint32_t* W, device const bfloat* S, device const bfloat* B_bias,
    device const bfloat* aux, device void* C, constant MlxParams& p,
    threadgroup bfloat* smW, uint2 tgid, uint tid
) {
    uint num_n = (p.N + 31u) >> 5;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 32u;
    uint m0 = tgid.y * (uint)BM;
    if (n0 >= p.N || m0 >= p.M) return;

    constexpr uint LDS = 136u;
    auto tA   = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW = tensor<threadgroup bfloat, extents<int32_t, (int32_t)LDS, 32>, tensor_inline>(smW, extents<int32_t, (int32_t)LDS, 32>()).slice<128, 32>(0, 0);

    constexpr auto desc = matmul2d_descriptor(BM, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kw = p.K >> 3, kg = p.K >> 6;
    uint r_loc = tid >> 2, c_off = (tid & 3u) * 32u;
    uint r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);
    threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW + r_loc * LDS + c_off);

    if (valid_r) {
        uint g = c_off >> 6;
        float sc = (float)S[(uint64_t)r_glob * kg + g], bi = (float)B_bias[(uint64_t)r_glob * kg + g];
        uint4 q = *(device const uint4*)(W + (uint64_t)r_glob * kw + (c_off >> 3));
        unpack_u4_8_to_bf4(q.x, sc, bi, dst + 0u); unpack_u4_8_to_bf4(q.y, sc, bi, dst + 2u);
        unpack_u4_8_to_bf4(q.z, sc, bi, dst + 4u); unpack_u4_8_to_bf4(q.w, sc, bi, dst + 6u);
    } else {
        for (uint i = 0u; i < 8u; ++i) dst[i] = bfloat4(float4(0.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
        uint4 qn = uint4(0u); float scn = 0.0f, bin = 0.0f;
        uint kn = k0 + 128u;
        if (kn < p.K && valid_r) {
            uint gn = (kn + c_off) >> 6;
            scn = (float)S[(uint64_t)r_glob * kg + gn]; bin = (float)B_bias[(uint64_t)r_glob * kg + gn];
            qn = *(device const uint4*)(W + (uint64_t)r_glob * kw + ((kn + c_off) >> 3));
        }
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        op.run(mA, tSmW, cC);
        if (kn < p.K) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (valid_r) {
                unpack_u4_8_to_bf4(qn.x, scn, bin, dst + 0u); unpack_u4_8_to_bf4(qn.y, scn, bin, dst + 2u);
                unpack_u4_8_to_bf4(qn.z, scn, bin, dst + 4u); unpack_u4_8_to_bf4(qn.w, scn, bin, dst + 6u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0];
            uint row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * p.N + col;
                float val = cC[i];
                if (add_r) val += (float)aux[off];
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)val;
                else       ((device float*)C)[off]  = val;
            }
        }
    }
}

kernel void gemm_mlx4_nax_bn32_m8(
    device bfloat* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant MlxParams& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[32u * 136u]; gemm_mlx4_nax_bn32_impl<8>(A, W, S, B_bias, aux, C, p, smW, tgid, tid); }

kernel void gemm_mlx4_nax_bn32_m16(
    device bfloat* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant MlxParams& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[32u * 136u]; gemm_mlx4_nax_bn32_impl<16>(A, W, S, B_bias, aux, C, p, smW, tgid, tid); }

kernel void gemm_mlx4_nax_bn32_m32(
    device bfloat* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant MlxParams& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[32u * 136u]; gemm_mlx4_nax_bn32_impl<32>(A, W, S, B_bias, aux, C, p, smW, tgid, tid); }

kernel void gemm_mlx4_nax_bn32_m64(
    device bfloat* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant MlxParams& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[32u * 136u]; gemm_mlx4_nax_bn32_impl<64>(A, W, S, B_bias, aux, C, p, smW, tgid, tid); }

// Split-K 8 KB Coalesced BN=32 BK=128 MLX4 NAX for skinny N<=4096 (out_proj, o_proj): grid = (ceil(N/32), SK, 1)
struct MlxSkParams { uint32_t M, N, K, sk; };

template <int BM>
inline void gemm_mlx4_nax_sk_impl(
    device bfloat* A, device const uint32_t* W, device const bfloat* S, device const bfloat* B_bias,
    device float* partial, constant MlxSkParams& p,
    threadgroup bfloat* smW, uint2 tgid, uint tid
) {
    uint num_n = (p.N + 31u) >> 5;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 32u;
    uint sk_id = tgid.y;
    if (n0 >= p.N || sk_id >= p.sk) return;

    uint k_per = ((p.K / p.sk) + 127u) & ~127u;
    uint k_start = sk_id * k_per;
    uint k_end   = min(p.K, k_start + k_per);
    if (k_start >= k_end) return;

    constexpr uint LDS = 136u;
    auto tA   = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW = tensor<threadgroup bfloat, extents<int32_t, (int32_t)LDS, 32>, tensor_inline>(smW, extents<int32_t, (int32_t)LDS, 32>()).slice<128, 32>(0, 0);

    constexpr auto desc = matmul2d_descriptor(BM, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kw = p.K >> 3, kg = p.K >> 6;
    uint r_loc = tid >> 2, c_off = (tid & 3u) * 32u;
    uint r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);
    threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW + r_loc * LDS + c_off);

    if (valid_r) {
        uint g = (k_start + c_off) >> 6;
        float sc = (float)S[(uint64_t)r_glob * kg + g], bi = (float)B_bias[(uint64_t)r_glob * kg + g];
        uint4 q = *(device const uint4*)(W + (uint64_t)r_glob * kw + ((k_start + c_off) >> 3));
        unpack_u4_8_to_bf4(q.x, sc, bi, dst + 0u); unpack_u4_8_to_bf4(q.y, sc, bi, dst + 2u);
        unpack_u4_8_to_bf4(q.z, sc, bi, dst + 4u); unpack_u4_8_to_bf4(q.w, sc, bi, dst + 6u);
    } else {
        for (uint i = 0u; i < 8u; ++i) dst[i] = bfloat4(float4(0.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = k_start; k0 < k_end; k0 += 128u) {
        uint4 qn = uint4(0u); float scn = 0.0f, bin = 0.0f;
        uint kn = k0 + 128u;
        if (kn < k_end && valid_r) {
            uint gn = (kn + c_off) >> 6;
            scn = (float)S[(uint64_t)r_glob * kg + gn]; bin = (float)B_bias[(uint64_t)r_glob * kg + gn];
            qn = *(device const uint4*)(W + (uint64_t)r_glob * kw + ((kn + c_off) >> 3));
        }
        auto mA = tA.slice((int32_t)k0, 0);
        op.run(mA, tSmW, cC);
        if (kn < k_end) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (valid_r) {
                unpack_u4_8_to_bf4(qn.x, scn, bin, dst + 0u); unpack_u4_8_to_bf4(qn.y, scn, bin, dst + 2u);
                unpack_u4_8_to_bf4(qn.z, scn, bin, dst + 4u); unpack_u4_8_to_bf4(qn.w, scn, bin, dst + 6u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    uint64_t base_sk = (uint64_t)sk_id * (uint64_t)p.M * p.N;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0];
            uint row = (uint)idx[1];
            if (row < p.M && col < p.N) {
                partial[base_sk + (uint64_t)row * p.N + col] = cC[i];
            }
        }
    }
}

kernel void gemm_mlx4_nax_sk_m8(
    device bfloat* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* partial [[buffer(4)]], constant MlxSkParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[32u * 136u]; gemm_mlx4_nax_sk_impl<8>(A, W, S, B_bias, partial, p, smW, tgid, tid); }

kernel void gemm_mlx4_nax_sk_m16(
    device bfloat* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* partial [[buffer(4)]], constant MlxSkParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[32u * 136u]; gemm_mlx4_nax_sk_impl<16>(A, W, S, B_bias, partial, p, smW, tgid, tid); }

kernel void gemm_mlx4_nax_sk_m32(
    device bfloat* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* partial [[buffer(4)]], constant MlxSkParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[32u * 136u]; gemm_mlx4_nax_sk_impl<32>(A, W, S, B_bias, partial, p, smW, tgid, tid); }

kernel void gemm_mlx4_nax_sk_m64(
    device bfloat* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* partial [[buffer(4)]], constant MlxSkParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[32u * 136u]; gemm_mlx4_nax_sk_impl<64>(A, W, S, B_bias, partial, p, smW, tgid, tid); }

kernel void gemm_mlx4_nax_sk_m128(
    device bfloat* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* partial [[buffer(4)]], constant MlxSkParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[32u * 136u]; gemm_mlx4_nax_sk_impl<128>(A, W, S, B_bias, partial, p, smW, tgid, tid); }

struct SkReduceParams { uint32_t total, sk, flags; };
kernel void splitk_reduce_f32(
    device const float* partial [[buffer(0)]],
    device const bfloat* aux    [[buffer(1)]],
    device void* out            [[buffer(2)]],
    constant SkReduceParams& p  [[buffer(3)]],
    uint tid                    [[thread_position_in_grid]]
) {
    uint i = tid * 4u;
    if (i >= p.total) return;
    float4 acc = *(device const float4*)(partial + i);
    for (uint s = 1u; s < p.sk; ++s) {
        acc += *(device const float4*)(partial + (uint64_t)s * p.total + i);
    }
    if (p.flags & 2u) {
        acc += float4(*(device const bfloat4*)(aux + i));
    }
    if (p.flags & 1u) {
        *(device bfloat4*)((device bfloat*)out + i) = bfloat4(acc);
    } else {
        *(device float4*)((device float*)out + i) = acc;
    }
}

kernel void gemm_mlx8_nax_m32(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant MlxParams& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    uint m0 = tgid.y * 32u;
    if (n0 >= p.N || m0 >= p.M) return;

    threadgroup bfloat smW_pair[8192];
    auto tA    = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW0 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW_pair, extents<int32_t, 64, 64>());
    auto tSmW1 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW_pair + 4096, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(32, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kg = p.K >> 6;
    uint r_loc = tid >> 1;
    uint c_off = (tid & 1u) * 32u;
    uint r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);

    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW_pair + buf * 4096u + r_loc * 64u + c_off);
        if (valid_r) {
            uint g = k0 >> 6;
            float sc = (float)S[(uint64_t)r_glob * kg + g];
            float bi = (float)B_bias[(uint64_t)r_glob * kg + g];
            device const uchar* wp = W + (uint64_t)r_glob * p.K + k0 + c_off;
            uint4 qlo = *(device const uint4*)wp;
            uint4 qhi = *(device const uint4*)(wp + 16u);
            dst[0] = bfloat4(fma(float4(as_type<uchar4>(qlo.x)), sc, bi));
            dst[1] = bfloat4(fma(float4(as_type<uchar4>(qlo.y)), sc, bi));
            dst[2] = bfloat4(fma(float4(as_type<uchar4>(qlo.z)), sc, bi));
            dst[3] = bfloat4(fma(float4(as_type<uchar4>(qlo.w)), sc, bi));
            dst[4] = bfloat4(fma(float4(as_type<uchar4>(qhi.x)), sc, bi));
            dst[5] = bfloat4(fma(float4(as_type<uchar4>(qhi.y)), sc, bi));
            dst[6] = bfloat4(fma(float4(as_type<uchar4>(qhi.z)), sc, bi));
            dst[7] = bfloat4(fma(float4(as_type<uchar4>(qhi.w)), sc, bi));
        } else {
            for (uint i = 0u; i < 8u; ++i) dst[i] = bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        if (buf == 0u) op.run(mA, tSmW0, cC);
        else           op.run(mA, tSmW1, cC);
        buf ^= 1u;
    }

    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0];
            uint row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * p.N + col;
                float val = cC[i];
                if (add_r) val += (float)aux[off];
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)val;
                else       ((device float*)C)[off]  = val;
            }
        }
    }
}

// ============================================================================
// 4. Gated DeltaNet (30 layers: 16 K heads, 32 V heads, HD=128, conv_dim=8192)
// ============================================================================

struct GdnParams {
    uint32_t B;             // total tokens
    uint32_t toks_per_slot; // B for single-slot, 1 for AR multi-slot, K for batched verify
    uint32_t slot;
    uint32_t row_off;
    uint32_t in_buf_mask;
    uint32_t out_buf_mask;
    uint32_t max_slots;
    uint32_t conv_dim;      // 8192
    uint32_t stride_all;    // 12352
    uint32_t conv_stride;   // 3 * 8192
    uint32_t ssm_stride;    // 32 * 128 * 128
    float eps;              // 1e-6
    uint32_t fork_depth;    // tree fork depth (when b1_start > 0 && b1_start != 0xFFFFFFFFu)
    uint32_t b1_start;      // 0 = linear, 1..7 = Branch-1 start index, 0xFFFFFFFFu = commit via row_map
    uint32_t row_map_lo;    // packed bytes 0..3 for non-contiguous tree commit
    uint32_t row_map_hi;    // packed bytes 4..7 for non-contiguous tree commit
};

// Grid = (64, B / toks_per_slot), TG = (128)
// tgid.x: 0..15 = Q (L2-norm * 1/sqrt(128)), 16..31 = K (L2-norm), 32..63 = V (32 heads)
// Move 37 R4: BM=128 double-buffered MLX8 NAX (1.53x faster router_all prefill, 0.000000 diff!)
kernel void gemm_mlx8_nax_m128(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant MlxParams& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    uint m0 = tgid.y * 128u;
    if (n0 >= p.N || m0 >= p.M) return;

    threadgroup bfloat smW_pair[8192];
    auto tA    = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW0 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW_pair, extents<int32_t, 64, 64>());
    auto tSmW1 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW_pair + 4096, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(128, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kg = p.K >> 6;
    uint r_loc = tid >> 1;
    uint c_off = (tid & 1u) * 32u;
    uint r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);

    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW_pair + buf * 4096u + r_loc * 64u + c_off);
        if (valid_r) {
            uint g = k0 >> 6;
            float sc = (float)S[(uint64_t)r_glob * kg + g];
            float bi = (float)B_bias[(uint64_t)r_glob * kg + g];
            device const uchar* wp = W + (uint64_t)r_glob * p.K + k0 + c_off;
            uint4 qlo = *(device const uint4*)wp;
            uint4 qhi = *(device const uint4*)(wp + 16u);
            dst[0] = bfloat4(fma(float4(as_type<uchar4>(qlo.x)), sc, bi));
            dst[1] = bfloat4(fma(float4(as_type<uchar4>(qlo.y)), sc, bi));
            dst[2] = bfloat4(fma(float4(as_type<uchar4>(qlo.z)), sc, bi));
            dst[3] = bfloat4(fma(float4(as_type<uchar4>(qlo.w)), sc, bi));
            dst[4] = bfloat4(fma(float4(as_type<uchar4>(qhi.x)), sc, bi));
            dst[5] = bfloat4(fma(float4(as_type<uchar4>(qhi.y)), sc, bi));
            dst[6] = bfloat4(fma(float4(as_type<uchar4>(qhi.z)), sc, bi));
            dst[7] = bfloat4(fma(float4(as_type<uchar4>(qhi.w)), sc, bi));
        } else {
            for (uint i = 0u; i < 8u; ++i) dst[i] = bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        if (buf == 0u) op.run(mA, tSmW0, cC);
        else           op.run(mA, tSmW1, cC);
        buf ^= 1u;
    }

    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0];
            uint row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * p.N + col;
                float v = cC[i];
                if (add_r) v += (float)aux[off];
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)v;
                else       ((device float*)C)[off]  = v;
            }
        }
    }
}

kernel void gdn_conv_silu_qk_norm(
    device const bfloat* qkvzba    [[buffer(0)]], // [B, 12352]
    device const bfloat* conv_in   [[buffer(1)]], // [2*MAX_SLOTS, 3, 8192]
    device bfloat* conv_out        [[buffer(2)]], // [2*MAX_SLOTS, 3, 8192]
    device const bfloat* conv_w    [[buffer(3)]], // [8192, 4]
    device const int32_t* slot_ids [[buffer(4)]], // [B]
    device bfloat* q_out           [[buffer(5)]], // [B, 2048]
    device bfloat* k_out           [[buffer(6)]], // [B, 2048]
    device bfloat* v_out           [[buffer(7)]], // [B, 4096]
    device bfloat* saved_x         [[buffer(8)]], // optional [B, 8192] for verify rollback (may be null)
    constant GdnParams& p          [[buffer(9)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint ch = tgid.x * 128u + tid;
    if (ch >= p.conv_dim) return;
    uint r_start, t_len;
    if (p.toks_per_slot == 0u) {
        device const uint2* segs = (device const uint2*)(((uint64_t)p.row_map_hi << 32) | (uint64_t)p.row_map_lo);
        uint2 seg = segs[tgid.y];
        r_start = seg.x; t_len = seg.y;
    } else {
        r_start = p.row_off + tgid.y * p.toks_per_slot;
        t_len   = p.toks_per_slot;
    }
    uint r_end = r_start + t_len;
    uint slot = (p.toks_per_slot == p.B && p.toks_per_slot > 0u) ? p.slot : (uint)slot_ids[r_start];
    uint in_slot  = slot + (((p.in_buf_mask  >> slot) & 1u) ? p.max_slots : 0u);
    uint out_slot = slot + (((p.out_buf_mask >> slot) & 1u) ? p.max_slots : 0u);

    float w0 = (float)conv_w[ch * 4u + 0u];
    float w1 = (float)conv_w[ch * 4u + 1u];
    float w2 = (float)conv_w[ch * 4u + 2u];
    float w3 = (float)conv_w[ch * 4u + 3u];

    uint64_t ibase = (uint64_t)in_slot * p.conv_stride;
    uint64_t obase = (uint64_t)out_slot * p.conv_stride;
    float s0 = (float)conv_in[ibase + 0u * p.conv_dim + ch];
    float s1 = (float)conv_in[ibase + 1u * p.conv_dim + ch];
    float s2 = (float)conv_in[ibase + 2u * p.conv_dim + ch];

    threadgroup float sbuf[4];
    bool is_q = (tgid.x < 16u);
    bool is_k = (tgid.x >= 16u && tgid.x < 32u);
    const float q_scale = 0.08838834764831845f; // 1 / sqrt(128)

    float sf0 = s0, sf1 = s1, sf2 = s2;
    bool has_fork = (p.b1_start > 0u && p.b1_start != 0xFFFFFFFFu);
    for (uint r = r_start; r < r_end; ++r) {
        if (has_fork && r == r_start + p.b1_start) {
            s0 = sf0; s1 = sf1; s2 = sf2;
        }
        bfloat xbf = qkvzba[(uint64_t)r * p.stride_all + ch];
        if (saved_x != nullptr) saved_x[(uint64_t)r * p.conv_dim + ch] = xbf;
        float x = (float)xbf;
        float cval = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
        float act = silu_f32((float)(bfloat)cval);
        s0 = s1; s1 = s2; s2 = x;
        if (has_fork && r == r_start + p.fork_depth) {
            sf0 = s0; sf1 = s1; sf2 = s2;
        }

        if (is_q || is_k) {
            float ab = (float)(bfloat)act;
            float ss = block_sum<128>(ab * ab, sbuf, lane, sg);
            float inv = metal::precise::rsqrt(ss + p.eps);
            float ov = ab * inv * (is_q ? q_scale : 1.0f);
            if (is_q) q_out[(uint64_t)r * 2048u + tgid.x * 128u + tid] = (bfloat)ov;
            else      k_out[(uint64_t)r * 2048u + (tgid.x - 16u) * 128u + tid] = (bfloat)ov;
        } else {
            v_out[(uint64_t)r * 4096u + (tgid.x - 32u) * 128u + tid] = (bfloat)act;
        }
    }
    conv_out[obase + 0u * p.conv_dim + ch] = (bfloat)s0;
    conv_out[obase + 1u * p.conv_dim + ch] = (bfloat)s1;
    conv_out[obase + 2u * p.conv_dim + ch] = (bfloat)s2;
}

// Move 37 R6.5: Zero-Barrier 1-Warp/Head bfloat4 Vectorized Parallel Prefill Conv-4 + SiLU + QK L2-norm!
// 4 heads/TG x 32 tokens/TG -> 8x fewer TGs, 0 shared memory, 0 barriers, 4x bfloat4 bandwidth!
// Grid = (16, ceil(B / 32)), TG = (128)
kernel void gdn_conv_silu_qk_norm_pf(
    device const bfloat* qkvzba    [[buffer(0)]],
    device const bfloat* conv_in   [[buffer(1)]],
    device const bfloat* conv_w    [[buffer(2)]],
    device bfloat* q_out           [[buffer(3)]],
    device bfloat* k_out           [[buffer(4)]],
    device bfloat* v_out           [[buffer(5)]],
    constant GdnParams& p          [[buffer(6)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x * 4u + sg;
    uint ch0 = h * 128u + lane * 4u;
    uint r_start = tgid.y * 32u;
    if (h >= 64u || r_start >= p.B) return;
    uint r_end = min(r_start + 32u, p.B);
    uint in_slot = p.slot + (((p.in_buf_mask >> p.slot) & 1u) ? p.max_slots : 0u);
    uint64_t ibase = (uint64_t)in_slot * p.conv_stride;

    float4 cw0 = float4(*(device const bfloat4*)(conv_w + (ch0 + 0u) * 4u));
    float4 cw1 = float4(*(device const bfloat4*)(conv_w + (ch0 + 1u) * 4u));
    float4 cw2 = float4(*(device const bfloat4*)(conv_w + (ch0 + 2u) * 4u));
    float4 cw3 = float4(*(device const bfloat4*)(conv_w + (ch0 + 3u) * 4u));
    float4 w0 = float4(cw0.x, cw1.x, cw2.x, cw3.x);
    float4 w1 = float4(cw0.y, cw1.y, cw2.y, cw3.y);
    float4 w2 = float4(cw0.z, cw1.z, cw2.z, cw3.z);
    float4 w3 = float4(cw0.w, cw1.w, cw2.w, cw3.w);

    float4 s0 = (r_start >= 3u) ? float4(*(device const bfloat4*)(qkvzba + (uint64_t)(r_start - 3u) * p.stride_all + ch0))
                                : float4(*(device const bfloat4*)(conv_in + ibase + (uint64_t)r_start * p.conv_dim + ch0));
    float4 s1 = (r_start >= 2u) ? float4(*(device const bfloat4*)(qkvzba + (uint64_t)(r_start - 2u) * p.stride_all + ch0))
                                : float4(*(device const bfloat4*)(conv_in + ibase + (uint64_t)(r_start + 1u) * p.conv_dim + ch0));
    float4 s2 = (r_start >= 1u) ? float4(*(device const bfloat4*)(qkvzba + (uint64_t)(r_start - 1u) * p.stride_all + ch0))
                                : float4(*(device const bfloat4*)(conv_in + ibase + (uint64_t)(r_start + 2u) * p.conv_dim + ch0));

    bool is_q = (h < 16u);
    bool is_k = (h >= 16u && h < 32u);
    const float q_scale = 0.08838834764831845f;

    for (uint r = r_start; r < r_end; ++r) {
        float4 x = float4(*(device const bfloat4*)(qkvzba + (uint64_t)r * p.stride_all + ch0));
        float4 cval = s0 * w0 + s1 * w1 + s2 * w2 + x * w3;
        float4 cv_bf = float4(bfloat4(cval));
        float4 act = float4(silu_f32(cv_bf.x), silu_f32(cv_bf.y), silu_f32(cv_bf.z), silu_f32(cv_bf.w));
        s0 = s1; s1 = s2; s2 = x;
        if (is_q || is_k) {
            float4 ab = float4(bfloat4(act));
            float ss = simd_sum(dot(ab, ab));
            float inv = metal::precise::rsqrt(ss + p.eps) * (is_q ? q_scale : 1.0f);
            bfloat4 ov = bfloat4(ab * inv);
            if (is_q) *(device bfloat4*)(q_out + (uint64_t)r * 2048u + h * 128u + lane * 4u) = ov;
            else      *(device bfloat4*)(k_out + (uint64_t)r * 2048u + (h - 16u) * 128u + lane * 4u) = ov;
        } else {
            *(device bfloat4*)(v_out + (uint64_t)r * 4096u + (h - 32u) * 128u + lane * 4u) = bfloat4(act);
        }
    }
}

// Writes final 3 conv history rows after parallel prefill conv (runs alongside gdn_recurrence_f32, 0 extra barrier!)
kernel void gdn_conv_write_tail(
    device const bfloat* qkvzba [[buffer(0)]],
    device bfloat* conv_out     [[buffer(1)]],
    constant GdnParams& p       [[buffer(2)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]
) {
    uint ch = tgid * 128u + tid;
    if (ch >= p.conv_dim) return;
    uint out_slot = p.slot + (((p.out_buf_mask >> p.slot) & 1u) ? p.max_slots : 0u);
    uint64_t obase = (uint64_t)out_slot * p.conv_stride;
    conv_out[obase + 0u * p.conv_dim + ch] = qkvzba[(uint64_t)(p.B - 3u) * p.stride_all + ch];
    conv_out[obase + 1u * p.conv_dim + ch] = qkvzba[(uint64_t)(p.B - 2u) * p.stride_all + ch];
    conv_out[obase + 2u * p.conv_dim + ch] = qkvzba[(uint64_t)(p.B - 1u) * p.stride_all + ch];
    if (p.fork_depth >= 3u) {
        uint alt_slot = p.slot + (((p.out_buf_mask >> p.slot) & 1u) ? 0u : p.max_slots);
        uint64_t abase = (uint64_t)alt_slot * p.conv_stride;
        conv_out[abase + 0u * p.conv_dim + ch] = qkvzba[(uint64_t)(p.fork_depth - 3u) * p.stride_all + ch];
        conv_out[abase + 1u * p.conv_dim + ch] = qkvzba[(uint64_t)(p.fork_depth - 2u) * p.stride_all + ch];
        conv_out[abase + 2u * p.conv_dim + ch] = qkvzba[(uint64_t)(p.fork_depth - 1u) * p.stride_all + ch];
    }
}

// Move 37 R6.4: 8-rows/TG GDN (g, beta) precompute (8x fewer exp(A_log) & TGs when B >= 64!)
// Grid = (B >= 64 ? ceil(B/8) : B), TG = (32)
kernel void gdn_precompute_gb(
    device const bfloat* qkvzba [[buffer(0)]], // [B, 12352] (b at +12288, a at +12320)
    device const float* A_log   [[buffer(1)]], // [32] F32
    device const bfloat* dt_bias[[buffer(2)]], // [32] BF16
    device float2* gb_out       [[buffer(3)]], // [B, 32] = (g, beta)
    constant GdnParams& p       [[buffer(4)]],
    uint tgid                   [[threadgroup_position_in_grid]],
    uint hv                     [[thread_index_in_threadgroup]]
) {
    if (hv >= 32u) return;
    uint r_per_tg = (p.B >= 64u) ? 8u : 1u;
    uint r0 = tgid * r_per_tg;
    if (r0 >= p.B) return;
    float neg_exp_A = -metal::precise::exp(A_log[hv]);
    float dtb = (float)dt_bias[hv];
    for (uint j = 0u; j < r_per_tg; ++j) {
        uint r = r0 + j;
        if (r >= p.B) break;
        float b_val = (float)qkvzba[(uint64_t)r * p.stride_all + 12288u + hv];
        float a_val = (float)qkvzba[(uint64_t)r * p.stride_all + 12320u + hv];
        float g = metal::precise::exp(neg_exp_A * softplus_f32(a_val + dtb));
        float beta = sigmoid_f32(b_val);
        gb_out[(uint64_t)r * 32u + hv] = float2(g, beta);
    }
}

// Grid = (32, 32, B / toks_per_slot), TG = (128) (4 SGs -> 4 dv rows/TG)
kernel void gdn_recurrence_f32(
    device const bfloat* q_in     [[buffer(0)]], // [B, 16, 128]
    device const bfloat* k_in     [[buffer(1)]], // [B, 16, 128]
    device const bfloat* v_in     [[buffer(2)]], // [B, 32, 128]
    device const float2* gb_in    [[buffer(3)]], // [B, 32]
    device const float* ssm_in    [[buffer(4)]], // [2*MAX_SLOTS, 32, 128, 128]
    device float* ssm_out         [[buffer(5)]], // [2*MAX_SLOTS, 32, 128, 128]
    device const int32_t* slot_ids[[buffer(6)]],
    device bfloat* y_out          [[buffer(7)]], // [B, 32, 128] (may be null for commit replay)
    constant GdnParams& p         [[buffer(8)]],
    uint3 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint hv = tgid.x;
    uint dv = tgid.y * 4u + sg;
    if (hv >= 32u || dv >= 128u) return;
    uint hk = hv >> 1; // repeat_interleave(32 / 16 = 2)
    uint r_start, t_len;
    if (p.toks_per_slot == 0u) {
        device const uint2* segs = (device const uint2*)(((uint64_t)p.row_map_hi << 32) | (uint64_t)p.row_map_lo);
        uint2 seg = segs[tgid.z];
        r_start = seg.x; t_len = seg.y;
    } else {
        r_start = p.row_off + tgid.z * p.toks_per_slot;
        t_len   = p.toks_per_slot;
    }
    uint slot = (p.toks_per_slot == p.B && p.toks_per_slot > 0u) ? p.slot : (uint)slot_ids[r_start];
    uint in_slot  = slot + (((p.in_buf_mask  >> slot) & 1u) ? p.max_slots : 0u);
    uint out_slot = slot + (((p.out_buf_mask >> slot) & 1u) ? p.max_slots : 0u);

    uint64_t in_off4  = (((uint64_t)in_slot  * p.ssm_stride) + ((uint64_t)hv * 128u + dv) * 128u) >> 2;
    uint64_t out_off4 = (((uint64_t)out_slot * p.ssm_stride) + ((uint64_t)hv * 128u + dv) * 128u) >> 2;
    float4 st = ((device const float4*)ssm_in)[in_off4 + lane];
    float4 st_f = st;
    bool has_fork = (p.b1_start > 0u && p.b1_start != 0xFFFFFFFFu);
    bool use_map  = (p.b1_start == 0xFFFFFFFFu);

    for (uint ri = 0u; ri < t_len; ++ri) {
        uint r = use_map
            ? (((ri < 4u) ? (p.row_map_lo >> (ri * 8u)) : (p.row_map_hi >> ((ri - 4u) * 8u))) & 0xFFu)
            : (r_start + ri);
        if (has_fork && ri == p.b1_start) st = st_f;
        float2 gb = gb_in[(uint64_t)r * 32u + hv];
        float4 qv = float4(*(device const bfloat4*)(q_in + (uint64_t)r * 2048u + hk * 128u + lane * 4u));
        float4 kv = float4(*(device const bfloat4*)(k_in + (uint64_t)r * 2048u + hk * 128u + lane * 4u));
        float vv = (float)v_in[(uint64_t)r * 4096u + hv * 128u + dv];

        st *= gb.x;
        float kv_mem = simd_sum(dot(st, kv));
        float delta = (vv - kv_mem) * gb.y;
        st += kv * delta;
        if (has_fork && ri == p.fork_depth) st_f = st;
        float y = simd_sum(dot(st, qv));
        if (lane == 0u && y_out != nullptr) {
            y_out[(uint64_t)r * 4096u + hv * 128u + dv] = (bfloat)y;
        }
    }
    ((device float4*)ssm_out)[out_off4 + lane] = st;
}

// Move 37 R2: 4-dv/SG GDN Recurrence Prefill Kernel (4x fewer Q/K loads, 4-way ILP, bit-exact FP32!)
// Grid = (32, 8, B / toks_per_slot), TG = (128) (4 SGs x 4 dv/SG = 16 dv/TG -> 8 TGs = 128 dv)
kernel void gdn_recurrence_f32_4dv(
    device const bfloat* q_in     [[buffer(0)]], // [B, 16, 128]
    device const bfloat* k_in     [[buffer(1)]], // [B, 16, 128]
    device const bfloat* v_in     [[buffer(2)]], // [B, 32, 128]
    device const float2* gb_in    [[buffer(3)]], // [B, 32]
    device const float* ssm_in    [[buffer(4)]], // [2*MAX_SLOTS, 32, 128, 128]
    device float* ssm_out         [[buffer(5)]], // [2*MAX_SLOTS, 32, 128, 128]
    device const int32_t* slot_ids[[buffer(6)]],
    device bfloat* y_out          [[buffer(7)]], // [B, 32, 128]
    constant GdnParams& p         [[buffer(8)]],
    uint3 tgid                    [[threadgroup_position_in_grid]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint hv = tgid.x;
    uint dv0 = tgid.y * 16u + sg * 4u;
    if (hv >= 32u || dv0 >= 128u) return;
    uint hk = hv >> 1;
    uint r_start, t_len;
    if (p.toks_per_slot == 0u) {
        device const uint2* segs = (device const uint2*)(((uint64_t)p.row_map_hi << 32) | (uint64_t)p.row_map_lo);
        uint2 seg = segs[tgid.z];
        r_start = seg.x; t_len = seg.y;
    } else {
        r_start = p.row_off + tgid.z * p.toks_per_slot;
        t_len   = p.toks_per_slot;
    }
    uint r_end = r_start + t_len;
    uint slot = (p.toks_per_slot == p.B && p.toks_per_slot > 0u) ? p.slot : (uint)slot_ids[r_start];
    uint in_slot  = slot + (((p.in_buf_mask  >> slot) & 1u) ? p.max_slots : 0u);
    uint out_slot = slot + (((p.out_buf_mask >> slot) & 1u) ? p.max_slots : 0u);

    uint64_t in_base4  = (((uint64_t)in_slot  * p.ssm_stride) + ((uint64_t)hv * 128u + dv0) * 128u) >> 2;
    uint64_t out_base4 = (((uint64_t)out_slot * p.ssm_stride) + ((uint64_t)hv * 128u + dv0) * 128u) >> 2;
    device const float4* sin4 = (device const float4*)ssm_in;
    device float4* sout4 = (device float4*)ssm_out;

    float4 st0 = sin4[in_base4 +  0u + lane];
    float4 st1 = sin4[in_base4 + 32u + lane];
    float4 st2 = sin4[in_base4 + 64u + lane];
    float4 st3 = sin4[in_base4 + 96u + lane];

    for (uint r = r_start; r < r_end; ++r) {
        float2 gb = gb_in[(uint64_t)r * 32u + hv];
        float4 qv = float4(*(device const bfloat4*)(q_in + (uint64_t)r * 2048u + hk * 128u + lane * 4u));
        float4 kv = float4(*(device const bfloat4*)(k_in + (uint64_t)r * 2048u + hk * 128u + lane * 4u));
        float4 vv = float4(*(device const bfloat4*)(v_in + (uint64_t)r * 4096u + hv * 128u + dv0));

        st0 *= gb.x; st1 *= gb.x; st2 *= gb.x; st3 *= gb.x;
        float km0 = simd_sum(dot(st0, kv));
        float km1 = simd_sum(dot(st1, kv));
        float km2 = simd_sum(dot(st2, kv));
        float km3 = simd_sum(dot(st3, kv));
        st0 = fma(kv, (vv.x - km0) * gb.y, st0);
        st1 = fma(kv, (vv.y - km1) * gb.y, st1);
        st2 = fma(kv, (vv.z - km2) * gb.y, st2);
        st3 = fma(kv, (vv.w - km3) * gb.y, st3);
        float y0 = simd_sum(dot(st0, qv));
        float y1 = simd_sum(dot(st1, qv));
        float y2 = simd_sum(dot(st2, qv));
        float y3 = simd_sum(dot(st3, qv));
        if (lane == 0u && y_out != nullptr) {
            *(device bfloat4*)(y_out + (uint64_t)r * 4096u + hv * 128u + dv0) = bfloat4(float4(y0, y1, y2, y3));
        }
    }
    sout4[out_base4 +  0u + lane] = st0;
    sout4[out_base4 + 32u + lane] = st1;
    sout4[out_base4 + 64u + lane] = st2;
    sout4[out_base4 + 96u + lane] = st3;
}

kernel void gdn_save_conv_x(
    device const bfloat* qkvzba [[buffer(0)]],
    device bfloat* saved_x      [[buffer(1)]],
    constant GdnParams& p       [[buffer(2)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]]
) {
    uint ch4 = tgid.x * 256u + tid;
    uint r = tgid.y;
    if (r >= p.B || ch4 >= (p.conv_dim >> 2)) return;
    ((device bfloat4*)(saved_x + (uint64_t)r * p.conv_dim))[ch4] =
        ((device const bfloat4*)(qkvzba + (uint64_t)r * p.stride_all))[ch4];
}

kernel void gdn_conv_commit_prefix(
    device const bfloat* saved_x [[buffer(0)]],
    device bfloat* conv_state    [[buffer(1)]],
    constant GdnParams& p        [[buffer(2)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    uint ch = tgid * 128u + tid;
    if (ch >= p.conv_dim) return;
    uint out_slot = p.slot + (((p.out_buf_mask >> p.slot) & 1u) ? p.max_slots : 0u);
    uint64_t sbase = (uint64_t)out_slot * p.conv_stride;
    bfloat s0 = conv_state[sbase + 0u * p.conv_dim + ch];
    bfloat s1 = conv_state[sbase + 1u * p.conv_dim + ch];
    bfloat s2 = conv_state[sbase + 2u * p.conv_dim + ch];
    bool use_map = (p.b1_start == 0xFFFFFFFFu);
    for (uint r = 0u; r < p.B; ++r) {
        uint rr = use_map
            ? (((r < 4u) ? (p.row_map_lo >> (r * 8u)) : (p.row_map_hi >> ((r - 4u) * 8u))) & 0xFFu)
            : (p.row_off + r);
        s0 = s1; s1 = s2; s2 = saved_x[(uint64_t)rr * p.conv_dim + ch];
    }
    conv_state[sbase + 0u * p.conv_dim + ch] = s0;
    conv_state[sbase + 1u * p.conv_dim + ch] = s1;
    conv_state[sbase + 2u * p.conv_dim + ch] = s2;
}

// Move 37 R6.4: Zero-Barrier 1-Warp/Head bfloat4 Vectorized GDN Norm+Gate (4 heads/TG -> 4x fewer TGs, 0 barriers!)
// Grid = (8, B), TG = (128) (4 SGs x 32 lanes x bfloat4 = 4 heads x 128 dims!)
kernel void gdn_norm_gate(
    device const bfloat* y_in   [[buffer(0)]], // [B, 32, 128]
    device const bfloat* qkvzba [[buffer(1)]], // [B, 12352] (z at +8192)
    device const float* norm_w  [[buffer(2)]], // [128] F32 (1-centered)
    device bfloat* out          [[buffer(3)]], // [B, 4096]
    constant GdnParams& p       [[buffer(4)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint hv = tgid.x * 4u + sg;
    uint r = tgid.y;
    if (hv >= 32u || r >= p.B) return;
    uint off = hv * 128u + lane * 4u;
    float4 yv = float4(*(device const bfloat4*)(y_in + (uint64_t)r * 4096u + off));
    float4 zv = float4(*(device const bfloat4*)(qkvzba + (uint64_t)r * p.stride_all + 8192u + off));
    float4 nw = *(device const float4*)(norm_w + lane * 4u);
    float ss = simd_sum(dot(yv, yv));
    float inv = metal::precise::rsqrt(ss * (1.0f / 128.0f) + p.eps);
    float4 s = yv * (inv * nw);
    float4 res = float4(
        s.x * silu_f32(zv.x),
        s.y * silu_f32(zv.y),
        s.z * silu_f32(zv.z),
        s.w * silu_f32(zv.w)
    );
    *(device bfloat4*)(out + (uint64_t)r * 4096u + off) = bfloat4(res);
}

// ============================================================================
// 5. Full Attention (16 Q heads, 2 KV heads, HD=256, RoPE=64, output gate)
//    Elastic head-major KV pool: [2, kv_pool_tokens, 256]
// ============================================================================

struct FaPrepParams {
    uint32_t B, q_heads, kv_heads, head_dim, qkv_dim, kv_pool_tokens, q_head_major, tree_base_pos;
    float rope_theta, eps;
    uint32_t _pad0, _pad1;
    uint32_t slot_kv_base[32];    // Elastic FA KV base token offset per slot
    int32_t  slot_rope_delta[32]; // 0 for text-only; mm.mrope_delta for VL decode!
};

// Grid = (18, B), TG = (256)
kernel void fa_qkv_norm_rope_kv_write(
    device const bfloat* qkv       [[buffer(0)]], // [B, 9216]
    device const bfloat* q_norm_w  [[buffer(1)]], // [256] (1-centered)
    device const bfloat* k_norm_w  [[buffer(2)]], // [256] (1-centered)
    device const int32_t* slot_ids [[buffer(3)]],
    device const uint32_t* pos_ids [[buffer(4)]],
    device bfloat* q_out           [[buffer(5)]], // [B, 16, 256] or [16, B, 256] or [2, B, 8, 256]
    device bfloat* gate_out        [[buffer(6)]], // [B, 16, 256]
    device bfloat* k_cache         [[buffer(7)]], // [2, kv_pool_tokens, 256]
    device bfloat* v_cache         [[buffer(8)]], // [2, kv_pool_tokens, 256]
    constant FaPrepParams& p       [[buffer(9)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint hb = tgid.x, b = tgid.y;
    if (b >= p.B || hb >= p.q_heads + p.kv_heads) return;
    uint slot = (uint)slot_ids[b];
    uint pos = pos_ids[b];
    int32_t rope_pos = (int32_t)pos + p.slot_rope_delta[slot];
    threadgroup float sbuf[8];
    threadgroup float nbuf[256];

    if (hb < p.q_heads) {
        device const bfloat* qp = qkv + (uint64_t)b * p.qkv_dim + hb * 512u;
        float qv = (float)qp[tid];
        gate_out[((uint64_t)b * p.q_heads + hb) * 256u + tid] = qp[256u + tid];
        float ss = block_sum<256>(qv * qv, sbuf, lane, sg);
        float inv = metal::precise::rsqrt(ss / 256.0f + p.eps);
        float qn = (float)(bfloat)(qv * inv * (float)q_norm_w[tid]);
        nbuf[tid] = qn;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ov = qn;
        if (tid < 64u) {
            uint fi = (tid < 32u) ? tid : (tid - 32u);
            float c, s;
            fa_rope_sincos(rope_pos, fi, c, s);
            float x0 = nbuf[fi], x1 = nbuf[fi + 32u];
            ov = (tid < 32u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        uint64_t qrow = (p.q_head_major == 2u) ? (((uint64_t)(hb >> 3) * p.B + b) * 8u + (hb & 7u))
                      : (p.q_head_major == 1u) ? ((uint64_t)hb * p.B + b)
                      : ((uint64_t)b * p.q_heads + hb);
        q_out[qrow * 256u + tid] = (bfloat)ov;
    } else {
        uint kvh = hb - p.q_heads;
        device const bfloat* kp = qkv + (uint64_t)b * p.qkv_dim + 8192u + kvh * 256u;
        device const bfloat* vp = qkv + (uint64_t)b * p.qkv_dim + 8704u + kvh * 256u;
        uint kv_pos = (p.tree_base_pos > 0u) ? (p.tree_base_pos + b) : pos;
        uint64_t kv_off = ((uint64_t)kvh * p.kv_pool_tokens + (uint64_t)p.slot_kv_base[slot] + (uint64_t)kv_pos) * 256u;
        v_cache[kv_off + tid] = vp[tid];
        float kv = (float)kp[tid];
        float ss = block_sum<256>(kv * kv, sbuf, lane, sg);
        float inv = metal::precise::rsqrt(ss / 256.0f + p.eps);
        float kn = (float)(bfloat)(kv * inv * (float)k_norm_w[tid]);
        nbuf[tid] = kn;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ov = kn;
        if (tid < 64u) {
            uint fi = (tid < 32u) ? tid : (tid - 32u);
            float c, s;
            fa_rope_sincos(rope_pos, fi, c, s);
            float x0 = nbuf[fi], x1 = nbuf[fi + 32u];
            ov = (tid < 32u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        k_cache[kv_off + tid] = (bfloat)ov;
    }
}

// Qwen3.6-VL Prefill QKV Norm + Exact 3D Interleaved M-RoPE (mrope_section=[11,11,10], rotary_dim=64) + KV Write
// Interleaved layout over 32 frequency pairs (fi in 0..31): axis = fi % 3u
//   T (0): 0,3,6,...,30 [11 pairs] | H (1): 1,4,7,...,31 [11 pairs] | W (2): 2,5,8,...,29 [10 pairs]
// Used ONLY during multimodal prefill; text-only prefill and ALL decode use fa_qkv_norm_rope_kv_write!
// Grid = (18, B), TG = (256)
kernel void fa_qkv_norm_rope_kv_write_mrope(
    device const bfloat* qkv       [[buffer(0)]], // [B, 9216]
    device const bfloat* q_norm_w  [[buffer(1)]], // [256] (1-centered)
    device const bfloat* k_norm_w  [[buffer(2)]], // [256] (1-centered)
    device const int32_t* slot_ids [[buffer(3)]],
    device const uint32_t* pos_ids [[buffer(4)]], // physical KV cache index per token
    device bfloat* q_out           [[buffer(5)]],
    device bfloat* gate_out        [[buffer(6)]],
    device bfloat* k_cache         [[buffer(7)]], // [2, kv_pool_tokens, 256]
    device bfloat* v_cache         [[buffer(8)]], // [2, kv_pool_tokens, 256]
    constant FaPrepParams& p       [[buffer(9)]],
    device const int32_t* pos_3d   [[buffer(10)]], // [B, 3] (T, H, W per token)
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint hb = tgid.x, b = tgid.y;
    if (b >= p.B || hb >= p.q_heads + p.kv_heads) return;
    uint slot = (uint)slot_ids[b];
    uint kv_pos = pos_ids[b];
    threadgroup float sbuf[8];
    threadgroup float nbuf[256];

    if (hb < p.q_heads) {
        device const bfloat* qp = qkv + (uint64_t)b * p.qkv_dim + hb * 512u;
        float qv = (float)qp[tid];
        gate_out[((uint64_t)b * p.q_heads + hb) * 256u + tid] = qp[256u + tid];
        float ss = block_sum<256>(qv * qv, sbuf, lane, sg);
        float inv = metal::precise::rsqrt(ss / 256.0f + p.eps);
        float qn = (float)(bfloat)(qv * inv * (float)q_norm_w[tid]);
        nbuf[tid] = qn;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ov = qn;
        if (tid < 64u) {
            uint fi = (tid < 32u) ? tid : (tid - 32u);
            uint axis = fi % 3u;
            int32_t mpos = pos_3d[(uint64_t)b * 3u + axis];
            float c, s;
            fa_rope_sincos(mpos, fi, c, s);
            float x0 = nbuf[fi], x1 = nbuf[fi + 32u];
            ov = (tid < 32u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        uint64_t qrow = (p.q_head_major == 2u) ? (((uint64_t)(hb >> 3) * p.B + b) * 8u + (hb & 7u))
                      : (p.q_head_major == 1u) ? ((uint64_t)hb * p.B + b)
                      : ((uint64_t)b * p.q_heads + hb);
        q_out[qrow * 256u + tid] = (bfloat)ov;
    } else {
        uint kvh = hb - p.q_heads;
        device const bfloat* kp = qkv + (uint64_t)b * p.qkv_dim + 8192u + kvh * 256u;
        device const bfloat* vp = qkv + (uint64_t)b * p.qkv_dim + 8704u + kvh * 256u;
        uint64_t kv_off = ((uint64_t)kvh * p.kv_pool_tokens + (uint64_t)p.slot_kv_base[slot] + (uint64_t)kv_pos) * 256u;
        v_cache[kv_off + tid] = vp[tid];
        float kv = (float)kp[tid];
        float ss = block_sum<256>(kv * kv, sbuf, lane, sg);
        float inv = metal::precise::rsqrt(ss / 256.0f + p.eps);
        float kn = (float)(bfloat)(kv * inv * (float)k_norm_w[tid]);
        nbuf[tid] = kn;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float ov = kn;
        if (tid < 64u) {
            uint fi = (tid < 32u) ? tid : (tid - 32u);
            uint axis = fi % 3u;
            int32_t mpos = pos_3d[(uint64_t)b * 3u + axis];
            float c, s;
            fa_rope_sincos(mpos, fi, c, s);
            float x0 = nbuf[fi], x1 = nbuf[fi + 32u];
            ov = (tid < 32u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        k_cache[kv_off + tid] = (bfloat)ov;
    }
}

struct FaAttnParams {
    uint32_t B, start_pos, slot, q_heads, kv_heads, kv_pool_tokens, kv_base;
    float scale; // 1 / sqrt(256) = 0.0625
    uint32_t tree_base_pos; // 0 = linear causal; >0 = tree verify with base tree_base_pos
    uint32_t tree_mask_lo;  // bytes 0..3 = ancestor bitmasks for tree nodes 0..3
    uint32_t tree_mask_hi;  // bytes 4..7 = ancestor bitmasks for tree nodes 4..7
    uint32_t _pad0;
    uint32_t slot_kv_base[32]; // Elastic FA KV base token offset per slot (multi-slot decode)
};

// Decode / Verify SDPA + fused * sigmoid(gate): Grid = (16, B), TG = (256)
kernel void fa_gqa_decode_sdpa_gate(
    device const bfloat* q_in      [[buffer(0)]],
    device const bfloat* gate_in   [[buffer(1)]],
    device const bfloat* k_cache   [[buffer(2)]],
    device const bfloat* v_cache   [[buffer(3)]],
    device const int32_t* slot_ids [[buffer(4)]],
    device const uint32_t* pos_ids [[buffer(5)]],
    device bfloat* out             [[buffer(6)]],
    constant FaAttnParams& p       [[buffer(7)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (h >= p.q_heads || b >= p.B) return;
    uint kvh = h >> 3; // 16 / 2 = 8
    uint slot = (uint)slot_ids[b];
    uint kv_end = pos_ids[b] + 1u;

    device const bfloat4* qp = (device const bfloat4*)(q_in + ((uint64_t)b * p.q_heads + h) * 256u);
    float sc_log2 = p.scale * 1.4426950408889634f;
    float4 q0 = float4(qp[lane * 2u + 0u]) * sc_log2;
    float4 q1 = float4(qp[lane * 2u + 1u]) * sc_log2;

    device const bfloat* kb = k_cache + ((uint64_t)kvh * p.kv_pool_tokens + (uint64_t)p.slot_kv_base[slot]) * 256u;
    device const bfloat* vb = v_cache + ((uint64_t)kvh * p.kv_pool_tokens + (uint64_t)p.slot_kv_base[slot]) * 256u;

    float m = -INFINITY, l = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    uint prefix_end = (p.tree_base_pos > 0u) ? p.tree_base_pos : kv_end;
    for (uint pos = sg; pos < prefix_end; pos += 8u) {
        device const bfloat4* kp = (device const bfloat4*)(kb + (uint64_t)pos * 256u);
        float score = simd_sum(dot(q0, float4(kp[lane * 2u + 0u])) + dot(q1, float4(kp[lane * 2u + 1u])));
        float mn = max(m, score);
        float alpha = (m == -INFINITY) ? 0.0f : metal::fast::exp2(m - mn);
        float beta = metal::fast::exp2(score - mn);
        l = fma(l, alpha, beta); m = mn;
        device const bfloat4* vp = (device const bfloat4*)(vb + (uint64_t)pos * 256u);
        o0 = fma(float4(beta), float4(vp[lane * 2u + 0u]), o0 * alpha);
        o1 = fma(float4(beta), float4(vp[lane * 2u + 1u]), o1 * alpha);
    }
    if (p.tree_base_pos > 0u && sg < p.B) {
        uint tmask = ((b < 4u) ? (p.tree_mask_lo >> (b * 8u)) : (p.tree_mask_hi >> ((b - 4u) * 8u))) & 0xFFu;
        if ((tmask >> sg) & 1u) {
            uint pos = p.tree_base_pos + sg;
            device const bfloat4* kp = (device const bfloat4*)(kb + (uint64_t)pos * 256u);
            float score = simd_sum(dot(q0, float4(kp[lane * 2u + 0u])) + dot(q1, float4(kp[lane * 2u + 1u])));
            float mn = max(m, score);
            float alpha = (m == -INFINITY) ? 0.0f : metal::fast::exp2(m - mn);
            float beta = metal::fast::exp2(score - mn);
            l = fma(l, alpha, beta); m = mn;
            device const bfloat4* vp = (device const bfloat4*)(vb + (uint64_t)pos * 256u);
            o0 = fma(float4(beta), float4(vp[lane * 2u + 0u]), o0 * alpha);
            o1 = fma(float4(beta), float4(vp[lane * 2u + 1u]), o1 * alpha);
        }
    }
    threadgroup float tg_m[8], tg_l[8];
    threadgroup float4 tg_o0[8][32], tg_o1[8][32];
    if (lane == 0u) { tg_m[sg] = m; tg_l[sg] = l; }
    tg_o0[sg][lane] = o0; tg_o1[sg][lane] = o1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float gm = -INFINITY;
        for (uint s = 0u; s < 8u; ++s) gm = max(gm, tg_m[s]);
        float gl = 0.0f;
        float4 go0 = float4(0.0f), go1 = float4(0.0f);
        for (uint s = 0u; s < 8u; ++s) {
            if (tg_m[s] > -INFINITY) {
                float w = metal::fast::exp2(tg_m[s] - gm);
                gl = fma(tg_l[s], w, gl);
                go0 = fma(tg_o0[s][lane], float4(w), go0);
                go1 = fma(tg_o1[s][lane], float4(w), go1);
            }
        }
        float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        uint64_t row_off = ((uint64_t)b * p.q_heads + h) * 256u;
        device const bfloat4* gp = (device const bfloat4*)(gate_in + row_off);
        float4 g0 = float4(gp[lane * 2u + 0u]), g1 = float4(gp[lane * 2u + 1u]);
        g0 = float4(sigmoid_f32(g0.x), sigmoid_f32(g0.y), sigmoid_f32(g0.z), sigmoid_f32(g0.w));
        g1 = float4(sigmoid_f32(g1.x), sigmoid_f32(g1.y), sigmoid_f32(g1.z), sigmoid_f32(g1.w));
        device bfloat4* dst = (device bfloat4*)(out + row_off);
        dst[lane * 2u + 0u] = bfloat4(go0 * inv_l * g0);
        dst[lane * 2u + 1u] = bfloat4(go1 * inv_l * g1);
    }
}

// Direct-Device-Tensor NAX FlashAttention-2 Prefill (BQ=32, BK=64, HD=256, fast unmasked exp2 + reverse causal wave!)
// Grid = (16, ceil(B / 32)), TG = (128)
kernel void fa_gqa_prefill_nax_gate(
    device bfloat* q_hm            [[buffer(0)]], // [16, B, 256]
    device const bfloat* gate_in   [[buffer(1)]], // [B, 16, 256]
    device bfloat* k_cache         [[buffer(2)]], // [MAX_SLOTS, 2, max_ctx, 256]
    device bfloat* v_cache         [[buffer(3)]], // [MAX_SLOTS, 2, max_ctx, 256]
    device bfloat* out             [[buffer(4)]], // [B, 16, 256]
    constant FaAttnParams& p       [[buffer(5)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint n_qb = (p.B + 31u) >> 5;
    if (h >= p.q_heads || tgid.y >= n_qb) return;
    uint qb0 = (n_qb - 1u - tgid.y) * 32u; // Longest causal tiles first -> zero tail wave!
    uint q_cnt = min(32u, p.B - qb0);
    uint kvh = h >> 3;

    threadgroup float  smS[32][64];
    threadgroup bfloat smP[32][64];
    threadgroup float  sm_m[32], sm_l[32], sm_alpha[32];
    if (tid < 32u) { sm_m[tid] = -INFINITY; sm_l[tid] = 0.0f; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint kv_end = p.start_pos + qb0 + q_cnt;
    device bfloat* q_base = q_hm + (uint64_t)h * p.B * 256u;
    device bfloat* k_base = k_cache + ((uint64_t)kvh * p.kv_pool_tokens + (uint64_t)p.kv_base) * 256u;
    device bfloat* v_base = v_cache + ((uint64_t)kvh * p.kv_pool_tokens + (uint64_t)p.kv_base) * 256u;

    auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(q_base, dextents<int32_t, 2>(256, (int32_t)p.B));
    auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_base, dextents<int32_t, 2>(256, (int32_t)kv_end));
    auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_base, dextents<int32_t, 2>(256, (int32_t)kv_end));
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smP[0][0], extents<int32_t, 64, 32>());

    constexpr auto descQK = matmul2d_descriptor(32, 64, 256, false, true, false);
    matmul2d<descQK, execution_simdgroups<4>> opQK;
    constexpr auto descPV = matmul2d_descriptor(32, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<4>> opPV;

    auto mQ = tQ.slice(0, (int32_t)qb0);
    auto cO0 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV.slice(0, 0)), float>();
    auto cO1 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV.slice(128, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; }

    constexpr float LOG2E = 1.4426950408889634f;
    float scale_log2 = p.scale * LOG2E;

    for (uint k0 = 0u; k0 < kv_end; k0 += 64u) {
        uint k_cnt = min(64u, kv_end - k0);
        auto mK = tK.slice(0, (int32_t)k0);
        auto cS = opQK.get_destination_cooperative_tensor<decltype(mQ), decltype(mK), float>();
        opQK.run(mQ, mK, cS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                smS[(uint)idx[1]][(uint)idx[0]] = cS[i] * scale_log2;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool full_valid = (q_cnt == 32u) && (k_cnt == 64u) && (k0 + 63u <= p.start_pos + qb0);
        uint c0 = lane, c1 = lane + 32u;
        if (full_valid) {
            for (uint rr = sg; rr < 32u; rr += 4u) {
                float s0 = smS[rr][c0], s1 = smS[rr][c1];
                float rm = simd_max(max(s0, s1));
                float mo = sm_m[rr], mn = max(mo, rm);
                float alpha = (mo == -INFINITY) ? 0.0f : metal::fast::exp2(mo - mn);
                float p0 = metal::fast::exp2(s0 - mn);
                float p1 = metal::fast::exp2(s1 - mn);
                float ps = simd_sum(p0 + p1);
                smP[rr][c0] = (bfloat)p0; smP[rr][c1] = (bfloat)p1;
                if (lane == 0u) { sm_alpha[rr] = alpha; sm_l[rr] = sm_l[rr] * alpha + ps; sm_m[rr] = mn; }
            }
        } else {
            for (uint rr = sg; rr < 32u; rr += 4u) {
                uint qpos = p.start_pos + qb0 + rr;
                bool v0 = (rr < q_cnt) && (c0 < k_cnt) && (k0 + c0 <= qpos);
                bool v1 = (rr < q_cnt) && (c1 < k_cnt) && (k0 + c1 <= qpos);
                float s0 = v0 ? smS[rr][c0] : -INFINITY;
                float s1 = v1 ? smS[rr][c1] : -INFINITY;
                float rm = simd_max(max(s0, s1));
                float mo = sm_m[rr], mn = max(mo, rm);
                float alpha = (mo == -INFINITY) ? 0.0f : metal::fast::exp2(mo - mn);
                float p0 = v0 ? metal::fast::exp2(s0 - mn) : 0.0f;
                float p1 = v1 ? metal::fast::exp2(s1 - mn) : 0.0f;
                float ps = simd_sum(p0 + p1);
                smP[rr][c0] = (bfloat)p0; smP[rr][c1] = (bfloat)p1;
                if (lane == 0u) { sm_alpha[rr] = alpha; sm_l[rr] = sm_l[rr] * alpha + ps; sm_m[rr] = mn; }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k0 > 0u) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
                if (cO0.is_valid_element(i)) {
                    auto idx = cO0.get_multidimensional_index(i);
                    float a = sm_alpha[(uint)idx[1]];
                    cO0[i] *= a; cO1[i] *= a;
                }
            }
        }
        auto mV0 = tV.slice(0,   (int32_t)k0);
        auto mV1 = tV.slice(128, (int32_t)k0);
        opPV.run(tP, mV0, cO0);
        opPV.run(tP, mV1, cO1);
        // No trailing barrier needed: smS & smP are disjoint, and next iter writes smS -> Barrier #1 before writing smP!
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) {
            auto idx = cO0.get_multidimensional_index(i);
            uint col = (uint)idx[0], rr = (uint)idx[1];
            if (rr < q_cnt && col < 128u) {
                float inv_l = (sm_l[rr] > 0.0f) ? (1.0f / sm_l[rr]) : 0.0f;
                uint64_t off0 = ((uint64_t)(qb0 + rr) * p.q_heads + h) * 256u + col;
                uint64_t off1 = off0 + 128u;
                out[off0] = (bfloat)(cO0[i] * inv_l * sigmoid_f32((float)gate_in[off0]));
                out[off1] = (bfloat)(cO1[i] * inv_l * sigmoid_f32((float)gate_in[off1]));
            }
        }
    }
}

// Move 37 R5 V1: GQA-Grouped BQ=32 (8 Q-heads x 4 toks) BK=64 4-SG NAX FlashPrefill D=256 (12.4 KB SRAM -> 2x occupancy + 8x KV reuse!)
// Grid = (2, ceil(B / 4)), TG = (128)
kernel void fa_gqa_prefill_nax_gqa32_bk64(
    device bfloat* q_gqa           [[buffer(0)]], // [2, B * 8, 256]
    device const bfloat* gate_in   [[buffer(1)]], // [B, 16, 256]
    device bfloat* k_cache         [[buffer(2)]], // [max_slots, 2, max_ctx, 256]
    device bfloat* v_cache         [[buffer(3)]], // [max_slots, 2, max_ctx, 256]
    device bfloat* out             [[buffer(4)]], // [B, 16, 256]
    constant FaAttnParams& p       [[buffer(5)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint hkv = tgid.x;
    uint n_qb = (p.B + 3u) >> 2;
    if (hkv >= p.kv_heads || tgid.y >= n_qb) return;
    uint r0 = (n_qb - 1u - tgid.y) * 4u;
    uint rc = min(4u, p.B - r0);
    uint q_rows = rc * 8u;
    uint kv_end = p.start_pos + r0 + rc;

    threadgroup float  smS[32][64]; // 8 KB
    threadgroup bfloat smP[32][64]; // 4 KB -> 12.4 KB total = 2x occupancy!
    threadgroup float  sm_m[32], sm_l[32], sm_alpha[32];
    threadgroup uint   sm_any_rescale[2];

    if (tid < 32u) { sm_m[tid] = -INFINITY; sm_l[tid] = 0.0f; }
    if (tid < 2u)  { sm_any_rescale[tid] = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device bfloat* q_base = q_gqa + ((uint64_t)hkv * p.B + r0) * 8ull * 256ull;
    device bfloat* k_base = k_cache + ((uint64_t)hkv * p.kv_pool_tokens + (uint64_t)p.kv_base) * 256u;
    device bfloat* v_base = v_cache + ((uint64_t)hkv * p.kv_pool_tokens + (uint64_t)p.kv_base) * 256u;

    auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(q_base, dextents<int32_t, 2>(256, (int32_t)q_rows));
    auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_base, dextents<int32_t, 2>(256, (int32_t)kv_end));
    auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_base, dextents<int32_t, 2>(256, (int32_t)kv_end));
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 64, 32>, tensor_inline>(&smP[0][0], extents<int32_t, 64, 32>());

    constexpr auto descQK = matmul2d_descriptor(32, 64, 256, false, true, false);
    matmul2d<descQK, execution_simdgroups<4>> opQK;
    constexpr auto descPV = matmul2d_descriptor(32, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<4>> opPV;

    auto cO0 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV.slice(0, 0)), float>();
    auto cO1 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV.slice(128, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; }

    constexpr float LOG2E = 1.4426950408889634f;
    float scale_log2 = p.scale * LOG2E;
    uint c0 = lane, c1 = lane + 32u;

    for (uint k0 = 0u; k0 < kv_end; k0 += 64u) {
        uint bi = (k0 >> 6) & 1u;
        if (tid == 0u) sm_any_rescale[bi] = 0u;
        uint k_cnt = min(64u, kv_end - k0);

        auto mK = tK.slice(0, (int32_t)k0);
        auto cS = opQK.get_destination_cooperative_tensor<decltype(tQ), decltype(mK), float>();
        opQK.run(tQ, mK, cS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                smS[(uint)idx[1]][(uint)idx[0]] = cS[i] * scale_log2;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool full_valid = (q_rows == 32u) && (k_cnt == 64u) && (k0 + 63u <= p.start_pos + r0);
        if (full_valid) {
            for (uint rr = sg; rr < 32u; rr += 4u) {
                float s0 = smS[rr][c0], s1 = smS[rr][c1];
                float rm = simd_max(max(s0, s1));
                float mo = sm_m[rr], mn = max(mo, rm);
                float alpha = (mo == -INFINITY) ? 0.0f : ((mn == mo) ? 1.0f : metal::fast::exp2(mo - mn));
                float p0 = metal::fast::exp2(s0 - mn);
                float p1 = metal::fast::exp2(s1 - mn);
                float ps = simd_sum(p0 + p1);
                smP[rr][c0] = (bfloat)p0; smP[rr][c1] = (bfloat)p1;
                if (lane == 0u) {
                    sm_alpha[rr] = alpha; sm_l[rr] = sm_l[rr] * alpha + ps; sm_m[rr] = mn;
                    if (alpha != 1.0f && k0 > 0u) sm_any_rescale[bi] = 1u;
                }
            }
        } else {
            for (uint rr = sg; rr < 32u; rr += 4u) {
                uint qpos = p.start_pos + r0 + (rr >> 3);
                bool v0 = (rr < q_rows) && (c0 < k_cnt) && (k0 + c0 <= qpos);
                bool v1 = (rr < q_rows) && (c1 < k_cnt) && (k0 + c1 <= qpos);
                float s0 = v0 ? smS[rr][c0] : -INFINITY;
                float s1 = v1 ? smS[rr][c1] : -INFINITY;
                float rm = simd_max(max(s0, s1));
                float mo = sm_m[rr], mn = max(mo, rm);
                float alpha = (mo == -INFINITY) ? 0.0f : ((mn == mo) ? 1.0f : metal::fast::exp2(mo - mn));
                float p0 = v0 ? metal::fast::exp2(s0 - mn) : 0.0f;
                float p1 = v1 ? metal::fast::exp2(s1 - mn) : 0.0f;
                float ps = simd_sum(p0 + p1);
                smP[rr][c0] = (bfloat)p0; smP[rr][c1] = (bfloat)p1;
                if (lane == 0u) {
                    sm_alpha[rr] = alpha; sm_l[rr] = sm_l[rr] * alpha + ps; sm_m[rr] = mn;
                    if (alpha != 1.0f && k0 > 0u) sm_any_rescale[bi] = 1u;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sm_any_rescale[bi] != 0u) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
                if (cO0.is_valid_element(i)) {
                    auto idx = cO0.get_multidimensional_index(i);
                    float a = sm_alpha[(uint)idx[1]];
                    cO0[i] *= a; cO1[i] *= a;
                }
            }
        }
        auto mV0 = tV.slice(0,   (int32_t)k0);
        auto mV1 = tV.slice(128, (int32_t)k0);
        opPV.run(tP, mV0, cO0);
        opPV.run(tP, mV1, cO1);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) {
            auto idx = cO0.get_multidimensional_index(i);
            uint col = (uint)idx[0], qrow = (uint)idx[1];
            uint ro_i = qrow >> 3;
            if (ro_i < rc && col < 128u) {
                uint hq = hkv * 8u + (qrow & 7u);
                float inv_l = (sm_l[qrow] > 0.0f) ? (1.0f / sm_l[qrow]) : 0.0f;
                uint64_t off0 = ((uint64_t)(r0 + ro_i) * p.q_heads + hq) * 256u + col;
                uint64_t off1 = off0 + 128u;
                out[off0] = (bfloat)(cO0[i] * inv_l * sigmoid_f32((float)gate_in[off0]));
                out[off1] = (bfloat)(cO1[i] * inv_l * sigmoid_f32((float)gate_in[off1]));
            }
        }
    }
}

// Move 37 R5 V2: GQA-Grouped BQ=32 (8 Q-heads x 4 toks) BK=128 4-SG NAX FlashPrefill D=256 (EXACTLY 16.0 KB aliased SRAM -> 2x occupancy + 2x fewer iters!)
// Grid = (2, ceil(B / 4)), TG = (128)
kernel void fa_gqa_prefill_nax_gqa32_bk128(
    device bfloat* q_gqa           [[buffer(0)]], // [2, B * 8, 256]
    device const bfloat* gate_in   [[buffer(1)]], // [B, 16, 256]
    device bfloat* k_cache         [[buffer(2)]], // [max_slots, 2, max_ctx, 256]
    device bfloat* v_cache         [[buffer(3)]], // [max_slots, 2, max_ctx, 256]
    device bfloat* out             [[buffer(4)]], // [B, 16, 256]
    constant FaAttnParams& p       [[buffer(5)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint hkv = tgid.x;
    uint n_qb = (p.B + 3u) >> 2;
    if (hkv >= p.kv_heads || tgid.y >= n_qb) return;
    uint r0 = (n_qb - 1u - tgid.y) * 4u;
    uint rc = min(4u, p.B - r0);
    uint q_rows = rc * 8u;
    uint kv_end = p.start_pos + r0 + rc;

    // 16,384 bytes EXACTLY: [0..16383B]=smS[32][128] FP32; then [0..8191B]=smP[32][128] BF16, [8192..8319B]=sm_alpha[32], [8320..8447B]=sm_l[32], [8448]=sm_any_rescale!
    threadgroup uint smBuf[4096];
    threadgroup float*  smS = (threadgroup float*)smBuf;
    threadgroup bfloat* smP = (threadgroup bfloat*)smBuf;
    threadgroup float*  sm_alpha = (threadgroup float*)(smBuf + 2048);
    threadgroup float*  sm_l_out = (threadgroup float*)(smBuf + 2080);
    threadgroup uint*   sm_any   = smBuf + 2112;

    float reg_m[8], reg_l[8];
    #pragma clang loop unroll(full)
    for (uint u = 0u; u < 8u; ++u) { reg_m[u] = -INFINITY; reg_l[u] = 0.0f; }

    device bfloat* q_base = q_gqa + ((uint64_t)hkv * p.B + r0) * 8ull * 256ull;
    device bfloat* k_base = k_cache + ((uint64_t)hkv * p.kv_pool_tokens + (uint64_t)p.kv_base) * 256u;
    device bfloat* v_base = v_cache + ((uint64_t)hkv * p.kv_pool_tokens + (uint64_t)p.kv_base) * 256u;

    auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(q_base, dextents<int32_t, 2>(256, (int32_t)q_rows));
    auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_base, dextents<int32_t, 2>(256, (int32_t)kv_end));
    auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_base, dextents<int32_t, 2>(256, (int32_t)kv_end));
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(smP, extents<int32_t, 128, 32>());

    constexpr auto descQK = matmul2d_descriptor(32, 128, 256, false, true, false);
    matmul2d<descQK, execution_simdgroups<4>> opQK;
    constexpr auto descPV = matmul2d_descriptor(32, 128, 128, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<4>> opPV;

    auto cO0 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV.slice(0, 0)), float>();
    auto cO1 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV.slice(128, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; }

    constexpr float LOG2E = 1.4426950408889634f;
    float scale_log2 = p.scale * LOG2E;

    for (uint k0 = 0u; k0 < kv_end; k0 += 128u) {
        uint k_cnt = min(128u, kv_end - k0);
        auto mK = tK.slice(0, (int32_t)k0);
        auto cS = opQK.get_destination_cooperative_tensor<decltype(tQ), decltype(mK), float>();
        opQK.run(tQ, mK, cS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                smS[(uint)idx[1] * 128u + (uint)idx[0]] = cS[i] * scale_log2;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier #1: smS ready

        bool full_valid = (q_rows == 32u) && (k_cnt == 128u) && (k0 + 127u <= p.start_pos + r0);
        bfloat4 p_reg[8];
        float a_reg[8];
        uint any_loc = 0u;

        if (full_valid) {
            #pragma clang loop unroll(full)
            for (uint u = 0u; u < 8u; ++u) {
                uint rr = sg + (u << 2);
                uint base = rr * 128u;
                float s0 = smS[base + lane];
                float s1 = smS[base + lane + 32u];
                float s2 = smS[base + lane + 64u];
                float s3 = smS[base + lane + 96u];
                float rm = simd_max(max(max(s0, s1), max(s2, s3)));
                float mo = reg_m[u], mn = max(mo, rm);
                float alpha = (mo == -INFINITY) ? 0.0f : ((mn == mo) ? 1.0f : metal::fast::exp2(mo - mn));
                float p0 = metal::fast::exp2(s0 - mn);
                float p1 = metal::fast::exp2(s1 - mn);
                float p2 = metal::fast::exp2(s2 - mn);
                float p3 = metal::fast::exp2(s3 - mn);
                float ps = simd_sum((p0 + p1) + (p2 + p3));
                p_reg[u] = bfloat4((bfloat)p0, (bfloat)p1, (bfloat)p2, (bfloat)p3);
                a_reg[u] = alpha;
                reg_l[u] = reg_l[u] * alpha + ps;
                reg_m[u] = mn;
                if (alpha != 1.0f && k0 > 0u) any_loc = 1u;
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint u = 0u; u < 8u; ++u) {
                uint rr = sg + (u << 2);
                uint base = rr * 128u;
                uint qpos = p.start_pos + r0 + (rr >> 3);
                bool v0 = (rr < q_rows) && (lane        < k_cnt) && (k0 + lane        <= qpos);
                bool v1 = (rr < q_rows) && (lane + 32u  < k_cnt) && (k0 + lane + 32u  <= qpos);
                bool v2 = (rr < q_rows) && (lane + 64u  < k_cnt) && (k0 + lane + 64u  <= qpos);
                bool v3 = (rr < q_rows) && (lane + 96u  < k_cnt) && (k0 + lane + 96u  <= qpos);
                float s0 = v0 ? smS[base + lane]       : -INFINITY;
                float s1 = v1 ? smS[base + lane + 32u] : -INFINITY;
                float s2 = v2 ? smS[base + lane + 64u] : -INFINITY;
                float s3 = v3 ? smS[base + lane + 96u] : -INFINITY;
                float rm = simd_max(max(max(s0, s1), max(s2, s3)));
                float mo = reg_m[u], mn = max(mo, rm);
                float alpha = (mo == -INFINITY) ? 0.0f : ((mn == mo) ? 1.0f : metal::fast::exp2(mo - mn));
                float p0 = v0 ? metal::fast::exp2(s0 - mn) : 0.0f;
                float p1 = v1 ? metal::fast::exp2(s1 - mn) : 0.0f;
                float p2 = v2 ? metal::fast::exp2(s2 - mn) : 0.0f;
                float p3 = v3 ? metal::fast::exp2(s3 - mn) : 0.0f;
                float ps = simd_sum((p0 + p1) + (p2 + p3));
                p_reg[u] = bfloat4((bfloat)p0, (bfloat)p1, (bfloat)p2, (bfloat)p3);
                a_reg[u] = alpha;
                reg_l[u] = reg_l[u] * alpha + ps;
                reg_m[u] = mn;
                if (alpha != 1.0f && k0 > 0u) any_loc = 1u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier #2: all threads done reading smS!

        #pragma clang loop unroll(full)
        for (uint u = 0u; u < 8u; ++u) {
            uint rr = sg + (u << 2);
            uint base = rr * 128u;
            smP[base + lane]       = p_reg[u].x;
            smP[base + lane + 32u] = p_reg[u].y;
            smP[base + lane + 64u] = p_reg[u].z;
            smP[base + lane + 96u] = p_reg[u].w;
            if (lane == 0u) sm_alpha[rr] = a_reg[u];
        }
        if (lane == 0u) sm_any[sg] = any_loc;
        threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier #3: smP & sm_alpha ready!

        if ((sm_any[0] | sm_any[1] | sm_any[2] | sm_any[3]) != 0u) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
                if (cO0.is_valid_element(i)) {
                    auto idx = cO0.get_multidimensional_index(i);
                    float a = sm_alpha[(uint)idx[1]];
                    cO0[i] *= a; cO1[i] *= a;
                }
            }
        }
        auto mV0 = tV.slice(0,   (int32_t)k0);
        auto mV1 = tV.slice(128, (int32_t)k0);
        opPV.run(tP, mV0, cO0);
        opPV.run(tP, mV1, cO1);
        threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier #4: opPV done reading smP before next smS!
    }

    if (lane == 0u) {
        #pragma clang loop unroll(full)
        for (uint u = 0u; u < 8u; ++u) sm_l_out[sg + (u << 2)] = reg_l[u];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) {
            auto idx = cO0.get_multidimensional_index(i);
            uint col = (uint)idx[0], qrow = (uint)idx[1];
            uint ro_i = qrow >> 3;
            if (ro_i < rc && col < 128u) {
                uint hq = hkv * 8u + (qrow & 7u);
                float inv_l = (sm_l_out[qrow] > 0.0f) ? (1.0f / sm_l_out[qrow]) : 0.0f;
                uint64_t off0 = ((uint64_t)(r0 + ro_i) * p.q_heads + hq) * 256u + col;
                uint64_t off1 = off0 + 128u;
                out[off0] = (bfloat)(cO0[i] * inv_l * sigmoid_f32((float)gate_in[off0]));
                out[off1] = (bfloat)(cO1[i] * inv_l * sigmoid_f32((float)gate_in[off1]));
            }
        }
    }
}

// Move 37 R5 Wave 1.8: 8-SG GQA-Grouped BQ=32 (8 Q-heads x 4 toks) BK=128 NAX FlashPrefill D=256!
// - EXACT 16.000 KB FP32 smS -> 0.0000 bit-exact parity + 2 TGs/core occupancy!
// - 8 SGs (256 threads) -> HALVES register pressure (104 -> ~52 regs/thr, zero spill!) + 2x faster softmax!
// Grid = (2, ceil(B / 4)), TG = (256)
kernel void fa_gqa_prefill_nax_gqa32_bk128_8sg(
    device bfloat* q_gqa           [[buffer(0)]],
    device const bfloat* gate_in   [[buffer(1)]],
    device bfloat* k_cache         [[buffer(2)]],
    device bfloat* v_cache         [[buffer(3)]],
    device bfloat* out             [[buffer(4)]],
    constant FaAttnParams& p       [[buffer(5)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint hkv = tgid.x;
    uint n_qb = (p.B + 3u) >> 2;
    if (hkv >= p.kv_heads || tgid.y >= n_qb) return;
    uint r0 = (n_qb - 1u - tgid.y) * 4u;
    uint rc = min(4u, p.B - r0);
    uint q_rows = rc * 8u;
    uint kv_end = p.start_pos + r0 + rc;

    // 16,384 bytes EXACTLY: [0..16383B]=smS[32][128] FP32; then [0..8191B]=smP[32][128] BF16, [8192..8319B]=sm_alpha[32], [8320..8447B]=sm_l[32], [8448..8479B]=sm_any[8]!
    threadgroup uint smBuf[4096];
    threadgroup float*  smS      = (threadgroup float*)smBuf;
    threadgroup bfloat* smP      = (threadgroup bfloat*)smBuf;
    threadgroup float*  sm_alpha = (threadgroup float*)(smBuf + 2048);
    threadgroup float*  sm_l_out = (threadgroup float*)(smBuf + 2080);
    threadgroup uint*   sm_any   = smBuf + 2112;

    float reg_m[4], reg_l[4];
    #pragma clang loop unroll(full)
    for (uint u = 0u; u < 4u; ++u) { reg_m[u] = -INFINITY; reg_l[u] = 0.0f; }

    device bfloat* q_base = q_gqa + ((uint64_t)hkv * p.B + r0) * 8ull * 256ull;
    device bfloat* k_base = k_cache + ((uint64_t)hkv * p.kv_pool_tokens + (uint64_t)p.kv_base) * 256u;
    device bfloat* v_base = v_cache + ((uint64_t)hkv * p.kv_pool_tokens + (uint64_t)p.kv_base) * 256u;

    auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(q_base, dextents<int32_t, 2>(256, (int32_t)q_rows));
    auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_base, dextents<int32_t, 2>(256, (int32_t)kv_end));
    auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_base, dextents<int32_t, 2>(256, (int32_t)kv_end));
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(smP, extents<int32_t, 128, 32>());

    constexpr auto descQK = matmul2d_descriptor(32, 128, 256, false, true, false);
    matmul2d<descQK, execution_simdgroups<8>> opQK;
    constexpr auto descPV = matmul2d_descriptor(32, 128, 128, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<8>> opPV;

    auto cO0 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV.slice(0, 0)), float>();
    auto cO1 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV.slice(128, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; }

    constexpr float LOG2E = 1.4426950408889634f;
    float scale_log2 = p.scale * LOG2E;

    for (uint k0 = 0u; k0 < kv_end; k0 += 128u) {
        uint k_cnt = min(128u, kv_end - k0);
        auto mK = tK.slice(0, (int32_t)k0);
        auto cS = opQK.get_destination_cooperative_tensor<decltype(tQ), decltype(mK), float>();
        opQK.run(tQ, mK, cS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                smS[(uint)idx[1] * 128u + (uint)idx[0]] = cS[i] * scale_log2;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier #1: smS ready

        bool full_valid = (q_rows == 32u) && (k_cnt == 128u) && (k0 + 127u <= p.start_pos + r0);
        bfloat4 p_reg[4];
        float a_reg[4];
        uint any_loc = 0u;

        if (full_valid) {
            #pragma clang loop unroll(full)
            for (uint u = 0u; u < 4u; ++u) {
                uint rr = sg + (u << 3);
                uint base = rr * 128u;
                float s0 = smS[base + lane];
                float s1 = smS[base + lane + 32u];
                float s2 = smS[base + lane + 64u];
                float s3 = smS[base + lane + 96u];
                float rm = simd_max(max(max(s0, s1), max(s2, s3)));
                float mo = reg_m[u], mn = max(mo, rm);
                float alpha = (mo == -INFINITY) ? 0.0f : ((mn == mo) ? 1.0f : metal::fast::exp2(mo - mn));
                float p0 = metal::fast::exp2(s0 - mn);
                float p1 = metal::fast::exp2(s1 - mn);
                float p2 = metal::fast::exp2(s2 - mn);
                float p3 = metal::fast::exp2(s3 - mn);
                float ps = simd_sum((p0 + p1) + (p2 + p3));
                p_reg[u] = bfloat4((bfloat)p0, (bfloat)p1, (bfloat)p2, (bfloat)p3);
                a_reg[u] = alpha;
                reg_l[u] = reg_l[u] * alpha + ps;
                reg_m[u] = mn;
                if (alpha != 1.0f && k0 > 0u) any_loc = 1u;
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint u = 0u; u < 4u; ++u) {
                uint rr = sg + (u << 3);
                uint base = rr * 128u;
                uint qpos = p.start_pos + r0 + (rr >> 3);
                bool v0 = (rr < q_rows) && (lane        < k_cnt) && (k0 + lane        <= qpos);
                bool v1 = (rr < q_rows) && (lane + 32u  < k_cnt) && (k0 + lane + 32u  <= qpos);
                bool v2 = (rr < q_rows) && (lane + 64u  < k_cnt) && (k0 + lane + 64u  <= qpos);
                bool v3 = (rr < q_rows) && (lane + 96u  < k_cnt) && (k0 + lane + 96u  <= qpos);
                float s0 = v0 ? smS[base + lane]       : -INFINITY;
                float s1 = v1 ? smS[base + lane + 32u] : -INFINITY;
                float s2 = v2 ? smS[base + lane + 64u] : -INFINITY;
                float s3 = v3 ? smS[base + lane + 96u] : -INFINITY;
                float rm = simd_max(max(max(s0, s1), max(s2, s3)));
                float mo = reg_m[u], mn = max(mo, rm);
                float alpha = (mo == -INFINITY) ? 0.0f : ((mn == mo) ? 1.0f : metal::fast::exp2(mo - mn));
                float p0 = v0 ? metal::fast::exp2(s0 - mn) : 0.0f;
                float p1 = v1 ? metal::fast::exp2(s1 - mn) : 0.0f;
                float p2 = v2 ? metal::fast::exp2(s2 - mn) : 0.0f;
                float p3 = v3 ? metal::fast::exp2(s3 - mn) : 0.0f;
                float ps = simd_sum((p0 + p1) + (p2 + p3));
                p_reg[u] = bfloat4((bfloat)p0, (bfloat)p1, (bfloat)p2, (bfloat)p3);
                a_reg[u] = alpha;
                reg_l[u] = reg_l[u] * alpha + ps;
                reg_m[u] = mn;
                if (alpha != 1.0f && k0 > 0u) any_loc = 1u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier #2: all threads done reading smS!

        #pragma clang loop unroll(full)
        for (uint u = 0u; u < 4u; ++u) {
            uint rr = sg + (u << 3);
            uint base = rr * 128u;
            smP[base + lane]       = p_reg[u].x;
            smP[base + lane + 32u] = p_reg[u].y;
            smP[base + lane + 64u] = p_reg[u].z;
            smP[base + lane + 96u] = p_reg[u].w;
            if (lane == 0u) sm_alpha[rr] = a_reg[u];
        }
        if (lane == 0u) sm_any[sg] = any_loc;
        threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier #3: smP & sm_alpha ready!

        if ((sm_any[0] | sm_any[1] | sm_any[2] | sm_any[3] | sm_any[4] | sm_any[5] | sm_any[6] | sm_any[7]) != 0u) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
                if (cO0.is_valid_element(i)) {
                    auto idx = cO0.get_multidimensional_index(i);
                    float a = sm_alpha[(uint)idx[1]];
                    cO0[i] *= a; cO1[i] *= a;
                }
            }
        }
        auto mV0 = tV.slice(0,   (int32_t)k0);
        auto mV1 = tV.slice(128, (int32_t)k0);
        opPV.run(tP, mV0, cO0);
        opPV.run(tP, mV1, cO1);
        threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier #4: opPV done before next smS!
    }

    if (lane == 0u) {
        #pragma clang loop unroll(full)
        for (uint u = 0u; u < 4u; ++u) sm_l_out[sg + (u << 3)] = reg_l[u];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) {
            auto idx = cO0.get_multidimensional_index(i);
            uint col = (uint)idx[0], qrow = (uint)idx[1];
            uint ro_i = qrow >> 3;
            if (ro_i < rc && col < 128u) {
                uint hq = hkv * 8u + (qrow & 7u);
                float inv_l = (sm_l_out[qrow] > 0.0f) ? (1.0f / sm_l_out[qrow]) : 0.0f;
                uint64_t off0 = ((uint64_t)(r0 + ro_i) * p.q_heads + hq) * 256u + col;
                uint64_t off1 = off0 + 128u;
                out[off0] = (bfloat)(cO0[i] * inv_l * sigmoid_f32((float)gate_in[off0]));
                out[off1] = (bfloat)(cO1[i] * inv_l * sigmoid_f32((float)gate_in[off1]));
            }
        }
    }
}

// Move 37 R5 V5: GQA-Grouped BQ=32 BK=128 4-SG Disjoint FP16-smS (8KB) + BF16-smP (8KB) -> ONLY 2 BARRIERS PER 128 KEYS!
// Grid = (2, ceil(B / 4)), TG = (128)
kernel void fa_gqa_prefill_nax_gqa32_bk128_2b(
    device bfloat* q_gqa           [[buffer(0)]],
    device const bfloat* gate_in   [[buffer(1)]],
    device bfloat* k_cache         [[buffer(2)]],
    device bfloat* v_cache         [[buffer(3)]],
    device bfloat* out             [[buffer(4)]],
    constant FaAttnParams& p       [[buffer(5)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint hkv = tgid.x;
    uint n_qb = (p.B + 3u) >> 2;
    if (hkv >= p.kv_heads || tgid.y >= n_qb) return;
    uint r0 = (n_qb - 1u - tgid.y) * 4u;
    uint rc = min(4u, p.B - r0);
    uint q_rows = rc * 8u;
    uint kv_end = p.start_pos + r0 + rc;

    threadgroup half   smS[32 * 128]; // 8 KB (FP16: 10-bit mantissa, 8x finer than BF16, range +/-65504!)
    threadgroup bfloat smP[32 * 128]; // 8 KB (disjoint from smS -> ZERO alias barriers!)
    threadgroup float  sm_alpha[32];
    threadgroup uint   sm_any[2][4];  // ping-ponged -> ZERO extra barriers!

    float reg_m[8], reg_l[8];
    #pragma clang loop unroll(full)
    for (uint u = 0u; u < 8u; ++u) { reg_m[u] = -INFINITY; reg_l[u] = 0.0f; }

    device bfloat* q_base = q_gqa + ((uint64_t)hkv * p.B + r0) * 8ull * 256ull;
    device bfloat* k_base = k_cache + ((uint64_t)hkv * p.kv_pool_tokens + (uint64_t)p.kv_base) * 256u;
    device bfloat* v_base = v_cache + ((uint64_t)hkv * p.kv_pool_tokens + (uint64_t)p.kv_base) * 256u;

    auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(q_base, dextents<int32_t, 2>(256, (int32_t)q_rows));
    auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_base, dextents<int32_t, 2>(256, (int32_t)kv_end));
    auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_base, dextents<int32_t, 2>(256, (int32_t)kv_end));
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(smP, extents<int32_t, 128, 32>());

    constexpr auto descQK = matmul2d_descriptor(32, 128, 256, false, true, false);
    matmul2d<descQK, execution_simdgroups<4>> opQK;
    constexpr auto descPV = matmul2d_descriptor(32, 128, 128, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<4>> opPV;

    auto cO0 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV.slice(0, 0)), float>();
    auto cO1 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV.slice(128, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; }

    constexpr float LOG2E = 1.4426950408889634f;
    float scale_log2 = p.scale * LOG2E;

    for (uint k0 = 0u; k0 < kv_end; k0 += 128u) {
        uint bi = (k0 >> 7) & 1u;
        uint k_cnt = min(128u, kv_end - k0);
        auto mK = tK.slice(0, (int32_t)k0);
        auto cS = opQK.get_destination_cooperative_tensor<decltype(tQ), decltype(mK), float>();
        opQK.run(tQ, mK, cS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                smS[(uint)idx[1] * 128u + (uint)idx[0]] = (half)(cS[i] * scale_log2);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier #1: smS ready & previous opPV done with smP!

        bool full_valid = (q_rows == 32u) && (k_cnt == 128u) && (k0 + 127u <= p.start_pos + r0);
        uint any_loc = 0u;
        if (full_valid) {
            #pragma clang loop unroll(full)
            for (uint u = 0u; u < 8u; ++u) {
                uint rr = sg + (u << 2);
                uint base = rr * 128u;
                float s0 = (float)smS[base + lane];
                float s1 = (float)smS[base + lane + 32u];
                float s2 = (float)smS[base + lane + 64u];
                float s3 = (float)smS[base + lane + 96u];
                float rm = simd_max(max(max(s0, s1), max(s2, s3)));
                float mo = reg_m[u], mn = max(mo, rm);
                float alpha = (mo == -INFINITY) ? 0.0f : ((mn == mo) ? 1.0f : metal::fast::exp2(mo - mn));
                float p0 = metal::fast::exp2(s0 - mn);
                float p1 = metal::fast::exp2(s1 - mn);
                float p2 = metal::fast::exp2(s2 - mn);
                float p3 = metal::fast::exp2(s3 - mn);
                float ps = simd_sum((p0 + p1) + (p2 + p3));
                smP[base + lane]       = (bfloat)p0;
                smP[base + lane + 32u] = (bfloat)p1;
                smP[base + lane + 64u] = (bfloat)p2;
                smP[base + lane + 96u] = (bfloat)p3;
                reg_l[u] = reg_l[u] * alpha + ps;
                reg_m[u] = mn;
                if (lane == 0u) sm_alpha[rr] = alpha;
                if (alpha != 1.0f && k0 > 0u) any_loc = 1u;
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint u = 0u; u < 8u; ++u) {
                uint rr = sg + (u << 2);
                uint base = rr * 128u;
                uint qpos = p.start_pos + r0 + (rr >> 3);
                bool v0 = (rr < q_rows) && (lane        < k_cnt) && (k0 + lane        <= qpos);
                bool v1 = (rr < q_rows) && (lane + 32u  < k_cnt) && (k0 + lane + 32u  <= qpos);
                bool v2 = (rr < q_rows) && (lane + 64u  < k_cnt) && (k0 + lane + 64u  <= qpos);
                bool v3 = (rr < q_rows) && (lane + 96u  < k_cnt) && (k0 + lane + 96u  <= qpos);
                float s0 = v0 ? (float)smS[base + lane]       : -INFINITY;
                float s1 = v1 ? (float)smS[base + lane + 32u] : -INFINITY;
                float s2 = v2 ? (float)smS[base + lane + 64u] : -INFINITY;
                float s3 = v3 ? (float)smS[base + lane + 96u] : -INFINITY;
                float rm = simd_max(max(max(s0, s1), max(s2, s3)));
                float mo = reg_m[u], mn = max(mo, rm);
                float alpha = (mo == -INFINITY) ? 0.0f : ((mn == mo) ? 1.0f : metal::fast::exp2(mo - mn));
                float p0 = v0 ? metal::fast::exp2(s0 - mn) : 0.0f;
                float p1 = v1 ? metal::fast::exp2(s1 - mn) : 0.0f;
                float p2 = v2 ? metal::fast::exp2(s2 - mn) : 0.0f;
                float p3 = v3 ? metal::fast::exp2(s3 - mn) : 0.0f;
                float ps = simd_sum((p0 + p1) + (p2 + p3));
                smP[base + lane]       = (bfloat)p0;
                smP[base + lane + 32u] = (bfloat)p1;
                smP[base + lane + 64u] = (bfloat)p2;
                smP[base + lane + 96u] = (bfloat)p3;
                reg_l[u] = reg_l[u] * alpha + ps;
                reg_m[u] = mn;
                if (lane == 0u) sm_alpha[rr] = alpha;
                if (alpha != 1.0f && k0 > 0u) any_loc = 1u;
            }
        }
        if (lane == 0u) sm_any[bi][sg] = any_loc;
        threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier #2: smP & sm_alpha ready!

        if ((sm_any[bi][0] | sm_any[bi][1] | sm_any[bi][2] | sm_any[bi][3]) != 0u) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
                if (cO0.is_valid_element(i)) {
                    auto idx = cO0.get_multidimensional_index(i);
                    float a = sm_alpha[(uint)idx[1]];
                    cO0[i] *= a; cO1[i] *= a;
                }
            }
        }
        auto mV0 = tV.slice(0,   (int32_t)k0);
        auto mV1 = tV.slice(128, (int32_t)k0);
        opPV.run(tP, mV0, cO0);
        opPV.run(tP, mV1, cO1);
    }

    if (lane == 0u) {
        #pragma clang loop unroll(full)
        for (uint u = 0u; u < 8u; ++u) sm_alpha[sg + (u << 2)] = reg_l[u];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) {
            auto idx = cO0.get_multidimensional_index(i);
            uint col = (uint)idx[0], qrow = (uint)idx[1];
            uint ro_i = qrow >> 3;
            if (ro_i < rc && col < 128u) {
                uint hq = hkv * 8u + (qrow & 7u);
                float inv_l = (sm_alpha[qrow] > 0.0f) ? (1.0f / sm_alpha[qrow]) : 0.0f;
                uint64_t off0 = ((uint64_t)(r0 + ro_i) * p.q_heads + hq) * 256u + col;
                uint64_t off1 = off0 + 128u;
                out[off0] = (bfloat)(cO0[i] * inv_l * sigmoid_f32((float)gate_in[off0]));
                out[off1] = (bfloat)(cO1[i] * inv_l * sigmoid_f32((float)gate_in[off1]));
            }
        }
    }
}

// Move 37 R5: Zero-sm_kv Direct-Device GQA-Grouped BQ=64 (8 Q-heads x 8 toks) BK=64 8-SG NAX FlashPrefill D=256!
// - 8x KV cache reuse per TG (all 8 Q heads of a KV head share 1 K/V load!)
// - Contiguous per-KV-head direct-device K & V tensors (zero sm_kv copy loops!)
// - 8 SGs (256 threads -> half register pressure on cO0/cO1, 4 threads/row softmax)
// - Ping-ponged sm_any_rescale -> ONLY 2 barriers per 64-key block & zero redundant O rescales!
// - Reverse causal wave ordering (longest tiles first -> zero tail wave!)
// Grid = (2, ceil(B / 8)), TG = (256)
kernel void fa_gqa_prefill_nax_q64_gate(
    device bfloat* q_gqa           [[buffer(0)]], // [2, B * 8, 256]
    device const bfloat* gate_in   [[buffer(1)]], // [B, 16, 256]
    device bfloat* k_cache         [[buffer(2)]], // [max_slots, 2, max_ctx, 256]
    device bfloat* v_cache         [[buffer(3)]], // [max_slots, 2, max_ctx, 256]
    device bfloat* out             [[buffer(4)]], // [B, 16, 256]
    constant FaAttnParams& p       [[buffer(5)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    uint hkv = tgid.x;
    uint n_qb = (p.B + 7u) >> 3;
    if (hkv >= p.kv_heads || tgid.y >= n_qb) return;
    uint r0 = (n_qb - 1u - tgid.y) * 8u; // Longest causal tiles first!
    uint rc = min(8u, p.B - r0);
    uint q_rows = rc * 8u;
    uint kv_end = p.start_pos + r0 + rc;

    threadgroup float  smS[64 * 64]; // 16 KB
    threadgroup bfloat smP[64 * 64]; //  8 KB (disjoint from smS -> 2 barriers/iter!)
    threadgroup float  sm_m[64], sm_l[64], sm_alpha[64];
    threadgroup uint   sm_any_rescale[2];

    if (tid < 64u) { sm_m[tid] = -INFINITY; sm_l[tid] = 0.0f; }
    if (tid < 2u)  { sm_any_rescale[tid] = 0u; }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device bfloat* q_base = q_gqa + ((uint64_t)hkv * p.B + r0) * 8ull * 256ull;
    device bfloat* k_base = k_cache + ((uint64_t)hkv * p.kv_pool_tokens + (uint64_t)p.kv_base) * 256u;
    device bfloat* v_base = v_cache + ((uint64_t)hkv * p.kv_pool_tokens + (uint64_t)p.kv_base) * 256u;

    auto tQ = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(q_base, dextents<int32_t, 2>(256, (int32_t)q_rows));
    auto tK = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(k_base, dextents<int32_t, 2>(256, (int32_t)kv_end));
    auto tV = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(v_base, dextents<int32_t, 2>(256, (int32_t)kv_end));
    auto tP = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smP, extents<int32_t, 64, 64>());

    constexpr auto descQK = matmul2d_descriptor(64, 64, 256, false, true, false);
    matmul2d<descQK, execution_simdgroups<8>> opQK;
    constexpr auto descPV = matmul2d_descriptor(64, 128, 64, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descPV, execution_simdgroups<8>> opPV;

    auto cO0 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV.slice(0, 0)), float>();
    auto cO1 = opPV.get_destination_cooperative_tensor<decltype(tP), decltype(tV.slice(128, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) if (cO0.is_valid_element(i)) { cO0[i] = 0.0f; cO1[i] = 0.0f; }

    constexpr float LOG2E = 1.4426950408889634f;
    float scale_log2 = p.scale * LOG2E;

    uint qr = tid >> 2;            // 0..63
    uint col0 = (tid & 3u) * 16u;  // 0, 16, 32, 48
    uint ro = qr >> 3;             // 0..7
    uint causal_lim = p.start_pos + r0 + ro + 1u;

    for (uint k0 = 0u; k0 < kv_end; k0 += 64u) {
        uint bi = (k0 >> 6) & 1u;
        if (tid == 0u) sm_any_rescale[bi] = 0u;

        // 1. Direct-device NAX Q[64, 256] @ K[64, 256]^T -> smS[64, 64]
        auto mK = tK.slice(0, (int32_t)k0);
        auto cS = opQK.get_destination_cooperative_tensor<decltype(tQ), decltype(mK), float>();
        opQK.run(tQ, mK, cS);
        #pragma clang loop unroll(full)
        for (uint16_t i = 0; i < cS.get_capacity(); ++i) {
            if (cS.is_valid_element(i)) {
                auto idx = cS.get_multidimensional_index(i);
                smS[(uint)idx[1] * 64u + (uint)idx[0]] = cS[i] * scale_log2;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier #1: smS ready & sm_any_rescale[bi]=0 visible

        // 2. Online causal softmax over 64 keys (4 threads/row x 16 cols/thread -> smP[64, 64])
        {
            bool full_unmasked = (k0 + 64u <= p.start_pos + r0 + 1u) && (qr < q_rows);
            float vals[16];
            float m_loc = -INFINITY;
            if (full_unmasked) {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 16u; ++j) {
                    float s = smS[qr * 64u + col0 + j];
                    vals[j] = s;
                    m_loc = max(m_loc, s);
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint j = 0u; j < 16u; ++j) {
                    float s = (k0 + col0 + j < causal_lim && qr < q_rows) ? smS[qr * 64u + col0 + j] : -INFINITY;
                    vals[j] = s;
                    m_loc = max(m_loc, s);
                }
            }
            float m_blk = max(m_loc, simd_shuffle_xor(m_loc, 1));
            m_blk = max(m_blk, simd_shuffle_xor(m_blk, 2));
            float mo = sm_m[qr];
            float mn = max(mo, m_blk);
            float alpha = (mo == -INFINITY) ? 0.0f : ((mn == mo) ? 1.0f : metal::fast::exp2(mo - mn));
            float l_loc = 0.0f;
            #pragma clang loop unroll(full)
            for (uint j = 0u; j < 16u; ++j) {
                float s = vals[j];
                float pr = (s == -INFINITY) ? 0.0f : metal::fast::exp2(s - mn);
                smP[qr * 64u + col0 + j] = (bfloat)pr;
                l_loc += pr;
            }
            float l_blk = l_loc + simd_shuffle_xor(l_loc, 1);
            l_blk += simd_shuffle_xor(l_blk, 2);
            if ((tid & 3u) == 0u) {
                sm_m[qr] = mn;
                sm_l[qr] = sm_l[qr] * alpha + l_blk;
                sm_alpha[qr] = alpha;
                if (alpha != 1.0f && k0 > 0u) sm_any_rescale[bi] = 1u;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup); // Barrier #2: smP & sm_alpha ready

        if (sm_any_rescale[bi] != 0u) {
            #pragma clang loop unroll(full)
            for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
                if (cO0.is_valid_element(i)) {
                    auto idx = cO0.get_multidimensional_index(i);
                    float a = sm_alpha[(uint)idx[1]];
                    cO0[i] *= a; cO1[i] *= a;
                }
            }
        }

        // 3. Direct-device NAX P[64, 64] @ V[64, 256] -> 2x 64x128x64 ops
        auto mV0 = tV.slice(0,   (int32_t)k0);
        auto mV1 = tV.slice(128, (int32_t)k0);
        opPV.run(tP, mV0, cO0);
        opPV.run(tP, mV1, cO1);
    }

    // 4. Epilogue: normalize by 1/l[qr], multiply sigmoid(gate), write out[B, 16, 256]!
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cO0.get_capacity(); ++i) {
        if (cO0.is_valid_element(i)) {
            auto idx = cO0.get_multidimensional_index(i);
            uint col = (uint)idx[0], qrow = (uint)idx[1];
            uint ro_i = qrow >> 3;
            if (ro_i < rc && col < 128u) {
                uint hq = hkv * 8u + (qrow & 7u);
                float inv_l = (sm_l[qrow] > 0.0f) ? (1.0f / sm_l[qrow]) : 0.0f;
                uint64_t off0 = ((uint64_t)(r0 + ro_i) * p.q_heads + hq) * 256u + col;
                uint64_t off1 = off0 + 128u;
                out[off0] = (bfloat)(cO0[i] * inv_l * sigmoid_f32((float)gate_in[off0]));
                out[off1] = (bfloat)(cO1[i] * inv_l * sigmoid_f32((float)gate_in[off1]));
            }
        }
    }
}

// ============================================================================
// 6. Sparse MoE (256 Experts, Top-8, Inter=512, Shared Inter=512, MLX Q4 g64)
// ============================================================================

struct MoeRouterParams { uint32_t R, stride_router; }; // stride_router = 257

// Grid = (R), TG = (256)
// Computes: top-8 normalized routing indices & scores from router_raw[R, 257],
//           sh_gate[R] = sigmoid(router_raw[r, 256]),
//           sh_act[R, 512] = silu(sh_gu[r, 0..511]) * sh_gu[r, 512..1023]
kernel void moe_router_topk_sh_act(
    device const bfloat* router_raw [[buffer(0)]], // [R, 257]
    device const bfloat* sh_gu      [[buffer(1)]], // [R, 1024]
    device uint32_t* indices_out    [[buffer(2)]], // [R, 8]
    device bfloat* scores_out       [[buffer(3)]], // [R, 8]
    device bfloat* sh_act_out       [[buffer(4)]], // [R, 512]
    device bfloat* sh_gate_out      [[buffer(5)]], // [R]
    constant MoeRouterParams& p     [[buffer(6)]],
    uint r                          [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    if (r >= p.R) return;
    device const bfloat* rr = router_raw + (uint64_t)r * p.stride_router;
    device const bfloat* sgu = sh_gu + (uint64_t)r * 1024u;

    for (uint i = tid; i < 512u; i += 256u) {
        float g = (float)sgu[i];
        float u = (float)sgu[512u + i];
        sh_act_out[(uint64_t)r * 512u + i] = (bfloat)(silu_f32(g) * u);
    }
    if (tid == 0u) {
        sh_gate_out[r] = (bfloat)sigmoid_f32((float)rr[256u]);
    }
    // Zero-barrier register-only softmax + Top-8 on sg 0 (32 lanes x 8 experts/lane = 256)!
    if (sg == 0u) {
        float pr[8];
        float lm = -INFINITY;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            float v = (float)rr[j * 32u + lane];
            pr[j] = v;
            lm = max(lm, v);
        }
        float max_v = simd_max(lm);
        float lsum = 0.0f;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            float ex = metal::precise::exp(pr[j] - max_v);
            pr[j] = ex;
            lsum += ex;
        }
        float inv_s = 1.0f / simd_sum(lsum);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) pr[j] *= inv_s;

        uint  bidx[8];
        float bval[8];
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) {
            float bm = pr[0]; uint bi = lane;
            #pragma clang loop unroll(full)
            for (uint j = 1u; j < 8u; ++j) {
                if (pr[j] > bm) { bm = pr[j]; bi = j * 32u + lane; }
            }
            float top_v = simd_max(bm);
            uint win = simd_min((bm == top_v) ? bi : 999u);
            if ((win & 31u) == lane) pr[win >> 5] = -1.0f;
            bidx[k] = win;
            bval[k] = top_v;
        }
        if (lane < 8u) {
            float tot = (bval[0] + bval[1]) + (bval[2] + bval[3]) + (bval[4] + bval[5]) + (bval[6] + bval[7]);
            indices_out[r * 8u + lane] = bidx[lane];
            scores_out[r * 8u + lane]  = (bfloat)(bval[lane] / tot);
        }
    }
}

// 6A. B=1 Fast Fused MoE Gate + Up + SwiGLU (MLX Q4 g64)
// Grid = (8 * 128, 1, 1), TG = (128) (4 SGs -> 4 rows/TG, 512/4 = 128 tiles per expert)
struct MoeDecParams { uint32_t R, H, N, topk; };

kernel void moe_up_swiglu_mlx4_b1(
    device const bfloat* x          [[buffer(0)]],
    device const uint32_t* Wg       [[buffer(1)]],
    device const bfloat* Sg         [[buffer(2)]],
    device const bfloat* Bg         [[buffer(3)]],
    device const uint32_t* Wu       [[buffer(4)]],
    device const bfloat* Su         [[buffer(5)]],
    device const bfloat* Bu         [[buffer(6)]],
    device const uint32_t* indices  [[buffer(7)]],
    device bfloat* act_out          [[buffer(8)]],
    constant MoeDecParams& p        [[buffer(9)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint tiles_per_exp = p.N >> 3; // 64 (2 rows/SG -> 8 rows/TG)
    uint total_tiles = p.topk * tiles_per_exp;
    if (tgid >= total_tiles) return;
    uint flat = stripe_tile_id(tgid, total_tiles);
    uint slot = flat / tiles_per_exp;
    uint rb   = (flat - slot * tiles_per_exp) * 8u + sg * 2u;
    uint exp_id = indices[slot];
    uint64_t rg0 = (uint64_t)exp_id * p.N + rb, rg1 = rg0 + 1ull;
    uint kw = p.H >> 3;
    uint kg = p.H >> 6;

    device const uint32_t* wg0 = Wg + rg0 * kw, *wg1 = Wg + rg1 * kw;
    device const bfloat*   sg0 = Sg + rg0 * kg, *sg1 = Sg + rg1 * kg;
    device const bfloat*   bg0 = Bg + rg0 * kg, *bg1 = Bg + rg1 * kg;
    device const uint32_t* wu0 = Wu + rg0 * kw, *wu1 = Wu + rg1 * kw;
    device const bfloat*   su0 = Su + rg0 * kg, *su1 = Su + rg1 * kg;
    device const bfloat*   bu0 = Bu + rg0 * kg, *bu1 = Bu + rg1 * kg;

    float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
    for (uint k = lane * 16u; k < p.H; k += 512u) {
        uint g = k >> 6, ko = k >> 3;
        device const ulong2* xp = (device const ulong2*)(x + k);
        ulong2 x01 = xp[0], x23 = xp[1];
        half4 hx0 = half4(as_type<bfloat4>(x01.x)), hx1 = half4(as_type<bfloat4>(x01.y));
        half4 hx2 = half4(as_type<bfloat4>(x23.x)), hx3 = half4(as_type<bfloat4>(x23.y));
        half4 xe0 = half4(hx0.x, hx0.z, hx1.x, hx1.z), xo0 = half4(hx0.y, hx0.w, hx1.y, hx1.w);
        half4 xe1 = half4(hx2.x, hx2.z, hx3.x, hx3.z), xo1 = half4(hx2.y, hx2.w, hx3.y, hx3.w);
        half4 xs = (xe0 + xo0) + (xe1 + xo1);
        float sx = (float)(xs.x + xs.y) + (float)(xs.z + xs.w);

        uint2 qg0 = *(device const uint2*)(wg0 + ko), qg1 = *(device const uint2*)(wg1 + ko);
        uint2 qu0 = *(device const uint2*)(wu0 + ko), qu1 = *(device const uint2*)(wu1 + ko);
        ag0 = fma(((float)dot(half4(as_type<uchar4>(qg0.x & 0x0F0F0F0Fu)), xe0) + (float)dot(half4(as_type<uchar4>((qg0.x >> 4) & 0x0F0F0F0Fu)), xo0))
                + ((float)dot(half4(as_type<uchar4>(qg0.y & 0x0F0F0F0Fu)), xe1) + (float)dot(half4(as_type<uchar4>((qg0.y >> 4) & 0x0F0F0F0Fu)), xo1)), (float)sg0[g], fma(sx, (float)bg0[g], ag0));
        ag1 = fma(((float)dot(half4(as_type<uchar4>(qg1.x & 0x0F0F0F0Fu)), xe0) + (float)dot(half4(as_type<uchar4>((qg1.x >> 4) & 0x0F0F0F0Fu)), xo0))
                + ((float)dot(half4(as_type<uchar4>(qg1.y & 0x0F0F0F0Fu)), xe1) + (float)dot(half4(as_type<uchar4>((qg1.y >> 4) & 0x0F0F0F0Fu)), xo1)), (float)sg1[g], fma(sx, (float)bg1[g], ag1));
        au0 = fma(((float)dot(half4(as_type<uchar4>(qu0.x & 0x0F0F0F0Fu)), xe0) + (float)dot(half4(as_type<uchar4>((qu0.x >> 4) & 0x0F0F0F0Fu)), xo0))
                + ((float)dot(half4(as_type<uchar4>(qu0.y & 0x0F0F0F0Fu)), xe1) + (float)dot(half4(as_type<uchar4>((qu0.y >> 4) & 0x0F0F0F0Fu)), xo1)), (float)su0[g], fma(sx, (float)bu0[g], au0));
        au1 = fma(((float)dot(half4(as_type<uchar4>(qu1.x & 0x0F0F0F0Fu)), xe0) + (float)dot(half4(as_type<uchar4>((qu1.x >> 4) & 0x0F0F0F0Fu)), xo0))
                + ((float)dot(half4(as_type<uchar4>(qu1.y & 0x0F0F0F0Fu)), xe1) + (float)dot(half4(as_type<uchar4>((qu1.y >> 4) & 0x0F0F0F0Fu)), xo1)), (float)su1[g], fma(sx, (float)bu1[g], au1));
    }
    float gv0 = (float)(bfloat)simd_sum(ag0), uv0 = (float)(bfloat)simd_sum(au0);
    float gv1 = (float)(bfloat)simd_sum(ag1), uv1 = (float)(bfloat)simd_sum(au1);
    if (lane == 0u) {
        act_out[(uint64_t)slot * p.N + rb]      = (bfloat)(silu_f32(gv0) * uv0);
        act_out[(uint64_t)slot * p.N + rb + 1u] = (bfloat)(silu_f32(gv1) * uv1);
    }
}

// 6B. B=1 Fast Fused MoE Down + Shared Down + Residual Add (2 rows/SG -> 8 rows/TG, half4 2x ALU!)
// Grid = (256, 1, 1), TG = (128)
kernel void moe_dn_combine_mlx4_b1(
    device const bfloat* act        [[buffer(0)]],
    device const uint32_t* Wd       [[buffer(1)]],
    device const bfloat* Sd         [[buffer(2)]],
    device const bfloat* Bd         [[buffer(3)]],
    device const uint32_t* indices  [[buffer(4)]],
    device const bfloat* scores     [[buffer(5)]],
    device const bfloat* sh_act     [[buffer(6)]],
    device const uint32_t* Wsh      [[buffer(7)]],
    device const bfloat* Ssh        [[buffer(8)]],
    device const bfloat* Bsh        [[buffer(9)]],
    device const bfloat* sh_gate    [[buffer(10)]],
    device bfloat* h_res            [[buffer(11)]],
    constant MoeDecParams& p        [[buffer(12)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint num_tiles = p.H >> 3; // 256
    if (tgid >= num_tiles) return;
    uint h0 = stripe_tile_id(tgid, num_tiles) * 8u + sg * 2u;
    uint h1 = h0 + 1u;
    uint kw = p.N >> 3; // 64
    uint kg = p.N >> 6; // 8
    uint k = lane * 16u;
    uint g = k >> 6;

    float tot0 = 0.0f, tot1 = 0.0f;
    for (uint s = 0u; s < p.topk; ++s) {
        uint exp_id = indices[s];
        float sc_r = (float)scores[s];
        device const ulong2* xp = (device const ulong2*)(act + (uint64_t)s * p.N + k);
        ulong2 x01 = xp[0], x23 = xp[1];
        half4 hx0 = half4(as_type<bfloat4>(x01.x));
        half4 hx1 = half4(as_type<bfloat4>(x01.y));
        half4 hx2 = half4(as_type<bfloat4>(x23.x));
        half4 hx3 = half4(as_type<bfloat4>(x23.y));
        half4 xe0 = half4(hx0.x, hx0.z, hx1.x, hx1.z), xo0 = half4(hx0.y, hx0.w, hx1.y, hx1.w);
        half4 xe1 = half4(hx2.x, hx2.z, hx3.x, hx3.z), xo1 = half4(hx2.y, hx2.w, hx3.y, hx3.w);
        half4 xs = (xe0 + xo0) + (xe1 + xo1);
        float sx = (float)(xs.x + xs.y) + (float)(xs.z + xs.w);

        uint64_t r0 = (uint64_t)exp_id * p.H + h0;
        uint64_t r1 = r0 + 1ull;
        uint2 q0 = *(device const uint2*)(Wd + r0 * kw + (k >> 3));
        uint2 q1 = *(device const uint2*)(Wd + r1 * kw + (k >> 3));
        float tv0 = ((float)dot(half4(as_type<uchar4>(q0.x & 0x0F0F0F0Fu)), xe0) + (float)dot(half4(as_type<uchar4>((q0.x >> 4) & 0x0F0F0F0Fu)), xo0))
                  + ((float)dot(half4(as_type<uchar4>(q0.y & 0x0F0F0F0Fu)), xe1) + (float)dot(half4(as_type<uchar4>((q0.y >> 4) & 0x0F0F0F0Fu)), xo1));
        float tv1 = ((float)dot(half4(as_type<uchar4>(q1.x & 0x0F0F0F0Fu)), xe0) + (float)dot(half4(as_type<uchar4>((q1.x >> 4) & 0x0F0F0F0Fu)), xo0))
                  + ((float)dot(half4(as_type<uchar4>(q1.y & 0x0F0F0F0Fu)), xe1) + (float)dot(half4(as_type<uchar4>((q1.y >> 4) & 0x0F0F0F0Fu)), xo1));
        float a0 = fma(tv0, (float)Sd[r0 * kg + g], sx * (float)Bd[r0 * kg + g]);
        float a1 = fma(tv1, (float)Sd[r1 * kg + g], sx * (float)Bd[r1 * kg + g]);
        tot0 += (float)(bfloat)simd_sum(a0) * sc_r;
        tot1 += (float)(bfloat)simd_sum(a1) * sc_r;
    }

    {
        device const ulong2* xp = (device const ulong2*)(sh_act + k);
        ulong2 x01 = xp[0], x23 = xp[1];
        half4 hx0 = half4(as_type<bfloat4>(x01.x));
        half4 hx1 = half4(as_type<bfloat4>(x01.y));
        half4 hx2 = half4(as_type<bfloat4>(x23.x));
        half4 hx3 = half4(as_type<bfloat4>(x23.y));
        half4 xe0 = half4(hx0.x, hx0.z, hx1.x, hx1.z), xo0 = half4(hx0.y, hx0.w, hx1.y, hx1.w);
        half4 xe1 = half4(hx2.x, hx2.z, hx3.x, hx3.z), xo1 = half4(hx2.y, hx2.w, hx3.y, hx3.w);
        half4 xs = (xe0 + xo0) + (xe1 + xo1);
        float sx = (float)(xs.x + xs.y) + (float)(xs.z + xs.w);

        uint2 q0 = *(device const uint2*)(Wsh + (uint64_t)h0 * kw + (k >> 3));
        uint2 q1 = *(device const uint2*)(Wsh + (uint64_t)h1 * kw + (k >> 3));
        float tv0 = ((float)dot(half4(as_type<uchar4>(q0.x & 0x0F0F0F0Fu)), xe0) + (float)dot(half4(as_type<uchar4>((q0.x >> 4) & 0x0F0F0F0Fu)), xo0))
                  + ((float)dot(half4(as_type<uchar4>(q0.y & 0x0F0F0F0Fu)), xe1) + (float)dot(half4(as_type<uchar4>((q0.y >> 4) & 0x0F0F0F0Fu)), xo1));
        float tv1 = ((float)dot(half4(as_type<uchar4>(q1.x & 0x0F0F0F0Fu)), xe0) + (float)dot(half4(as_type<uchar4>((q1.x >> 4) & 0x0F0F0F0Fu)), xo0))
                  + ((float)dot(half4(as_type<uchar4>(q1.y & 0x0F0F0F0Fu)), xe1) + (float)dot(half4(as_type<uchar4>((q1.y >> 4) & 0x0F0F0F0Fu)), xo1));
        float a0 = fma(tv0, (float)Ssh[(uint64_t)h0 * kg + g], sx * (float)Bsh[(uint64_t)h0 * kg + g]);
        float a1 = fma(tv1, (float)Ssh[(uint64_t)h1 * kg + g], sx * (float)Bsh[(uint64_t)h1 * kg + g]);
        float sgv = (float)sh_gate[0];
        tot0 += (float)(bfloat)simd_sum(a0) * sgv;
        tot1 += (float)(bfloat)simd_sum(a1) * sgv;
    }

    if (lane == 0u) {
        h_res[h0] = (bfloat)((float)h_res[h0] + tot0);
        h_res[h1] = (bfloat)((float)h_res[h1] + tot1);
    }
}

// 6C. Unique-Expert Deduplicated MoE (R = 2..8 verify & c4 batching!)
struct MoeDedupBuildParams { uint32_t R, topk, up_tiles_per_u, dn_tiles_per_u; };

kernel void moe_build_dedup(
    device const uint32_t* indices  [[buffer(0)]],
    device const bfloat* scores     [[buffer(1)]],
    device uint32_t* u_exp          [[buffer(2)]],
    device uint32_t* u_cnt          [[buffer(3)]],
    device uint32_t* u_rows         [[buffer(4)]],
    device uint32_t* u_slots        [[buffer(5)]],
    device bfloat* u_scores         [[buffer(6)]],
    device uint32_t* ind_up         [[buffer(7)]],
    device uint32_t* ind_dn         [[buffer(8)]],
    device uint32_t* u_num_out      [[buffer(9)]],
    constant MoeDedupBuildParams& p [[buffer(10)]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    if (tid != 0u) return;
    uint total = p.R * p.topk;
    uint U = 0u;
    for (uint s = 0u; s < total; ++s) {
        uint e = indices[s];
        uint r = s / p.topk;
        bfloat sc = scores[s];
        uint found = U;
        for (uint u = 0u; u < U; ++u) {
            if (u_exp[u] == e) { found = u; break; }
        }
        if (found == U) {
            u_exp[U] = e; u_cnt[U] = 1u;
            u_rows[U * 32u] = r; u_slots[U * 32u] = s; u_scores[U * 32u] = sc;
            U++;
        } else {
            uint c = u_cnt[found];
            u_rows[found * 32u + c] = r;
            u_slots[found * 32u + c] = s;
            u_scores[found * 32u + c] = sc;
            u_cnt[found] = c + 1u;
        }
    }
    u_num_out[0] = U;
    ind_up[0] = U * p.up_tiles_per_u; ind_up[1] = 1u; ind_up[2] = 1u;
    ind_dn[0] = U * p.dn_tiles_per_u; ind_dn[1] = 1u; ind_dn[2] = 1u;
}

// FUSED 8-SG Parallel Register-Only Router Softmax + Top-8 + Shared SwiGLU + O(1) Dedup for B=2..16!
// Cuts TG barriers from 256 -> 1 per layer (15x faster)! Grid=(1), TG=(256)
struct MoeRouterDedupParams { uint32_t R, stride_router, topk, up_tiles_per_u, dn_tiles_per_u; };

kernel void moe_router_and_dedup(
    device const bfloat* router_raw [[buffer(0)]], // [R, 257]
    device const bfloat* sh_gu      [[buffer(1)]], // [R, 1024]
    device bfloat* sh_act_out       [[buffer(2)]], // [R, 512]
    device bfloat* sh_gate_out      [[buffer(3)]], // [R]
    device uint32_t* u_exp          [[buffer(4)]],
    device uint32_t* u_cnt          [[buffer(5)]],
    device uint32_t* u_rows         [[buffer(6)]],
    device uint32_t* u_slots        [[buffer(7)]],
    device bfloat* u_scores         [[buffer(8)]],
    device uint32_t* ind_up         [[buffer(9)]],
    device uint32_t* ind_dn         [[buffer(10)]],
    device uint32_t* u_num_out      [[buffer(11)]],
    constant MoeRouterDedupParams& p [[buffer(12)]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    threadgroup uint        sm_idx[32][8];
    threadgroup bfloat      sm_sc[32][8];
    threadgroup atomic_uint exp_cnt[256];
    threadgroup uint        sm_slot_pos[256];
    threadgroup uint        sm_sg_tot[8];
    threadgroup uint        sm_exp_to_u[256];

    atomic_store_explicit(&exp_cnt[tid], 0u, memory_order_relaxed);
    if (tid < p.R) {
        sh_gate_out[tid] = (bfloat)sigmoid_f32((float)router_raw[(uint64_t)tid * p.stride_router + 256u]);
    }
    uint sh_tot = p.R * 512u;
    for (uint idx = tid; idx < sh_tot; idx += 256u) {
        uint r = idx >> 9;
        uint c = idx & 511u;
        device const bfloat* sgu = sh_gu + (uint64_t)r * 1024u;
        sh_act_out[idx] = (bfloat)(silu_f32((float)sgu[c]) * (float)sgu[512u + c]);
    }

    // 1. ALL tokens (up to 8 simultaneously) run zero-barrier register-only Softmax + Top-8!
    for (uint r = sg; r < p.R; r += 8u) {
        device const bfloat* rr = router_raw + (uint64_t)r * p.stride_router;
        float pr[8];
        float lm = -INFINITY;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            float v = (float)rr[j * 32u + lane];
            pr[j] = v;
            lm = max(lm, v);
        }
        float max_v = simd_max(lm);
        float lsum = 0.0f;
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) {
            float ex = metal::precise::exp(pr[j] - max_v);
            pr[j] = ex;
            lsum += ex;
        }
        float inv_s = 1.0f / simd_sum(lsum);
        #pragma clang loop unroll(full)
        for (uint j = 0u; j < 8u; ++j) pr[j] *= inv_s;

        uint  bidx[8];
        float bval[8];
        #pragma clang loop unroll(full)
        for (uint k = 0u; k < 8u; ++k) {
            float bm = pr[0]; uint bi = lane;
            #pragma clang loop unroll(full)
            for (uint j = 1u; j < 8u; ++j) {
                if (pr[j] > bm) { bm = pr[j]; bi = j * 32u + lane; }
            }
            float top_v = simd_max(bm);
            uint win = simd_min((bm == top_v) ? bi : 999u);
            if ((win & 31u) == lane) pr[win >> 5] = -1.0f;
            bidx[k] = win;
            bval[k] = top_v;
        }
        if (lane < 8u) {
            float tot = (bval[0] + bval[1]) + (bval[2] + bval[3]) + (bval[4] + bval[5]) + (bval[6] + bval[7]);
            sm_idx[r][lane] = bidx[lane];
            sm_sc[r][lane]  = (bfloat)(bval[lane] / tot);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 2. Parallel histogram of all R*8 slots (zero serial loops!)
    uint tot_slots = p.R * 8u;
    if (tid < tot_slots) {
        uint e = sm_idx[tid >> 3][tid & 7u];
        sm_slot_pos[tid] = atomic_fetch_add_explicit(&exp_cnt[e], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. 256-thread parallel stream compaction (ascending expert IDs -> better DRAM/SLC locality!)
    uint c = atomic_load_explicit(&exp_cnt[tid], memory_order_relaxed);
    uint has = (c > 0u) ? 1u : 0u;
    uint sg_off = simd_prefix_exclusive_sum(has);
    uint sg_sum = simd_sum(has);
    if (lane == 0u) sm_sg_tot[sg] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint base = 0u;
    for (uint i = 0u; i < sg; ++i) base += sm_sg_tot[i];
    uint u = base + sg_off;
    if (has) {
        sm_exp_to_u[tid] = u;
        u_exp[u] = tid;
        u_cnt[u] = c;
    }
    if (tid == 255u) {
        uint U = u + has;
        u_num_out[0] = U;
        ind_up[0] = U * p.up_tiles_per_u; ind_up[1] = 1u; ind_up[2] = 1u;
        ind_dn[0] = U * p.dn_tiles_per_u; ind_dn[1] = 1u; ind_dn[2] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. Parallel scatter of all R*8 slots to device memory in 1 burst!
    if (tid < tot_slots) {
        uint r = tid >> 3, k = tid & 7u;
        uint e = sm_idx[r][k];
        uint dst = sm_exp_to_u[e] * 32u + sm_slot_pos[tid];
        u_rows[dst]   = r;
        u_slots[dst]  = tid;
        u_scores[dst] = sm_sc[r][k];
    }
}

template <uint NC>
inline void moe_up_dedup_nc(
    device const bfloat* x,
    device const uint32_t* wg, device const bfloat* sg_p, device const bfloat* bg_p,
    device const uint32_t* wu, device const bfloat* su_p, device const bfloat* bu_p,
    device const uint32_t* u_rows, device const uint32_t* u_slots,
    device bfloat* act_out, uint u, uint row, constant MoeDecParams& p, uint lane
) {
    uint rows_l[NC], slots_l[NC];
    float ag[NC], au[NC];
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < NC; ++c) {
        rows_l[c] = u_rows[u * 32u + c];
        slots_l[c] = u_slots[u * 32u + c];
        ag[c] = 0.0f; au[c] = 0.0f;
    }
    for (uint k = lane * 16u; k < p.H; k += 512u) {
        uint g = k >> 6;
        float gsc = (float)sg_p[g], gbi = (float)bg_p[g];
        float usc = (float)su_p[g], ubi = (float)bu_p[g];
        uint2 qg = *(device const uint2*)(wg + (k >> 3));
        uint2 qu = *(device const uint2*)(wu + (k >> 3));
        half4 hge0 = half4(as_type<uchar4>(qg.x & 0x0F0F0F0Fu)), hgo0 = half4(as_type<uchar4>((qg.x >> 4) & 0x0F0F0F0Fu));
        half4 hge1 = half4(as_type<uchar4>(qg.y & 0x0F0F0F0Fu)), hgo1 = half4(as_type<uchar4>((qg.y >> 4) & 0x0F0F0F0Fu));
        half4 hue0 = half4(as_type<uchar4>(qu.x & 0x0F0F0F0Fu)), huo0 = half4(as_type<uchar4>((qu.x >> 4) & 0x0F0F0F0Fu));
        half4 hue1 = half4(as_type<uchar4>(qu.y & 0x0F0F0F0Fu)), huo1 = half4(as_type<uchar4>((qu.y >> 4) & 0x0F0F0F0Fu));
        #pragma clang loop unroll(full)
        for (uint c = 0u; c < NC; ++c) {
            device const ulong2* xp = (device const ulong2*)(x + (uint64_t)rows_l[c] * p.H + k);
            ulong2 x01 = xp[0], x23 = xp[1];
            half4 hx0 = half4(as_type<bfloat4>(x01.x));
            half4 hx1 = half4(as_type<bfloat4>(x01.y));
            half4 hx2 = half4(as_type<bfloat4>(x23.x));
            half4 hx3 = half4(as_type<bfloat4>(x23.y));
            half4 xe0 = half4(hx0.x, hx0.z, hx1.x, hx1.z), xo0 = half4(hx0.y, hx0.w, hx1.y, hx1.w);
            half4 xe1 = half4(hx2.x, hx2.z, hx3.x, hx3.z), xo1 = half4(hx2.y, hx2.w, hx3.y, hx3.w);
            half4 xs = (xe0 + xo0) + (xe1 + xo1);
            float sx = (float)(xs.x + xs.y) + (float)(xs.z + xs.w);
            float tg = ((float)dot(hge0, xe0) + (float)dot(hgo0, xo0)) + ((float)dot(hge1, xe1) + (float)dot(hgo1, xo1));
            float tu = ((float)dot(hue0, xe0) + (float)dot(huo0, xo0)) + ((float)dot(hue1, xe1) + (float)dot(huo1, xo1));
            ag[c] = fma(tg, gsc, fma(sx, gbi, ag[c]));
            au[c] = fma(tu, usc, fma(sx, ubi, au[c]));
        }
    }
    #pragma clang loop unroll(full)
    for (uint c = 0u; c < NC; ++c) {
        float gv = (float)(bfloat)simd_sum(ag[c]);
        float uv = (float)(bfloat)simd_sum(au[c]);
        if (lane == 0u) act_out[(uint64_t)slots_l[c] * p.N + row] = (bfloat)(silu_f32(gv) * uv);
    }
}

kernel void moe_up_swiglu_mlx4_dedup(
    device const bfloat* x          [[buffer(0)]],
    device const uint32_t* Wg       [[buffer(1)]],
    device const bfloat* Sg         [[buffer(2)]],
    device const bfloat* Bg         [[buffer(3)]],
    device const uint32_t* Wu       [[buffer(4)]],
    device const bfloat* Su         [[buffer(5)]],
    device const bfloat* Bu         [[buffer(6)]],
    device const uint32_t* u_exp    [[buffer(7)]],
    device const uint32_t* u_cnt    [[buffer(8)]],
    device const uint32_t* u_rows   [[buffer(9)]],
    device const uint32_t* u_slots  [[buffer(10)]],
    device const uint32_t* u_num    [[buffer(11)]],
    device bfloat* act_out          [[buffer(12)]],
    constant MoeDecParams& p        [[buffer(13)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint U = u_num[0];
    uint tiles_per_u = p.N >> 3;
    uint total_tiles = U * tiles_per_u;
    if (tgid >= total_tiles) return;
    uint flat = stripe_tile_id(tgid, total_tiles);
    uint u = flat / tiles_per_u;
    uint rb = (flat - u * tiles_per_u) * 8u + sg * 2u;
    uint exp_id = u_exp[u];
    uint cnt = u_cnt[u];
    uint kw = p.H >> 3;
    uint kg = p.H >> 6;

    if (cnt == 1u) {
        uint r_tok = u_rows[u * 32u];
        uint slot = u_slots[u * 32u];
        uint64_t rg0 = (uint64_t)exp_id * p.N + rb, rg1 = rg0 + 1ull;
        device const uint32_t* wg0 = Wg + rg0 * kw, *wg1 = Wg + rg1 * kw;
        device const uint32_t* wu0 = Wu + rg0 * kw, *wu1 = Wu + rg1 * kw;
        device const bfloat* sg0 = Sg + rg0 * kg, *bg0 = Bg + rg0 * kg, *sg1 = Sg + rg1 * kg, *bg1 = Bg + rg1 * kg;
        device const bfloat* su0 = Su + rg0 * kg, *bu0 = Bu + rg0 * kg, *su1 = Su + rg1 * kg, *bu1 = Bu + rg1 * kg;
        float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
        for (uint k = lane * 16u; k < p.H; k += 512u) {
            uint g = k >> 6, ko = k >> 3;
            device const ulong2* xp = (device const ulong2*)(x + (uint64_t)r_tok * p.H + k);
            ulong2 x01 = xp[0], x23 = xp[1];
            half4 hx0 = half4(as_type<bfloat4>(x01.x)), hx1 = half4(as_type<bfloat4>(x01.y));
            half4 hx2 = half4(as_type<bfloat4>(x23.x)), hx3 = half4(as_type<bfloat4>(x23.y));
            half4 xe0 = half4(hx0.x, hx0.z, hx1.x, hx1.z), xo0 = half4(hx0.y, hx0.w, hx1.y, hx1.w);
            half4 xe1 = half4(hx2.x, hx2.z, hx3.x, hx3.z), xo1 = half4(hx2.y, hx2.w, hx3.y, hx3.w);
            half4 xs = (xe0 + xo0) + (xe1 + xo1);
            float sx = (float)(xs.x + xs.y) + (float)(xs.z + xs.w);
            uint2 qg0 = *(device const uint2*)(wg0 + ko), qg1 = *(device const uint2*)(wg1 + ko);
            uint2 qu0 = *(device const uint2*)(wu0 + ko), qu1 = *(device const uint2*)(wu1 + ko);
            ag0 = fma(((float)dot(half4(as_type<uchar4>(qg0.x & 0x0F0F0F0Fu)), xe0) + (float)dot(half4(as_type<uchar4>((qg0.x >> 4) & 0x0F0F0F0Fu)), xo0))
                    + ((float)dot(half4(as_type<uchar4>(qg0.y & 0x0F0F0F0Fu)), xe1) + (float)dot(half4(as_type<uchar4>((qg0.y >> 4) & 0x0F0F0F0Fu)), xo1)), (float)sg0[g], fma(sx, (float)bg0[g], ag0));
            ag1 = fma(((float)dot(half4(as_type<uchar4>(qg1.x & 0x0F0F0F0Fu)), xe0) + (float)dot(half4(as_type<uchar4>((qg1.x >> 4) & 0x0F0F0F0Fu)), xo0))
                    + ((float)dot(half4(as_type<uchar4>(qg1.y & 0x0F0F0F0Fu)), xe1) + (float)dot(half4(as_type<uchar4>((qg1.y >> 4) & 0x0F0F0F0Fu)), xo1)), (float)sg1[g], fma(sx, (float)bg1[g], ag1));
            au0 = fma(((float)dot(half4(as_type<uchar4>(qu0.x & 0x0F0F0F0Fu)), xe0) + (float)dot(half4(as_type<uchar4>((qu0.x >> 4) & 0x0F0F0F0Fu)), xo0))
                    + ((float)dot(half4(as_type<uchar4>(qu0.y & 0x0F0F0F0Fu)), xe1) + (float)dot(half4(as_type<uchar4>((qu0.y >> 4) & 0x0F0F0F0Fu)), xo1)), (float)su0[g], fma(sx, (float)bu0[g], au0));
            au1 = fma(((float)dot(half4(as_type<uchar4>(qu1.x & 0x0F0F0F0Fu)), xe0) + (float)dot(half4(as_type<uchar4>((qu1.x >> 4) & 0x0F0F0F0Fu)), xo0))
                    + ((float)dot(half4(as_type<uchar4>(qu1.y & 0x0F0F0F0Fu)), xe1) + (float)dot(half4(as_type<uchar4>((qu1.y >> 4) & 0x0F0F0F0Fu)), xo1)), (float)su1[g], fma(sx, (float)bu1[g], au1));
        }
        float gv0 = (float)(bfloat)simd_sum(ag0), uv0 = (float)(bfloat)simd_sum(au0);
        float gv1 = (float)(bfloat)simd_sum(ag1), uv1 = (float)(bfloat)simd_sum(au1);
        if (lane == 0u) {
            act_out[(uint64_t)slot * p.N + rb]      = (bfloat)(silu_f32(gv0) * uv0);
            act_out[(uint64_t)slot * p.N + rb + 1u] = (bfloat)(silu_f32(gv1) * uv1);
        }
        return;
    }

    for (uint rr = 0u; rr < 2u; ++rr) {
        uint row = rb + rr;
        uint64_t r_glob = (uint64_t)exp_id * p.N + row;
        device const uint32_t* wg = Wg + r_glob * kw;
        device const bfloat*   sg_p = Sg + r_glob * kg;
        device const bfloat*   bg_p = Bg + r_glob * kg;
        device const uint32_t* wu = Wu + r_glob * kw;
        device const bfloat*   su_p = Su + r_glob * kg;
        device const bfloat*   bu_p = Bu + r_glob * kg;

        switch (cnt) {
            case 2u: moe_up_dedup_nc<2u>(x, wg, sg_p, bg_p, wu, su_p, bu_p, u_rows, u_slots, act_out, u, row, p, lane); break;
            case 3u: moe_up_dedup_nc<3u>(x, wg, sg_p, bg_p, wu, su_p, bu_p, u_rows, u_slots, act_out, u, row, p, lane); break;
            case 4u: moe_up_dedup_nc<4u>(x, wg, sg_p, bg_p, wu, su_p, bu_p, u_rows, u_slots, act_out, u, row, p, lane); break;
            case 5u: moe_up_dedup_nc<5u>(x, wg, sg_p, bg_p, wu, su_p, bu_p, u_rows, u_slots, act_out, u, row, p, lane); break;
            case 6u: moe_up_dedup_nc<6u>(x, wg, sg_p, bg_p, wu, su_p, bu_p, u_rows, u_slots, act_out, u, row, p, lane); break;
            case 7u: moe_up_dedup_nc<7u>(x, wg, sg_p, bg_p, wu, su_p, bu_p, u_rows, u_slots, act_out, u, row, p, lane); break;
            case 8u: moe_up_dedup_nc<8u>(x, wg, sg_p, bg_p, wu, su_p, bu_p, u_rows, u_slots, act_out, u, row, p, lane); break;
            default: {
                for (uint c0 = 0u; c0 < cnt; c0 += 8u) {
                    uint cn = min(8u, cnt - c0);
                    float ag[8], au[8];
                    uint rows_l[8], slots_l[8];
                    for (uint c = 0u; c < cn; ++c) {
                        rows_l[c] = u_rows[u * 32u + c0 + c];
                        slots_l[c] = u_slots[u * 32u + c0 + c];
                        ag[c] = 0.0f; au[c] = 0.0f;
                    }
                    for (uint k = lane * 16u; k < p.H; k += 512u) {
                        uint g = k >> 6;
                        float gsc = (float)sg_p[g], gbi = (float)bg_p[g];
                        float usc = (float)su_p[g], ubi = (float)bu_p[g];
                        uint2 qg = *(device const uint2*)(wg + (k >> 3));
                        uint2 qu = *(device const uint2*)(wu + (k >> 3));
                        half4 hge0 = half4(as_type<uchar4>(qg.x & 0x0F0F0F0Fu)), hgo0 = half4(as_type<uchar4>((qg.x >> 4) & 0x0F0F0F0Fu));
                        half4 hge1 = half4(as_type<uchar4>(qg.y & 0x0F0F0F0Fu)), hgo1 = half4(as_type<uchar4>((qg.y >> 4) & 0x0F0F0F0Fu));
                        half4 hue0 = half4(as_type<uchar4>(qu.x & 0x0F0F0F0Fu)), huo0 = half4(as_type<uchar4>((qu.x >> 4) & 0x0F0F0F0Fu));
                        half4 hue1 = half4(as_type<uchar4>(qu.y & 0x0F0F0F0Fu)), huo1 = half4(as_type<uchar4>((qu.y >> 4) & 0x0F0F0F0Fu));
                        for (uint c = 0u; c < cn; ++c) {
                            device const ulong2* xp = (device const ulong2*)(x + (uint64_t)rows_l[c] * p.H + k);
                            ulong2 x01 = xp[0], x23 = xp[1];
                            half4 hx0 = half4(as_type<bfloat4>(x01.x));
                            half4 hx1 = half4(as_type<bfloat4>(x01.y));
                            half4 hx2 = half4(as_type<bfloat4>(x23.x));
                            half4 hx3 = half4(as_type<bfloat4>(x23.y));
                            half4 xe0 = half4(hx0.x, hx0.z, hx1.x, hx1.z), xo0 = half4(hx0.y, hx0.w, hx1.y, hx1.w);
                            half4 xe1 = half4(hx2.x, hx2.z, hx3.x, hx3.z), xo1 = half4(hx2.y, hx2.w, hx3.y, hx3.w);
                            half4 xs = (xe0 + xo0) + (xe1 + xo1);
                            float sx = (float)(xs.x + xs.y) + (float)(xs.z + xs.w);
                            float tg = ((float)dot(hge0, xe0) + (float)dot(hgo0, xo0)) + ((float)dot(hge1, xe1) + (float)dot(hgo1, xo1));
                            float tu = ((float)dot(hue0, xe0) + (float)dot(huo0, xo0)) + ((float)dot(hue1, xe1) + (float)dot(huo1, xo1));
                            ag[c] = fma(tg, gsc, fma(sx, gbi, ag[c]));
                            au[c] = fma(tu, usc, fma(sx, ubi, au[c]));
                        }
                    }
                    for (uint c = 0u; c < cn; ++c) {
                        float gv = (float)(bfloat)simd_sum(ag[c]);
                        float uv = (float)(bfloat)simd_sum(au[c]);
                        if (lane == 0u) act_out[(uint64_t)slots_l[c] * p.N + row] = (bfloat)(silu_f32(gv) * uv);
                    }
                }
                break;
            }
        }
    }
}

// Dispatched indirectly: grid = (U * 128), TG = (128), 4 rows/SG (16 rows/TG -> 4x act reuse + half TGs!)
kernel void moe_dn_mlx4_dedup(
    device const bfloat* act        [[buffer(0)]],
    device const uint32_t* Wd       [[buffer(1)]],
    device const bfloat* Sd         [[buffer(2)]],
    device const bfloat* Bd         [[buffer(3)]],
    device const uint32_t* u_exp    [[buffer(4)]],
    device const uint32_t* u_cnt    [[buffer(5)]],
    device const uint32_t* u_slots  [[buffer(6)]],
    device const bfloat* u_scores   [[buffer(7)]],
    device const uint32_t* u_num    [[buffer(8)]],
    device float* y_slot_out        [[buffer(9)]], // [R, 2048, 8] FP32 contiguous per (r,h)!
    constant MoeDecParams& p        [[buffer(10)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint U = u_num[0];
    uint tiles_per_u = p.H >> 4; // 128
    uint total_tiles = U * tiles_per_u;
    if (tgid >= total_tiles) return;
    uint flat = stripe_tile_id(tgid, total_tiles);
    uint u = flat / tiles_per_u;
    uint hb = (flat - u * tiles_per_u) * 16u + sg * 4u;
    uint exp_id = u_exp[u];
    uint cnt = u_cnt[u];
    uint64_t rg0 = (uint64_t)exp_id * p.H + hb;
    uint kw = p.N >> 3;
    uint kg = p.N >> 6;
    uint k = lane * 16u;
    uint g = k >> 6;
    uint ko = k >> 3;

    float sc0 = (float)Sd[(rg0 + 0ull) * kg + g], bi0 = (float)Bd[(rg0 + 0ull) * kg + g];
    float sc1 = (float)Sd[(rg0 + 1ull) * kg + g], bi1 = (float)Bd[(rg0 + 1ull) * kg + g];
    float sc2 = (float)Sd[(rg0 + 2ull) * kg + g], bi2 = (float)Bd[(rg0 + 2ull) * kg + g];
    float sc3 = (float)Sd[(rg0 + 3ull) * kg + g], bi3 = (float)Bd[(rg0 + 3ull) * kg + g];
    uint2 q0 = *(device const uint2*)(Wd + (rg0 + 0ull) * kw + ko);
    uint2 q1 = *(device const uint2*)(Wd + (rg0 + 1ull) * kw + ko);
    uint2 q2 = *(device const uint2*)(Wd + (rg0 + 2ull) * kw + ko);
    uint2 q3 = *(device const uint2*)(Wd + (rg0 + 3ull) * kw + ko);

    // Move 37 R3: Unpack-Once hoist outside cnt loop (zero redundant unpacks for cnt=2..32!)
    half4 w0e0 = half4(as_type<uchar4>(q0.x & 0x0F0F0F0Fu)), w0o0 = half4(as_type<uchar4>((q0.x >> 4) & 0x0F0F0F0Fu));
    half4 w0e1 = half4(as_type<uchar4>(q0.y & 0x0F0F0F0Fu)), w0o1 = half4(as_type<uchar4>((q0.y >> 4) & 0x0F0F0F0Fu));
    half4 w1e0 = half4(as_type<uchar4>(q1.x & 0x0F0F0F0Fu)), w1o0 = half4(as_type<uchar4>((q1.x >> 4) & 0x0F0F0F0Fu));
    half4 w1e1 = half4(as_type<uchar4>(q1.y & 0x0F0F0F0Fu)), w1o1 = half4(as_type<uchar4>((q1.y >> 4) & 0x0F0F0F0Fu));
    half4 w2e0 = half4(as_type<uchar4>(q2.x & 0x0F0F0F0Fu)), w2o0 = half4(as_type<uchar4>((q2.x >> 4) & 0x0F0F0F0Fu));
    half4 w2e1 = half4(as_type<uchar4>(q2.y & 0x0F0F0F0Fu)), w2o1 = half4(as_type<uchar4>((q2.y >> 4) & 0x0F0F0F0Fu));
    half4 w3e0 = half4(as_type<uchar4>(q3.x & 0x0F0F0F0Fu)), w3o0 = half4(as_type<uchar4>((q3.x >> 4) & 0x0F0F0F0Fu));
    half4 w3e1 = half4(as_type<uchar4>(q3.y & 0x0F0F0F0Fu)), w3o1 = half4(as_type<uchar4>((q3.y >> 4) & 0x0F0F0F0Fu));

    for (uint c = 0u; c < cnt; ++c) {
        uint sl = u_slots[u * 32u + c];
        float scr = (float)u_scores[u * 32u + c];
        device const ulong2* xp = (device const ulong2*)(act + (uint64_t)sl * p.N + k);
        ulong2 x01 = xp[0], x23 = xp[1];
        half4 hx0 = half4(as_type<bfloat4>(x01.x)), hx1 = half4(as_type<bfloat4>(x01.y));
        half4 hx2 = half4(as_type<bfloat4>(x23.x)), hx3 = half4(as_type<bfloat4>(x23.y));
        half4 xe0 = half4(hx0.x, hx0.z, hx1.x, hx1.z), xo0 = half4(hx0.y, hx0.w, hx1.y, hx1.w);
        half4 xe1 = half4(hx2.x, hx2.z, hx3.x, hx3.z), xo1 = half4(hx2.y, hx2.w, hx3.y, hx3.w);
        half4 xs = (xe0 + xo0) + (xe1 + xo1);
        float sx = (float)(xs.x + xs.y) + (float)(xs.z + xs.w);
        float tv0 = ((float)dot(w0e0, xe0) + (float)dot(w0o0, xo0)) + ((float)dot(w0e1, xe1) + (float)dot(w0o1, xo1));
        float tv1 = ((float)dot(w1e0, xe0) + (float)dot(w1o0, xo0)) + ((float)dot(w1e1, xe1) + (float)dot(w1o1, xo1));
        float tv2 = ((float)dot(w2e0, xe0) + (float)dot(w2o0, xo0)) + ((float)dot(w2e1, xe1) + (float)dot(w2o1, xo1));
        float tv3 = ((float)dot(w3e0, xe0) + (float)dot(w3o0, xo0)) + ((float)dot(w3e1, xe1) + (float)dot(w3o1, xo1));
        float sv0 = (float)(bfloat)simd_sum(fma(tv0, sc0, sx * bi0));
        float sv1 = (float)(bfloat)simd_sum(fma(tv1, sc1, sx * bi1));
        float sv2 = (float)(bfloat)simd_sum(fma(tv2, sc2, sx * bi2));
        float sv3 = (float)(bfloat)simd_sum(fma(tv3, sc3, sx * bi3));
        if (lane == 0u) {
            uint r_tok = sl >> 3;
            uint k_sl  = sl & 7u;
            uint64_t base = ((uint64_t)r_tok * p.H + hb) * 8u + k_sl;
            y_slot_out[base +  0u] = sv0 * scr;
            y_slot_out[base +  8u] = sv1 * scr;
            y_slot_out[base + 16u] = sv2 * scr;
            y_slot_out[base + 24u] = sv3 * scr;
        }
    }
}

// Shared expert down (2 rows/SG -> 8 rows/TG, grid=256) + FP32 routed sum (contiguous float4x2!) + in-place residual add
kernel void moe_combine_shared_mlx4(
    device const float* y_slot      [[buffer(0)]], // [R, 2048, 8] FP32 contiguous per (r,h)!
    device const bfloat* sh_act     [[buffer(1)]],
    device const uint32_t* Wsh      [[buffer(2)]],
    device const bfloat* Ssh        [[buffer(3)]],
    device const bfloat* Bsh        [[buffer(4)]],
    device const bfloat* sh_gate    [[buffer(5)]],
    device bfloat* h_res            [[buffer(6)]],
    constant MoeDecParams& p        [[buffer(7)]],
    uint2 tgid                      [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint num_tiles = p.H >> 3; // 256
    uint r_start = tgid.y * 8u;
    if (tgid.x >= num_tiles || r_start >= p.R) return;
    uint r_end = min(r_start + 8u, p.R);
    uint h0 = stripe_tile_id(tgid.x, num_tiles) * 8u + sg * 2u;
    uint h1 = h0 + 1u;
    uint kw = p.N >> 3;
    uint kg = p.N >> 6;
    uint k = lane * 16u;
    uint g = k >> 6;
    uint ko = k >> 3;

    float sc0 = (float)Ssh[(uint64_t)h0 * kg + g], bi0 = (float)Bsh[(uint64_t)h0 * kg + g];
    float sc1 = (float)Ssh[(uint64_t)h1 * kg + g], bi1 = (float)Bsh[(uint64_t)h1 * kg + g];
    uint2 q0 = *(device const uint2*)(Wsh + (uint64_t)h0 * kw + ko);
    uint2 q1 = *(device const uint2*)(Wsh + (uint64_t)h1 * kw + ko);
    half4 we0a = half4(as_type<uchar4>(q0.x & 0x0F0F0F0Fu)), wo0a = half4(as_type<uchar4>((q0.x >> 4) & 0x0F0F0F0Fu));
    half4 we0b = half4(as_type<uchar4>(q0.y & 0x0F0F0F0Fu)), wo0b = half4(as_type<uchar4>((q0.y >> 4) & 0x0F0F0F0Fu));
    half4 we1a = half4(as_type<uchar4>(q1.x & 0x0F0F0F0Fu)), wo1a = half4(as_type<uchar4>((q1.x >> 4) & 0x0F0F0F0Fu));
    half4 we1b = half4(as_type<uchar4>(q1.y & 0x0F0F0F0Fu)), wo1b = half4(as_type<uchar4>((q1.y >> 4) & 0x0F0F0F0Fu));

    for (uint r = r_start; r < r_end; ++r) {
        device const ulong2* xp = (device const ulong2*)(sh_act + (uint64_t)r * p.N + k);
        ulong2 x01 = xp[0], x23 = xp[1];
        half4 hx0 = half4(as_type<bfloat4>(x01.x)), hx1 = half4(as_type<bfloat4>(x01.y));
        half4 hx2 = half4(as_type<bfloat4>(x23.x)), hx3 = half4(as_type<bfloat4>(x23.y));
        half4 xe0 = half4(hx0.x, hx0.z, hx1.x, hx1.z), xo0 = half4(hx0.y, hx0.w, hx1.y, hx1.w);
        half4 xe1 = half4(hx2.x, hx2.z, hx3.x, hx3.z), xo1 = half4(hx2.y, hx2.w, hx3.y, hx3.w);
        half4 xs = (xe0 + xo0) + (xe1 + xo1);
        float sx = (float)(xs.x + xs.y) + (float)(xs.z + xs.w);
        float tv0 = ((float)dot(we0a, xe0) + (float)dot(wo0a, xo0)) + ((float)dot(we0b, xe1) + (float)dot(wo0b, xo1));
        float tv1 = ((float)dot(we1a, xe0) + (float)dot(wo1a, xo0)) + ((float)dot(we1b, xe1) + (float)dot(wo1b, xo1));
        float s0 = (float)(bfloat)simd_sum(fma(tv0, sc0, sx * bi0));
        float s1 = (float)(bfloat)simd_sum(fma(tv1, sc1, sx * bi1));
        if (lane == 0u) {
            float sgv = (float)sh_gate[r];
            uint64_t idx0 = (uint64_t)r * p.H + h0;
            device const float4* yp0 = (device const float4*)(y_slot + idx0 * 8u);
            float4 ys0 = yp0[0] + yp0[1];
            float4 ys1 = yp0[2] + yp0[3];
            h_res[idx0]      = (bfloat)((float)h_res[idx0]      + s0 * sgv + ((ys0.x + ys0.y) + (ys0.z + ys0.w)));
            h_res[idx0 + 1u] = (bfloat)((float)h_res[idx0 + 1u] + s1 * sgv + ((ys1.x + ys1.y) + (ys1.z + ys1.w)));
        }
    }
}

// 6D. Grouped Metal 4.1 NAX MoE Prefill (On-The-Fly Q4 g64 -> BF16 NAX!)
struct MoePfSortParams { uint32_t R, topk; };

kernel void moe_pf_sort(
    device const uint32_t* indices  [[buffer(0)]],
    device uint32_t* sorted_tok     [[buffer(1)]],
    device uint32_t* sorted_slot    [[buffer(2)]], // Move 37 R5: sorted_slot[dst] = orig slot (tok*8+k) for contiguous combine!
    device uint32_t* tile_exp       [[buffer(3)]], // [0..1023]=BM128 shared by both up & dn!
    device uint32_t* tile_m0        [[buffer(4)]],
    device uint32_t* tile_mc        [[buffer(5)]],
    device uint32_t* ind_up         [[buffer(6)]],
    device uint32_t* ind_dn         [[buffer(7)]],
    constant MoePfSortParams& p     [[buffer(8)]],
    uint tid                        [[thread_index_in_threadgroup]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    threadgroup atomic_uint cnt[256];
    threadgroup uint off[256];
    threadgroup uint t128_off[256];
    threadgroup uint sg_sum_m[8], sg_sum_128[8];

    atomic_store_explicit(&cnt[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total = p.R * p.topk;
    for (uint i = tid; i < total; i += 256u) {
        atomic_fetch_add_explicit(&cnt[indices[i]], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel 256-thread SIMD prefix sum (0 serial 256-iter loops!)
    uint my_c = atomic_load_explicit(&cnt[tid], memory_order_relaxed);
    uint my_n128 = (my_c + 127u) >> 7;
    uint pref_m = simd_prefix_exclusive_sum(my_c);
    uint pref_128 = simd_prefix_exclusive_sum(my_n128);
    if (lane == 31u) {
        sg_sum_m[sg] = pref_m + my_c;
        sg_sum_128[sg] = pref_128 + my_n128;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        uint sm = (lane < 8u) ? sg_sum_m[lane] : 0u;
        uint s1 = (lane < 8u) ? sg_sum_128[lane] : 0u;
        uint pm = simd_prefix_exclusive_sum(sm);
        uint p1 = simd_prefix_exclusive_sum(s1);
        if (lane < 8u) { sg_sum_m[lane] = pm; sg_sum_128[lane] = p1; }
        if (lane == 7u) {
            uint sum_128 = p1 + s1;
            ind_up[0] = sum_128 * 16u; ind_up[1] = 1u; ind_up[2] = 1u; // 8 BN=64 tiles x 2 (gate+up) = 16
            ind_dn[0] = sum_128 * 32u; ind_dn[1] = 1u; ind_dn[2] = 1u; // 32 BN=64 tiles = 32
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint my_m0 = pref_m + sg_sum_m[sg];
    uint my_o128 = pref_128 + sg_sum_128[sg];
    off[tid] = my_m0;
    t128_off[tid] = my_o128;
    atomic_store_explicit(&cnt[tid], my_m0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint ti = 0u; ti < my_n128; ++ti) {
        tile_exp[my_o128 + ti] = tid;
        tile_m0[my_o128 + ti]  = my_m0 + ti * 128u;
        tile_mc[my_o128 + ti]  = min(128u, my_c - ti * 128u);
    }

    for (uint i = tid; i < total; i += 256u) {
        uint e = indices[i];
        uint dst = atomic_fetch_add_explicit(&cnt[e], 1u, memory_order_relaxed);
        sorted_tok[dst] = i / p.topk;
        sorted_slot[i] = dst; // inv_pos[i] = dst for sequential y_packed!
    }
}

// Move 37 R5 Wave 1.8: Dual-Die Striped 4-Rows/TG Gather (4x fewer TGs -> near-1TB/s DRAM saturation!)
// Grid = (ceil(R*8 / 4)), TG = (256)
kernel void moe_pf_gather_x(
    device const bfloat* x          [[buffer(0)]],
    device const uint32_t* sorted_tok [[buffer(1)]],
    device bfloat* x_packed         [[buffer(2)]],
    constant uint32_t& total_rows   [[buffer(3)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint num_tgs                    [[threadgroups_per_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    uint blk = stripe_tile_id(tgid, num_tgs);
    uint r0 = blk * 4u;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        uint row = r0 + j;
        if (row < total_rows) {
            uint tok = sorted_tok[row];
            ((device ulong2*)(x_packed + (uint64_t)row * 2048u))[tid] =
                ((device const ulong2*)(x + (uint64_t)tok * 2048u))[tid];
        }
    }
}

// Move 37 R5 Wave 1.9 Winner: 8-SG 32KB Double-Buffered BK=128 BN=64 uint4 Single-Acc Grouped Gate/Up Projection (16 barriers total!)
template<int BM>
inline void moe_pf_up_bn64_1acc_8sg_impl(
    device bfloat* x_packed, device const uint32_t* Wp, device const bfloat* Sp, device const bfloat* Bp,
    uint64_t r_glob, uint r_loc, uint c_off, uint m0, int32_t mc, uint n0,
    threadgroup bfloat* smW_pair, device bfloat* out_packed
) {
    auto tA    = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(x_packed + (uint64_t)m0 * 2048u, dextents<int32_t, 2>(2048, mc));
    auto tSmW0 = tensor<threadgroup bfloat, extents<int32_t, 128, 64>, tensor_inline>(smW_pair, extents<int32_t, 128, 64>());
    auto tSmW1 = tensor<threadgroup bfloat, extents<int32_t, 128, 64>, tensor_inline>(smW_pair + 8192, extents<int32_t, 128, 64>());

    constexpr auto desc = matmul2d_descriptor(BM, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint buf = 0u;
    for (uint k0 = 0u; k0 < 2048u; k0 += 128u) {
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW_pair + buf * 8192u + r_loc * 128u + c_off);
        uint g = (k0 + c_off) >> 6;
        float sc = (float)Sp[r_glob * 32u + g];
        float bi = (float)Bp[r_glob * 32u + g];
        uint4 qv = *(device const uint4*)(Wp + r_glob * 256u + ((k0 + c_off) >> 3));
        unpack_u4_8_to_bf4(qv.x, sc, bi, dst + 0u);
        unpack_u4_8_to_bf4(qv.y, sc, bi, dst + 2u);
        unpack_u4_8_to_bf4(qv.z, sc, bi, dst + 4u);
        unpack_u4_8_to_bf4(qv.w, sc, bi, dst + 6u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k0, 0);
        if (buf == 0u) op.run(mA, tSmW0, cC);
        else           op.run(mA, tSmW1, cC);
        buf ^= 1u;
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0];
            int32_t row = (int32_t)idx[1];
            if (row < mc && col < 512u) {
                out_packed[(uint64_t)(m0 + (uint)row) * 512u + col] = (bfloat)cC[i];
            }
        }
    }
}

// Indirect dispatch: grid = (num_tiles_128 * 16), TG = (256)
kernel void moe_pf_up_nax_mlx4(
    device bfloat* x_packed         [[buffer(0)]],
    device const uint32_t* Wg       [[buffer(1)]],
    device const bfloat* Sg         [[buffer(2)]],
    device const bfloat* Bg         [[buffer(3)]],
    device const uint32_t* Wu       [[buffer(4)]],
    device const bfloat* Su         [[buffer(5)]],
    device const bfloat* Bu         [[buffer(6)]],
    device const uint32_t* tile_exp [[buffer(7)]],
    device const uint32_t* tile_m0  [[buffer(8)]],
    device const uint32_t* tile_mc  [[buffer(9)]],
    device bfloat* act_gate         [[buffer(10)]],
    device bfloat* act_up           [[buffer(11)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint num_tgs                    [[threadgroups_per_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    uint flat = stripe_tile_id(tgid, num_tgs);
    uint m_tile = flat >> 4;
    uint n_tile = flat & 15u;
    uint is_up  = n_tile >> 3;
    uint n0     = (n_tile & 7u) * 64u;
    uint e  = tile_exp[m_tile];
    uint m0 = tile_m0[m_tile];
    int32_t mc = (int32_t)tile_mc[m_tile];

    threadgroup bfloat smW_pair[16384]; // 32 KB double-buffered (2 x 64 x 128)
    uint r_loc = tid >> 2;          // 0..63
    uint c_off = (tid & 3u) * 32u;  // 0, 32, 64, 96 -> uint4!
    uint64_t r_glob = (uint64_t)e * 512ull + n0 + r_loc;
    device const uint32_t* Wp = is_up ? Wu : Wg;
    device const bfloat*   Sp = is_up ? Su : Sg;
    device const bfloat*   Bp = is_up ? Bu : Bg;
    device bfloat* out_p = is_up ? act_up : act_gate;

    if (mc <= 32)      moe_pf_up_bn64_1acc_8sg_impl<32> (x_packed, Wp, Sp, Bp, r_glob, r_loc, c_off, m0, mc, n0, smW_pair, out_p);
    else if (mc <= 64) moe_pf_up_bn64_1acc_8sg_impl<64> (x_packed, Wp, Sp, Bp, r_glob, r_loc, c_off, m0, mc, n0, smW_pair, out_p);
    else               moe_pf_up_bn64_1acc_8sg_impl<128>(x_packed, Wp, Sp, Bp, r_glob, r_loc, c_off, m0, mc, n0, smW_pair, out_p);
}

// Move 37 R6: 16KB BK=64 2-TG/core Grouped MoE Up (for B < 256 batched decode c16/c32 -> +103 tok/s at c32!)
template<int BM>
inline void moe_pf_up_bk64_small_impl(
    device bfloat* x_packed, device const uint32_t* Wp, device const bfloat* Sp, device const bfloat* Bp,
    uint64_t r_glob, uint r_loc, uint c_off, uint m0, int32_t mc, uint n0,
    threadgroup bfloat* smW_pair, device bfloat* out_packed
) {
    auto tA    = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(x_packed + (uint64_t)m0 * 2048u, dextents<int32_t, 2>(2048, mc));
    auto tSmW0 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW_pair, extents<int32_t, 64, 64>());
    auto tSmW1 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW_pair + 4096, extents<int32_t, 64, 64>());
    constexpr auto desc = matmul2d_descriptor(BM, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;
    uint buf = 0u;
    for (uint k0 = 0u; k0 < 2048u; k0 += 64u) {
        uint g = k0 >> 6;
        float sc = (float)Sp[r_glob * 32u + g], bi = (float)Bp[r_glob * 32u + g];
        uint2 q = *(device const uint2*)(Wp + r_glob * 256u + ((k0 + c_off) >> 3));
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW_pair + buf * 4096u + r_loc * 64u + c_off);
        unpack_u4_8_to_bf4(q.x, sc, bi, dst + 0u);
        unpack_u4_8_to_bf4(q.y, sc, bi, dst + 2u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k0, 0);
        if (buf == 0u) op.run(mA, tSmW0, cC);
        else           op.run(mA, tSmW1, cC);
        buf ^= 1u;
    }
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0];
            int32_t row = (int32_t)idx[1];
            if (row < mc && col < 512u) out_packed[(uint64_t)(m0 + (uint)row) * 512u + col] = (bfloat)cC[i];
        }
    }
}

kernel void moe_pf_up_nax_mlx4_small(
    device bfloat* x_packed         [[buffer(0)]],
    device const uint32_t* Wg       [[buffer(1)]],
    device const bfloat* Sg         [[buffer(2)]],
    device const bfloat* Bg         [[buffer(3)]],
    device const uint32_t* Wu       [[buffer(4)]],
    device const bfloat* Su         [[buffer(5)]],
    device const bfloat* Bu         [[buffer(6)]],
    device const uint32_t* tile_exp [[buffer(7)]],
    device const uint32_t* tile_m0  [[buffer(8)]],
    device const uint32_t* tile_mc  [[buffer(9)]],
    device bfloat* act_gate         [[buffer(10)]],
    device bfloat* act_up           [[buffer(11)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint num_tgs                    [[threadgroups_per_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    uint flat = stripe_tile_id(tgid, num_tgs);
    uint m_tile = flat >> 4;
    uint n_tile = flat & 15u;
    uint is_up  = n_tile >> 3;
    uint n0     = (n_tile & 7u) * 64u;
    uint e  = tile_exp[m_tile];
    uint m0 = tile_m0[m_tile];
    int32_t mc = (int32_t)tile_mc[m_tile];
    threadgroup bfloat smW_pair[8192]; // 16 KB -> 2 TGs/core!
    uint r_loc = tid >> 2;
    uint c_off = (tid & 3u) * 16u;
    uint64_t r_glob = (uint64_t)e * 512ull + n0 + r_loc;
    device const uint32_t* Wp = is_up ? Wu : Wg;
    device const bfloat*   Sp = is_up ? Su : Sg;
    device const bfloat*   Bp = is_up ? Bu : Bg;
    device bfloat* out_p = is_up ? act_up : act_gate;
    if (mc <= 8)       moe_pf_up_bk64_small_impl<8>  (x_packed, Wp, Sp, Bp, r_glob, r_loc, c_off, m0, mc, n0, smW_pair, out_p);
    else if (mc <= 16) moe_pf_up_bk64_small_impl<16> (x_packed, Wp, Sp, Bp, r_glob, r_loc, c_off, m0, mc, n0, smW_pair, out_p);
    else if (mc <= 32) moe_pf_up_bk64_small_impl<32> (x_packed, Wp, Sp, Bp, r_glob, r_loc, c_off, m0, mc, n0, smW_pair, out_p);
    else if (mc <= 64) moe_pf_up_bk64_small_impl<64> (x_packed, Wp, Sp, Bp, r_glob, r_loc, c_off, m0, mc, n0, smW_pair, out_p);
    else               moe_pf_up_bk64_small_impl<128>(x_packed, Wp, Sp, Bp, r_glob, r_loc, c_off, m0, mc, n0, smW_pair, out_p);
}

// Striped 4-rows/TG in-place SwiGLU: act_gate[r, 512] = silu(act_gate) * act_up!
// Grid = (ceil(R*8 / 4)), TG = (128)
kernel void moe_pf_swiglu_bf16(
    device bfloat* act_gate   [[buffer(0)]],
    device const bfloat* act_up [[buffer(1)]],
    constant uint32_t& total_rows [[buffer(2)]],
    uint tgid                 [[threadgroup_position_in_grid]],
    uint num_tgs              [[threadgroups_per_grid]],
    uint tid                  [[thread_index_in_threadgroup]]
) {
    uint blk = stripe_tile_id(tgid, num_tgs);
    uint r0 = blk * 4u;
    #pragma clang loop unroll(full)
    for (uint j = 0u; j < 4u; ++j) {
        uint row = r0 + j;
        if (row < total_rows) {
            uint64_t off = (uint64_t)row * 128u + tid;
            float4 g = float4(((device bfloat4*)act_gate)[off]);
            float4 u = float4(((device const bfloat4*)act_up)[off]);
            ((device bfloat4*)act_gate)[off] = bfloat4(
                (bfloat)(silu_f32(g.x) * u.x),
                (bfloat)(silu_f32(g.y) * u.y),
                (bfloat)(silu_f32(g.z) * u.z),
                (bfloat)(silu_f32(g.w) * u.w)
            );
        }
    }
}

template<int BM>
inline void moe_pf_dn_bm128_8sg_seq_impl(
    device bfloat* act_packed, device const uint32_t* Wd, device const bfloat* Sd, device const bfloat* Bd,
    uint64_t r_glob, uint r_loc, uint c_off, uint m0, int32_t mc, uint h0,
    threadgroup bfloat* smW_pair, device bfloat* y_packed
) {
    auto tA    = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(act_packed + (uint64_t)m0 * 512u, dextents<int32_t, 2>(512, mc));
    auto tSmW0 = tensor<threadgroup bfloat, extents<int32_t, 128, 64>, tensor_inline>(smW_pair, extents<int32_t, 128, 64>());
    auto tSmW1 = tensor<threadgroup bfloat, extents<int32_t, 128, 64>, tensor_inline>(smW_pair + 8192, extents<int32_t, 128, 64>());

    constexpr auto desc = matmul2d_descriptor(BM, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto cD = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cD.get_capacity(); ++i) if (cD.is_valid_element(i)) cD[i] = 0.0f;

    uint buf = 0u;
    for (uint k0 = 0u; k0 < 512u; k0 += 128u) {
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW_pair + buf * 8192u + r_loc * 128u + c_off);
        uint g = (k0 + c_off) >> 6;
        float sc = (float)Sd[r_glob * 8u + g];
        float bi = (float)Bd[r_glob * 8u + g];
        uint4 qv = *(device const uint4*)(Wd + r_glob * 64u + ((k0 + c_off) >> 3));
        unpack_u4_8_to_bf4(qv.x, sc, bi, dst + 0u);
        unpack_u4_8_to_bf4(qv.y, sc, bi, dst + 2u);
        unpack_u4_8_to_bf4(qv.z, sc, bi, dst + 4u);
        unpack_u4_8_to_bf4(qv.w, sc, bi, dst + 6u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k0, 0);
        if (buf == 0u) op.run(mA, tSmW0, cD);
        else           op.run(mA, tSmW1, cD);
        buf ^= 1u;
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cD.get_capacity(); ++i) {
        if (cD.is_valid_element(i)) {
            auto idx = cD.get_multidimensional_index(i);
            uint col = h0 + (uint)idx[0];
            int32_t row = (int32_t)idx[1];
            if (row < mc && col < 2048u) {
                y_packed[(uint64_t)(m0 + (uint)row) * 2048u + col] = (bfloat)cD[i];
            }
        }
    }
}

// Move 37 R5 Wave 1.9 Winner: 8-SG 32KB Double-Buffered BK=128 (ONLY 4 BARRIERS!) Sequential Write Down!
// Indirect dispatch: grid = (num_tiles_128 * 32), TG = (256)
kernel void moe_pf_dn_nax_mlx4(
    device bfloat* act_packed       [[buffer(0)]],
    device const uint32_t* Wd       [[buffer(1)]],
    device const bfloat* Sd         [[buffer(2)]],
    device const bfloat* Bd         [[buffer(3)]],
    device const uint32_t* tile_exp [[buffer(4)]],
    device const uint32_t* tile_m0  [[buffer(5)]],
    device const uint32_t* tile_mc  [[buffer(6)]],
    device bfloat* y_packed         [[buffer(7)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint num_tgs                    [[threadgroups_per_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    uint flat = stripe_tile_id(tgid, num_tgs);
    uint m_tile = flat >> 5;
    uint n_tile = flat & 31u;
    uint e  = tile_exp[m_tile];
    uint m0 = tile_m0[m_tile];
    int32_t mc = (int32_t)tile_mc[m_tile];
    uint h0 = n_tile * 64u;

    threadgroup bfloat smW_pair[16384]; // 32 KB double-buffered (2 x 64 x 128)
    uint r_loc = tid >> 2;
    uint c_off = (tid & 3u) * 32u;
    uint64_t r_glob = (uint64_t)e * 2048ull + h0 + r_loc;

    if (mc <= 32)      moe_pf_dn_bm128_8sg_seq_impl<32> (act_packed, Wd, Sd, Bd, r_glob, r_loc, c_off, m0, mc, h0, smW_pair, y_packed);
    else if (mc <= 64) moe_pf_dn_bm128_8sg_seq_impl<64> (act_packed, Wd, Sd, Bd, r_glob, r_loc, c_off, m0, mc, h0, smW_pair, y_packed);
    else               moe_pf_dn_bm128_8sg_seq_impl<128>(act_packed, Wd, Sd, Bd, r_glob, r_loc, c_off, m0, mc, h0, smW_pair, y_packed);
}

// Move 37 R6: 16KB BK=64 2-TG/core Grouped MoE Down (for B < 256 batched decode c16/c32!)
template<int BM>
inline void moe_pf_dn_bk64_small_impl(
    device bfloat* act_packed, device const uint32_t* Wd, device const bfloat* Sd, device const bfloat* Bd,
    uint64_t r_glob, uint r_loc, uint c_off, uint m0, int32_t mc, uint h0,
    threadgroup bfloat* smW_pair, device bfloat* y_packed
) {
    auto tA    = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(act_packed + (uint64_t)m0 * 512u, dextents<int32_t, 2>(512, mc));
    auto tSmW0 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW_pair, extents<int32_t, 64, 64>());
    auto tSmW1 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW_pair + 4096, extents<int32_t, 64, 64>());
    constexpr auto desc = matmul2d_descriptor(BM, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto cD = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cD.get_capacity(); ++i) if (cD.is_valid_element(i)) cD[i] = 0.0f;
    uint buf = 0u;
    for (uint k0 = 0u; k0 < 512u; k0 += 64u) {
        uint g = k0 >> 6;
        float sc = (float)Sd[r_glob * 8u + g], bi = (float)Bd[r_glob * 8u + g];
        uint2 q = *(device const uint2*)(Wd + r_glob * 64u + ((k0 + c_off) >> 3));
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW_pair + buf * 4096u + r_loc * 64u + c_off);
        unpack_u4_8_to_bf4(q.x, sc, bi, dst + 0u);
        unpack_u4_8_to_bf4(q.y, sc, bi, dst + 2u);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k0, 0);
        if (buf == 0u) op.run(mA, tSmW0, cD);
        else           op.run(mA, tSmW1, cD);
        buf ^= 1u;
    }
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cD.get_capacity(); ++i) {
        if (cD.is_valid_element(i)) {
            auto idx = cD.get_multidimensional_index(i);
            uint col = h0 + (uint)idx[0];
            int32_t row = (int32_t)idx[1];
            if (row < mc && col < 2048u) y_packed[(uint64_t)(m0 + (uint)row) * 2048u + col] = (bfloat)cD[i];
        }
    }
}

kernel void moe_pf_dn_nax_mlx4_small(
    device bfloat* act_packed       [[buffer(0)]],
    device const uint32_t* Wd       [[buffer(1)]],
    device const bfloat* Sd         [[buffer(2)]],
    device const bfloat* Bd         [[buffer(3)]],
    device const uint32_t* tile_exp [[buffer(4)]],
    device const uint32_t* tile_m0  [[buffer(5)]],
    device const uint32_t* tile_mc  [[buffer(6)]],
    device bfloat* y_packed         [[buffer(7)]],
    uint tgid                       [[threadgroup_position_in_grid]],
    uint num_tgs                    [[threadgroups_per_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    uint flat = stripe_tile_id(tgid, num_tgs);
    uint m_tile = flat >> 5;
    uint n_tile = flat & 31u;
    uint e  = tile_exp[m_tile];
    uint m0 = tile_m0[m_tile];
    int32_t mc = (int32_t)tile_mc[m_tile];
    uint h0 = n_tile * 64u;
    threadgroup bfloat smW_pair[8192]; // 16 KB -> 2 TGs/core!
    uint r_loc = tid >> 2;
    uint c_off = (tid & 3u) * 16u;
    uint64_t r_glob = (uint64_t)e * 2048ull + h0 + r_loc;
    if (mc <= 8)       moe_pf_dn_bk64_small_impl<8>  (act_packed, Wd, Sd, Bd, r_glob, r_loc, c_off, m0, mc, h0, smW_pair, y_packed);
    else if (mc <= 16) moe_pf_dn_bk64_small_impl<16> (act_packed, Wd, Sd, Bd, r_glob, r_loc, c_off, m0, mc, h0, smW_pair, y_packed);
    else if (mc <= 32) moe_pf_dn_bk64_small_impl<32> (act_packed, Wd, Sd, Bd, r_glob, r_loc, c_off, m0, mc, h0, smW_pair, y_packed);
    else if (mc <= 64) moe_pf_dn_bk64_small_impl<64> (act_packed, Wd, Sd, Bd, r_glob, r_loc, c_off, m0, mc, h0, smW_pair, y_packed);
    else               moe_pf_dn_bk64_small_impl<128>(act_packed, Wd, Sd, Bd, r_glob, r_loc, c_off, m0, mc, h0, smW_pair, y_packed);
}

// Move 37 R5 Wave 1.8: Dual-Die Striped Combine with TG-preloaded inv_pos/scores + 2x-in-flight MLP!
kernel void moe_pf_combine_res(
    device const bfloat* y_packed   [[buffer(0)]], // [R * 8, 2048]
    device const uint32_t* inv_pos  [[buffer(1)]], // [R * 8]
    device const bfloat* scores     [[buffer(2)]], // [R * 8]
    device const bfloat* sh_out     [[buffer(3)]], // [R, 2048]
    device const bfloat* sh_gate    [[buffer(4)]], // [R]
    device bfloat* h_res            [[buffer(5)]], // [R, 2048]
    uint tgid                       [[threadgroup_position_in_grid]],
    uint num_tgs                    [[threadgroups_per_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    uint r = stripe_tile_id(tgid, num_tgs);
    uint base_slot = r * 8u;
    threadgroup uint  sm_row[8];
    threadgroup float sm_sc[8];
    if (tid < 8u) {
        sm_row[tid] = inv_pos[base_slot + tid];
        sm_sc[tid]  = (float)scores[base_slot + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float sg_val = (float)sh_gate[r];
    ulong2 sh_raw = ((device const ulong2*)(sh_out + (uint64_t)r * 2048u))[tid];
    ulong2 h_old  = ((device const ulong2*)(h_res  + (uint64_t)r * 2048u))[tid];
    float4 acc0 = fma(float4(as_type<bfloat4>(sh_raw.x)), sg_val, float4(as_type<bfloat4>(h_old.x)));
    float4 acc1 = fma(float4(as_type<bfloat4>(sh_raw.y)), sg_val, float4(as_type<bfloat4>(h_old.y)));

    // 2x-in-flight loads to hide DRAM latency across 8 expert rows!
    #pragma clang loop unroll(full)
    for (uint k = 0u; k < 8u; k += 2u) {
        ulong2 ya = ((device const ulong2*)(y_packed + (uint64_t)sm_row[k]      * 2048u))[tid];
        ulong2 yb = ((device const ulong2*)(y_packed + (uint64_t)sm_row[k + 1u] * 2048u))[tid];
        float sa = sm_sc[k], sb = sm_sc[k + 1u];
        acc0 = fma(float4(as_type<bfloat4>(ya.x)), sa, fma(float4(as_type<bfloat4>(yb.x)), sb, acc0));
        acc1 = fma(float4(as_type<bfloat4>(ya.y)), sa, fma(float4(as_type<bfloat4>(yb.y)), sb, acc1));
    }
    device bfloat* dst = h_res + (uint64_t)r * 2048u + tid * 8u;
    *(device bfloat4*)(dst)      = bfloat4(acc0);
    *(device bfloat4*)(dst + 4u) = bfloat4(acc1);
}

// ============================================================================
// 7. MTP Input Prep (Norm Embed Q4 + Norm Hidden -> Concat [R, 4096])
// ============================================================================
struct MtpPrepParams { uint32_t R, H; float eps; };

// Grid = (R), TG = (256)
kernel void mtp_norm_concat_mlx4(
    device const int32_t* tok_ids [[buffer(0)]],
    device const uint32_t* W_emb  [[buffer(1)]],
    device const bfloat* S_emb    [[buffer(2)]],
    device const bfloat* B_emb    [[buffer(3)]],
    device const bfloat* h_in     [[buffer(4)]], // [R, 2048]
    device const bfloat* w_emb_n  [[buffer(5)]], // [2048] (1-centered)
    device const bfloat* w_hid_n  [[buffer(6)]], // [2048] (1-centered)
    device bfloat* out_4096       [[buffer(7)]], // [R, 4096] = [norm_emb(2048), norm_hid(2048)]
    constant MtpPrepParams& p     [[buffer(8)]],
    uint r                        [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    if (r >= p.R) return;
    threadgroup float sbuf[8];
    uint64_t tok = (uint64_t)(uint32_t)tok_ids[r];
    uint kw = p.H >> 3; // 256
    uint kg = p.H >> 6; // 32

    // 1. Dequant embed[tok] (8 elements per thread -> 2048) & RMSNorm
    uint g = tid >> 3;
    float sc = (float)S_emb[tok * kg + g];
    float bi = (float)B_emb[tok * kg + g];
    uchar4 eb = as_type<uchar4>(W_emb[tok * kw + tid]);
    float4 e0 = float4(bfloat4(fma(float4(half4(U4_PAIR_H[eb.x], U4_PAIR_H[eb.y])), sc, bi)));
    float4 e1 = float4(bfloat4(fma(float4(half4(U4_PAIR_H[eb.z], U4_PAIR_H[eb.w])), sc, bi)));
    float sse = block_sum<256>(dot(e0, e0) + dot(e1, e1), sbuf, lane, sg);
    float inv_e = metal::precise::rsqrt(sse / (float)p.H + p.eps);

    device const bfloat4* wen = (device const bfloat4*)w_emb_n;
    device bfloat4* dst_e = (device bfloat4*)(out_4096 + (uint64_t)r * (2u * p.H));
    dst_e[tid * 2u + 0u] = bfloat4(e0 * inv_e * float4(wen[tid * 2u + 0u]));
    dst_e[tid * 2u + 1u] = bfloat4(e1 * inv_e * float4(wen[tid * 2u + 1u]));

    // 2. RMSNorm of h_in[r, 2048]
    device const bfloat4* hp = (device const bfloat4*)(h_in + (uint64_t)r * p.H);
    float4 h0 = float4(hp[tid * 2u + 0u]);
    float4 h1 = float4(hp[tid * 2u + 1u]);
    float ssh = block_sum<256>(dot(h0, h0) + dot(h1, h1), sbuf, lane, sg);
    float inv_h = metal::precise::rsqrt(ssh / (float)p.H + p.eps);

    device const bfloat4* whn = (device const bfloat4*)w_hid_n;
    device bfloat4* dst_h = (device bfloat4*)(out_4096 + (uint64_t)r * (2u * p.H) + p.H);
    dst_h[tid * 2u + 0u] = bfloat4(h0 * inv_h * float4(whn[tid * 2u + 0u]));
    dst_h[tid * 2u + 1u] = bfloat4(h1 * inv_h * float4(whn[tid * 2u + 1u]));
}

// ============================================================================
// 8. Two-Stage GPU Argmax over F32 Logits [B, V]
// ============================================================================
struct ArgmaxParams { uint32_t B, V, blocks; };

kernel void argmax_f32_stage1(
    device const float* logits [[buffer(0)]],
    device float* blk_val      [[buffer(1)]],
    device int32_t* blk_idx    [[buffer(2)]],
    constant ArgmaxParams& p   [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint b = tgid.y;
    if (b >= p.B || tgid.x >= p.blocks) return;
    uint chunk = (p.V + p.blocks - 1u) / p.blocks;
    uint start = tgid.x * chunk;
    uint end = min(start + chunk, p.V);
    device const float* row = logits + (uint64_t)b * p.V;

    float bv = -INFINITY;
    int32_t bi = 0;
    for (uint i = start + tid; i < end; i += 256u) {
        float v = row[i];
        if (v > bv) { bv = v; bi = (int32_t)i; }
    }
    for (ushort off = 16; off >= 1; off >>= 1) {
        float ov = simd_shuffle_down(bv, off);
        int32_t oi = simd_shuffle_down(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    threadgroup float sv[8];
    threadgroup int32_t si[8];
    if (lane == 0u) { sv[sg] = bv; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? sv[lane] : -INFINITY;
        int32_t idx = (lane < 8u) ? si[lane] : 0;
        for (ushort off = 4; off >= 1; off >>= 1) {
            float ov = simd_shuffle_down(v, off);
            int32_t oi = simd_shuffle_down(idx, off);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0u) {
            blk_val[(uint64_t)b * p.blocks + tgid.x] = v;
            blk_idx[(uint64_t)b * p.blocks + tgid.x] = idx;
        }
    }
}

kernel void argmax_f32_stage2(
    device const float* blk_val [[buffer(0)]],
    device const int32_t* blk_idx [[buffer(1)]],
    device int32_t* out_ids     [[buffer(2)]],
    constant ArgmaxParams& p    [[buffer(3)]],
    uint b                      [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    if (b >= p.B) return;
    device const float* rv = blk_val + (uint64_t)b * p.blocks;
    device const int32_t* ri = blk_idx + (uint64_t)b * p.blocks;
    float bv = (tid < p.blocks) ? rv[tid] : -INFINITY;
    int32_t bi = (tid < p.blocks) ? ri[tid] : 0;
    for (ushort off = 16; off >= 1; off >>= 1) {
        float ov = simd_shuffle_down(bv, off);
        int32_t oi = simd_shuffle_down(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    threadgroup float sv[8];
    threadgroup int32_t si[8];
    if (lane == 0u) { sv[sg] = bv; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? sv[lane] : -INFINITY;
        int32_t idx = (lane < 8u) ? si[lane] : 0;
        for (ushort off = 4; off >= 1; off >>= 1) {
            float ov = simd_shuffle_down(v, off);
            int32_t oi = simd_shuffle_down(idx, off);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0u) out_ids[b] = idx;
    }
}

// Pruned Draft LM Head (B=1): evaluates first V_head rows + last V_tail special tokens -> 3.8x faster MTP draft, 100% lossless!
// Grid = (ceil((V_head + V_tail) / 8), 1), TG = (128) (2 rows/SG, 1 full 64-elem group/lane!)
struct DraftLmParams { uint32_t V_head, V_tail, V_tail_off, K; };
kernel void draft_lm_head_mlx4_b1(
    device const bfloat* X     [[buffer(0)]],
    device const uint32_t* W   [[buffer(1)]],
    device const bfloat* S     [[buffer(2)]],
    device const bfloat* B     [[buffer(3)]],
    device float* logits_out   [[buffer(4)]], // [V_head + V_tail]
    constant DraftLmParams& p  [[buffer(5)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint V_tot = p.V_head + p.V_tail;
    uint num_tiles = (V_tot + 7u) >> 3;
    uint c0 = stripe_tile_id(tgid, num_tiles) * 8u + sg * 2u;
    if (c0 >= V_tot) return;
    bool has_c1 = (c0 + 1u < V_tot);
    uint c1 = has_c1 ? (c0 + 1u) : c0;
    uint r0 = (c0 < p.V_head) ? c0 : (p.V_tail_off + (c0 - p.V_head));
    uint r1 = (c1 < p.V_head) ? c1 : (p.V_tail_off + (c1 - p.V_head));
    uint kw = p.K >> 3;
    uint kg = p.K >> 6;
    uint k = lane * 64u;
    uint g = lane;
    uint ko = k >> 3;

    float sc0 = (float)S[(uint64_t)r0 * kg + g], bi0 = (float)B[(uint64_t)r0 * kg + g];
    float sc1 = (float)S[(uint64_t)r1 * kg + g], bi1 = (float)B[(uint64_t)r1 * kg + g];
    uint4 q0a = *(device const uint4*)(W + (uint64_t)r0 * kw + ko);
    uint4 q0b = *(device const uint4*)(W + (uint64_t)r0 * kw + ko + 4u);
    uint4 q1a = *(device const uint4*)(W + (uint64_t)r1 * kw + ko);
    uint4 q1b = *(device const uint4*)(W + (uint64_t)r1 * kw + ko + 4u);

    device const ulong2* xp = (device const ulong2*)(X + k);
    float tv0 = 0.0f, tv1 = 0.0f;
    half4 xsum = half4(0.0h);
    #define DSTEP8(QA, QB, IDX) {         ulong2 xr = xp[IDX];         half4 fx0 = half4(as_type<bfloat4>(xr.x));         half4 fx1 = half4(as_type<bfloat4>(xr.y));         xsum += fx0 + fx1;         tv0 += u4_dot8_h4(QA, fx0, fx1);         tv1 += u4_dot8_h4(QB, fx0, fx1);     }
    DSTEP8(q0a.x, q1a.x, 0); DSTEP8(q0a.y, q1a.y, 1);
    DSTEP8(q0a.z, q1a.z, 2); DSTEP8(q0a.w, q1a.w, 3);
    DSTEP8(q0b.x, q1b.x, 4); DSTEP8(q0b.y, q1b.y, 5);
    DSTEP8(q0b.z, q1b.z, 6); DSTEP8(q0b.w, q1b.w, 7);
    #undef DSTEP8

    float sx = (float)(xsum.x + xsum.y) + (float)(xsum.z + xsum.w);
    float s0 = simd_sum(fma(tv0, sc0, sx * bi0));
    float s1 = simd_sum(fma(tv1, sc1, sx * bi1));
    if (lane == 0u) {
        logits_out[c0] = s0;
        if (has_c1) logits_out[c1] = s1;
    }
}

struct DraftArgmaxParams { uint32_t V_head, V_tail, V_tail_off, blocks, out_idx; };
kernel void draft_argmax_stage2(
    device const float* blk_val   [[buffer(0)]],
    device const int32_t* blk_idx [[buffer(1)]],
    device int32_t* out_arr       [[buffer(2)]],
    constant DraftArgmaxParams& p [[buffer(3)]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    float bv = (tid < p.blocks) ? blk_val[tid] : -INFINITY;
    int32_t bi = (tid < p.blocks) ? blk_idx[tid] : 0;
    for (ushort off = 16; off >= 1; off >>= 1) {
        float ov = simd_shuffle_down(bv, off);
        int32_t oi = simd_shuffle_down(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    threadgroup float sv[8];
    threadgroup int32_t si[8];
    if (lane == 0u) { sv[sg] = bv; si[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float v = (lane < 8u) ? sv[lane] : -INFINITY;
        int32_t idx = (lane < 8u) ? si[lane] : 0;
        for (ushort off = 4; off >= 1; off >>= 1) {
            float ov = simd_shuffle_down(v, off);
            int32_t oi = simd_shuffle_down(idx, off);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0u) {
            int32_t real_id = ((uint32_t)idx < p.V_head) ? idx : (int32_t)(p.V_tail_off + ((uint32_t)idx - p.V_head));
            out_arr[p.out_idx] = real_id;
        }
    }
}

// ============================================================================
// 9. DFlash2 Block-Diffusion Speculative Drafter Kernels (Q8_0 + BF16 NAX)
//    incoai/Qwen3.6-35B-A3B-DFlash2: 6 layers, 8 taps, block=8, H=2048, I=6144
// ============================================================================

struct Bf16GemvParams { uint32_t B, N, K, flags; };

template <uint NB>
inline void gemv_bf16_mb_2r(
    device const bfloat* X, device const bfloat* wr0, device const bfloat* wr1,
    device const bfloat* aux, device void* Y, uint b0, uint r0, uint r1, bool has_r1,
    constant Bf16GemvParams& p, uint lane
) {
    float a0[NB], a1[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { a0[i] = 0.0f; a1[i] = 0.0f; }
    uint K8 = p.K >> 3;
    device const ulong2* w0p = (device const ulong2*)wr0;
    device const ulong2* w1p = (device const ulong2*)wr1;
    for (uint k = lane; k < K8; k += 32u) {
        ulong2 r0v = w0p[k], r1v = w1p[k];
        float4 f0a = float4(as_type<bfloat4>(r0v.x)), f0b = float4(as_type<bfloat4>(r0v.y));
        float4 f1a = float4(as_type<bfloat4>(r1v.x)), f1b = float4(as_type<bfloat4>(r1v.y));
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            ulong2 xr = ((device const ulong2*)(X + (uint64_t)(b0 + i) * p.K))[k];
            float4 x0 = float4(as_type<bfloat4>(xr.x)), x1 = float4(as_type<bfloat4>(xr.y));
            a0[i] += dot(f0a, x0) + dot(f0b, x1);
            a1[i] += dot(f1a, x0) + dot(f1b, x1);
        }
    }
    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float s0 = simd_sum(a0[i]), s1 = simd_sum(a1[i]);
        if (lane == 0u) {
            uint64_t idx0 = (uint64_t)(b0 + i) * p.N + r0;
            if (add_r) s0 += (float)aux[idx0];
            if (is_bf) ((device bfloat*)Y)[idx0] = (bfloat)s0;
            else       ((device float*)Y)[idx0]  = s0;
            if (has_r1) {
                uint64_t idx1 = (uint64_t)(b0 + i) * p.N + r1;
                if (add_r) s1 += (float)aux[idx1];
                if (is_bf) ((device bfloat*)Y)[idx1] = (bfloat)s1;
                else       ((device float*)Y)[idx1]  = s1;
            }
        }
    }
}

kernel void gemv_bf16_mb(
    device const bfloat* X   [[buffer(0)]],
    device const bfloat* W   [[buffer(1)]],
    device const bfloat* aux [[buffer(2)]],
    device void* Y           [[buffer(3)]],
    constant Bf16GemvParams& p [[buffer(4)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 7u) >> 3;
    uint r0 = stripe_tile_id(tgid.x, num_tiles) * 8u + sg * 2u;
    uint b0 = tgid.y * 8u;
    if (r0 >= p.N || b0 >= p.B) return;
    bool has_r1 = (r0 + 1u < p.N);
    uint r1 = has_r1 ? (r0 + 1u) : r0;
    uint nb = min(8u, p.B - b0);
    device const bfloat* wr0 = W + (uint64_t)r0 * p.K;
    device const bfloat* wr1 = W + (uint64_t)r1 * p.K;
    switch (nb) {
        case 1u: gemv_bf16_mb_2r<1u>(X, wr0, wr1, aux, Y, b0, r0, r1, has_r1, p, lane); break;
        case 2u: gemv_bf16_mb_2r<2u>(X, wr0, wr1, aux, Y, b0, r0, r1, has_r1, p, lane); break;
        case 3u: gemv_bf16_mb_2r<3u>(X, wr0, wr1, aux, Y, b0, r0, r1, has_r1, p, lane); break;
        case 4u: gemv_bf16_mb_2r<4u>(X, wr0, wr1, aux, Y, b0, r0, r1, has_r1, p, lane); break;
        case 5u: gemv_bf16_mb_2r<5u>(X, wr0, wr1, aux, Y, b0, r0, r1, has_r1, p, lane); break;
        case 6u: gemv_bf16_mb_2r<6u>(X, wr0, wr1, aux, Y, b0, r0, r1, has_r1, p, lane); break;
        case 7u: gemv_bf16_mb_2r<7u>(X, wr0, wr1, aux, Y, b0, r0, r1, has_r1, p, lane); break;
        default: gemv_bf16_mb_2r<8u>(X, wr0, wr1, aux, Y, b0, r0, r1, has_r1, p, lane); break;
    }
}

struct Bf16NaxParams { int32_t M, N, K; uint32_t flags; };
kernel void gemm_bf16_nax_m32(
    device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]],
    device const bfloat* aux [[buffer(2)]], device void* C [[buffer(3)]],
    constant Bf16NaxParams& p [[buffer(4)]], uint2 tgid [[threadgroup_position_in_grid]]
) {
    uint num_nx = (uint)((p.N + 63) >> 6);
    int32_t n0 = (int32_t)stripe_tile_id(tgid.x, num_nx) * 64;
    int32_t m0 = (int32_t)tgid.y * 32;
    if (m0 >= p.M || n0 >= p.N) return;
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>(p.K, p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>(p.K, p.N));
    constexpr auto desc = matmul2d_descriptor(32, 64, dynamic_length_v<int>, false, true, false);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto mA = tA.slice(0, m0);
    auto mB = tB.slice(0, n0);
    auto cT = op.get_destination_cooperative_tensor<decltype(mA), decltype(mB), float>();
    op.run(mA, mB, cT);
    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cT.get_capacity(); ++i) {
        if (cT.is_valid_element(i)) {
            auto idx = cT.get_multidimensional_index(i);
            int32_t col = n0 + (int32_t)idx[0], row = m0 + (int32_t)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * (uint64_t)p.N + (uint64_t)col;
                float v = cT[i];
                if (add_r) v += (float)aux[off];
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)v;
                else       ((device float*)C)[off]  = v;
            }
        }
    }
}

struct Q8GemvParams { uint32_t M, N, K, flags; };

template <uint NB>
inline void gemv_q8_mb_1r(
    device const bfloat* X, device const char* wr, device const half* sr,
    device const bfloat* aux, device void* Y, uint b0, uint r,
    constant Q8GemvParams& p, uint lane
) {
    float a[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) a[i] = 0.0f;
    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        float sc = (float)sr[k >> 5];
        uint4 qlo = *(device const uint4*)(wr + k);
        uint4 qhi = *(device const uint4*)(wr + k + 16u);
        float4 w0 = float4(as_type<char4>(qlo.x)), w1 = float4(as_type<char4>(qlo.y));
        float4 w2 = float4(as_type<char4>(qlo.z)), w3 = float4(as_type<char4>(qlo.w));
        float4 w4 = float4(as_type<char4>(qhi.x)), w5 = float4(as_type<char4>(qhi.y));
        float4 w6 = float4(as_type<char4>(qhi.z)), w7 = float4(as_type<char4>(qhi.w));
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const ulong2* xp = (device const ulong2*)(X + (uint64_t)(b0 + i) * p.K + k);
            ulong2 x01 = xp[0], x23 = xp[1], x45 = xp[2], x67 = xp[3];
            float tv = dot(w0, float4(as_type<bfloat4>(x01.x))) + dot(w1, float4(as_type<bfloat4>(x01.y)))
                     + dot(w2, float4(as_type<bfloat4>(x23.x))) + dot(w3, float4(as_type<bfloat4>(x23.y)))
                     + dot(w4, float4(as_type<bfloat4>(x45.x))) + dot(w5, float4(as_type<bfloat4>(x45.y)))
                     + dot(w6, float4(as_type<bfloat4>(x67.x))) + dot(w7, float4(as_type<bfloat4>(x67.y)));
            a[i] = fma(tv, sc, a[i]);
        }
    }
    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float s = simd_sum(a[i]);
        if (lane == 0u) {
            uint64_t idx = (uint64_t)(b0 + i) * p.N + r;
            if (add_r) s += (float)aux[idx];
            if (is_bf) ((device bfloat*)Y)[idx] = (bfloat)s;
            else       ((device float*)Y)[idx]  = s;
        }
    }
}

kernel void gemv_q8_mb(
    device const bfloat* X   [[buffer(0)]],
    device const char* W     [[buffer(1)]],
    device const half* S     [[buffer(2)]],
    device const bfloat* aux [[buffer(3)]],
    device void* Y           [[buffer(4)]],
    constant Q8GemvParams& p [[buffer(5)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint r = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    uint b0 = tgid.y * 8u;
    if (r >= p.N || b0 >= p.M) return;
    uint nb = min(8u, p.M - b0);
    device const char* wr = W + (uint64_t)r * p.K;
    device const half* sr = S + (uint64_t)r * (p.K >> 5);
    switch (nb) {
        case 1u: gemv_q8_mb_1r<1u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        case 2u: gemv_q8_mb_1r<2u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        case 3u: gemv_q8_mb_1r<3u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        case 4u: gemv_q8_mb_1r<4u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        case 5u: gemv_q8_mb_1r<5u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        case 6u: gemv_q8_mb_1r<6u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        case 7u: gemv_q8_mb_1r<7u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        default: gemv_q8_mb_1r<8u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
    }
}

template <uint NB>
inline void gemv_q8_gu_silu_1r(
    device const bfloat* X, device const char* gw, device const half* gs,
    device const char* uw, device const half* us, device bfloat* Y,
    uint b0, uint r, constant Q8GemvParams& p, uint lane
) {
    float ag[NB], au[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { ag[i] = 0.0f; au[i] = 0.0f; }
    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        float gsc = (float)gs[k >> 5], usc = (float)us[k >> 5];
        device const uint4* gp = (device const uint4*)(gw + k);
        device const uint4* up = (device const uint4*)(uw + k);
        uint4 gq0 = gp[0], gq1 = gp[1];
        uint4 uq0 = up[0], uq1 = up[1];
        float4 g0=float4(as_type<char4>(gq0.x)), g1=float4(as_type<char4>(gq0.y)),
               g2=float4(as_type<char4>(gq0.z)), g3=float4(as_type<char4>(gq0.w)),
               g4=float4(as_type<char4>(gq1.x)), g5=float4(as_type<char4>(gq1.y)),
               g6=float4(as_type<char4>(gq1.z)), g7=float4(as_type<char4>(gq1.w));
        float4 u0=float4(as_type<char4>(uq0.x)), u1=float4(as_type<char4>(uq0.y)),
               u2=float4(as_type<char4>(uq0.z)), u3=float4(as_type<char4>(uq0.w)),
               u4=float4(as_type<char4>(uq1.x)), u5=float4(as_type<char4>(uq1.y)),
               u6=float4(as_type<char4>(uq1.z)), u7=float4(as_type<char4>(uq1.w));
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const ulong2* xp = (device const ulong2*)(X + (uint64_t)(b0 + i) * p.K + k);
            ulong2 xr0 = xp[0], xr1 = xp[1], xr2 = xp[2], xr3 = xp[3];
            float4 x0=float4(as_type<bfloat4>(xr0.x)), x1=float4(as_type<bfloat4>(xr0.y)),
                   x2=float4(as_type<bfloat4>(xr1.x)), x3=float4(as_type<bfloat4>(xr1.y)),
                   x4=float4(as_type<bfloat4>(xr2.x)), x5=float4(as_type<bfloat4>(xr2.y)),
                   x6=float4(as_type<bfloat4>(xr3.x)), x7=float4(as_type<bfloat4>(xr3.y));
            float tg = dot(g0,x0)+dot(g1,x1)+dot(g2,x2)+dot(g3,x3)+dot(g4,x4)+dot(g5,x5)+dot(g6,x6)+dot(g7,x7);
            float tu = dot(u0,x0)+dot(u1,x1)+dot(u2,x2)+dot(u3,x3)+dot(u4,x4)+dot(u5,x5)+dot(u6,x6)+dot(u7,x7);
            ag[i] = fma(tg, gsc, ag[i]);
            au[i] = fma(tu, usc, au[i]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float og = (float)(bfloat)simd_sum(ag[i]);
        float ou = (float)(bfloat)simd_sum(au[i]);
        if (lane == 0u) Y[(uint64_t)(b0 + i) * p.N + r] = (bfloat)(silu_f32(og) * ou);
    }
}

kernel void gemv_q8_gate_up_silu_mb(
    device const bfloat* X   [[buffer(0)]],
    device const char* Wg    [[buffer(1)]],
    device const half* Sg    [[buffer(2)]],
    device const char* Wu    [[buffer(3)]],
    device const half* Su    [[buffer(4)]],
    device bfloat* Y         [[buffer(5)]],
    constant Q8GemvParams& p [[buffer(6)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint r = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    uint b0 = tgid.y * 8u;
    if (r >= p.N || b0 >= p.M) return;
    uint nb = min(8u, p.M - b0);
    uint kg = p.K >> 5;
    device const char* gw = Wg + (uint64_t)r * p.K, *uw = Wu + (uint64_t)r * p.K;
    device const half* gs = Sg + (uint64_t)r * kg,  *us = Su + (uint64_t)r * kg;
    switch (nb) {
        case 1u: gemv_q8_gu_silu_1r<1u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 2u: gemv_q8_gu_silu_1r<2u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 3u: gemv_q8_gu_silu_1r<3u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 4u: gemv_q8_gu_silu_1r<4u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 5u: gemv_q8_gu_silu_1r<5u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 6u: gemv_q8_gu_silu_1r<6u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 7u: gemv_q8_gu_silu_1r<7u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        default: gemv_q8_gu_silu_1r<8u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
    }
}

struct Topk16Params { uint32_t B, V, chunks; };

kernel void topk16_f32_stage1(
    device const float* logits [[buffer(0)]],
    device float* part_vals    [[buffer(1)]],
    device int32_t* part_ids   [[buffer(2)]],
    constant Topk16Params& p   [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint chunk = tgid.x, b = tgid.y;
    if (chunk >= p.chunks || b >= p.B) return;
    uint start = chunk * 1024u, end = min(start + 1024u, p.V);
    device const float* row = logits + (uint64_t)b * p.V;
    float lv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    int32_t li[4] = {0, 0, 0, 0};
    uint n_loc = 0u;
    for (uint i = start + tid; i < end; i += 256u) {
        float v = row[i]; int32_t idx = (int32_t)i;
        uint pos = n_loc;
        while (pos > 0u && v > lv[pos - 1u]) { lv[pos] = lv[pos - 1u]; li[pos] = li[pos - 1u]; --pos; }
        lv[pos] = v; li[pos] = idx; ++n_loc;
    }
    uint ptr = 0u;
    threadgroup float sv[8];
    threadgroup int32_t si[8];
    uint64_t base = ((uint64_t)b * p.chunks + chunk) * 16u;
    for (uint k = 0u; k < 16u; ++k) {
        float mv = (ptr < n_loc) ? lv[ptr] : -INFINITY;
        int32_t mi = (ptr < n_loc) ? li[ptr] : 0;
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(mv, off); int32_t oi = simd_shuffle_down(mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0u) { sv[sg] = mv; si[sg] = mi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            mv = (lane < 8u) ? sv[lane] : -INFINITY;
            mi = (lane < 8u) ? si[lane] : 0;
            for (uint off = 4u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_down(mv, off); int32_t oi = simd_shuffle_down(mi, off);
                if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
            }
            if (lane == 0u) { part_vals[base + k] = mv; part_ids[base + k] = mi; sv[0] = mv; si[0] = mi; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ptr < n_loc && li[ptr] == si[0]) ++ptr;
    }
}

kernel void topk16_f32_stage2(
    device const float* part_vals  [[buffer(0)]],
    device const int32_t* part_ids [[buffer(1)]],
    device float* out_vals         [[buffer(2)]],
    device int32_t* out_ids        [[buffer(3)]],
    constant Topk16Params& p       [[buffer(4)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    uint total = p.chunks * 16u;
    device const float* pv = part_vals + (uint64_t)b * total;
    device const int32_t* pi = part_ids + (uint64_t)b * total;
    float lv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    int32_t li[4] = {0, 0, 0, 0};
    for (uint i = tid; i < total; i += 256u) {
        float v = pv[i]; int32_t id = pi[i];
        if (v > lv[3]) {
            if (v > lv[0])      { lv[3]=lv[2]; li[3]=li[2]; lv[2]=lv[1]; li[2]=li[1]; lv[1]=lv[0]; li[1]=li[0]; lv[0]=v; li[0]=id; }
            else if (v > lv[1]) { lv[3]=lv[2]; li[3]=li[2]; lv[2]=lv[1]; li[2]=li[1]; lv[1]=v; li[1]=id; }
            else if (v > lv[2]) { lv[3]=lv[2]; li[3]=li[2]; lv[2]=v; li[2]=id; }
            else                { lv[3]=v; li[3]=id; }
        }
    }
    uint ptr = 0u;
    threadgroup float sv[8];
    threadgroup int32_t si[8];
    for (uint k = 0u; k < 16u; ++k) {
        float mv = (ptr < 4u) ? lv[ptr] : -INFINITY;
        int32_t mi = (ptr < 4u) ? li[ptr] : 0;
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(mv, off); int32_t oi = simd_shuffle_down(mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0u) { sv[sg] = mv; si[sg] = mi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            mv = (lane < 8u) ? sv[lane] : -INFINITY;
            mi = (lane < 8u) ? si[lane] : 0;
            for (uint off = 4u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_down(mv, off); int32_t oi = simd_shuffle_down(mi, off);
                if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
            }
            if (lane == 0u) { out_vals[(uint64_t)b * 16u + k] = mv; out_ids[(uint64_t)b * 16u + k] = mi; sv[0] = mv; si[0] = mi; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ptr < 4u && li[ptr] == si[0]) ++ptr;
    }
}

// Move 37 R5 Wave 2 (oMLX PR #6203 inspired): Exact GPU Batched Top-K (1 <= K <= 64) + Argmax!
// Eliminates 281 us/row CPU 248K-vocab logit scan on T>0 verify (1.4ms/step at c1, 9ms/step at c4, 36ms/step at c32!).
struct TopkDynParams { uint32_t B, V, chunks, K; };

kernel void topk_f32_stage1(
    device const float* logits [[buffer(0)]],
    device float* part_vals    [[buffer(1)]],
    device int32_t* part_ids   [[buffer(2)]],
    constant TopkDynParams& p  [[buffer(3)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint chunk = tgid.x, b = tgid.y;
    if (chunk >= p.chunks || b >= p.B) return;
    uint start = chunk * 1024u, end = min(start + 1024u, p.V);
    device const float* row = logits + (uint64_t)b * p.V;
    float lv[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
    int32_t li[4] = {0, 0, 0, 0};
    uint n_loc = 0u;
    for (uint i = start + tid; i < end; i += 256u) {
        float v = row[i]; int32_t idx = (int32_t)i;
        uint pos = n_loc;
        while (pos > 0u && v > lv[pos - 1u]) { lv[pos] = lv[pos - 1u]; li[pos] = li[pos - 1u]; --pos; }
        lv[pos] = v; li[pos] = idx; ++n_loc;
    }
    uint ptr = 0u;
    threadgroup float sv[8];
    threadgroup int32_t si[8];
    uint64_t base = ((uint64_t)b * p.chunks + chunk) * p.K;
    for (uint k = 0u; k < p.K; ++k) {
        float mv = (ptr < n_loc) ? lv[ptr] : -INFINITY;
        int32_t mi = (ptr < n_loc) ? li[ptr] : 0;
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(mv, off); int32_t oi = simd_shuffle_down(mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0u) { sv[sg] = mv; si[sg] = mi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            mv = (lane < 8u) ? sv[lane] : -INFINITY;
            mi = (lane < 8u) ? si[lane] : 0;
            for (uint off = 4u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_down(mv, off); int32_t oi = simd_shuffle_down(mi, off);
                if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
            }
            if (lane == 0u) { part_vals[base + k] = mv; part_ids[base + k] = mi; sv[0] = mv; si[0] = mi; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ptr < n_loc && li[ptr] == si[0]) ++ptr;
    }
}

kernel void topk_f32_stage2(
    device const float* part_vals  [[buffer(0)]],
    device const int32_t* part_ids [[buffer(1)]],
    device float* out_vals         [[buffer(2)]],
    device int32_t* out_ids        [[buffer(3)]],
    device int32_t* argmax_out     [[buffer(4)]],
    constant TopkDynParams& p      [[buffer(5)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    uint total = p.chunks * p.K;
    device const float* pv = part_vals + (uint64_t)b * total;
    device const int32_t* pi = part_ids + (uint64_t)b * total;

    float lv[8];
    int32_t li[8];
    #pragma clang loop unroll(full)
    for (uint u = 0u; u < 8u; ++u) { lv[u] = -INFINITY; li[u] = 0; }
    for (uint i = tid; i < total; i += 256u) {
        float v = pv[i]; int32_t id = pi[i];
        if (v > lv[7] || (v == lv[7] && id < li[7])) {
            uint pos = 7u;
            while (pos > 0u && (v > lv[pos - 1u] || (v == lv[pos - 1u] && id < li[pos - 1u]))) {
                lv[pos] = lv[pos - 1u]; li[pos] = li[pos - 1u]; --pos;
            }
            lv[pos] = v; li[pos] = id;
        }
    }

    uint ptr = 0u;
    float ceil_v = INFINITY;
    int32_t ceil_i = -1;
    threadgroup float sv[8];
    threadgroup int32_t si[8];
    uint64_t obase = (uint64_t)b * p.K;
    for (uint k = 0u; k < p.K; ++k) {
        // Exact refill if a single thread ever contributed >8 elements to global top-K!
        if (ptr == 8u) {
            #pragma clang loop unroll(full)
            for (uint u = 0u; u < 8u; ++u) { lv[u] = -INFINITY; li[u] = 0; }
            for (uint i = tid; i < total; i += 256u) {
                float v = pv[i]; int32_t id = pi[i];
                if (v > ceil_v || (v == ceil_v && id <= ceil_i)) continue;
                if (v > lv[7] || (v == lv[7] && id < li[7])) {
                    uint pos = 7u;
                    while (pos > 0u && (v > lv[pos - 1u] || (v == lv[pos - 1u] && id < li[pos - 1u]))) {
                        lv[pos] = lv[pos - 1u]; li[pos] = li[pos - 1u]; --pos;
                    }
                    lv[pos] = v; li[pos] = id;
                }
            }
            ptr = 0u;
        }
        float mv = lv[ptr];
        int32_t mi = li[ptr];
        for (uint off = 16u; off > 0u; off >>= 1) {
            float ov = simd_shuffle_down(mv, off); int32_t oi = simd_shuffle_down(mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0u) { sv[sg] = mv; si[sg] = mi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            mv = (lane < 8u) ? sv[lane] : -INFINITY;
            mi = (lane < 8u) ? si[lane] : 0;
            for (uint off = 4u; off > 0u; off >>= 1) {
                float ov = simd_shuffle_down(mv, off); int32_t oi = simd_shuffle_down(mi, off);
                if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
            }
            if (lane == 0u) {
                out_vals[obase + k] = mv;
                out_ids[obase + k] = mi;
                if (k == 0u) argmax_out[b] = mi;
                sv[0] = mv; si[0] = mi;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ceil_v = sv[0]; ceil_i = si[0];
        if (ptr < 8u && li[ptr] == ceil_i) ++ptr;
    }
}

struct DFlashConcatParams { uint32_t B, H; };
kernel void dflash_concat8_bf16(
    device const bfloat* h0 [[buffer(0)]],
    device const bfloat* h1 [[buffer(1)]],
    device const bfloat* h2 [[buffer(2)]],
    device const bfloat* h3 [[buffer(3)]],
    device const bfloat* h4 [[buffer(4)]],
    device const bfloat* h5 [[buffer(5)]],
    device const bfloat* h6 [[buffer(6)]],
    device const bfloat* h7 [[buffer(7)]],
    device bfloat* out      [[buffer(8)]],
    constant DFlashConcatParams& p [[buffer(9)]],
    uint tgid               [[threadgroup_position_in_grid]],
    uint tid                [[thread_index_in_threadgroup]]
) {
    if (tgid >= p.B) return;
    uint H4 = p.H >> 2;
    device bfloat4* d = (device bfloat4*)(out + (uint64_t)tgid * (8u * p.H));
    device const bfloat4* s0 = (device const bfloat4*)(h0 + (uint64_t)tgid * p.H);
    device const bfloat4* s1 = (device const bfloat4*)(h1 + (uint64_t)tgid * p.H);
    device const bfloat4* s2 = (device const bfloat4*)(h2 + (uint64_t)tgid * p.H);
    device const bfloat4* s3 = (device const bfloat4*)(h3 + (uint64_t)tgid * p.H);
    device const bfloat4* s4 = (device const bfloat4*)(h4 + (uint64_t)tgid * p.H);
    device const bfloat4* s5 = (device const bfloat4*)(h5 + (uint64_t)tgid * p.H);
    device const bfloat4* s6 = (device const bfloat4*)(h6 + (uint64_t)tgid * p.H);
    device const bfloat4* s7 = (device const bfloat4*)(h7 + (uint64_t)tgid * p.H);
    for (uint i = tid; i < H4; i += 256u) {
        d[0u*H4+i]=s0[i]; d[1u*H4+i]=s1[i]; d[2u*H4+i]=s2[i]; d[3u*H4+i]=s3[i];
        d[4u*H4+i]=s4[i]; d[5u*H4+i]=s5[i]; d[6u*H4+i]=s6[i]; d[7u*H4+i]=s7[i];
    }
}

struct DraftConvParams { uint32_t B, H, group_size, num_groups, block_size, side, has_norm; float eps; };

kernel void dflash2_conv_prepare(
    device const bfloat* x           [[buffer(0)]],
    device const bfloat* proj        [[buffer(1)]],
    device const bfloat* base_kernel [[buffer(2)]],
    device bfloat* out               [[buffer(3)]],
    constant DraftConvParams& p      [[buffer(4)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    uint pos_in_blk = b % p.block_size;
    uint64_t cur_off = (uint64_t)b * p.H;
    uint64_t prv_off = (pos_in_blk > 0u) ? ((uint64_t)(b - 1u) * p.H) : 0ull;
    uint64_t p0 = (((uint64_t)b * 2ull + p.side) * 2ull + 0ull) * p.num_groups;
    uint64_t p1 = (((uint64_t)b * 2ull + p.side) * 2ull + 1ull) * p.num_groups;
    uint64_t bk0 = ((uint64_t)p.side * 2ull + 0ull) * p.H;
    uint64_t bk1 = ((uint64_t)p.side * 2ull + 1ull) * p.H;
    device const bfloat4* bk0_4 = (device const bfloat4*)(base_kernel + bk0);
    device const bfloat4* bk1_4 = (device const bfloat4*)(base_kernel + bk1);
    device const bfloat4* xc_4  = (device const bfloat4*)(x + cur_off);
    device const bfloat4* xp_4  = (device const bfloat4*)(x + prv_off);
    device bfloat4*       out_4 = (device bfloat4*)(out + cur_off);
    uint H4 = p.H >> 2;
    for (uint i = tid; i < H4; i += 256u) {
        uint g = (i << 2) >> 4; // group_size == 16 -> 4 contiguous elems share 1 group!
        float4 c0 = float4(bk0_4[i]) + (float)proj[p0 + g];
        float4 v  = c0 * float4(xc_4[i]);
        if (pos_in_blk > 0u) {
            float4 c1 = float4(bk1_4[i]) + (float)proj[p1 + g];
            v = fma(c1, float4(xp_4[i]), v);
        }
        out_4[i] = bfloat4(v);
    }
}

kernel void dflash2_conv_finish_add_norm(
    device const bfloat* x           [[buffer(0)]],
    device const bfloat* proj        [[buffer(1)]],
    device const bfloat* base_kernel [[buffer(2)]],
    device const bfloat* res_in      [[buffer(3)]],
    device const bfloat* norm_w      [[buffer(4)]],
    device bfloat* res_out           [[buffer(5)]],
    device bfloat* normed_out        [[buffer(6)]],
    constant DraftConvParams& p      [[buffer(7)]],
    uint tgid                        [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    uint pos_in_blk = b % p.block_size;
    uint64_t cur_off = (uint64_t)b * p.H;
    uint64_t prv_off = (pos_in_blk > 0u) ? ((uint64_t)(b - 1u) * p.H) : 0ull;
    uint64_t p0 = (((uint64_t)b * 2ull + 1ull) * 2ull + 0ull) * p.num_groups;
    uint64_t p1 = (((uint64_t)b * 2ull + 1ull) * 2ull + 1ull) * p.num_groups;
    uint64_t bk0 = (1ull * 2ull + 0ull) * p.H;
    uint64_t bk1 = (1ull * 2ull + 1ull) * p.H;
    device const bfloat4* bk0_4 = (device const bfloat4*)(base_kernel + bk0);
    device const bfloat4* bk1_4 = (device const bfloat4*)(base_kernel + bk1);
    device const bfloat4* xc_4  = (device const bfloat4*)(x + cur_off);
    device const bfloat4* xp_4  = (device const bfloat4*)(x + prv_off);
    device const bfloat4* ri_4  = (device const bfloat4*)(res_in + cur_off);
    device bfloat4*       ro_4  = (device bfloat4*)(res_out + cur_off);
    device const bfloat4* nw_4  = (device const bfloat4*)norm_w;
    device bfloat4*       no_4  = (device bfloat4*)(normed_out + cur_off);
    uint H4 = p.H >> 2;
    float ss = 0.0f;
    bfloat4 r_reg[2];
    for (uint it = 0u; it < 2u; ++it) {
        uint i = tid + it * 256u;
        if (i < H4) {
            uint g = (i << 2) >> 4;
            float4 c0 = float4(bk0_4[i]) + (float)proj[p0 + g];
            float4 cv = c0 * float4(xc_4[i]);
            if (pos_in_blk > 0u) {
                float4 c1 = float4(bk1_4[i]) + (float)proj[p1 + g];
                cv = fma(c1, float4(xp_4[i]), cv);
            }
            bfloat4 rbf = bfloat4(float4(ri_4[i]) + float4(bfloat4(cv)));
            ro_4[i] = rbf;
            r_reg[it] = rbf;
            float4 rf = float4(rbf);
            ss += dot(rf, rf);
        }
    }
    if (p.has_norm) {
        threadgroup float sbuf[8];
        float inv = metal::precise::rsqrt(block_sum<256>(ss, sbuf, lane, sg) / (float)p.H + p.eps);
        for (uint it = 0u; it < 2u; ++it) {
            uint i = tid + it * 256u;
            if (i < H4) no_4[i] = bfloat4(float4(r_reg[it]) * inv * float4(nw_4[i]));
        }
    }
}

struct DFlash2HeadParams { uint32_t B, n_heads, start_pos, write_kv, ring_cap; float eps, rope_theta; };

kernel void dflash2_qk_norm_rope(
    device const bfloat* x        [[buffer(0)]],
    device const bfloat* norm_w   [[buffer(1)]],
    device bfloat* out            [[buffer(2)]],
    constant DFlash2HeadParams& p [[buffer(3)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (h >= p.n_heads || b >= p.B) return;
    device const bfloat* src = x + ((uint64_t)b * p.n_heads + h) * 128u;
    float v = (float)src[tid];
    threadgroup float sbuf[4], tmp[128];
    float ss = block_sum<128>(v * v, sbuf, lane, sg);
    float inv = metal::precise::rsqrt(ss / 128.0f + p.eps);
    tmp[tid] = (float)(bfloat)(v * inv * (float)norm_w[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint pos = p.start_pos + b;
    uint dst_r = p.write_kv ? (pos & (p.ring_cap - 1u)) : b;
    device bfloat* dst = out + ((uint64_t)dst_r * p.n_heads + h) * 128u;
    uint fi = (tid < 64u) ? tid : (tid - 64u);
    float c, s;
    df_rope_sincos((int32_t)pos, fi, c, s);
    float x0 = tmp[fi], x1 = tmp[fi + 64u];
    dst[tid] = (bfloat)((tid < 64u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s));
}

kernel void dflash2_v_write_ring(
    device const bfloat* v_in     [[buffer(0)]],
    device bfloat* v_ring         [[buffer(1)]],
    constant DFlash2HeadParams& p [[buffer(2)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (h >= p.n_heads || b >= p.B) return;
    uint dst_r = (p.start_pos + b) & (p.ring_cap - 1u);
    v_ring[((uint64_t)dst_r * p.n_heads + h) * 128u + tid] = v_in[((uint64_t)b * p.n_heads + h) * 128u + tid];
}

struct DFlash2AttnParams { uint32_t q_len, ctx_end, window, ring_cap; float scale; };
kernel void dflash2_noncausal_sdpa(
    device const bfloat* q_noise [[buffer(0)]],
    device const bfloat* k_ring  [[buffer(1)]],
    device const bfloat* v_ring  [[buffer(2)]],
    device const bfloat* k_noise [[buffer(3)]],
    device const bfloat* v_noise [[buffer(4)]],
    device bfloat* out           [[buffer(5)]],
    constant DFlash2AttnParams& p[[buffer(6)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, qb = tgid.y;
    if (h >= 32u || qb >= p.q_len) return;
    uint kvh = h >> 2;
    device const bfloat4* qp = (device const bfloat4*)(q_noise + ((uint64_t)qb * 32u + h) * 128u);
    float4 q4 = float4(qp[lane]) * p.scale;
    uint total_end = p.ctx_end + p.q_len;
    uint kv_start = (total_end > p.window) ? (total_end - p.window) : 0u;
    uint mask = p.ring_cap - 1u;
    float m = -INFINITY, l = 0.0f;
    float4 o = float4(0.0f);
    for (uint pos = kv_start + sg; pos < p.ctx_end; pos += 8u) {
        uint cp = pos & mask;
        device const bfloat4* kp = (device const bfloat4*)(k_ring + ((uint64_t)cp * 8u + kvh) * 128u);
        float sc = simd_sum(dot(q4, float4(kp[lane])));
        float mn = max(m, sc);
        float a = (m == -INFINITY) ? 0.0f : exp(m - mn), be = exp(sc - mn);
        l = l * a + be; m = mn;
        device const bfloat4* vp = (device const bfloat4*)(v_ring + ((uint64_t)cp * 8u + kvh) * 128u);
        o = o * a + float4(vp[lane]) * be;
    }
    if (sg < p.q_len) {
        device const bfloat4* kp = (device const bfloat4*)(k_noise + ((uint64_t)sg * 8u + kvh) * 128u);
        float sc = simd_sum(dot(q4, float4(kp[lane])));
        float mn = max(m, sc);
        float a = (m == -INFINITY) ? 0.0f : exp(m - mn), be = exp(sc - mn);
        l = l * a + be; m = mn;
        device const bfloat4* vp = (device const bfloat4*)(v_noise + ((uint64_t)sg * 8u + kvh) * 128u);
        o = o * a + float4(vp[lane]) * be;
    }
    threadgroup float tg_m[8], tg_l[8];
    threadgroup float4 tg_o[8][32];
    if (lane == 0u) { tg_m[sg] = m; tg_l[sg] = l; }
    tg_o[sg][lane] = o;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float gm = -INFINITY;
        for (uint s = 0u; s < 8u; ++s) gm = max(gm, tg_m[s]);
        float gl = 0.0f; float4 go = float4(0.0f);
        for (uint s = 0u; s < 8u; ++s) {
            if (tg_m[s] > -INFINITY) {
                float w = exp(tg_m[s] - gm);
                gl += tg_l[s] * w; go += tg_o[s][lane] * w;
            }
        }
        float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        ((device bfloat4*)(out + ((uint64_t)qb * 32u + h) * 128u))[lane] = bfloat4(go * inv_l);
    }
}

kernel void dflash2_qk_norm_rope_batch(
    device const bfloat* x        [[buffer(0)]],
    device const bfloat* norm_w   [[buffer(1)]],
    device const uint32_t* pos_ids[[buffer(2)]],
    device bfloat* out            [[buffer(3)]],
    constant DFlash2HeadParams& p [[buffer(4)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (h >= p.n_heads || b >= p.B) return;
    device const bfloat* src = x + ((uint64_t)b * p.n_heads + h) * 128u;
    float v = (float)src[tid];
    threadgroup float sbuf[4], tmp[128];
    float ss = block_sum<128>(v * v, sbuf, lane, sg);
    float inv = metal::precise::rsqrt(ss / 128.0f + p.eps);
    tmp[tid] = (float)(bfloat)(v * inv * (float)norm_w[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint pos = pos_ids[b];
    device bfloat* dst = out + ((uint64_t)b * p.n_heads + h) * 128u;
    uint fi = (tid < 64u) ? tid : (tid - 64u);
    float c, s;
    df_rope_sincos((int32_t)pos, fi, c, s);
    float x0 = tmp[fi], x1 = tmp[fi + 64u];
    dst[tid] = (bfloat)((tid < 64u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s));
}

struct DFlash2BatchAttnParams { uint32_t B_streams, block_size, window, ring_cap, kv_stride; float scale; };
kernel void dflash2_noncausal_sdpa_batch(
    device const bfloat* q_noise      [[buffer(0)]],
    device const bfloat* k_ring_all   [[buffer(1)]],
    device const bfloat* v_ring_all   [[buffer(2)]],
    device const bfloat* k_noise      [[buffer(3)]],
    device const bfloat* v_noise      [[buffer(4)]],
    device const int32_t* stream_slots[[buffer(5)]],
    device const uint32_t* ctx_ends   [[buffer(6)]],
    device const uint32_t* ctx_starts [[buffer(7)]],
    device bfloat* out                [[buffer(8)]],
    constant DFlash2BatchAttnParams& p[[buffer(9)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, qb = tgid.y;
    uint B_tot = p.B_streams * p.block_size;
    if (h >= 32u || qb >= B_tot) return;
    uint blk = qb / p.block_size;
    uint blk_base = blk * p.block_size;
    uint slot = (uint)stream_slots[blk];
    uint ctx_end = ctx_ends[blk];
    uint ctx_start = ctx_starts[blk];
    uint kvh = h >> 2;
    device const bfloat* k_ring = k_ring_all + (uint64_t)slot * p.kv_stride;
    device const bfloat* v_ring = v_ring_all + (uint64_t)slot * p.kv_stride;
    device const bfloat4* qp = (device const bfloat4*)(q_noise + ((uint64_t)qb * 32u + h) * 128u);
    float4 q4 = float4(qp[lane]) * p.scale;
    uint total_end = ctx_end + p.block_size;
    uint kv_start = max(ctx_start, (total_end > p.window) ? (total_end - p.window) : 0u);
    uint mask = p.ring_cap - 1u;
    float m = -INFINITY, l = 0.0f;
    float4 o = float4(0.0f);
    for (uint pos = kv_start + sg; pos < ctx_end; pos += 8u) {
        uint cp = pos & mask;
        device const bfloat4* kp = (device const bfloat4*)(k_ring + ((uint64_t)cp * 8u + kvh) * 128u);
        float sc = simd_sum(dot(q4, float4(kp[lane])));
        float mn = max(m, sc);
        float a = (m == -INFINITY) ? 0.0f : exp(m - mn), be = exp(sc - mn);
        l = l * a + be; m = mn;
        device const bfloat4* vp = (device const bfloat4*)(v_ring + ((uint64_t)cp * 8u + kvh) * 128u);
        o = o * a + float4(vp[lane]) * be;
    }
    if (sg < p.block_size) {
        uint kb = blk_base + sg;
        device const bfloat4* kp = (device const bfloat4*)(k_noise + ((uint64_t)kb * 8u + kvh) * 128u);
        float sc = simd_sum(dot(q4, float4(kp[lane])));
        float mn = max(m, sc);
        float a = (m == -INFINITY) ? 0.0f : exp(m - mn), be = exp(sc - mn);
        l = l * a + be; m = mn;
        device const bfloat4* vp = (device const bfloat4*)(v_noise + ((uint64_t)kb * 8u + kvh) * 128u);
        o = o * a + float4(vp[lane]) * be;
    }
    threadgroup float tg_m[8], tg_l[8];
    threadgroup float4 tg_o[8][32];
    if (lane == 0u) { tg_m[sg] = m; tg_l[sg] = l; }
    tg_o[sg][lane] = o;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float gm = -INFINITY;
        for (uint s = 0u; s < 8u; ++s) gm = max(gm, tg_m[s]);
        float gl = 0.0f; float4 go = float4(0.0f);
        for (uint s = 0u; s < 8u; ++s) {
            if (tg_m[s] > -INFINITY) {
                float w = exp(tg_m[s] - gm);
                gl += tg_l[s] * w; go += tg_o[s][lane] * w;
            }
        }
        float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        ((device bfloat4*)(out + ((uint64_t)qb * 32u + h) * 128u))[lane] = bfloat4(go * inv_l);
    }
}

struct GatherPredParams { uint32_t B_streams, H, K_pred; };
kernel void dflash2_gather_pred_rows(
    device const bfloat* src     [[buffer(0)]],
    device bfloat* dst           [[buffer(1)]],
    constant GatherPredParams& p [[buffer(2)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    uint kp = p.K_pred ? p.K_pred : 7u;
    uint total = p.B_streams * kp;
    if (tgid >= total) return;
    uint blk = tgid / kp;
    uint k   = tgid % kp;
    uint src_row = blk * 8u + 1u + k;
    uint H4 = p.H >> 2;
    device const bfloat4* sp = (device const bfloat4*)(src + (uint64_t)src_row * p.H);
    device bfloat4* dp       = (device bfloat4*)(dst + (uint64_t)tgid * p.H);
    for (uint i = tid; i < H4; i += 256u) dp[i] = sp[i];
}

// ============================================================================
// 10. Exp 6 Accelerators: Q8_0 NAX (DFlash2 6L), Pruned MLX4 NAX Draft LM Head
// ============================================================================

struct PairElemParams { uint32_t n; };
kernel void silu_pair_bf16(
    device const bfloat* g [[buffer(0)]],
    device const bfloat* u [[buffer(1)]],
    device bfloat* out     [[buffer(2)]],
    constant PairElemParams& p [[buffer(3)]],
    uint tid               [[thread_position_in_grid]]
) {
    uint i = tid * 4u;
    if (i >= p.n) return;
    float4 gv = float4(*(device const bfloat4*)(g + i));
    float4 uv = float4(*(device const bfloat4*)(u + i));
    *(device bfloat4*)(out + i) = bfloat4(float4(
        silu_f32(gv.x) * uv.x, silu_f32(gv.y) * uv.y,
        silu_f32(gv.z) * uv.z, silu_f32(gv.w) * uv.w));
}

// Double-buffered Q8_0 (g32) -> BF16 -> Metal 4.1 NAX GEMM (BM x 64 x 64, 16KB TG mem!)
template <int BM>
inline void gemm_q8_nax_impl(
    device bfloat* A, device const char* W, device const half* S,
    device const bfloat* aux, device void* C, constant Q8GemvParams& p,
    threadgroup bfloat* smW_pair, uint2 tgid, uint tid
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    uint m0 = tgid.y * (uint)BM;
    if (n0 >= p.N || m0 >= p.M) return;

    auto tA    = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW0 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW_pair, extents<int32_t, 64, 64>());
    auto tSmW1 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW_pair + 4096, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(BM, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kg = p.K >> 5; // group_size = 32!
    uint r_loc = tid >> 1;          // 0..63
    uint c_off = (tid & 1u) * 32u;  // 0 or 32 (exact 1 Q8_0 group!)
    uint r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);

    uint buf = 0u;
    for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW_pair + buf * 4096u + r_loc * 64u + c_off);
        if (valid_r) {
            uint g = (k0 + c_off) >> 5;
            float sc = (float)S[(uint64_t)r_glob * kg + g];
            device const char* wp = W + (uint64_t)r_glob * p.K + k0 + c_off;
            uint4 qlo = *(device const uint4*)wp;
            uint4 qhi = *(device const uint4*)(wp + 16u);
            dst[0] = bfloat4(float4(as_type<char4>(qlo.x)) * sc);
            dst[1] = bfloat4(float4(as_type<char4>(qlo.y)) * sc);
            dst[2] = bfloat4(float4(as_type<char4>(qlo.z)) * sc);
            dst[3] = bfloat4(float4(as_type<char4>(qlo.w)) * sc);
            dst[4] = bfloat4(float4(as_type<char4>(qhi.x)) * sc);
            dst[5] = bfloat4(float4(as_type<char4>(qhi.y)) * sc);
            dst[6] = bfloat4(float4(as_type<char4>(qhi.z)) * sc);
            dst[7] = bfloat4(float4(as_type<char4>(qhi.w)) * sc);
        } else {
            for (uint i = 0u; i < 8u; ++i) dst[i] = bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        if (buf == 0u) op.run(mA, tSmW0, cC);
        else           op.run(mA, tSmW1, cC);
        buf ^= 1u;
    }

    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * p.N + col;
                float val = cC[i];
                if (add_r) val += (float)aux[off];
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)val;
                else       ((device float*)C)[off]  = val;
            }
        }
    }
}

kernel void gemm_q8_nax_m8(
    device bfloat* A [[buffer(0)]], device const char* W [[buffer(1)]], device const half* S [[buffer(2)]],
    device const bfloat* aux [[buffer(3)]], device void* C [[buffer(4)]], constant Q8GemvParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[8192]; gemm_q8_nax_impl<8>(A, W, S, aux, C, p, smW, tgid, tid); }

kernel void gemm_q8_nax_m32(
    device bfloat* A [[buffer(0)]], device const char* W [[buffer(1)]], device const half* S [[buffer(2)]],
    device const bfloat* aux [[buffer(3)]], device void* C [[buffer(4)]], constant Q8GemvParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[8192]; gemm_q8_nax_impl<32>(A, W, S, aux, C, p, smW, tgid, tid); }

// Move 37 R3: 4-SG 8 KB Coalesced BN=32 BK=128 Pruned Draft LM Head NAX (2x occupancy, 2x faster!)
struct PrunedLmNaxParams { uint32_t M, V_head, V_tail, V_tail_off, K; };

template <int BM>
inline void draft_lm_nax_impl(
    device bfloat* A, device const uint32_t* W, device const bfloat* S, device const bfloat* B_bias,
    device float* C, constant PrunedLmNaxParams& p, threadgroup bfloat* smW, uint2 tgid, uint tid
) {
    uint V_tot = p.V_head + p.V_tail;
    uint num_n = (V_tot + 31u) >> 5;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 32u;
    uint m0 = tgid.y * (uint)BM;
    if (n0 >= V_tot || m0 >= p.M) return;

    auto tA   = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(smW, extents<int32_t, 128, 32>());

    constexpr auto desc = matmul2d_descriptor(BM, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kw = p.K >> 3, kg = p.K >> 6;
    uint r_loc = tid >> 2, c_off = (tid & 3u) * 32u;
    uint c_glob = n0 + r_loc;
    bool valid_r = (c_glob < V_tot);
    uint r_real = (c_glob < p.V_head) ? c_glob : (p.V_tail_off + (c_glob - p.V_head));
    threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW + r_loc * 128u + c_off);

    for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
        if (valid_r) {
            uint g = (k0 + c_off) >> 6;
            float sc = (float)S[(uint64_t)r_real * kg + g];
            float bi = (float)B_bias[(uint64_t)r_real * kg + g];
            uint4 q = *(device const uint4*)(W + (uint64_t)r_real * kw + ((k0 + c_off) >> 3));
            unpack_u4_8_to_bf4(q.x, sc, bi, dst + 0u);
            unpack_u4_8_to_bf4(q.y, sc, bi, dst + 2u);
            unpack_u4_8_to_bf4(q.z, sc, bi, dst + 4u);
            unpack_u4_8_to_bf4(q.w, sc, bi, dst + 6u);
        } else {
            for (uint i = 0u; i < 8u; ++i) dst[i] = bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        op.run(mA, tSmW, cC);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
            if (row < p.M && col < V_tot) C[(uint64_t)row * V_tot + col] = cC[i];
        }
    }
}

kernel void draft_lm_nax_m8(
    device bfloat* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* C [[buffer(4)]], constant PrunedLmNaxParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; draft_lm_nax_impl<8>(A, W, S, B_bias, C, p, smW, tgid, tid); }

// Move 37 R3: Zero-Barrier 1-Group/Lane half4 MLX4 LM Head (K=2048, M=1..8, 4 rows/TG!)
// Reads X from L1, 1 full g64 group/lane -> ZERO K-loop, ZERO smW, ZERO barriers!
template <uint NB>
inline void draft_lm_mlx4_h4_1r(
    device const bfloat* X, device const uint32_t* W, device const bfloat* S, device const bfloat* B_bias,
    device float* C, uint c_glob, uint r_real, uint V_tot, constant PrunedLmNaxParams& p, uint lane
) {
    uint kw = p.K >> 3; // 256
    uint kg = p.K >> 6; // 32
    uint k0 = lane * 64u;
    uint ko = k0 >> 3;  // lane * 8

    float sc = (float)S[(uint64_t)r_real * kg + lane];
    float bi = (float)B_bias[(uint64_t)r_real * kg + lane];
    uint4 qa = *(device const uint4*)(W + (uint64_t)r_real * kw + ko);
    uint4 qb = *(device const uint4*)(W + (uint64_t)r_real * kw + ko + 4u);

    float tv[NB], sx[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { tv[i] = 0.0f; sx[i] = 0.0f; }

    // First half of g64 group (32 elems: qa.x, qa.y, qa.z, qa.w)
    {
        half4 we0 = half4(as_type<uchar4>(qa.x & 0x0F0F0F0Fu)), wo0 = half4(as_type<uchar4>((qa.x >> 4) & 0x0F0F0F0Fu));
        half4 we1 = half4(as_type<uchar4>(qa.y & 0x0F0F0F0Fu)), wo1 = half4(as_type<uchar4>((qa.y >> 4) & 0x0F0F0F0Fu));
        half4 we2 = half4(as_type<uchar4>(qa.z & 0x0F0F0F0Fu)), wo2 = half4(as_type<uchar4>((qa.z >> 4) & 0x0F0F0F0Fu));
        half4 we3 = half4(as_type<uchar4>(qa.w & 0x0F0F0F0Fu)), wo3 = half4(as_type<uchar4>((qa.w >> 4) & 0x0F0F0F0Fu));
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const ulong2* xp = (device const ulong2*)(X + (uint64_t)i * p.K + k0);
            ulong2 r0 = xp[0], r1 = xp[1], r2 = xp[2], r3 = xp[3];
            half4 h0 = half4(as_type<bfloat4>(r0.x)), h1 = half4(as_type<bfloat4>(r0.y));
            half4 h2 = half4(as_type<bfloat4>(r1.x)), h3 = half4(as_type<bfloat4>(r1.y));
            half4 h4 = half4(as_type<bfloat4>(r2.x)), h5 = half4(as_type<bfloat4>(r2.y));
            half4 h6 = half4(as_type<bfloat4>(r3.x)), h7 = half4(as_type<bfloat4>(r3.y));
            half4 xs = ((h0 + h1) + (h2 + h3)) + ((h4 + h5) + (h6 + h7));
            sx[i] = (float)(xs.x + xs.y) + (float)(xs.z + xs.w);
            tv[i] = ((float)dot(we0, half4(h0.x,h0.z,h1.x,h1.z)) + (float)dot(wo0, half4(h0.y,h0.w,h1.y,h1.w)))
                  + ((float)dot(we1, half4(h2.x,h2.z,h3.x,h3.z)) + (float)dot(wo1, half4(h2.y,h2.w,h3.y,h3.w)))
                  + ((float)dot(we2, half4(h4.x,h4.z,h5.x,h5.z)) + (float)dot(wo2, half4(h4.y,h4.w,h5.y,h5.w)))
                  + ((float)dot(we3, half4(h6.x,h6.z,h7.x,h7.z)) + (float)dot(wo3, half4(h6.y,h6.w,h7.y,h7.w)));
        }
    }
    // Second half of g64 group (32 elems: qb.x, qb.y, qb.z, qb.w)
    {
        half4 we0 = half4(as_type<uchar4>(qb.x & 0x0F0F0F0Fu)), wo0 = half4(as_type<uchar4>((qb.x >> 4) & 0x0F0F0F0Fu));
        half4 we1 = half4(as_type<uchar4>(qb.y & 0x0F0F0F0Fu)), wo1 = half4(as_type<uchar4>((qb.y >> 4) & 0x0F0F0F0Fu));
        half4 we2 = half4(as_type<uchar4>(qb.z & 0x0F0F0F0Fu)), wo2 = half4(as_type<uchar4>((qb.z >> 4) & 0x0F0F0F0Fu));
        half4 we3 = half4(as_type<uchar4>(qb.w & 0x0F0F0F0Fu)), wo3 = half4(as_type<uchar4>((qb.w >> 4) & 0x0F0F0F0Fu));
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const ulong2* xp = (device const ulong2*)(X + (uint64_t)i * p.K + k0 + 32u);
            ulong2 r0 = xp[0], r1 = xp[1], r2 = xp[2], r3 = xp[3];
            half4 h0 = half4(as_type<bfloat4>(r0.x)), h1 = half4(as_type<bfloat4>(r0.y));
            half4 h2 = half4(as_type<bfloat4>(r1.x)), h3 = half4(as_type<bfloat4>(r1.y));
            half4 h4 = half4(as_type<bfloat4>(r2.x)), h5 = half4(as_type<bfloat4>(r2.y));
            half4 h6 = half4(as_type<bfloat4>(r3.x)), h7 = half4(as_type<bfloat4>(r3.y));
            half4 xs = ((h0 + h1) + (h2 + h3)) + ((h4 + h5) + (h6 + h7));
            sx[i] += (float)(xs.x + xs.y) + (float)(xs.z + xs.w);
            tv[i] += ((float)dot(we0, half4(h0.x,h0.z,h1.x,h1.z)) + (float)dot(wo0, half4(h0.y,h0.w,h1.y,h1.w)))
                   + ((float)dot(we1, half4(h2.x,h2.z,h3.x,h3.z)) + (float)dot(wo1, half4(h2.y,h2.w,h3.y,h3.w)))
                   + ((float)dot(we2, half4(h4.x,h4.z,h5.x,h5.z)) + (float)dot(wo2, half4(h4.y,h4.w,h5.y,h5.w)))
                   + ((float)dot(we3, half4(h6.x,h6.z,h7.x,h7.z)) + (float)dot(wo3, half4(h6.y,h6.w,h7.y,h7.w)));
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float s = simd_sum(fma(tv[i], sc, sx[i] * bi));
        if (lane == 0u) C[(uint64_t)i * V_tot + c_glob] = s;
    }
}

kernel void draft_lm_mlx4_h4_mb(
    device const bfloat* X     [[buffer(0)]],
    device const uint32_t* W   [[buffer(1)]],
    device const bfloat* S     [[buffer(2)]],
    device const bfloat* B_bias[[buffer(3)]],
    device float* C            [[buffer(4)]],
    constant PrunedLmNaxParams& p [[buffer(5)]],
    uint tgid                  [[threadgroup_position_in_grid]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint V_tot = p.V_head + p.V_tail;
    uint num_tiles = (V_tot + 3u) >> 2;
    uint c_glob = stripe_tile_id(tgid, num_tiles) * 4u + sg;
    if (c_glob >= V_tot) return;
    uint r_real = (c_glob < p.V_head) ? c_glob : (p.V_tail_off + (c_glob - p.V_head));
    switch (p.M) {
        case 1u: draft_lm_mlx4_h4_1r<1u>(X, W, S, B_bias, C, c_glob, r_real, V_tot, p, lane); break;
        case 2u: draft_lm_mlx4_h4_1r<2u>(X, W, S, B_bias, C, c_glob, r_real, V_tot, p, lane); break;
        case 3u: draft_lm_mlx4_h4_1r<3u>(X, W, S, B_bias, C, c_glob, r_real, V_tot, p, lane); break;
        case 4u: draft_lm_mlx4_h4_1r<4u>(X, W, S, B_bias, C, c_glob, r_real, V_tot, p, lane); break;
        case 5u: draft_lm_mlx4_h4_1r<5u>(X, W, S, B_bias, C, c_glob, r_real, V_tot, p, lane); break;
        case 6u: draft_lm_mlx4_h4_1r<6u>(X, W, S, B_bias, C, c_glob, r_real, V_tot, p, lane); break;
        case 7u: draft_lm_mlx4_h4_1r<7u>(X, W, S, B_bias, C, c_glob, r_real, V_tot, p, lane); break;
        default: draft_lm_mlx4_h4_1r<8u>(X, W, S, B_bias, C, c_glob, r_real, V_tot, p, lane); break;
    }
}

kernel void draft_lm_nax_m32(
    device bfloat* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* C [[buffer(4)]], constant PrunedLmNaxParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; draft_lm_nax_impl<32>(A, W, S, B_bias, C, p, smW, tgid, tid); }

kernel void draft_lm_nax_m64(
    device bfloat* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* C [[buffer(4)]], constant PrunedLmNaxParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; draft_lm_nax_impl<64>(A, W, S, B_bias, C, p, smW, tgid, tid); }


struct DraftArgmaxBatchParams {
    uint32_t B, V_head, V_tail, V_tail_off, blocks, stride_a, off_a;
};

kernel void draft_argmax_scatter_batch(
    device const float* blk_val    [[buffer(0)]],
    device const int32_t* blk_idx  [[buffer(1)]],
    device int32_t* tok_out_a      [[buffer(2)]],
    device int32_t* tok_out_b      [[buffer(3)]],
    constant DraftArgmaxBatchParams& p [[buffer(4)]],
    uint tgid                      [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]]
) {
    uint b = tgid;
    if (b >= p.B) return;
    threadgroup float sv[256];
    threadgroup int32_t si[256];
    float best_v = -1e38f;
    int32_t best_i = 0;
    uint base = b * p.blocks;
    for (uint i = tid; i < p.blocks; i += 256u) {
        float v = blk_val[base + i];
        if (v > best_v) { best_v = v; best_i = blk_idx[base + i]; }
    }
    sv[tid] = best_v; si[tid] = best_i;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 128u; s > 0u; s >>= 1) {
        if (tid < s) {
            if (sv[tid + s] > sv[tid]) { sv[tid] = sv[tid + s]; si[tid] = si[tid + s]; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        int32_t raw = si[0];
        int32_t mapped = ((uint32_t)raw < p.V_head) ? raw : (int32_t)(p.V_tail_off + ((uint32_t)raw - p.V_head));
        tok_out_a[b * p.stride_a + p.off_a] = mapped;
        tok_out_b[b] = mapped;
    }
}

// ============================================================================
// 11. Move 37 R2: De-Interleaved Q4_0 (g32) DFlash2 GEMV + NAX (BN=32, BK=128)
//     + Single-Pass Batched Multi-Slot DFlash2 Ingest Kernels
// ============================================================================

struct Q4GemvParams { uint32_t M, N, K, flags; };

template <uint NB>
inline void gemv_q4_mb_1r(
    device const bfloat* X, device const uchar* wr, device const half* sr,
    device const bfloat* aux, device void* Y, uint b0, uint r,
    constant Q4GemvParams& p, uint lane
) {
    float a[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) a[i] = 0.0f;
    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        float sc = (float)sr[k >> 5];
        uint4 q = *(device const uint4*)(wr + (k >> 1));
        half4 w0 = half4(as_type<uchar4>(q.x & 0x0F0F0F0Fu)) - 8.0h;
        half4 w1 = half4(as_type<uchar4>(q.y & 0x0F0F0F0Fu)) - 8.0h;
        half4 w2 = half4(as_type<uchar4>(q.z & 0x0F0F0F0Fu)) - 8.0h;
        half4 w3 = half4(as_type<uchar4>(q.w & 0x0F0F0F0Fu)) - 8.0h;
        half4 w4 = half4(as_type<uchar4>((q.x >> 4) & 0x0F0F0F0Fu)) - 8.0h;
        half4 w5 = half4(as_type<uchar4>((q.y >> 4) & 0x0F0F0F0Fu)) - 8.0h;
        half4 w6 = half4(as_type<uchar4>((q.z >> 4) & 0x0F0F0F0Fu)) - 8.0h;
        half4 w7 = half4(as_type<uchar4>((q.w >> 4) & 0x0F0F0F0Fu)) - 8.0h;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const ulong2* xp = (device const ulong2*)(X + (uint64_t)(b0 + i) * p.K + k);
            ulong2 x01 = xp[0], x23 = xp[1], x45 = xp[2], x67 = xp[3];
            float tv = ((float)dot(w0, half4(as_type<bfloat4>(x01.x))) + (float)dot(w1, half4(as_type<bfloat4>(x01.y))))
                     + ((float)dot(w2, half4(as_type<bfloat4>(x23.x))) + (float)dot(w3, half4(as_type<bfloat4>(x23.y))))
                     + ((float)dot(w4, half4(as_type<bfloat4>(x45.x))) + (float)dot(w5, half4(as_type<bfloat4>(x45.y))))
                     + ((float)dot(w6, half4(as_type<bfloat4>(x67.x))) + (float)dot(w7, half4(as_type<bfloat4>(x67.y))));
            a[i] = fma(tv, sc, a[i]);
        }
    }
    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float s = simd_sum(a[i]);
        if (lane == 0u) {
            uint64_t idx = (uint64_t)(b0 + i) * p.N + r;
            if (add_r) s += (float)aux[idx];
            if (is_bf) ((device bfloat*)Y)[idx] = (bfloat)s;
            else       ((device float*)Y)[idx]  = s;
        }
    }
}

kernel void gemv_q4_mb(
    device const bfloat* X   [[buffer(0)]],
    device const uchar* W    [[buffer(1)]],
    device const half* S     [[buffer(2)]],
    device const bfloat* aux [[buffer(3)]],
    device void* Y           [[buffer(4)]],
    constant Q4GemvParams& p [[buffer(5)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint r = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    uint b0 = tgid.y * 8u;
    if (r >= p.N || b0 >= p.M) return;
    uint nb = min(8u, p.M - b0);
    device const uchar* wr = W + (uint64_t)r * (p.K >> 1);
    device const half*  sr = S + (uint64_t)r * (p.K >> 5);
    switch (nb) {
        case 1u: gemv_q4_mb_1r<1u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        case 2u: gemv_q4_mb_1r<2u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        case 3u: gemv_q4_mb_1r<3u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        case 4u: gemv_q4_mb_1r<4u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        case 5u: gemv_q4_mb_1r<5u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        case 6u: gemv_q4_mb_1r<6u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        case 7u: gemv_q4_mb_1r<7u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
        default: gemv_q4_mb_1r<8u>(X, wr, sr, aux, Y, b0, r, p, lane); break;
    }
}

template <uint NB>
inline void gemv_q4_gu_silu_1r(
    device const bfloat* X, device const uchar* gw, device const half* gs,
    device const uchar* uw, device const half* us, device bfloat* Y,
    uint b0, uint r, constant Q4GemvParams& p, uint lane
) {
    float ag[NB], au[NB];
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) { ag[i] = 0.0f; au[i] = 0.0f; }
    for (uint k = lane * 32u; k < p.K; k += 1024u) {
        float gsc = (float)gs[k >> 5], usc = (float)us[k >> 5];
        uint4 gq = *(device const uint4*)(gw + (k >> 1));
        uint4 uq = *(device const uint4*)(uw + (k >> 1));
        half4 g0=half4(as_type<uchar4>(gq.x&0x0F0F0F0Fu))-8.0h, g1=half4(as_type<uchar4>(gq.y&0x0F0F0F0Fu))-8.0h,
              g2=half4(as_type<uchar4>(gq.z&0x0F0F0F0Fu))-8.0h, g3=half4(as_type<uchar4>(gq.w&0x0F0F0F0Fu))-8.0h,
              g4=half4(as_type<uchar4>((gq.x>>4)&0x0F0F0F0Fu))-8.0h, g5=half4(as_type<uchar4>((gq.y>>4)&0x0F0F0F0Fu))-8.0h,
              g6=half4(as_type<uchar4>((gq.z>>4)&0x0F0F0F0Fu))-8.0h, g7=half4(as_type<uchar4>((gq.w>>4)&0x0F0F0F0Fu))-8.0h;
        half4 u0=half4(as_type<uchar4>(uq.x&0x0F0F0F0Fu))-8.0h, u1=half4(as_type<uchar4>(uq.y&0x0F0F0F0Fu))-8.0h,
              u2=half4(as_type<uchar4>(uq.z&0x0F0F0F0Fu))-8.0h, u3=half4(as_type<uchar4>(uq.w&0x0F0F0F0Fu))-8.0h,
              u4=half4(as_type<uchar4>((uq.x>>4)&0x0F0F0F0Fu))-8.0h, u5=half4(as_type<uchar4>((uq.y>>4)&0x0F0F0F0Fu))-8.0h,
              u6=half4(as_type<uchar4>((uq.z>>4)&0x0F0F0F0Fu))-8.0h, u7=half4(as_type<uchar4>((uq.w>>4)&0x0F0F0F0Fu))-8.0h;
        #pragma clang loop unroll(full)
        for (uint i = 0u; i < NB; ++i) {
            device const ulong2* xp = (device const ulong2*)(X + (uint64_t)(b0 + i) * p.K + k);
            ulong2 xr0 = xp[0], xr1 = xp[1], xr2 = xp[2], xr3 = xp[3];
            half4 x0=half4(as_type<bfloat4>(xr0.x)), x1=half4(as_type<bfloat4>(xr0.y)),
                  x2=half4(as_type<bfloat4>(xr1.x)), x3=half4(as_type<bfloat4>(xr1.y)),
                  x4=half4(as_type<bfloat4>(xr2.x)), x5=half4(as_type<bfloat4>(xr2.y)),
                  x6=half4(as_type<bfloat4>(xr3.x)), x7=half4(as_type<bfloat4>(xr3.y));
            float tg = ((float)dot(g0,x0)+(float)dot(g1,x1))+((float)dot(g2,x2)+(float)dot(g3,x3))
                     + ((float)dot(g4,x4)+(float)dot(g5,x5))+((float)dot(g6,x6)+(float)dot(g7,x7));
            float tu = ((float)dot(u0,x0)+(float)dot(u1,x1))+((float)dot(u2,x2)+(float)dot(u3,x3))
                     + ((float)dot(u4,x4)+(float)dot(u5,x5))+((float)dot(u6,x6)+(float)dot(u7,x7));
            ag[i] = fma(tg, gsc, ag[i]);
            au[i] = fma(tu, usc, au[i]);
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0u; i < NB; ++i) {
        float og = (float)(bfloat)simd_sum(ag[i]);
        float ou = (float)(bfloat)simd_sum(au[i]);
        if (lane == 0u) Y[(uint64_t)(b0 + i) * p.N + r] = (bfloat)(silu_f32(og) * ou);
    }
}

kernel void gemv_q4_gate_up_silu_mb(
    device const bfloat* X   [[buffer(0)]],
    device const uchar* Wg   [[buffer(1)]],
    device const half* Sg    [[buffer(2)]],
    device const uchar* Wu   [[buffer(3)]],
    device const half* Su    [[buffer(4)]],
    device bfloat* Y         [[buffer(5)]],
    constant Q4GemvParams& p [[buffer(6)]],
    uint2 tgid               [[threadgroup_position_in_grid]],
    uint sg                  [[simdgroup_index_in_threadgroup]],
    uint lane                [[thread_index_in_simdgroup]]
) {
    uint num_tiles = (p.N + 3u) >> 2;
    uint r = stripe_tile_id(tgid.x, num_tiles) * 4u + sg;
    uint b0 = tgid.y * 8u;
    if (r >= p.N || b0 >= p.M) return;
    uint nb = min(8u, p.M - b0);
    uint kb = p.K >> 1, kg = p.K >> 5;
    device const uchar* gw = Wg + (uint64_t)r * kb, *uw = Wu + (uint64_t)r * kb;
    device const half*  gs = Sg + (uint64_t)r * kg, *us = Su + (uint64_t)r * kg;
    switch (nb) {
        case 1u: gemv_q4_gu_silu_1r<1u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 2u: gemv_q4_gu_silu_1r<2u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 3u: gemv_q4_gu_silu_1r<3u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 4u: gemv_q4_gu_silu_1r<4u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 5u: gemv_q4_gu_silu_1r<5u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 6u: gemv_q4_gu_silu_1r<6u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        case 7u: gemv_q4_gu_silu_1r<7u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
        default: gemv_q4_gu_silu_1r<8u>(X, gw, gs, uw, us, Y, b0, r, p, lane); break;
    }
}

// Move 37 R3: 8 KB Single-Buffer Coalesced De-Interleaved Q4_0 -> BF16 -> Metal 4.1 NAX (BM x 32 x 128, 4-SG, 2x occupancy!)
template <int BM>
inline void gemm_q4_nax_impl(
    device bfloat* A, device const uchar* W, device const half* S,
    device const bfloat* aux, device void* C, constant Q4GemvParams& p,
    threadgroup bfloat* smW, uint2 tgid, uint tid
) {
    uint num_n = (p.N + 31u) >> 5;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 32u;
    uint m0 = tgid.y * (uint)BM;
    if (n0 >= p.N || m0 >= p.M) return;

    constexpr uint LDS = 136u;
    auto tA   = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW = tensor<threadgroup bfloat, extents<int32_t, (int32_t)LDS, 32>, tensor_inline>(smW, extents<int32_t, (int32_t)LDS, 32>()).slice<128, 32>(0, 0);

    constexpr auto desc = matmul2d_descriptor(BM, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kb = p.K >> 1, kg = p.K >> 5;
    uint r_loc = tid >> 2, c_off = (tid & 3u) * 32u;
    uint r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);
    threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW + r_loc * LDS + c_off);

    if (valid_r) {
        uint g = c_off >> 5;
        half sc = S[(uint64_t)r_glob * kg + g], n8 = -8.0h * sc;
        uint4 q = *(device const uint4*)(W + (uint64_t)r_glob * kb + (c_off >> 1));
        dst[0] = bfloat4(fma(half4(as_type<uchar4>(q.x & 0x0F0F0F0Fu)), sc, n8));
        dst[1] = bfloat4(fma(half4(as_type<uchar4>(q.y & 0x0F0F0F0Fu)), sc, n8));
        dst[2] = bfloat4(fma(half4(as_type<uchar4>(q.z & 0x0F0F0F0Fu)), sc, n8));
        dst[3] = bfloat4(fma(half4(as_type<uchar4>(q.w & 0x0F0F0F0Fu)), sc, n8));
        dst[4] = bfloat4(fma(half4(as_type<uchar4>((q.x >> 4) & 0x0F0F0F0Fu)), sc, n8));
        dst[5] = bfloat4(fma(half4(as_type<uchar4>((q.y >> 4) & 0x0F0F0F0Fu)), sc, n8));
        dst[6] = bfloat4(fma(half4(as_type<uchar4>((q.z >> 4) & 0x0F0F0F0Fu)), sc, n8));
        dst[7] = bfloat4(fma(half4(as_type<uchar4>((q.w >> 4) & 0x0F0F0F0Fu)), sc, n8));
    } else {
        for (uint i = 0u; i < 8u; ++i) dst[i] = bfloat4(float4(0.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
        uint4 qn = uint4(0u); half scn = 0.0h;
        uint kn = k0 + 128u;
        if (kn < p.K && valid_r) {
            uint gn = (kn + c_off) >> 5;
            scn = S[(uint64_t)r_glob * kg + gn];
            qn = *(device const uint4*)(W + (uint64_t)r_glob * kb + ((kn + c_off) >> 1));
        }
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        op.run(mA, tSmW, cC);
        if (kn < p.K) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (valid_r) {
                half n8n = -8.0h * scn;
                dst[0] = bfloat4(fma(half4(as_type<uchar4>(qn.x & 0x0F0F0F0Fu)), scn, n8n));
                dst[1] = bfloat4(fma(half4(as_type<uchar4>(qn.y & 0x0F0F0F0Fu)), scn, n8n));
                dst[2] = bfloat4(fma(half4(as_type<uchar4>(qn.z & 0x0F0F0F0Fu)), scn, n8n));
                dst[3] = bfloat4(fma(half4(as_type<uchar4>(qn.w & 0x0F0F0F0Fu)), scn, n8n));
                dst[4] = bfloat4(fma(half4(as_type<uchar4>((qn.x >> 4) & 0x0F0F0F0Fu)), scn, n8n));
                dst[5] = bfloat4(fma(half4(as_type<uchar4>((qn.y >> 4) & 0x0F0F0F0Fu)), scn, n8n));
                dst[6] = bfloat4(fma(half4(as_type<uchar4>((qn.z >> 4) & 0x0F0F0F0Fu)), scn, n8n));
                dst[7] = bfloat4(fma(half4(as_type<uchar4>((qn.w >> 4) & 0x0F0F0F0Fu)), scn, n8n));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * p.N + col;
                float val = cC[i];
                if (add_r) val += (float)aux[off];
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)val;
                else       ((device float*)C)[off]  = val;
            }
        }
    }
}

kernel void gemm_q4_nax_m8(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const half* S [[buffer(2)]],
    device const bfloat* aux [[buffer(3)]], device void* C [[buffer(4)]], constant Q4GemvParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[32u * 136u]; gemm_q4_nax_impl<8>(A, W, S, aux, C, p, smW, tgid, tid); }

kernel void gemm_q4_nax_m16(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const half* S [[buffer(2)]],
    device const bfloat* aux [[buffer(3)]], device void* C [[buffer(4)]], constant Q4GemvParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[32u * 136u]; gemm_q4_nax_impl<16>(A, W, S, aux, C, p, smW, tgid, tid); }

kernel void gemm_q4_nax_m32(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const half* S [[buffer(2)]],
    device const bfloat* aux [[buffer(3)]], device void* C [[buffer(4)]], constant Q4GemvParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[32u * 136u]; gemm_q4_nax_impl<32>(A, W, S, aux, C, p, smW, tgid, tid); }

kernel void gemm_q4_nax_m64(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const half* S [[buffer(2)]],
    device const bfloat* aux [[buffer(3)]], device void* C [[buffer(4)]], constant Q4GemvParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[32u * 136u]; gemm_q4_nax_impl<64>(A, W, S, aux, C, p, smW, tgid, tid); }

// Move 37 R3: 8 KB Split-K Q4_0 NAX (o_proj [2048,4096], down_proj [2048,6144], fc_w [2048,16384])!
template <int BM>
inline void gemm_q4_nax_sk_impl(
    device bfloat* A, device const uchar* W, device const half* S,
    device float* partial, constant MlxSkParams& p,
    threadgroup bfloat* smW, uint2 tgid, uint tid
) {
    uint num_n = (p.N + 31u) >> 5;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 32u;
    uint sk_id = tgid.y;
    if (n0 >= p.N || sk_id >= p.sk) return;

    uint k_per = ((p.K / p.sk) + 127u) & ~127u;
    uint k_start = sk_id * k_per;
    uint k_end   = min(p.K, k_start + k_per);
    if (k_start >= k_end) return;

    constexpr uint LDS = 136u;
    auto tA   = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW = tensor<threadgroup bfloat, extents<int32_t, (int32_t)LDS, 32>, tensor_inline>(smW, extents<int32_t, (int32_t)LDS, 32>()).slice<128, 32>(0, 0);

    constexpr auto desc = matmul2d_descriptor(BM, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kb = p.K >> 1, kg = p.K >> 5;
    uint r_loc = tid >> 2, c_off = (tid & 3u) * 32u;
    uint r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);
    threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW + r_loc * LDS + c_off);

    if (valid_r) {
        uint g = (k_start + c_off) >> 5;
        half sc = S[(uint64_t)r_glob * kg + g], n8 = -8.0h * sc;
        uint4 q = *(device const uint4*)(W + (uint64_t)r_glob * kb + ((k_start + c_off) >> 1));
        dst[0] = bfloat4(fma(half4(as_type<uchar4>(q.x & 0x0F0F0F0Fu)), sc, n8));
        dst[1] = bfloat4(fma(half4(as_type<uchar4>(q.y & 0x0F0F0F0Fu)), sc, n8));
        dst[2] = bfloat4(fma(half4(as_type<uchar4>(q.z & 0x0F0F0F0Fu)), sc, n8));
        dst[3] = bfloat4(fma(half4(as_type<uchar4>(q.w & 0x0F0F0F0Fu)), sc, n8));
        dst[4] = bfloat4(fma(half4(as_type<uchar4>((q.x >> 4) & 0x0F0F0F0Fu)), sc, n8));
        dst[5] = bfloat4(fma(half4(as_type<uchar4>((q.y >> 4) & 0x0F0F0F0Fu)), sc, n8));
        dst[6] = bfloat4(fma(half4(as_type<uchar4>((q.z >> 4) & 0x0F0F0F0Fu)), sc, n8));
        dst[7] = bfloat4(fma(half4(as_type<uchar4>((q.w >> 4) & 0x0F0F0F0Fu)), sc, n8));
    } else {
        for (uint i = 0u; i < 8u; ++i) dst[i] = bfloat4(float4(0.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = k_start; k0 < k_end; k0 += 128u) {
        uint4 qn = uint4(0u); half scn = 0.0h;
        uint kn = k0 + 128u;
        if (kn < k_end && valid_r) {
            uint gn = (kn + c_off) >> 5;
            scn = S[(uint64_t)r_glob * kg + gn];
            qn = *(device const uint4*)(W + (uint64_t)r_glob * kb + ((kn + c_off) >> 1));
        }
        auto mA = tA.slice((int32_t)k0, 0);
        op.run(mA, tSmW, cC);
        if (kn < k_end) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (valid_r) {
                half n8n = -8.0h * scn;
                dst[0] = bfloat4(fma(half4(as_type<uchar4>(qn.x & 0x0F0F0F0Fu)), scn, n8n));
                dst[1] = bfloat4(fma(half4(as_type<uchar4>(qn.y & 0x0F0F0F0Fu)), scn, n8n));
                dst[2] = bfloat4(fma(half4(as_type<uchar4>(qn.z & 0x0F0F0F0Fu)), scn, n8n));
                dst[3] = bfloat4(fma(half4(as_type<uchar4>(qn.w & 0x0F0F0F0Fu)), scn, n8n));
                dst[4] = bfloat4(fma(half4(as_type<uchar4>((qn.x >> 4) & 0x0F0F0F0Fu)), scn, n8n));
                dst[5] = bfloat4(fma(half4(as_type<uchar4>((qn.y >> 4) & 0x0F0F0F0Fu)), scn, n8n));
                dst[6] = bfloat4(fma(half4(as_type<uchar4>((qn.z >> 4) & 0x0F0F0F0Fu)), scn, n8n));
                dst[7] = bfloat4(fma(half4(as_type<uchar4>((qn.w >> 4) & 0x0F0F0F0Fu)), scn, n8n));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    uint64_t base_sk = (uint64_t)sk_id * (uint64_t)p.M * p.N;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], row = (uint)idx[1];
            if (row < p.M && col < p.N) partial[base_sk + (uint64_t)row * p.N + col] = cC[i];
        }
    }
}

kernel void gemm_q4_nax_sk_m8(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const half* S [[buffer(2)]],
    device float* partial [[buffer(3)]], constant MlxSkParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[32u * 136u]; gemm_q4_nax_sk_impl<8>(A, W, S, partial, p, smW, tgid, tid); }

kernel void gemm_q4_nax_sk_m16(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const half* S [[buffer(2)]],
    device float* partial [[buffer(3)]], constant MlxSkParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[32u * 136u]; gemm_q4_nax_sk_impl<16>(A, W, S, partial, p, smW, tgid, tid); }

kernel void gemm_q4_nax_sk_m32(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const half* S [[buffer(2)]],
    device float* partial [[buffer(3)]], constant MlxSkParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[32u * 136u]; gemm_q4_nax_sk_impl<32>(A, W, S, partial, p, smW, tgid, tid); }

// Fused SiLU(gate)*up from concatenated gate_up [M, 2*N] -> [M, N]
struct SiluSplitParams { uint32_t M, N; };
kernel void silu_split_gu_bf16(
    device const bfloat* gu [[buffer(0)]],
    device bfloat* out      [[buffer(1)]],
    constant SiluSplitParams& p [[buffer(2)]],
    uint2 tid               [[thread_position_in_grid]]
) {
    uint col = tid.x * 4u, row = tid.y;
    if (col >= p.N || row >= p.M) return;
    uint64_t g_off = (uint64_t)row * (2u * p.N) + col;
    float4 gv = float4(*(device const bfloat4*)(gu + g_off));
    float4 uv = float4(*(device const bfloat4*)(gu + g_off + p.N));
    *(device bfloat4*)(out + (uint64_t)row * p.N + col) = bfloat4(float4(
        silu_f32(gv.x) * uv.x, silu_f32(gv.y) * uv.y,
        silu_f32(gv.z) * uv.z, silu_f32(gv.w) * uv.w));
}

// Fused DFlash2 QKV split + QK-RMSNorm + RoPE (reads [B, 6144] -> writes q_rot[B,4096], k_rot[B,1024], v_out[B,1024])
// Grid = (48, B), TG = (128): tgid.x 0..31 = Q, 32..39 = K, 40..47 = V!
struct DFlash2QkvPrepParams { uint32_t B, start_pos, use_pos_arr; float eps, rope_theta; };
kernel void dflash2_qkv_norm_rope(
    device const bfloat* qkv      [[buffer(0)]], // [B, 6144]
    device const bfloat* q_norm   [[buffer(1)]], // [128]
    device const bfloat* k_norm   [[buffer(2)]], // [128]
    device const uint32_t* pos_ids[[buffer(3)]], // [B] (optional when use_pos_arr=1)
    device bfloat* q_rot          [[buffer(4)]], // [B, 4096]
    device bfloat* k_rot          [[buffer(5)]], // [B, 1024]
    device bfloat* v_out          [[buffer(6)]], // [B, 1024]
    constant DFlash2QkvPrepParams& p [[buffer(7)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint hb = tgid.x, b = tgid.y;
    if (hb >= 48u || b >= p.B) return;
    if (hb >= 40u) {
        uint vh = hb - 40u;
        v_out[((uint64_t)b * 8u + vh) * 128u + tid] = qkv[(uint64_t)b * 6144u + 5120u + vh * 128u + tid];
        return;
    }
    bool is_q = (hb < 32u);
    uint h = is_q ? hb : (hb - 32u);
    device const bfloat* src = qkv + (uint64_t)b * 6144u + (is_q ? (h * 128u) : (4096u + h * 128u));
    device const bfloat* nw  = is_q ? q_norm : k_norm;
    float v = (float)src[tid];
    threadgroup float sbuf[4], tmp[128];
    float ss = block_sum<128>(v * v, sbuf, lane, sg);
    float inv = metal::precise::rsqrt(ss / 128.0f + p.eps);
    tmp[tid] = (float)(bfloat)(v * inv * (float)nw[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint pos = p.use_pos_arr ? pos_ids[b] : (p.start_pos + b);
    uint fi = (tid < 64u) ? tid : (tid - 64u);
    float c, s;
    df_rope_sincos((int32_t)pos, fi, c, s);
    float x0 = tmp[fi], x1 = tmp[fi + 64u];
    bfloat ov = (bfloat)((tid < 64u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s));
    if (is_q) q_rot[((uint64_t)b * 32u + h) * 128u + tid] = ov;
    else      k_rot[((uint64_t)b * 8u  + h) * 128u + tid] = ov;
}

// Single-pass Multi-Slot Batched DFlash2 Ingest Kernels!
kernel void dflash_concat8_gather_bf16(
    device const bfloat* h0 [[buffer(0)]],
    device const bfloat* h1 [[buffer(1)]],
    device const bfloat* h2 [[buffer(2)]],
    device const bfloat* h3 [[buffer(3)]],
    device const bfloat* h4 [[buffer(4)]],
    device const bfloat* h5 [[buffer(5)]],
    device const bfloat* h6 [[buffer(6)]],
    device const bfloat* h7 [[buffer(7)]],
    device const uint32_t* src_rows [[buffer(8)]],
    device bfloat* out      [[buffer(9)]],
    constant DFlashConcatParams& p [[buffer(10)]],
    uint tgid               [[threadgroup_position_in_grid]],
    uint tid                [[thread_index_in_threadgroup]]
) {
    if (tgid >= p.B) return;
    uint sr = src_rows[tgid];
    uint H4 = p.H >> 2;
    device bfloat4* d = (device bfloat4*)(out + (uint64_t)tgid * (8u * p.H));
    device const bfloat4* s0 = (device const bfloat4*)(h0 + (uint64_t)sr * p.H);
    device const bfloat4* s1 = (device const bfloat4*)(h1 + (uint64_t)sr * p.H);
    device const bfloat4* s2 = (device const bfloat4*)(h2 + (uint64_t)sr * p.H);
    device const bfloat4* s3 = (device const bfloat4*)(h3 + (uint64_t)sr * p.H);
    device const bfloat4* s4 = (device const bfloat4*)(h4 + (uint64_t)sr * p.H);
    device const bfloat4* s5 = (device const bfloat4*)(h5 + (uint64_t)sr * p.H);
    device const bfloat4* s6 = (device const bfloat4*)(h6 + (uint64_t)sr * p.H);
    device const bfloat4* s7 = (device const bfloat4*)(h7 + (uint64_t)sr * p.H);
    for (uint i = tid; i < H4; i += 256u) {
        d[0u*H4+i]=s0[i]; d[1u*H4+i]=s1[i]; d[2u*H4+i]=s2[i]; d[3u*H4+i]=s3[i];
        d[4u*H4+i]=s4[i]; d[5u*H4+i]=s5[i]; d[6u*H4+i]=s6[i]; d[7u*H4+i]=s7[i];
    }
}

struct DFlash2ScatterParams { uint32_t B, n_heads, ring_cap, kv_stride; float eps, rope_theta; };

kernel void dflash2_k_norm_rope_scatter(
    device const bfloat* x           [[buffer(0)]],
    device const bfloat* norm_w      [[buffer(1)]],
    device const uint32_t* slot_ids  [[buffer(2)]],
    device const uint32_t* pos_ids   [[buffer(3)]],
    device bfloat* k_ring_all        [[buffer(4)]],
    constant DFlash2ScatterParams& p [[buffer(5)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (h >= p.n_heads || b >= p.B) return;
    device const bfloat* src = x + ((uint64_t)b * p.n_heads + h) * 128u;
    float v = (float)src[tid];
    threadgroup float sbuf[4], tmp[128];
    float ss = block_sum<128>(v * v, sbuf, lane, sg);
    float inv = metal::precise::rsqrt(ss / 128.0f + p.eps);
    tmp[tid] = (float)(bfloat)(v * inv * (float)norm_w[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint slot = slot_ids[b];
    uint pos  = pos_ids[b];
    uint dst_r = pos & (p.ring_cap - 1u);
    device bfloat* dst = k_ring_all + (uint64_t)slot * p.kv_stride + ((uint64_t)dst_r * p.n_heads + h) * 128u;
    uint fi = (tid < 64u) ? tid : (tid - 64u);
    float c, s;
    df_rope_sincos((int32_t)pos, fi, c, s);
    float x0 = tmp[fi], x1 = tmp[fi + 64u];
    dst[tid] = (bfloat)((tid < 64u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s));
}

kernel void dflash2_v_write_ring_scatter(
    device const bfloat* v_in        [[buffer(0)]],
    device const uint32_t* slot_ids  [[buffer(1)]],
    device const uint32_t* pos_ids   [[buffer(2)]],
    device bfloat* v_ring_all        [[buffer(3)]],
    constant DFlash2ScatterParams& p [[buffer(4)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]]
) {
    uint h = tgid.x, b = tgid.y;
    if (h >= p.n_heads || b >= p.B) return;
    uint slot = slot_ids[b];
    uint dst_r = pos_ids[b] & (p.ring_cap - 1u);
    v_ring_all[(uint64_t)slot * p.kv_stride + ((uint64_t)dst_r * p.n_heads + h) * 128u + tid] =
        v_in[((uint64_t)b * p.n_heads + h) * 128u + tid];
}


// ============================================================================
// 12. Move 37 R4 Wave 1: DFlash2 Nuclear Turbo Kernels
//     - Register-Shared R=4 & R=2 Zero-Loop-Barrier fast::exp2 SDPA (4x/2x fewer KV loads!)
//     - Split-K BN=16 BF16 NAX for skinny conv_proj [512, 2048] (-40%!)
// ============================================================================

// Register-Shared R=4 Zero-Loop-Barrier DFlash2 SDPA (Grid = (32, 2), TG = (256): 64 TGs, 4x fewer KV loads!)
kernel void dflash2_noncausal_sdpa_r4(
    device const bfloat* q_noise [[buffer(0)]],
    device const bfloat* k_ring  [[buffer(1)]],
    device const bfloat* v_ring  [[buffer(2)]],
    device const bfloat* k_noise [[buffer(3)]],
    device const bfloat* v_noise [[buffer(4)]],
    device bfloat* out           [[buffer(5)]],
    constant DFlash2AttnParams& p[[buffer(6)]],
    uint2 tgid                   [[threadgroup_position_in_grid]],
    uint sg                      [[simdgroup_index_in_threadgroup]],
    uint lane                    [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x, qb0 = tgid.y * 4u;
    if (h >= 32u || qb0 >= p.q_len) return;
    uint kvh = h >> 2;
    constexpr float LOG2E = 1.4426950408889634f;
    float sc_l2 = p.scale * LOG2E;
    float4 q0 = float4(((device const bfloat4*)(q_noise + ((uint64_t)(qb0 + 0u) * 32u + h) * 128u))[lane]) * sc_l2;
    float4 q1 = float4(((device const bfloat4*)(q_noise + ((uint64_t)(qb0 + 1u) * 32u + h) * 128u))[lane]) * sc_l2;
    float4 q2 = float4(((device const bfloat4*)(q_noise + ((uint64_t)(qb0 + 2u) * 32u + h) * 128u))[lane]) * sc_l2;
    float4 q3 = float4(((device const bfloat4*)(q_noise + ((uint64_t)(qb0 + 3u) * 32u + h) * 128u))[lane]) * sc_l2;

    uint total_end = p.ctx_end + p.q_len;
    uint kv_start = (total_end > p.window) ? (total_end - p.window) : 0u;
    uint mask = p.ring_cap - 1u;

    float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);

    for (uint pos = kv_start + sg; pos < p.ctx_end; pos += 8u) {
        uint cp = pos & mask;
        uint64_t off = ((uint64_t)cp * 8u + kvh) * 128u;
        float4 kv = float4(((device const bfloat4*)(k_ring + off))[lane]);
        float4 vv = float4(((device const bfloat4*)(v_ring + off))[lane]);

        float s0 = simd_sum(dot(q0, kv)); float mn0 = max(m0, s0);
        float a0 = (m0 == -INFINITY) ? 0.0f : metal::fast::exp2(m0 - mn0), b0 = metal::fast::exp2(s0 - mn0);
        l0 = l0 * a0 + b0; m0 = mn0; o0 = fma(vv, b0, o0 * a0);

        float s1 = simd_sum(dot(q1, kv)); float mn1 = max(m1, s1);
        float a1 = (m1 == -INFINITY) ? 0.0f : metal::fast::exp2(m1 - mn1), b1 = metal::fast::exp2(s1 - mn1);
        l1 = l1 * a1 + b1; m1 = mn1; o1 = fma(vv, b1, o1 * a1);

        float s2 = simd_sum(dot(q2, kv)); float mn2 = max(m2, s2);
        float a2 = (m2 == -INFINITY) ? 0.0f : metal::fast::exp2(m2 - mn2), b2 = metal::fast::exp2(s2 - mn2);
        l2 = l2 * a2 + b2; m2 = mn2; o2 = fma(vv, b2, o2 * a2);

        float s3 = simd_sum(dot(q3, kv)); float mn3 = max(m3, s3);
        float a3 = (m3 == -INFINITY) ? 0.0f : metal::fast::exp2(m3 - mn3), b3 = metal::fast::exp2(s3 - mn3);
        l3 = l3 * a3 + b3; m3 = mn3; o3 = fma(vv, b3, o3 * a3);
    }
    if (sg < p.q_len) {
        uint64_t noff = ((uint64_t)sg * 8u + kvh) * 128u;
        float4 kv = float4(((device const bfloat4*)(k_noise + noff))[lane]);
        float4 vv = float4(((device const bfloat4*)(v_noise + noff))[lane]);

        float s0 = simd_sum(dot(q0, kv)); float mn0 = max(m0, s0);
        float a0 = (m0 == -INFINITY) ? 0.0f : metal::fast::exp2(m0 - mn0), b0 = metal::fast::exp2(s0 - mn0);
        l0 = l0 * a0 + b0; m0 = mn0; o0 = fma(vv, b0, o0 * a0);

        float s1 = simd_sum(dot(q1, kv)); float mn1 = max(m1, s1);
        float a1 = (m1 == -INFINITY) ? 0.0f : metal::fast::exp2(m1 - mn1), b1 = metal::fast::exp2(s1 - mn1);
        l1 = l1 * a1 + b1; m1 = mn1; o1 = fma(vv, b1, o1 * a1);

        float s2 = simd_sum(dot(q2, kv)); float mn2 = max(m2, s2);
        float a2 = (m2 == -INFINITY) ? 0.0f : metal::fast::exp2(m2 - mn2), b2 = metal::fast::exp2(s2 - mn2);
        l2 = l2 * a2 + b2; m2 = mn2; o2 = fma(vv, b2, o2 * a2);

        float s3 = simd_sum(dot(q3, kv)); float mn3 = max(m3, s3);
        float a3 = (m3 == -INFINITY) ? 0.0f : metal::fast::exp2(m3 - mn3), b3 = metal::fast::exp2(s3 - mn3);
        l3 = l3 * a3 + b3; m3 = mn3; o3 = fma(vv, b3, o3 * a3);
    }

    threadgroup float  tg_m[4][8], tg_l[4][8];
    threadgroup float4 tg_o[4][8][32];
    if (lane == 0u) {
        tg_m[0][sg] = m0; tg_l[0][sg] = l0; tg_m[1][sg] = m1; tg_l[1][sg] = l1;
        tg_m[2][sg] = m2; tg_l[2][sg] = l2; tg_m[3][sg] = m3; tg_l[3][sg] = l3;
    }
    tg_o[0][sg][lane] = o0; tg_o[1][sg][lane] = o1;
    tg_o[2][sg][lane] = o2; tg_o[3][sg][lane] = o3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4 SGs merge the 4 rows in parallel!
    if (sg < 4u) {
        float gm = -INFINITY;
        for (uint s = 0u; s < 8u; ++s) gm = max(gm, tg_m[sg][s]);
        float gl = 0.0f; float4 go = float4(0.0f);
        for (uint s = 0u; s < 8u; ++s) {
            if (tg_m[sg][s] > -INFINITY) {
                float w = metal::fast::exp2(tg_m[sg][s] - gm);
                gl += tg_l[sg][s] * w; go = fma(tg_o[sg][s][lane], w, go);
            }
        }
        float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        ((device bfloat4*)(out + ((uint64_t)(qb0 + sg) * 32u + h) * 128u))[lane] = bfloat4(go * inv_l);
    }
}

// Batch R=4 Zero-Loop-Barrier DFlash2 SDPA (Grid = (32, B_streams * 2), TG = (256): 256 TGs for c4!)
kernel void dflash2_noncausal_sdpa_batch_r4(
    device const bfloat* q_noise      [[buffer(0)]],
    device const bfloat* k_ring_all   [[buffer(1)]],
    device const bfloat* v_ring_all   [[buffer(2)]],
    device const bfloat* k_noise      [[buffer(3)]],
    device const bfloat* v_noise      [[buffer(4)]],
    device const int32_t* stream_slots[[buffer(5)]],
    device const uint32_t* ctx_ends   [[buffer(6)]],
    device const uint32_t* ctx_starts [[buffer(7)]],
    device bfloat* out                [[buffer(8)]],
    constant DFlash2BatchAttnParams& p[[buffer(9)]],
    uint2 tgid                        [[threadgroup_position_in_grid]],
    uint sg                           [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]]
) {
    uint h = tgid.x;
    uint qb0 = tgid.y * 4u;
    uint B_tot = p.B_streams * p.block_size;
    if (h >= 32u || qb0 >= B_tot) return;
    uint blk = qb0 / p.block_size;
    uint blk_base = blk * p.block_size;
    uint slot = (uint)stream_slots[blk];
    uint ctx_end = ctx_ends[blk];
    uint ctx_start = ctx_starts[blk];
    uint kvh = h >> 2;
    device const bfloat* k_ring = k_ring_all + (uint64_t)slot * p.kv_stride;
    device const bfloat* v_ring = v_ring_all + (uint64_t)slot * p.kv_stride;

    constexpr float LOG2E = 1.4426950408889634f;
    float sc_l2 = p.scale * LOG2E;
    float4 q0 = float4(((device const bfloat4*)(q_noise + ((uint64_t)(qb0 + 0u) * 32u + h) * 128u))[lane]) * sc_l2;
    float4 q1 = float4(((device const bfloat4*)(q_noise + ((uint64_t)(qb0 + 1u) * 32u + h) * 128u))[lane]) * sc_l2;
    float4 q2 = float4(((device const bfloat4*)(q_noise + ((uint64_t)(qb0 + 2u) * 32u + h) * 128u))[lane]) * sc_l2;
    float4 q3 = float4(((device const bfloat4*)(q_noise + ((uint64_t)(qb0 + 3u) * 32u + h) * 128u))[lane]) * sc_l2;

    uint total_end = ctx_end + p.block_size;
    uint kv_start = max(ctx_start, (total_end > p.window) ? (total_end - p.window) : 0u);
    uint mask = p.ring_cap - 1u;

    float m0 = -INFINITY, m1 = -INFINITY, m2 = -INFINITY, m3 = -INFINITY;
    float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);

    for (uint pos = kv_start + sg; pos < ctx_end; pos += 8u) {
        uint cp = pos & mask;
        uint64_t off = ((uint64_t)cp * 8u + kvh) * 128u;
        float4 kv = float4(((device const bfloat4*)(k_ring + off))[lane]);
        float4 vv = float4(((device const bfloat4*)(v_ring + off))[lane]);

        float s0 = simd_sum(dot(q0, kv)); float mn0 = max(m0, s0);
        float a0 = (m0 == -INFINITY) ? 0.0f : metal::fast::exp2(m0 - mn0), b0 = metal::fast::exp2(s0 - mn0);
        l0 = l0 * a0 + b0; m0 = mn0; o0 = fma(vv, b0, o0 * a0);

        float s1 = simd_sum(dot(q1, kv)); float mn1 = max(m1, s1);
        float a1 = (m1 == -INFINITY) ? 0.0f : metal::fast::exp2(m1 - mn1), b1 = metal::fast::exp2(s1 - mn1);
        l1 = l1 * a1 + b1; m1 = mn1; o1 = fma(vv, b1, o1 * a1);

        float s2 = simd_sum(dot(q2, kv)); float mn2 = max(m2, s2);
        float a2 = (m2 == -INFINITY) ? 0.0f : metal::fast::exp2(m2 - mn2), b2 = metal::fast::exp2(s2 - mn2);
        l2 = l2 * a2 + b2; m2 = mn2; o2 = fma(vv, b2, o2 * a2);

        float s3 = simd_sum(dot(q3, kv)); float mn3 = max(m3, s3);
        float a3 = (m3 == -INFINITY) ? 0.0f : metal::fast::exp2(m3 - mn3), b3 = metal::fast::exp2(s3 - mn3);
        l3 = l3 * a3 + b3; m3 = mn3; o3 = fma(vv, b3, o3 * a3);
    }
    if (sg < p.block_size) {
        uint64_t noff = ((uint64_t)(blk_base + sg) * 8u + kvh) * 128u;
        float4 kv = float4(((device const bfloat4*)(k_noise + noff))[lane]);
        float4 vv = float4(((device const bfloat4*)(v_noise + noff))[lane]);

        float s0 = simd_sum(dot(q0, kv)); float mn0 = max(m0, s0);
        float a0 = (m0 == -INFINITY) ? 0.0f : metal::fast::exp2(m0 - mn0), b0 = metal::fast::exp2(s0 - mn0);
        l0 = l0 * a0 + b0; m0 = mn0; o0 = fma(vv, b0, o0 * a0);

        float s1 = simd_sum(dot(q1, kv)); float mn1 = max(m1, s1);
        float a1 = (m1 == -INFINITY) ? 0.0f : metal::fast::exp2(m1 - mn1), b1 = metal::fast::exp2(s1 - mn1);
        l1 = l1 * a1 + b1; m1 = mn1; o1 = fma(vv, b1, o1 * a1);

        float s2 = simd_sum(dot(q2, kv)); float mn2 = max(m2, s2);
        float a2 = (m2 == -INFINITY) ? 0.0f : metal::fast::exp2(m2 - mn2), b2 = metal::fast::exp2(s2 - mn2);
        l2 = l2 * a2 + b2; m2 = mn2; o2 = fma(vv, b2, o2 * a2);

        float s3 = simd_sum(dot(q3, kv)); float mn3 = max(m3, s3);
        float a3 = (m3 == -INFINITY) ? 0.0f : metal::fast::exp2(m3 - mn3), b3 = metal::fast::exp2(s3 - mn3);
        l3 = l3 * a3 + b3; m3 = mn3; o3 = fma(vv, b3, o3 * a3);
    }

    threadgroup float  tg_m[4][8], tg_l[4][8];
    threadgroup float4 tg_o[4][8][32];
    if (lane == 0u) {
        tg_m[0][sg] = m0; tg_l[0][sg] = l0; tg_m[1][sg] = m1; tg_l[1][sg] = l1;
        tg_m[2][sg] = m2; tg_l[2][sg] = l2; tg_m[3][sg] = m3; tg_l[3][sg] = l3;
    }
    tg_o[0][sg][lane] = o0; tg_o[1][sg][lane] = o1;
    tg_o[2][sg][lane] = o2; tg_o[3][sg][lane] = o3;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < 4u) {
        float gm = -INFINITY;
        for (uint s = 0u; s < 8u; ++s) gm = max(gm, tg_m[sg][s]);
        float gl = 0.0f; float4 go = float4(0.0f);
        for (uint s = 0u; s < 8u; ++s) {
            if (tg_m[sg][s] > -INFINITY) {
                float w = metal::fast::exp2(tg_m[sg][s] - gm);
                gl += tg_l[sg][s] * w; go = fma(tg_o[sg][s][lane], w, go);
            }
        }
        float inv_l = (gl > 0.0f) ? (1.0f / gl) : 0.0f;
        ((device bfloat4*)(out + ((uint64_t)(qb0 + sg) * 32u + h) * 128u))[lane] = bfloat4(go * inv_l);
    }
}

// Direct Zero-TG-SRAM Split-K BN=16 BF16 NAX for skinny conv_proj [512, 2048] & sel_hidden_proj [256, 2048]!
template <int BM>
inline void gemm_bf16_nax_sk_impl(
    device bfloat* A, device bfloat* B, device float* partial, constant MlxSkParams& p, uint2 tgid
) {
    uint num_n = (p.N + 15u) >> 4;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 16u;
    uint sk_id = tgid.y;
    if (n0 >= p.N || sk_id >= p.sk) return;
    uint k_per = ((p.K / p.sk) + 63u) & ~63u;
    uint k_start = sk_id * k_per;
    uint k_end   = min(p.K, k_start + k_per);
    if (k_start >= k_end) return;

    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tB = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(B, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.N));
    constexpr auto desc = matmul2d_descriptor(BM, 16, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tB.slice(0, 0)), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    for (uint k0 = k_start; k0 < k_end; k0 += 64u) {
        auto mA = tA.slice((int32_t)k0, 0);
        auto mB = tB.slice((int32_t)k0, (int32_t)n0);
        op.run(mA, mB, cC);
    }

    uint64_t base_sk = (uint64_t)sk_id * (uint64_t)p.M * p.N;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], row = (uint)idx[1];
            if (row < p.M && col < p.N) partial[base_sk + (uint64_t)row * p.N + col] = cC[i];
        }
    }
}

kernel void gemm_bf16_nax_sk_m8(
    device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]], device float* partial [[buffer(2)]],
    constant MlxSkParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]
) { gemm_bf16_nax_sk_impl<8>(A, B, partial, p, tgid); }

kernel void gemm_bf16_nax_sk_m32(
    device bfloat* A [[buffer(0)]], device bfloat* B [[buffer(1)]], device float* partial [[buffer(2)]],
    constant MlxSkParams& p [[buffer(3)]], uint2 tgid [[threadgroup_position_in_grid]]
) { gemm_bf16_nax_sk_impl<32>(A, B, partial, p, tgid); }


// ============================================================================
// 13. Move 37 R4 Wave 2B+2C: Ultra-Lean Direct-Tensor Chunked WY NAX GDN (C=32, 10 KB Stage 2)
//     + BQ=64 Aliased-smS 8-SG NAX FlashAttention Prefill (2x K/V reuse, 16 KB TG SRAM!)
// ============================================================================

struct GdnWyParams {
    uint32_t B, num_chunks, slot, in_buf_mask, out_buf_mask, max_slots, ssm_stride, snap_chunk;
};

// Stage 1: Lean 16.25 KB Aliased TG SRAM (smK 8KB + smB 8KB + smL/smBeta 256B, aliased smA+smM!)
// Grid = (32, num_chunks), TG = (128) (4 SGs)
kernel void gdn_wy_stage1_c32(
    device const bfloat* q_in  [[buffer(0)]],
    device const bfloat* k_in  [[buffer(1)]],
    device const bfloat* v_in  [[buffer(2)]],
    device const float2* gb_in [[buffer(3)]],
    device bfloat* w_out       [[buffer(4)]],
    device bfloat* u_out       [[buffer(5)]],
    device bfloat* qs_out      [[buffer(6)]],
    device bfloat* ks_out      [[buffer(7)]],
    device bfloat* p_out       [[buffer(8)]],
    device float*  gend_out    [[buffer(9)]],
    constant GdnWyParams& p    [[buffer(10)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint hv = tgid.x, c = tgid.y;
    if (hv >= 32u || c >= p.num_chunks) return;
    uint hk = hv >> 1;
    uint t0 = c * 32u;
    uint len = min(32u, p.B - t0);
    uint64_t ch_idx = (uint64_t)c * 32u + hv;

    threadgroup uint  smK_raw[2048];   // 8 KB
    threadgroup uint  smB_raw[2048];   // 8 KB (then aliased smA[0..4095B] + smM[4096..6143B])
    threadgroup float smL[32];
    threadgroup float smBeta[32];
    threadgroup bfloat* smK = (threadgroup bfloat*)smK_raw;
    threadgroup bfloat* smB = (threadgroup bfloat*)smB_raw;

    if (sg == 0u) {
        float lg = 0.0f, bt = 0.0f;
        if (lane < len) {
            float2 gb = gb_in[(uint64_t)(t0 + lane) * 32u + hv];
            lg = metal::fast::log2(max(gb.x, 1e-30f));
            bt = gb.y;
        }
        float cum_l = simd_prefix_inclusive_sum(lg);
        smL[lane] = cum_l;
        smBeta[lane] = bt;
        if (lane == len - 1u) gend_out[ch_idx] = metal::fast::exp2(cum_l);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float l_end = smL[len - 1u];
    device bfloat* qsdst = qs_out + ch_idx * 4096u;
    device bfloat* ksdst = ks_out + ch_idx * 4096u;
    for (uint r = sg; r < 32u; r += 4u) {
        float rl = smL[r];
        threadgroup bfloat4* dk = (threadgroup bfloat4*)(smK + r * 128u);
        threadgroup bfloat4* dq = (threadgroup bfloat4*)(smB + r * 128u);
        if (r < len) {
            uint64_t qk_off = (uint64_t)(t0 + r) * 2048u + hk * 128u;
            bfloat4 kv = ((device const bfloat4*)(k_in + qk_off))[lane];
            bfloat4 qv = ((device const bfloat4*)(q_in + qk_off))[lane];
            dk[lane] = kv;
            dq[lane] = qv;
            ((device bfloat4*)(qsdst + r * 128u))[lane] = bfloat4(float4(qv) * metal::fast::exp2(rl));
            ((device bfloat4*)(ksdst + r * 128u))[lane] = bfloat4(float4(kv) * metal::fast::exp2(l_end - rl));
        } else {
            dk[lane] = bfloat4(float4(0.0f));
            dq[lane] = bfloat4(float4(0.0f));
            ((device bfloat4*)(qsdst + r * 128u))[lane] = bfloat4(float4(0.0f));
            ((device bfloat4*)(ksdst + r * 128u))[lane] = bfloat4(float4(0.0f));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tK = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(smK, extents<int32_t, 128, 32>());
    auto tB = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(smB, extents<int32_t, 128, 32>());
    constexpr auto desc32 = matmul2d_descriptor(32, 32, 128, false, true, false);
    matmul2d<desc32, execution_simdgroups<4>> op32;

    {
        auto cQK = op32.get_destination_cooperative_tensor<decltype(tB), decltype(tK), float>();
        op32.run(tB, tK, cQK);
        device bfloat* pdst = p_out + ch_idx * 1024u;
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cQK.get_capacity(); ++k) {
            if (cQK.is_valid_element(k)) {
                auto idx = cQK.get_multidimensional_index(k);
                uint j = (uint)idx[0], i = (uint)idx[1];
                float val = (j <= i && i < len) ? (cQK[k] * metal::fast::exp2(smL[i] - smL[j])) : 0.0f;
                pdst[i * 32u + j] = (bfloat)val;
            }
        }
    }
    auto cKK = op32.get_destination_cooperative_tensor<decltype(tK), decltype(tK), float>();
    op32.run(tK, tK, cKK);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float*  smA = (threadgroup float*)smB_raw;
    threadgroup bfloat* smM = (threadgroup bfloat*)(smB_raw + 1024);
    #pragma clang loop unroll(full)
    for (uint16_t k = 0; k < cKK.get_capacity(); ++k) {
        if (cKK.is_valid_element(k)) {
            auto idx = cKK.get_multidimensional_index(k);
            uint j = (uint)idx[0], i = (uint)idx[1];
            smA[i * 32u + j] = (j < i && i < len) ? (smBeta[i] * metal::fast::exp2(smL[i] - smL[j]) * cKK[k]) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        uint j = lane;
        float m_col[32];
        for (uint i = 0u; i < 32u; ++i) m_col[i] = 0.0f;
        m_col[j] = 1.0f;
        for (uint i = j + 1u; i < 32u; ++i) {
            float acc = 0.0f;
            for (uint m = j; m < i; ++m) acc = fma(smA[i * 32u + m], m_col[m], acc);
            m_col[i] = -acc;
        }
        for (uint i = 0u; i < 32u; ++i) smM[i * 32u + j] = (bfloat)m_col[i];
    }
    for (uint r = sg; r < 32u; r += 4u) {
        float wk = smBeta[r] * metal::fast::exp2(smL[r]);
        threadgroup bfloat4* dk = (threadgroup bfloat4*)(smK + r * 128u);
        dk[lane] = bfloat4(float4(dk[lane]) * wk);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tM = tensor<threadgroup bfloat, extents<int32_t, 32, 32>, tensor_inline>(smM, extents<int32_t, 32, 32>());
    constexpr auto descMU = matmul2d_descriptor(32, 128, 32, false, false, false);
    matmul2d<descMU, execution_simdgroups<4>> opMU;

    {
        auto cW = opMU.get_destination_cooperative_tensor<decltype(tM), decltype(tK), float>();
        opMU.run(tM, tK, cW);
        device bfloat* wdst = w_out + ch_idx * 4096u;
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cW.get_capacity(); ++k) {
            if (cW.is_valid_element(k)) {
                auto idx = cW.get_multidimensional_index(k);
                wdst[(uint)idx[1] * 128u + (uint)idx[0]] = (bfloat)cW[k];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = sg; r < 32u; r += 4u) {
        float br = smBeta[r];
        threadgroup bfloat4* dv = (threadgroup bfloat4*)(smK + r * 128u);
        if (r < len) {
            uint64_t v_off = (uint64_t)(t0 + r) * 4096u + hv * 128u;
            dv[lane] = bfloat4(float4(((device const bfloat4*)(v_in + v_off))[lane]) * br);
        } else {
            dv[lane] = bfloat4(float4(0.0f));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        auto cU = opMU.get_destination_cooperative_tensor<decltype(tM), decltype(tK), float>();
        opMU.run(tM, tK, cU);
        device bfloat* udst = u_out + ch_idx * 4096u;
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cU.get_capacity(); ++k) {
            if (cU.is_valid_element(k)) {
                auto idx = cU.get_multidimensional_index(k);
                udst[(uint)idx[1] * 128u + (uint)idx[0]] = (bfloat)cU[k];
            }
        }
    }
}

// Move 37 R5 Wave 1.7: Chunked C=64 WY GDN Stage 1 & Stage 2 (HALF the sequential chunk depth in Stage 2: 64 vs 128!)
// Stage 1: Exact Block 32x32 Lower-Triangular Inverse: M = [[M0, 0], [-M1*A10*M0, M1]], sg0/sg1 invert L0/L1 in parallel!
// Grid = (32, num_chunks_64), TG = (128) (4 SGs)
kernel void gdn_wy_stage1_c64(
    device const bfloat* q_in  [[buffer(0)]],
    device const bfloat* k_in  [[buffer(1)]],
    device const bfloat* v_in  [[buffer(2)]],
    device const float2* gb_in [[buffer(3)]],
    device bfloat* w_out       [[buffer(4)]], // [nc64, 32, 64, 128]
    device bfloat* u_out       [[buffer(5)]], // [nc64, 32, 64, 128]
    device bfloat* qs_out      [[buffer(6)]], // [nc64, 32, 64, 128]
    device bfloat* ks_out      [[buffer(7)]], // [nc64, 32, 64, 128]
    device bfloat* p_out       [[buffer(8)]], // [nc64, 32, 64, 64]
    device float*  gend_out    [[buffer(9)]], // [nc64, 32]
    constant GdnWyParams& p    [[buffer(10)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint hv = tgid.x, c = tgid.y;
    if (hv >= 32u || c >= p.num_chunks) return;
    uint hk = hv >> 1;
    uint t0 = c * 64u;
    uint len = min(64u, p.B - t0);
    uint64_t ch_idx = (uint64_t)c * 32u + hv;

    threadgroup bfloat smK[64 * 128];   // 16 KB (K, then reused for V!)
    threadgroup uint   smAux[2560];     // 10 KB: Phase1=smQ_half[32*128](8KB), Phase2=smA0/A1(8KB)+smTmp(2KB), Phase3=smM[64*64](8KB)+smTmp(2KB)
    threadgroup float  smL[64];
    threadgroup float  smBeta[64];

    // 1. Prefix inclusive sum of log2(g) over 64 tokens (sg 0 = 0..31, sg 1 = 32..63)
    if (sg < 2u) {
        uint idx = sg * 32u + lane;
        float lg = 0.0f, bt = 0.0f;
        if (idx < len) {
            float2 gb = gb_in[(uint64_t)(t0 + idx) * 32u + hv];
            lg = metal::fast::log2(max(gb.x, 1e-30f));
            bt = gb.y;
        }
        float cum = simd_prefix_inclusive_sum(lg);
        smL[idx] = cum;
        smBeta[idx] = bt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 1u) {
        smL[32u + lane] += smL[31u];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) gend_out[ch_idx] = metal::fast::exp2(smL[len - 1u]);

    float l_end = smL[len - 1u];
    device bfloat* qsdst = qs_out + ch_idx * 8192u;
    device bfloat* ksdst = ks_out + ch_idx * 8192u;
    // Load K[0..63] into smK & write ks_out; also load Q[0..31] into smQ_half & write qs_out[0..31]
    threadgroup bfloat* smQ_half = (threadgroup bfloat*)smAux;
    for (uint r = sg; r < 64u; r += 4u) {
        float rl = smL[r];
        threadgroup bfloat4* dk = (threadgroup bfloat4*)(smK + r * 128u);
        if (r < len) {
            uint64_t qk_off = (uint64_t)(t0 + r) * 2048u + hk * 128u;
            bfloat4 kv = ((device const bfloat4*)(k_in + qk_off))[lane];
            bfloat4 qv = ((device const bfloat4*)(q_in + qk_off))[lane];
            dk[lane] = kv;
            ((device bfloat4*)(ksdst + r * 128u))[lane] = bfloat4(float4(kv) * metal::fast::exp2(l_end - rl));
            ((device bfloat4*)(qsdst + r * 128u))[lane] = bfloat4(float4(qv) * metal::fast::exp2(rl));
            if (r < 32u) ((threadgroup bfloat4*)(smQ_half + r * 128u))[lane] = qv;
        } else {
            dk[lane] = bfloat4(float4(0.0f));
            ((device bfloat4*)(ksdst + r * 128u))[lane] = bfloat4(float4(0.0f));
            ((device bfloat4*)(qsdst + r * 128u))[lane] = bfloat4(float4(0.0f));
            if (r < 32u) ((threadgroup bfloat4*)(smQ_half + r * 128u))[lane] = bfloat4(float4(0.0f));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tK0 = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(smK,        extents<int32_t, 128, 32>());
    auto tK1 = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(smK + 4096, extents<int32_t, 128, 32>());
    auto tK64= tensor<threadgroup bfloat, extents<int32_t, 128, 64>, tensor_inline>(smK,        extents<int32_t, 128, 64>());
    auto tQh = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(smQ_half,   extents<int32_t, 128, 32>());
    constexpr auto desc32x64 = matmul2d_descriptor(32, 64, 128, false, true, false);
    constexpr auto desc32x32 = matmul2d_descriptor(32, 32, 128, false, true, false);
    matmul2d<desc32x64, execution_simdgroups<4>> op32x64;
    matmul2d<desc32x32, execution_simdgroups<4>> op32x32;

    device bfloat* pdst = p_out + ch_idx * 4096u;
    // 2A. P top half [0..31, 0..63] = Q[0..31] @ K[0..63]^T
    {
        auto cP0 = op32x64.get_destination_cooperative_tensor<decltype(tQh), decltype(tK64), float>();
        op32x64.run(tQh, tK64, cP0);
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cP0.get_capacity(); ++k) {
            if (cP0.is_valid_element(k)) {
                auto idx = cP0.get_multidimensional_index(k);
                uint j = (uint)idx[0], i = (uint)idx[1];
                float val = (j <= i && i < len) ? (cP0[k] * metal::fast::exp2(smL[i] - smL[j])) : 0.0f;
                pdst[i * 64u + j] = (bfloat)val;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Load Q[32..63] into smQ_half
    for (uint r = sg; r < 32u; r += 4u) {
        uint rr = 32u + r;
        threadgroup bfloat4* dq = (threadgroup bfloat4*)(smQ_half + r * 128u);
        if (rr < len) {
            uint64_t qk_off = (uint64_t)(t0 + rr) * 2048u + hk * 128u;
            dq[lane] = ((device const bfloat4*)(q_in + qk_off))[lane];
        } else {
            dq[lane] = bfloat4(float4(0.0f));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // 2B. P bottom half [32..63, 0..63] = Q[32..63] @ K[0..63]^T
    {
        auto cP1 = op32x64.get_destination_cooperative_tensor<decltype(tQh), decltype(tK64), float>();
        op32x64.run(tQh, tK64, cP1);
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cP1.get_capacity(); ++k) {
            if (cP1.is_valid_element(k)) {
                auto idx = cP1.get_multidimensional_index(k);
                uint j = (uint)idx[0], i = 32u + (uint)idx[1];
                float val = (j <= i && i < len) ? (cP1[k] * metal::fast::exp2(smL[i] - smL[j])) : 0.0f;
                pdst[i * 64u + j] = (bfloat)val;
            }
        }
    }

    // 3. Compute A00, A11, A10 (all three 32x32 blocks of K @ K^T) before aliasing smAux!
    auto cA00 = op32x32.get_destination_cooperative_tensor<decltype(tK0), decltype(tK0), float>();
    auto cA11 = op32x32.get_destination_cooperative_tensor<decltype(tK1), decltype(tK1), float>();
    auto cA10 = op32x32.get_destination_cooperative_tensor<decltype(tK1), decltype(tK0), float>();
    op32x32.run(tK0, tK0, cA00);
    op32x32.run(tK1, tK1, cA11);
    op32x32.run(tK1, tK0, cA10);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Store A00 (4KB FP32), A11 (4KB FP32), A10 (2KB BF16) into smAux (10 KB!)
    threadgroup float*  smA0 = (threadgroup float*)smAux;         // [0..1023] = 4 KB
    threadgroup float*  smA1 = (threadgroup float*)(smAux + 1024);// [1024..2047] = 4 KB
    threadgroup bfloat* smB  = (threadgroup bfloat*)(smAux + 2048);// [2048..2559] = 2 KB (A10 in BF16)
    #pragma clang loop unroll(full)
    for (uint16_t k = 0; k < cA00.get_capacity(); ++k) {
        if (cA00.is_valid_element(k)) {
            auto idx = cA00.get_multidimensional_index(k);
            uint j = (uint)idx[0], i = (uint)idx[1];
            smA0[i * 32u + j] = (j < i && i < len) ? (smBeta[i] * metal::fast::exp2(smL[i] - smL[j]) * cA00[k]) : 0.0f;
            uint i1 = 32u + i, j1 = 32u + j;
            smA1[i * 32u + j] = (j < i && i1 < len) ? (smBeta[i1] * metal::fast::exp2(smL[i1] - smL[j1]) * cA11[k]) : 0.0f;
            smB[i * 32u + j]  = (bfloat)((i1 < len) ? (smBeta[i1] * metal::fast::exp2(smL[i1] - smL[j]) * cA10[k]) : 0.0f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. Parallel 2-SG Triangular Inversion: sg 0 inverts I+A00 -> M0, sg 1 inverts I+A11 -> M1!
    // Hold inverted column in registers first so we can safely overwrite smAux with smM[64*64] (8KB)!
    float m_col[32];
    if (sg < 2u) {
        threadgroup float* smA = (sg == 0u) ? smA0 : smA1;
        uint j = lane;
        for (uint i = 0u; i < 32u; ++i) m_col[i] = 0.0f;
        m_col[j] = 1.0f;
        for (uint i = j + 1u; i < 32u; ++i) {
            float acc = 0.0f;
            for (uint m = j; m < i; ++m) acc = fma(smA[i * 32u + m], m_col[m], acc);
            m_col[i] = -acc;
        }
    }
    // Scale smK by beta * exp2(L) in parallel while sg 0 & 1 finish!
    for (uint r = sg; r < 64u; r += 4u) {
        float wk = smBeta[r] * metal::fast::exp2(smL[r]);
        threadgroup bfloat4* dk = (threadgroup bfloat4*)(smK + r * 128u);
        dk[lane] = bfloat4(float4(dk[lane]) * wk);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Now write M0 into smM0 (smAux[0..511] = 2KB) and M1 into smM1 (smAux[512..1023] = 2KB)
    // Layout in smAux (10 KB): [0..4095 bfloat]=smM[64*64] (8KB), [4096..5119 bfloat]=smB (2KB, preserved!)
    threadgroup bfloat* smM = (threadgroup bfloat*)smAux; // [64, 64]
    // Zero upper-right 32x32 block of smM
    for (uint r = sg; r < 32u; r += 4u) smM[r * 64u + 32u + lane] = (bfloat)0.0f;
    if (sg == 0u) {
        for (uint i = 0u; i < 32u; ++i) smM[i * 64u + lane] = (bfloat)m_col[i];
    } else if (sg == 1u) {
        for (uint i = 0u; i < 32u; ++i) smM[(32u + i) * 64u + (32u + lane)] = (bfloat)m_col[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Compute off-diagonal block X = -M1 @ (A10 @ M0) using 2 tiny 32x32x32 NAX matmuls!
    constexpr auto descM32 = matmul2d_descriptor(32, 32, 32, false, false, false);
    matmul2d<descM32, execution_simdgroups<4>> opM32;
    auto tM_full = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smM, extents<int32_t, 64, 64>());
    auto tM0 = tM_full.slice<32, 32>(0, 0);
    auto tM1 = tM_full.slice<32, 32>(32, 32);
    auto tB  = tensor<threadgroup bfloat, extents<int32_t, 32, 32>, tensor_inline>(smB, extents<int32_t, 32, 32>());
    {
        auto cT = opM32.get_destination_cooperative_tensor<decltype(tB), decltype(tM0), float>();
        opM32.run(tB, tM0, cT);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cT.get_capacity(); ++k) {
            if (cT.is_valid_element(k)) {
                auto idx = cT.get_multidimensional_index(k);
                smB[(uint)idx[1] * 32u + (uint)idx[0]] = (bfloat)cT[k];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto cX = opM32.get_destination_cooperative_tensor<decltype(tM1), decltype(tB), float>();
        opM32.run(tM1, tB, cX);
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cX.get_capacity(); ++k) {
            if (cX.is_valid_element(k)) {
                auto idx = cX.get_multidimensional_index(k);
                smM[(32u + (uint)idx[1]) * 64u + (uint)idx[0]] = (bfloat)(-cX[k]);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 5. W = M @ (beta * exp(L) * K) -> [64, 128]
    constexpr auto descMU = matmul2d_descriptor(64, 128, 64, false, false, false);
    matmul2d<descMU, execution_simdgroups<4>> opMU;
    {
        auto cW = opMU.get_destination_cooperative_tensor<decltype(tM_full), decltype(tK64), float>();
        opMU.run(tM_full, tK64, cW);
        device bfloat* wdst = w_out + ch_idx * 8192u;
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cW.get_capacity(); ++k) {
            if (cW.is_valid_element(k)) {
                auto idx = cW.get_multidimensional_index(k);
                wdst[(uint)idx[1] * 128u + (uint)idx[0]] = (bfloat)cW[k];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 6. Load beta * V into smK -> U = M @ (beta * V) -> [64, 128]
    for (uint r = sg; r < 64u; r += 4u) {
        float br = smBeta[r];
        threadgroup bfloat4* dv = (threadgroup bfloat4*)(smK + r * 128u);
        if (r < len) {
            uint64_t v_off = (uint64_t)(t0 + r) * 4096u + hv * 128u;
            dv[lane] = bfloat4(float4(((device const bfloat4*)(v_in + v_off))[lane]) * br);
        } else {
            dv[lane] = bfloat4(float4(0.0f));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        auto cU = opMU.get_destination_cooperative_tensor<decltype(tM_full), decltype(tK64), float>();
        opMU.run(tM_full, tK64, cU);
        device bfloat* udst = u_out + ch_idx * 8192u;
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cU.get_capacity(); ++k) {
            if (cU.is_valid_element(k)) {
                auto idx = cU.get_multidimensional_index(k);
                udst[(uint)idx[1] * 128u + (uint)idx[0]] = (bfloat)cU[k];
            }
        }
    }
}

// Stage 2 C=64: 12 KB TG SRAM (2x occupancy!), HALF sequential chunks (64 vs 128), 2x larger NAX tiles!
// Grid = (32, 4), TG = (128) (4 SGs)
kernel void gdn_wy_stage2_c64(
    device bfloat* w_in        [[buffer(0)]], // [nc64, 32, 64, 128]
    device const bfloat* u_in  [[buffer(1)]], // [nc64, 32, 64, 128]
    device bfloat* qs_in       [[buffer(2)]], // [nc64, 32, 64, 128]
    device bfloat* ks_in       [[buffer(3)]], // [nc64, 32, 64, 128]
    device bfloat* p_in        [[buffer(4)]], // [nc64, 32, 64, 64]
    device const float* gend_in[[buffer(5)]], // [nc64, 32]
    device const float* ssm_in [[buffer(6)]],
    device float* ssm_out      [[buffer(7)]],
    device bfloat* y_out       [[buffer(8)]],
    constant GdnWyParams& p    [[buffer(9)]],
    uint2 tgid                 [[threadgroup_position_in_grid]]
) {
    uint hv = tgid.x;
    uint dv0 = tgid.y * 32u;
    if (hv >= 32u || dv0 >= 128u) return;
    uint in_slot  = p.slot + (((p.in_buf_mask  >> p.slot) & 1u) ? p.max_slots : 0u);
    uint out_slot = p.slot + (((p.out_buf_mask >> p.slot) & 1u) ? p.max_slots : 0u);
    device const float* sin_sub  = ssm_in  + (uint64_t)in_slot  * p.ssm_stride + ((uint64_t)hv * 128u + dv0) * 128u;
    device float*       sout_sub = ssm_out + (uint64_t)out_slot * p.ssm_stride + ((uint64_t)hv * 128u + dv0) * 128u;

    threadgroup bfloat smS[32 * 128];   // 8 KB
    threadgroup bfloat smUt[64 * 32];   // 4 KB -> ONLY 12 KB TOTAL (2x occupancy!)

    auto tSmS  = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(smS,  extents<int32_t, 128, 32>());
    auto tSmUt = tensor<threadgroup bfloat, extents<int32_t, 32,  64>, tensor_inline>(smUt, extents<int32_t, 32,  64>());

    constexpr auto descWS  = matmul2d_descriptor(64, 32,  128, false, true,  false);
    constexpr auto descPU  = matmul2d_descriptor(64, 32,  64,  false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto descUpd = matmul2d_descriptor(32, 128, 64,  true,  false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descWS,  execution_simdgroups<4>> opWS;
    matmul2d<descPU,  execution_simdgroups<4>> opPU;
    matmul2d<descUpd, execution_simdgroups<4>> opUpd;

    auto tDummyK = tensor<device bfloat, extents<int32_t, 128, 64>, tensor_inline>(ks_in, extents<int32_t, 128, 64>());
    auto cS = opUpd.get_destination_cooperative_tensor<decltype(tSmUt), decltype(tDummyK), float>();
    #pragma clang loop unroll(full)
    for (uint16_t k = 0; k < cS.get_capacity(); ++k) {
        if (cS.is_valid_element(k)) {
            auto idx = cS.get_multidimensional_index(k);
            cS[k] = sin_sub[(uint)idx[1] * 128u + (uint)idx[0]];
        }
    }

    for (uint c = 0u; c < p.num_chunks; ++c) {
        uint t0 = c * 64u;
        uint len = min(64u, p.B - t0);
        uint64_t ch_idx = (uint64_t)c * 32u + hv;

        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cS.get_capacity(); ++k) {
            if (cS.is_valid_element(k)) {
                auto idx = cS.get_multidimensional_index(k);
                smS[(uint)idx[1] * 128u + (uint)idx[0]] = (bfloat)cS[k];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tW = tensor<device bfloat, extents<int32_t, 128, 64>, tensor_inline>(w_in + ch_idx * 8192u, extents<int32_t, 128, 64>());
        auto cWS = opWS.get_destination_cooperative_tensor<decltype(tW), decltype(tSmS), float>();
        opWS.run(tW, tSmS, cWS);
        device const bfloat* u_ptr = u_in + ch_idx * 8192u;
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cWS.get_capacity(); ++k) {
            if (cWS.is_valid_element(k)) {
                auto idx = cWS.get_multidimensional_index(k);
                uint dvl = (uint)idx[0], i = (uint)idx[1];
                float ut = (i < len) ? ((float)u_ptr[i * 128u + dv0 + dvl] - cWS[k]) : 0.0f;
                smUt[i * 32u + dvl] = (bfloat)ut;
            }
        }

        auto tQs = tensor<device bfloat, extents<int32_t, 128, 64>, tensor_inline>(qs_in + ch_idx * 8192u, extents<int32_t, 128, 64>());
        auto cQS = opWS.get_destination_cooperative_tensor<decltype(tQs), decltype(tSmS), float>();
        opWS.run(tQs, tSmS, cQS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tP = tensor<device bfloat, extents<int32_t, 64, 64>, tensor_inline>(p_in + ch_idx * 4096u, extents<int32_t, 64, 64>());
        auto cY = opPU.get_destination_cooperative_tensor<decltype(tP), decltype(tSmUt), float>();
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cY.get_capacity(); ++k) if (cY.is_valid_element(k)) cY[k] = cQS[k];
        opPU.run(tP, tSmUt, cY);
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cY.get_capacity(); ++k) {
            if (cY.is_valid_element(k)) {
                auto idx = cY.get_multidimensional_index(k);
                uint dvl = (uint)idx[0], i = (uint)idx[1];
                if (i < len) y_out[(uint64_t)(t0 + i) * 4096u + hv * 128u + dv0 + dvl] = (bfloat)cY[k];
            }
        }

        float g_end = gend_in[ch_idx];
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cS.get_capacity(); ++k) if (cS.is_valid_element(k)) cS[k] *= g_end;
        auto tKs = tensor<device bfloat, extents<int32_t, 128, 64>, tensor_inline>(ks_in + ch_idx * 8192u, extents<int32_t, 128, 64>());
        opUpd.run(tSmUt, tKs, cS);
    }

    #pragma clang loop unroll(full)
    for (uint16_t k = 0; k < cS.get_capacity(); ++k) {
        if (cS.is_valid_element(k)) {
            auto idx = cS.get_multidimensional_index(k);
            sout_sub[(uint)idx[1] * 128u + (uint)idx[0]] = cS[k];
        }
    }
}

// Move 37 R5: 5 KB Ultra-Lean 256-TG GDN WY Stage 2 (dv_tile=16 -> 32x8=256 TGs saturates 80-core M5 Ultra with 0% idle cores!)
// Grid = (32, 8), TG = (128) (4 SGs)
kernel void gdn_wy_stage2_c32_dv16(
    device bfloat* w_in        [[buffer(0)]],
    device const bfloat* u_in  [[buffer(1)]],
    device bfloat* qs_in       [[buffer(2)]],
    device bfloat* ks_in       [[buffer(3)]],
    device bfloat* p_in        [[buffer(4)]],
    device const float* gend_in[[buffer(5)]],
    device const float* ssm_in [[buffer(6)]],
    device float* ssm_out      [[buffer(7)]],
    device bfloat* y_out       [[buffer(8)]],
    constant GdnWyParams& p    [[buffer(9)]],
    uint2 tgid                 [[threadgroup_position_in_grid]]
) {
    uint hv = tgid.x;
    uint dv0 = tgid.y * 16u;
    if (hv >= 32u || dv0 >= 128u) return;
    uint in_slot  = p.slot + (((p.in_buf_mask  >> p.slot) & 1u) ? p.max_slots : 0u);
    uint out_slot = p.slot + (((p.out_buf_mask >> p.slot) & 1u) ? p.max_slots : 0u);
    device const float* sin_sub  = ssm_in  + (uint64_t)in_slot  * p.ssm_stride + ((uint64_t)hv * 128u + dv0) * 128u;
    device float*       sout_sub = ssm_out + (uint64_t)out_slot * p.ssm_stride + ((uint64_t)hv * 128u + dv0) * 128u;

    threadgroup bfloat smS[16 * 128];   // 4 KB
    threadgroup bfloat smUt[32 * 16];   // 1 KB -> ONLY 5 KB TOTAL (4x occupancy!)

    auto tSmS  = tensor<threadgroup bfloat, extents<int32_t, 128, 16>, tensor_inline>(smS,  extents<int32_t, 128, 16>());
    auto tSmUt = tensor<threadgroup bfloat, extents<int32_t, 16,  32>, tensor_inline>(smUt, extents<int32_t, 16,  32>());

    constexpr auto descWS  = matmul2d_descriptor(32, 16,  128, false, true,  false);
    constexpr auto descPU  = matmul2d_descriptor(32, 16,  32,  false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto descUpd = matmul2d_descriptor(16, 128, 32,  true,  false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descWS,  execution_simdgroups<4>> opWS;
    matmul2d<descPU,  execution_simdgroups<4>> opPU;
    matmul2d<descUpd, execution_simdgroups<4>> opUpd;

    auto tDummyK = tensor<device bfloat, extents<int32_t, 128, 32>, tensor_inline>(ks_in, extents<int32_t, 128, 32>());
    auto cS = opUpd.get_destination_cooperative_tensor<decltype(tSmUt), decltype(tDummyK), float>();
    #pragma clang loop unroll(full)
    for (uint16_t k = 0; k < cS.get_capacity(); ++k) {
        if (cS.is_valid_element(k)) {
            auto idx = cS.get_multidimensional_index(k);
            cS[k] = sin_sub[(uint)idx[1] * 128u + (uint)idx[0]];
        }
    }

    for (uint c = 0u; c < p.num_chunks; ++c) {
        uint t0 = c * 32u;
        uint len = min(32u, p.B - t0);
        uint64_t ch_idx = (uint64_t)c * 32u + hv;

        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cS.get_capacity(); ++k) {
            if (cS.is_valid_element(k)) {
                auto idx = cS.get_multidimensional_index(k);
                smS[(uint)idx[1] * 128u + (uint)idx[0]] = (bfloat)cS[k];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tW = tensor<device bfloat, extents<int32_t, 128, 32>, tensor_inline>(w_in + ch_idx * 4096u, extents<int32_t, 128, 32>());
        auto cWS = opWS.get_destination_cooperative_tensor<decltype(tW), decltype(tSmS), float>();
        opWS.run(tW, tSmS, cWS);
        device const bfloat* u_ptr = u_in + ch_idx * 4096u;
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cWS.get_capacity(); ++k) {
            if (cWS.is_valid_element(k)) {
                auto idx = cWS.get_multidimensional_index(k);
                uint dvl = (uint)idx[0], i = (uint)idx[1];
                float ut = (i < len) ? ((float)u_ptr[i * 128u + dv0 + dvl] - cWS[k]) : 0.0f;
                smUt[i * 16u + dvl] = (bfloat)ut;
            }
        }

        auto tQs = tensor<device bfloat, extents<int32_t, 128, 32>, tensor_inline>(qs_in + ch_idx * 4096u, extents<int32_t, 128, 32>());
        auto cQS = opWS.get_destination_cooperative_tensor<decltype(tQs), decltype(tSmS), float>();
        opWS.run(tQs, tSmS, cQS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tP = tensor<device bfloat, extents<int32_t, 32, 32>, tensor_inline>(p_in + ch_idx * 1024u, extents<int32_t, 32, 32>());
        auto cY = opPU.get_destination_cooperative_tensor<decltype(tP), decltype(tSmUt), float>();
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cY.get_capacity(); ++k) if (cY.is_valid_element(k)) cY[k] = cQS[k];
        opPU.run(tP, tSmUt, cY);
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cY.get_capacity(); ++k) {
            if (cY.is_valid_element(k)) {
                auto idx = cY.get_multidimensional_index(k);
                uint dvl = (uint)idx[0], i = (uint)idx[1];
                if (i < len) y_out[(uint64_t)(t0 + i) * 4096u + hv * 128u + dv0 + dvl] = (bfloat)cY[k];
            }
        }

        float g_end = gend_in[ch_idx];
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cS.get_capacity(); ++k) if (cS.is_valid_element(k)) cS[k] *= g_end;
        auto tKs = tensor<device bfloat, extents<int32_t, 128, 32>, tensor_inline>(ks_in + ch_idx * 4096u, extents<int32_t, 128, 32>());
        opUpd.run(tSmUt, tKs, cS);
    }

    #pragma clang loop unroll(full)
    for (uint16_t k = 0; k < cS.get_capacity(); ++k) {
        if (cS.is_valid_element(k)) {
            auto idx = cS.get_multidimensional_index(k);
            sout_sub[(uint)idx[1] * 128u + (uint)idx[0]] = cS[k];
        }
    }
}

// Stage 2: Ultra-Lean 10 KB TG SRAM (2x occupancy!), 0 exp() in loop, direct device tensors tW/tQs/tKs/tP!
// Grid = (32, 4), TG = (128) (4 SGs)
kernel void gdn_wy_stage2_c32(
    device bfloat* w_in        [[buffer(0)]], // [num_chunks, 32, 32, 128]
    device const bfloat* u_in  [[buffer(1)]], // [num_chunks, 32, 32, 128]
    device bfloat* qs_in       [[buffer(2)]], // [num_chunks, 32, 32, 128]
    device bfloat* ks_in       [[buffer(3)]], // [num_chunks, 32, 32, 128]
    device bfloat* p_in        [[buffer(4)]], // [num_chunks, 32, 32, 32]
    device const float* gend_in[[buffer(5)]], // [num_chunks, 32]
    device const float* ssm_in [[buffer(6)]], // [2*MAX_SLOTS, 32, 128, 128]
    device float* ssm_out      [[buffer(7)]], // [2*MAX_SLOTS, 32, 128, 128]
    device bfloat* y_out       [[buffer(8)]], // [B, 32, 128]
    constant GdnWyParams& p    [[buffer(9)]],
    uint2 tgid                 [[threadgroup_position_in_grid]]
) {
    uint hv = tgid.x;
    uint dv0 = tgid.y * 32u;
    if (hv >= 32u || dv0 >= 128u) return;
    uint in_slot  = p.slot + (((p.in_buf_mask  >> p.slot) & 1u) ? p.max_slots : 0u);
    uint out_slot = p.slot + (((p.out_buf_mask >> p.slot) & 1u) ? p.max_slots : 0u);
    device const float* sin_sub  = ssm_in  + (uint64_t)in_slot  * p.ssm_stride + ((uint64_t)hv * 128u + dv0) * 128u;
    device float*       sout_sub = ssm_out + (uint64_t)out_slot * p.ssm_stride + ((uint64_t)hv * 128u + dv0) * 128u;

    threadgroup bfloat smS[32 * 128];   // 8 KB
    threadgroup bfloat smUt[32 * 32];   // 2 KB -> ONLY 10 KB TOTAL (2x occupancy!)

    auto tSmS  = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(smS,  extents<int32_t, 128, 32>());
    auto tSmUt = tensor<threadgroup bfloat, extents<int32_t, 32,  32>, tensor_inline>(smUt, extents<int32_t, 32,  32>());

    constexpr auto descWS  = matmul2d_descriptor(32, 32,  128, false, true,  false);
    constexpr auto descPU  = matmul2d_descriptor(32, 32,  32,  false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto descUpd = matmul2d_descriptor(32, 128, 32,  true,  false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descWS,  execution_simdgroups<4>> opWS;
    matmul2d<descPU,  execution_simdgroups<4>> opPU;
    matmul2d<descUpd, execution_simdgroups<4>> opUpd;

    auto tDummyK = tensor<device bfloat, extents<int32_t, 128, 32>, tensor_inline>(ks_in, extents<int32_t, 128, 32>());
    auto cS = opUpd.get_destination_cooperative_tensor<decltype(tSmUt), decltype(tDummyK), float>();
    #pragma clang loop unroll(full)
    for (uint16_t k = 0; k < cS.get_capacity(); ++k) {
        if (cS.is_valid_element(k)) {
            auto idx = cS.get_multidimensional_index(k);
            cS[k] = sin_sub[(uint)idx[1] * 128u + (uint)idx[0]];
        }
    }

    for (uint c = 0u; c < p.num_chunks; ++c) {
        uint t0 = c * 32u;
        uint len = min(32u, p.B - t0);
        uint64_t ch_idx = (uint64_t)c * 32u + hv;

        // 1. Snapshot FP32 cS -> BF16 smS (1 barrier!)
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cS.get_capacity(); ++k) {
            if (cS.is_valid_element(k)) {
                auto idx = cS.get_multidimensional_index(k);
                smS[(uint)idx[1] * 128u + (uint)idx[0]] = (bfloat)cS[k];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. U_tilde_sub = U_sub - W_c @ S_sub^T (direct device tW!)
        auto tW = tensor<device bfloat, extents<int32_t, 128, 32>, tensor_inline>(w_in + ch_idx * 4096u, extents<int32_t, 128, 32>());
        auto cWS = opWS.get_destination_cooperative_tensor<decltype(tW), decltype(tSmS), float>();
        opWS.run(tW, tSmS, cWS);
        device const bfloat* u_ptr = u_in + ch_idx * 4096u;
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cWS.get_capacity(); ++k) {
            if (cWS.is_valid_element(k)) {
                auto idx = cWS.get_multidimensional_index(k);
                uint dvl = (uint)idx[0], i = (uint)idx[1];
                float ut = (i < len) ? ((float)u_ptr[i * 128u + dv0 + dvl] - cWS[k]) : 0.0f;
                smUt[i * 32u + dvl] = (bfloat)ut;
            }
        }

        // 3. Y_inter = Qs_c @ S_sub^T (already scaled by exp(L)!) -> + P_c @ U_tilde_sub!
        auto tQs = tensor<device bfloat, extents<int32_t, 128, 32>, tensor_inline>(qs_in + ch_idx * 4096u, extents<int32_t, 128, 32>());
        auto cQS = opWS.get_destination_cooperative_tensor<decltype(tQs), decltype(tSmS), float>();
        opWS.run(tQs, tSmS, cQS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tP = tensor<device bfloat, extents<int32_t, 32, 32>, tensor_inline>(p_in + ch_idx * 1024u, extents<int32_t, 32, 32>());
        auto cY = opPU.get_destination_cooperative_tensor<decltype(tP), decltype(tSmUt), float>();
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cY.get_capacity(); ++k) if (cY.is_valid_element(k)) cY[k] = cQS[k];
        opPU.run(tP, tSmUt, cY);
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cY.get_capacity(); ++k) {
            if (cY.is_valid_element(k)) {
                auto idx = cY.get_multidimensional_index(k);
                uint dvl = (uint)idx[0], i = (uint)idx[1];
                if (i < len) y_out[(uint64_t)(t0 + i) * 4096u + hv * 128u + dv0 + dvl] = (bfloat)cY[k];
            }
        }

        // 4. Update FP32 cS = g_end * cS + smUt^T @ Ks_c (direct device tKs, 0 extra barriers!)
        float g_end = gend_in[ch_idx];
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cS.get_capacity(); ++k) if (cS.is_valid_element(k)) cS[k] *= g_end;
        auto tKs = tensor<device bfloat, extents<int32_t, 128, 32>, tensor_inline>(ks_in + ch_idx * 4096u, extents<int32_t, 128, 32>());
        opUpd.run(tSmUt, tKs, cS);
        // Move 37 R6.3: Inline 32-aligned split_pt SSM checkpoint into alt ping-pong buffer (0.06ms, ZERO tail chunk!)
        if (p.snap_chunk != 0u && (c + 1u) == p.snap_chunk) {
            uint alt_slot = p.slot + (((p.out_buf_mask >> p.slot) & 1u) ? 0u : p.max_slots);
            device float* salt_sub = ssm_out + (uint64_t)alt_slot * p.ssm_stride + ((uint64_t)hv * 128u + dv0) * 128u;
            #pragma clang loop unroll(full)
            for (uint16_t k = 0; k < cS.get_capacity(); ++k) {
                if (cS.is_valid_element(k)) {
                    auto idx = cS.get_multidimensional_index(k);
                    salt_sub[(uint)idx[1] * 128u + (uint)idx[0]] = cS[k];
                }
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint16_t k = 0; k < cS.get_capacity(); ++k) {
        if (cS.is_valid_element(k)) {
            auto idx = cS.get_multidimensional_index(k);
            sout_sub[(uint)idx[1] * 128u + (uint)idx[0]] = cS[k];
        }
    }
}

// Move 37 R6: 1-Wave 64-TG 8-SG GDN WY Stage 2 (dv=64 -> 32x2=64 TGs fits in 1 wave on 80-core M5 Ultra, HALF DRAM reads, 100% FP32-exact C=32!)
// Grid = (32, 2), TG = (256) (8 SGs)
kernel void gdn_wy_stage2_c32_dv64(
    device bfloat* w_in        [[buffer(0)]], // [num_chunks, 32, 32, 128]
    device const bfloat* u_in  [[buffer(1)]], // [num_chunks, 32, 32, 128]
    device bfloat* qs_in       [[buffer(2)]], // [num_chunks, 32, 32, 128]
    device bfloat* ks_in       [[buffer(3)]], // [num_chunks, 32, 32, 128]
    device bfloat* p_in        [[buffer(4)]], // [num_chunks, 32, 32, 32]
    device const float* gend_in[[buffer(5)]], // [num_chunks, 32]
    device const float* ssm_in [[buffer(6)]], // [2*MAX_SLOTS, 32, 128, 128]
    device float* ssm_out      [[buffer(7)]], // [2*MAX_SLOTS, 32, 128, 128]
    device bfloat* y_out       [[buffer(8)]], // [B, 32, 128]
    constant GdnWyParams& p    [[buffer(9)]],
    uint2 tgid                 [[threadgroup_position_in_grid]]
) {
    uint hv = tgid.x;
    uint dv0 = tgid.y * 64u;
    if (hv >= 32u || dv0 >= 128u) return;
    uint in_slot  = p.slot + (((p.in_buf_mask  >> p.slot) & 1u) ? p.max_slots : 0u);
    uint out_slot = p.slot + (((p.out_buf_mask >> p.slot) & 1u) ? p.max_slots : 0u);
    device const float* sin_sub  = ssm_in  + (uint64_t)in_slot  * p.ssm_stride + ((uint64_t)hv * 128u + dv0) * 128u;
    device float*       sout_sub = ssm_out + (uint64_t)out_slot * p.ssm_stride + ((uint64_t)hv * 128u + dv0) * 128u;

    threadgroup bfloat smS[64 * 128];   // 16 KB
    threadgroup bfloat smUt[32 * 64];   // 4 KB -> 20 KB total (64 TGs = 1 SINGLE WAVE on 80-core Ultra!)

    auto tSmS  = tensor<threadgroup bfloat, extents<int32_t, 128, 64>, tensor_inline>(smS,  extents<int32_t, 128, 64>());
    auto tSmUt = tensor<threadgroup bfloat, extents<int32_t, 64,  32>, tensor_inline>(smUt, extents<int32_t, 64,  32>());

    constexpr auto descWS  = matmul2d_descriptor(32, 64,  128, false, true,  false);
    constexpr auto descPU  = matmul2d_descriptor(32, 64,  32,  false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto descUpd = matmul2d_descriptor(64, 128, 32,  true,  false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descWS,  execution_simdgroups<8>> opWS;
    matmul2d<descPU,  execution_simdgroups<8>> opPU;
    matmul2d<descUpd, execution_simdgroups<8>> opUpd;

    auto tDummyK = tensor<device bfloat, extents<int32_t, 128, 32>, tensor_inline>(ks_in, extents<int32_t, 128, 32>());
    auto cS = opUpd.get_destination_cooperative_tensor<decltype(tSmUt), decltype(tDummyK), float>();
    #pragma clang loop unroll(full)
    for (uint16_t k = 0; k < cS.get_capacity(); ++k) {
        if (cS.is_valid_element(k)) {
            auto idx = cS.get_multidimensional_index(k);
            cS[k] = sin_sub[(uint)idx[1] * 128u + (uint)idx[0]];
        }
    }

    for (uint c = 0u; c < p.num_chunks; ++c) {
        uint t0 = c * 32u;
        uint len = min(32u, p.B - t0);
        uint64_t ch_idx = (uint64_t)c * 32u + hv;

        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cS.get_capacity(); ++k) {
            if (cS.is_valid_element(k)) {
                auto idx = cS.get_multidimensional_index(k);
                smS[(uint)idx[1] * 128u + (uint)idx[0]] = (bfloat)cS[k];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tW = tensor<device bfloat, extents<int32_t, 128, 32>, tensor_inline>(w_in + ch_idx * 4096u, extents<int32_t, 128, 32>());
        auto cWS = opWS.get_destination_cooperative_tensor<decltype(tW), decltype(tSmS), float>();
        opWS.run(tW, tSmS, cWS);
        device const bfloat* u_ptr = u_in + ch_idx * 4096u;
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cWS.get_capacity(); ++k) {
            if (cWS.is_valid_element(k)) {
                auto idx = cWS.get_multidimensional_index(k);
                uint dvl = (uint)idx[0], i = (uint)idx[1];
                float ut = (i < len) ? ((float)u_ptr[i * 128u + dv0 + dvl] - cWS[k]) : 0.0f;
                smUt[i * 64u + dvl] = (bfloat)ut;
            }
        }

        auto tQs = tensor<device bfloat, extents<int32_t, 128, 32>, tensor_inline>(qs_in + ch_idx * 4096u, extents<int32_t, 128, 32>());
        auto cQS = opWS.get_destination_cooperative_tensor<decltype(tQs), decltype(tSmS), float>();
        opWS.run(tQs, tSmS, cQS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tP = tensor<device bfloat, extents<int32_t, 32, 32>, tensor_inline>(p_in + ch_idx * 1024u, extents<int32_t, 32, 32>());
        auto cY = opPU.get_destination_cooperative_tensor<decltype(tP), decltype(tSmUt), float>();
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cY.get_capacity(); ++k) if (cY.is_valid_element(k)) cY[k] = cQS[k];
        opPU.run(tP, tSmUt, cY);
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cY.get_capacity(); ++k) {
            if (cY.is_valid_element(k)) {
                auto idx = cY.get_multidimensional_index(k);
                uint dvl = (uint)idx[0], i = (uint)idx[1];
                if (i < len) y_out[(uint64_t)(t0 + i) * 4096u + hv * 128u + dv0 + dvl] = (bfloat)cY[k];
            }
        }

        float g_end = gend_in[ch_idx];
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cS.get_capacity(); ++k) if (cS.is_valid_element(k)) cS[k] *= g_end;
        auto tKs = tensor<device bfloat, extents<int32_t, 128, 32>, tensor_inline>(ks_in + ch_idx * 4096u, extents<int32_t, 128, 32>());
        opUpd.run(tSmUt, tKs, cS);
    }

    #pragma clang loop unroll(full)
    for (uint16_t k = 0; k < cS.get_capacity(); ++k) {
        if (cS.is_valid_element(k)) {
            auto idx = cS.get_multidimensional_index(k);
            sout_sub[(uint)idx[1] * 128u + (uint)idx[0]] = cS[k];
        }
    }
}



// Move 37 R4 Wave 3B: Single-Dispatch Fused K-Norm-RoPE + V-Ring Write from contiguous kv_proj [B, 2048]!
// Grid = (16, B), TG = (128): tgid.x 0..7 = K, 8..15 = V (eliminates 6 linear + 6 ring dispatches per cycle!)
kernel void dflash2_kv_prep_ring(
    device const bfloat* kv_in    [[buffer(0)]], // [B, 2048] = [K(1024), V(1024)]
    device const bfloat* k_norm   [[buffer(1)]], // [128]
    device bfloat* k_ring         [[buffer(2)]], // [ring_cap, 8, 128]
    device bfloat* v_ring         [[buffer(3)]], // [ring_cap, 8, 128]
    constant DFlash2HeadParams& p [[buffer(4)]],
    uint2 tgid                    [[threadgroup_position_in_grid]],
    uint tid                      [[thread_index_in_threadgroup]],
    uint sg                       [[simdgroup_index_in_threadgroup]],
    uint lane                     [[thread_index_in_simdgroup]]
) {
    uint hb = tgid.x, b = tgid.y;
    if (hb >= 16u || b >= p.B) return;
    uint pos = p.start_pos + b;
    uint dst_r = pos & (p.ring_cap - 1u);
    if (hb >= 8u) {
        uint vh = hb - 8u;
        v_ring[((uint64_t)dst_r * 8u + vh) * 128u + tid] = kv_in[(uint64_t)b * 2048u + 1024u + vh * 128u + tid];
        return;
    }
    device const bfloat* src = kv_in + (uint64_t)b * 2048u + hb * 128u;
    float v = (float)src[tid];
    threadgroup float sbuf[4], tmp[128];
    float ss = block_sum<128>(v * v, sbuf, lane, sg);
    float inv = metal::precise::rsqrt(ss / 128.0f + p.eps);
    tmp[tid] = (float)(bfloat)(v * inv * (float)k_norm[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint fi = (tid < 64u) ? tid : (tid - 64u);
    float c, s;
    df_rope_sincos((int32_t)pos, fi, c, s);
    float x0 = tmp[fi], x1 = tmp[fi + 64u];
    k_ring[((uint64_t)dst_r * 8u + hb) * 128u + tid] = (bfloat)((tid < 64u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s));
}

kernel void dflash2_kv_prep_scatter(
    device const bfloat* kv_in       [[buffer(0)]], // [B, 2048]
    device const bfloat* k_norm      [[buffer(1)]], // [128]
    device const uint32_t* slot_ids  [[buffer(2)]],
    device const uint32_t* pos_ids   [[buffer(3)]],
    device bfloat* k_ring_all        [[buffer(4)]],
    device bfloat* v_ring_all        [[buffer(5)]],
    constant DFlash2ScatterParams& p [[buffer(6)]],
    uint2 tgid                       [[threadgroup_position_in_grid]],
    uint tid                         [[thread_index_in_threadgroup]],
    uint sg                          [[simdgroup_index_in_threadgroup]],
    uint lane                        [[thread_index_in_simdgroup]]
) {
    uint hb = tgid.x, b = tgid.y;
    if (hb >= 16u || b >= p.B) return;
    uint slot = slot_ids[b];
    uint pos  = pos_ids[b];
    uint dst_r = pos & (p.ring_cap - 1u);
    if (hb >= 8u) {
        uint vh = hb - 8u;
        v_ring_all[(uint64_t)slot * p.kv_stride + ((uint64_t)dst_r * 8u + vh) * 128u + tid] =
            kv_in[(uint64_t)b * 2048u + 1024u + vh * 128u + tid];
        return;
    }
    device const bfloat* src = kv_in + (uint64_t)b * 2048u + hb * 128u;
    float v = (float)src[tid];
    threadgroup float sbuf[4], tmp[128];
    float ss = block_sum<128>(v * v, sbuf, lane, sg);
    float inv = metal::precise::rsqrt(ss / 128.0f + p.eps);
    tmp[tid] = (float)(bfloat)(v * inv * (float)k_norm[tid]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint fi = (tid < 64u) ? tid : (tid - 64u);
    float c, s;
    df_rope_sincos((int32_t)pos, fi, c, s);
    float x0 = tmp[fi], x1 = tmp[fi + 64u];
    k_ring_all[(uint64_t)slot * p.kv_stride + ((uint64_t)dst_r * 8u + hb) * 128u + tid] =
        (bfloat)((tid < 64u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s));
}

// Move 37 R4 Wave 4: 2 KB Split-K BN=16 BK=64 MLX8 NAX for skinny router_all [257, 2048] Q8!
// Eliminates the 5-TG GPU starvation cliff at B=9..32 (1.465 ms -> ~0.18 ms = 8x faster!)
template <int BM>
inline void gemm_mlx8_nax_sk_impl(
    device bfloat* A, device const uchar* W, device const bfloat* S, device const bfloat* B_bias,
    device float* partial, constant MlxSkParams& p, threadgroup bfloat* smW, uint2 tgid, uint tid
) {
    uint num_n = (p.N + 15u) >> 4;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 16u;
    uint sk_id = tgid.y;
    if (n0 >= p.N || sk_id >= p.sk) return;

    uint k_per = ((p.K / p.sk) + 63u) & ~63u;
    uint k_start = sk_id * k_per;
    uint k_end   = min(p.K, k_start + k_per);
    if (k_start >= k_end) return;

    auto tA   = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW = tensor<threadgroup bfloat, extents<int32_t, 64, 16>, tensor_inline>(smW, extents<int32_t, 64, 16>());

    constexpr auto desc = matmul2d_descriptor(BM, 16, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kg = p.K >> 6;
    // 128 threads -> 16 rows x 8 threads/row -> 8 bytes (uint2 = 8 Q8 elems) per thread!
    uint r_loc = tid >> 3;         // 0..15
    uint c_off = (tid & 7u) * 8u;  // 0, 8, 16, ..., 56
    uint r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);
    threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW + r_loc * 64u + c_off);

    for (uint k0 = k_start; k0 < k_end; k0 += 64u) {
        if (valid_r) {
            uint g = k0 >> 6;
            float sc = (float)S[(uint64_t)r_glob * kg + g];
            float bi = (float)B_bias[(uint64_t)r_glob * kg + g];
            uint2 q = *(device const uint2*)(W + (uint64_t)r_glob * p.K + k0 + c_off);
            dst[0] = bfloat4(fma(float4(as_type<uchar4>(q.x)), sc, bi));
            dst[1] = bfloat4(fma(float4(as_type<uchar4>(q.y)), sc, bi));
        } else {
            dst[0] = bfloat4(float4(0.0f));
            dst[1] = bfloat4(float4(0.0f));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k0, 0);
        op.run(mA, tSmW, cC);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    uint64_t base_sk = (uint64_t)sk_id * (uint64_t)p.M * p.N;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0], row = (uint)idx[1];
            if (row < p.M && col < p.N) partial[base_sk + (uint64_t)row * p.N + col] = cC[i];
        }
    }
}

kernel void gemm_mlx8_nax_sk_m8(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* partial [[buffer(4)]], constant MlxSkParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[1024]; gemm_mlx8_nax_sk_impl<8>(A, W, S, B_bias, partial, p, smW, tgid, tid); }

kernel void gemm_mlx8_nax_sk_m16(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* partial [[buffer(4)]], constant MlxSkParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[1024]; gemm_mlx8_nax_sk_impl<16>(A, W, S, B_bias, partial, p, smW, tgid, tid); }

kernel void gemm_mlx8_nax_sk_m32(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* partial [[buffer(4)]], constant MlxSkParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[1024]; gemm_mlx8_nax_sk_impl<32>(A, W, S, B_bias, partial, p, smW, tgid, tid); }

kernel void gemm_mlx8_nax_sk_m64(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* partial [[buffer(4)]], constant MlxSkParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[1024]; gemm_mlx8_nax_sk_impl<64>(A, W, S, B_bias, partial, p, smW, tgid, tid); }

kernel void gemm_mlx8_nax_sk_m128(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* partial [[buffer(4)]], constant MlxSkParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[1024]; gemm_mlx8_nax_sk_impl<128>(A, W, S, B_bias, partial, p, smW, tgid, tid); }

// ================= EXP 1: 17.4 KiB Padded LDS=136 Software-Pipelined BK=128 NAX (2 TGs/core!) =================
kernel void gemm_mlx4_nax_m128_bk128_lds136(
    device bfloat* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant MlxParams& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    uint num_n = (p.N + 63u) >> 6;
    uint n0 = stripe_tile_id(tgid.x, num_n) * 64u;
    uint m0 = tgid.y * 128u;
    if (n0 >= p.N || m0 >= p.M) return;

    constexpr uint LDS = 136u;
    threadgroup bfloat smW[64u * LDS]; // 17.4 KiB -> 2 TGs/core, zero bank conflicts!
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tW = tensor<threadgroup bfloat, extents<int32_t, (int32_t)LDS, 64>, tensor_inline>(smW, extents<int32_t, (int32_t)LDS, 64>()).slice<128, 64>(0, 0);

    constexpr auto desc = matmul2d_descriptor(128, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto cC = op.get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kw = p.K >> 3;
    uint kg = p.K >> 6;
    uint r_loc = tid >> 2;
    uint c_off = (tid & 3u) * 32u;
    uint r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);
    threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW + r_loc * LDS + c_off);

    uint4 qv = uint4(0u); float sc = 0.0f, bi = 0.0f;
    if (valid_r) {
        uint g = c_off >> 6;
        sc = (float)S[(uint64_t)r_glob * kg + g];
        bi = (float)B_bias[(uint64_t)r_glob * kg + g];
        qv = *(device const uint4*)(W + (uint64_t)r_glob * kw + (c_off >> 3));
        unpack_u4_8_to_bf4(qv.x, sc, bi, dst + 0u);
        unpack_u4_8_to_bf4(qv.y, sc, bi, dst + 2u);
        unpack_u4_8_to_bf4(qv.z, sc, bi, dst + 4u);
        unpack_u4_8_to_bf4(qv.w, sc, bi, dst + 6u);
    } else {
        for (uint i = 0u; i < 8u; ++i) dst[i] = bfloat4(float4(0.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
        uint4 qn = uint4(0u); float scn = 0.0f, bin = 0.0f;
        uint kn = k0 + 128u;
        if (kn < p.K && valid_r) {
            uint gn = (kn + c_off) >> 6;
            scn = (float)S[(uint64_t)r_glob * kg + gn];
            bin = (float)B_bias[(uint64_t)r_glob * kg + gn];
            qn = *(device const uint4*)(W + (uint64_t)r_glob * kw + ((kn + c_off) >> 3));
        }
        auto mA = tA.slice((int32_t)k0, (int32_t)m0);
        op.run(mA, tW, cC);
        if (kn < p.K) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (valid_r) {
                unpack_u4_8_to_bf4(qn.x, scn, bin, dst + 0u);
                unpack_u4_8_to_bf4(qn.y, scn, bin, dst + 2u);
                unpack_u4_8_to_bf4(qn.z, scn, bin, dst + 4u);
                unpack_u4_8_to_bf4(qn.w, scn, bin, dst + 6u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    bool is_bf = (p.flags & 1u) != 0u;
    bool add_r = (p.flags & 2u) != 0u;
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0];
            uint row = m0 + (uint)idx[1];
            if (row < p.M && col < p.N) {
                uint64_t off = (uint64_t)row * p.N + col;
                float val = cC[i];
                if (add_r) val += (float)aux[off];
                if (is_bf) ((device bfloat*)C)[off] = (bfloat)val;
                else       ((device float*)C)[off]  = val;
            }
        }
    }
}

template<int BM>
inline void moe_pf_up_lds136_impl(
    device bfloat* x_packed, device const uint32_t* Wp, device const bfloat* Sp, device const bfloat* Bp,
    uint64_t r_glob, uint r_loc, uint c_off, uint m0, int32_t mc, uint n0,
    threadgroup bfloat* smW, device bfloat* out_packed
) {
    constexpr uint LDS = 136u;
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(x_packed + (uint64_t)m0 * 2048u, dextents<int32_t, 2>(2048, mc));
    auto tW = tensor<threadgroup bfloat, extents<int32_t, (int32_t)LDS, 64>, tensor_inline>(smW, extents<int32_t, (int32_t)LDS, 64>()).slice<128, 64>(0, 0);
    constexpr auto desc = matmul2d_descriptor(BM, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW + r_loc * LDS + c_off);
    device const uint32_t* wrow = Wp + r_glob * 256u;
    device const bfloat* srow = Sp + r_glob * 32u;
    device const bfloat* brow = Bp + r_glob * 32u;

    {
        uint g = c_off >> 6;
        float sc = (float)srow[g], bi = (float)brow[g];
        uint4 qv = *(device const uint4*)(wrow + (c_off >> 3));
        unpack_u4_8_to_bf4(qv.x, sc, bi, dst + 0u); unpack_u4_8_to_bf4(qv.y, sc, bi, dst + 2u);
        unpack_u4_8_to_bf4(qv.z, sc, bi, dst + 4u); unpack_u4_8_to_bf4(qv.w, sc, bi, dst + 6u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < 2048u; k0 += 128u) {
        uint4 qn = uint4(0u); float scn = 0.0f, bin = 0.0f;
        uint kn = k0 + 128u;
        if (kn < 2048u) {
            uint gn = (kn + c_off) >> 6;
            scn = (float)srow[gn]; bin = (float)brow[gn];
            qn = *(device const uint4*)(wrow + ((kn + c_off) >> 3));
        }
        auto mA = tA.slice((int32_t)k0, 0);
        op.run(mA, tW, cC);
        if (kn < 2048u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            unpack_u4_8_to_bf4(qn.x, scn, bin, dst + 0u); unpack_u4_8_to_bf4(qn.y, scn, bin, dst + 2u);
            unpack_u4_8_to_bf4(qn.z, scn, bin, dst + 4u); unpack_u4_8_to_bf4(qn.w, scn, bin, dst + 6u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) {
        if (cC.is_valid_element(i)) {
            auto idx = cC.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0];
            int32_t row = (int32_t)idx[1];
            if (row < mc && col < 512u) out_packed[(uint64_t)(m0 + (uint)row) * 512u + col] = (bfloat)cC[i];
        }
    }
}

kernel void moe_pf_up_nax_lds136(
    device bfloat* x_packed [[buffer(0)]], device const uint32_t* Wg [[buffer(1)]],
    device const bfloat* Sg [[buffer(2)]], device const bfloat* Bg [[buffer(3)]],
    device const uint32_t* Wu [[buffer(4)]], device const bfloat* Su [[buffer(5)]], device const bfloat* Bu [[buffer(6)]],
    device const uint32_t* tile_exp [[buffer(7)]], device const uint32_t* tile_m0 [[buffer(8)]], device const uint32_t* tile_mc [[buffer(9)]],
    device bfloat* act_gate [[buffer(10)]], device bfloat* act_up [[buffer(11)]],
    uint tgid [[threadgroup_position_in_grid]], uint num_tgs [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    uint flat = stripe_tile_id(tgid, num_tgs);
    uint m_tile = flat >> 4;
    uint n_tile = flat & 15u;
    uint is_up  = n_tile >> 3;
    uint n0     = (n_tile & 7u) * 64u;
    uint e = tile_exp[m_tile], m0 = tile_m0[m_tile];
    int32_t mc = (int32_t)tile_mc[m_tile];
    threadgroup bfloat smW[64u * 136u];
    uint r_loc = tid >> 2, c_off = (tid & 3u) * 32u;
    uint64_t r_glob = (uint64_t)e * 512ull + n0 + r_loc;
    device const uint32_t* Wp = is_up ? Wu : Wg;
    device const bfloat* Sp = is_up ? Su : Sg;
    device const bfloat* Bp = is_up ? Bu : Bg;
    device bfloat* out_p = is_up ? act_up : act_gate;
    if (mc <= 8)       moe_pf_up_lds136_impl<8>  (x_packed, Wp, Sp, Bp, r_glob, r_loc, c_off, m0, mc, n0, smW, out_p);
    else if (mc <= 16) moe_pf_up_lds136_impl<16> (x_packed, Wp, Sp, Bp, r_glob, r_loc, c_off, m0, mc, n0, smW, out_p);
    else if (mc <= 32) moe_pf_up_lds136_impl<32> (x_packed, Wp, Sp, Bp, r_glob, r_loc, c_off, m0, mc, n0, smW, out_p);
    else if (mc <= 64) moe_pf_up_lds136_impl<64> (x_packed, Wp, Sp, Bp, r_glob, r_loc, c_off, m0, mc, n0, smW, out_p);
    else               moe_pf_up_lds136_impl<128>(x_packed, Wp, Sp, Bp, r_glob, r_loc, c_off, m0, mc, n0, smW, out_p);
}


template<int BM>
inline void moe_pf_dn_lds136_impl(
    device bfloat* act_packed, device const uint32_t* Wd, device const bfloat* Sd, device const bfloat* Bd,
    uint64_t r_glob, uint r_loc, uint c_off, uint m0, int32_t mc, uint h0,
    threadgroup bfloat* smW, device bfloat* y_packed
) {
    constexpr uint LDS = 136u;
    auto tA = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(act_packed + (uint64_t)m0 * 512u, dextents<int32_t, 2>(512, mc));
    auto tW = tensor<threadgroup bfloat, extents<int32_t, (int32_t)LDS, 64>, tensor_inline>(smW, extents<int32_t, (int32_t)LDS, 64>()).slice<128, 64>(0, 0);
    constexpr auto desc = matmul2d_descriptor(BM, 64, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<8>> op;
    auto cD = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cD.get_capacity(); ++i) if (cD.is_valid_element(i)) cD[i] = 0.0f;

    threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW + r_loc * LDS + c_off);
    device const uint32_t* wrow = Wd + r_glob * 64u;
    device const bfloat* srow = Sd + r_glob * 8u;
    device const bfloat* brow = Bd + r_glob * 8u;

    {
        uint g = c_off >> 6;
        float sc = (float)srow[g], bi = (float)brow[g];
        uint4 qv = *(device const uint4*)(wrow + (c_off >> 3));
        unpack_u4_8_to_bf4(qv.x, sc, bi, dst + 0u); unpack_u4_8_to_bf4(qv.y, sc, bi, dst + 2u);
        unpack_u4_8_to_bf4(qv.z, sc, bi, dst + 4u); unpack_u4_8_to_bf4(qv.w, sc, bi, dst + 6u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k0 = 0u; k0 < 512u; k0 += 128u) {
        uint4 qn = uint4(0u); float scn = 0.0f, bin = 0.0f;
        uint kn = k0 + 128u;
        if (kn < 512u) {
            uint gn = (kn + c_off) >> 6;
            scn = (float)srow[gn]; bin = (float)brow[gn];
            qn = *(device const uint4*)(wrow + ((kn + c_off) >> 3));
        }
        auto mA = tA.slice((int32_t)k0, 0);
        op.run(mA, tW, cD);
        if (kn < 512u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            unpack_u4_8_to_bf4(qn.x, scn, bin, dst + 0u); unpack_u4_8_to_bf4(qn.y, scn, bin, dst + 2u);
            unpack_u4_8_to_bf4(qn.z, scn, bin, dst + 4u); unpack_u4_8_to_bf4(qn.w, scn, bin, dst + 6u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cD.get_capacity(); ++i) {
        if (cD.is_valid_element(i)) {
            auto idx = cD.get_multidimensional_index(i);
            uint col = h0 + (uint)idx[0];
            int32_t row = (int32_t)idx[1];
            if (row < mc && col < 2048u) y_packed[(uint64_t)(m0 + (uint)row) * 2048u + col] = (bfloat)cD[i];
        }
    }
}

kernel void moe_pf_dn_nax_lds136(
    device bfloat* act_packed [[buffer(0)]], device const uint32_t* Wd [[buffer(1)]],
    device const bfloat* Sd [[buffer(2)]], device const bfloat* Bd [[buffer(3)]],
    device const uint32_t* tile_exp [[buffer(4)]], device const uint32_t* tile_m0 [[buffer(5)]], device const uint32_t* tile_mc [[buffer(6)]],
    device bfloat* y_packed [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]], uint num_tgs [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]]
) {
    uint flat = stripe_tile_id(tgid, num_tgs);
    uint m_tile = flat >> 5;
    uint n_tile = flat & 31u;
    uint e = tile_exp[m_tile], m0 = tile_m0[m_tile];
    int32_t mc = (int32_t)tile_mc[m_tile];
    uint h0 = n_tile * 64u;
    threadgroup bfloat smW[64u * 136u];
    uint r_loc = tid >> 2, c_off = (tid & 3u) * 32u;
    uint64_t r_glob = (uint64_t)e * 2048ull + h0 + r_loc;
    if (mc <= 8)       moe_pf_dn_lds136_impl<8>  (act_packed, Wd, Sd, Bd, r_glob, r_loc, c_off, m0, mc, h0, smW, y_packed);
    else if (mc <= 16) moe_pf_dn_lds136_impl<16> (act_packed, Wd, Sd, Bd, r_glob, r_loc, c_off, m0, mc, h0, smW, y_packed);
    else if (mc <= 32) moe_pf_dn_lds136_impl<32> (act_packed, Wd, Sd, Bd, r_glob, r_loc, c_off, m0, mc, h0, smW, y_packed);
    else if (mc <= 64) moe_pf_dn_lds136_impl<64> (act_packed, Wd, Sd, Bd, r_glob, r_loc, c_off, m0, mc, h0, smW, y_packed);
    else               moe_pf_dn_lds136_impl<128>(act_packed, Wd, Sd, Bd, r_glob, r_loc, c_off, m0, mc, h0, smW, y_packed);
}


// ================= EXP 2B: <= 15 KiB 2-TG/core GDN WY Stage 1 (Direct tQ + LDS=136) & Stage 2 (LDS=136) =================
kernel void gdn_wy_stage1_c32_r10(
    device const bfloat* q_in  [[buffer(0)]],
    device const bfloat* k_in  [[buffer(1)]],
    device const bfloat* v_in  [[buffer(2)]],
    device const float2* gb_in [[buffer(3)]],
    device bfloat* w_out       [[buffer(4)]],
    device bfloat* u_out       [[buffer(5)]],
    device bfloat* qs_out      [[buffer(6)]],
    device bfloat* ks_out      [[buffer(7)]],
    device bfloat* p_out       [[buffer(8)]],
    device float*  gend_out    [[buffer(9)]],
    constant GdnWyParams& p    [[buffer(10)]],
    uint2 tgid                 [[threadgroup_position_in_grid]],
    uint tid                   [[thread_index_in_threadgroup]],
    uint sg                    [[simdgroup_index_in_threadgroup]],
    uint lane                  [[thread_index_in_simdgroup]]
) {
    uint hv = tgid.x, c = tgid.y;
    if (hv >= 32u || c >= p.num_chunks) return;
    uint hk = hv >> 1;
    uint t0 = c * 32u;
    uint len = min(32u, p.B - t0);
    uint64_t ch_idx = (uint64_t)c * 32u + hv;

    // 32 * 136 * 2 = 8,704 B + 4,096 B (smA) + 2,048 B (smM) + 256 B (smL+smBeta) = 15,104 B <= 16 KiB -> 2 TGs/core!
    constexpr uint LDS = 136u;
    threadgroup bfloat smK[32u * LDS];
    threadgroup float  smA[32u * 32u];
    threadgroup bfloat smM[32u * 32u];
    threadgroup float  smL[32];
    threadgroup float  smBeta[32];

    if (sg == 0u) {
        float lg = 0.0f, bt = 0.0f;
        if (lane < len) {
            float2 gb = gb_in[(uint64_t)(t0 + lane) * 32u + hv];
            lg = metal::fast::log2(max(gb.x, 1e-30f));
            bt = gb.y;
        }
        float cum_l = simd_prefix_inclusive_sum(lg);
        smL[lane] = cum_l;
        smBeta[lane] = bt;
        if (lane == len - 1u) gend_out[ch_idx] = metal::fast::exp2(cum_l);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float l_end = smL[len - 1u];
    device bfloat* qsdst = qs_out + ch_idx * 4096u;
    device bfloat* ksdst = ks_out + ch_idx * 4096u;
    for (uint r = sg; r < 32u; r += 4u) {
        float rl = smL[r];
        threadgroup bfloat4* dk = (threadgroup bfloat4*)(smK + r * LDS);
        if (r < len) {
            uint64_t qk_off = (uint64_t)(t0 + r) * 2048u + hk * 128u;
            bfloat4 kv = ((device const bfloat4*)(k_in + qk_off))[lane];
            bfloat4 qv = ((device const bfloat4*)(q_in + qk_off))[lane];
            dk[lane] = kv;
            ((device bfloat4*)(qsdst + r * 128u))[lane] = bfloat4(float4(qv) * metal::fast::exp2(rl));
            ((device bfloat4*)(ksdst + r * 128u))[lane] = bfloat4(float4(kv) * metal::fast::exp2(l_end - rl));
        } else {
            dk[lane] = bfloat4(float4(0.0f));
            ((device bfloat4*)(qsdst + r * 128u))[lane] = bfloat4(float4(0.0f));
            ((device bfloat4*)(ksdst + r * 128u))[lane] = bfloat4(float4(0.0f));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tK = tensor<threadgroup bfloat, extents<int32_t, (int32_t)LDS, 32>, tensor_inline>(smK, extents<int32_t, (int32_t)LDS, 32>()).slice<128, 32>(0, 0);
    // Read Q directly from contiguous qs_out (already written & hot in L1/L2, or directly from q_in with stride 2048!)
    // Better: read q_in directly via strided device tensor [2048, len] sliced at (hk*128, 0)!
    auto tQfull = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(const_cast<device bfloat*>(q_in + (uint64_t)t0 * 2048u), dextents<int32_t, 2>(2048, (int32_t)len));
    auto tQ = tQfull.slice<128, 32>((int32_t)(hk * 128u), 0);
    constexpr auto desc32 = matmul2d_descriptor(32, 32, 128, false, true, false);
    matmul2d<desc32, execution_simdgroups<4>> op32;

    {
        auto cQK = op32.get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
        op32.run(tQ, tK, cQK);
        device bfloat* pdst = p_out + ch_idx * 1024u;
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cQK.get_capacity(); ++k) {
            if (cQK.is_valid_element(k)) {
                auto idx = cQK.get_multidimensional_index(k);
                uint j = (uint)idx[0], i = (uint)idx[1];
                float val = (j <= i && i < len) ? (cQK[k] * metal::fast::exp2(smL[i] - smL[j])) : 0.0f;
                pdst[i * 32u + j] = (bfloat)val;
            }
        }
    }
    {
        auto cKK = op32.get_destination_cooperative_tensor<decltype(tK), decltype(tK), float>();
        op32.run(tK, tK, cKK);
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cKK.get_capacity(); ++k) {
            if (cKK.is_valid_element(k)) {
                auto idx = cKK.get_multidimensional_index(k);
                uint j = (uint)idx[0], i = (uint)idx[1];
                smA[i * 32u + j] = (j < i && i < len) ? (smBeta[i] * metal::fast::exp2(smL[i] - smL[j]) * cKK[k]) : 0.0f;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Parallel triangular solve across ALL 4 SGs? No, 32 cols -> 32 lanes of sg 0 is 1 warp; simultaneously scale smK in sg 0..3!
    if (sg == 0u) {
        uint j = lane;
        float m_col[32];
        for (uint i = 0u; i < 32u; ++i) m_col[i] = 0.0f;
        m_col[j] = 1.0f;
        for (uint i = j + 1u; i < 32u; ++i) {
            float acc = 0.0f;
            for (uint m = j; m < i; ++m) acc = fma(smA[i * 32u + m], m_col[m], acc);
            m_col[i] = -acc;
        }
        for (uint i = 0u; i < 32u; ++i) smM[i * 32u + j] = (bfloat)m_col[i];
    }
    for (uint r = sg; r < 32u; r += 4u) {
        float wk = smBeta[r] * metal::fast::exp2(smL[r]);
        threadgroup bfloat4* dk = (threadgroup bfloat4*)(smK + r * LDS);
        dk[lane] = bfloat4(float4(dk[lane]) * wk);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    auto tM = tensor<threadgroup bfloat, extents<int32_t, 32, 32>, tensor_inline>(smM, extents<int32_t, 32, 32>());
    constexpr auto descMU = matmul2d_descriptor(32, 128, 32, false, false, false);
    matmul2d<descMU, execution_simdgroups<4>> opMU;

    {
        auto cW = opMU.get_destination_cooperative_tensor<decltype(tM), decltype(tK), float>();
        opMU.run(tM, tK, cW);
        device bfloat* wdst = w_out + ch_idx * 4096u;
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cW.get_capacity(); ++k) {
            if (cW.is_valid_element(k)) {
                auto idx = cW.get_multidimensional_index(k);
                wdst[(uint)idx[1] * 128u + (uint)idx[0]] = (bfloat)cW[k];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = sg; r < 32u; r += 4u) {
        float br = smBeta[r];
        threadgroup bfloat4* dv = (threadgroup bfloat4*)(smK + r * LDS);
        if (r < len) {
            uint64_t v_off = (uint64_t)(t0 + r) * 4096u + hv * 128u;
            dv[lane] = bfloat4(float4(((device const bfloat4*)(v_in + v_off))[lane]) * br);
        } else {
            dv[lane] = bfloat4(float4(0.0f));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        auto cU = opMU.get_destination_cooperative_tensor<decltype(tM), decltype(tK), float>();
        opMU.run(tM, tK, cU);
        device bfloat* udst = u_out + ch_idx * 4096u;
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cU.get_capacity(); ++k) {
            if (cU.is_valid_element(k)) {
                auto idx = cU.get_multidimensional_index(k);
                udst[(uint)idx[1] * 128u + (uint)idx[0]] = (bfloat)cU[k];
            }
        }
    }
}

kernel void gdn_wy_stage2_c32_r10(
    device bfloat* w_in        [[buffer(0)]],
    device const bfloat* u_in  [[buffer(1)]],
    device bfloat* qs_in       [[buffer(2)]],
    device bfloat* ks_in       [[buffer(3)]],
    device bfloat* p_in        [[buffer(4)]],
    device const float* gend_in[[buffer(5)]],
    device const float* ssm_in [[buffer(6)]],
    device float* ssm_out      [[buffer(7)]],
    device bfloat* y_out       [[buffer(8)]],
    constant GdnWyParams& p    [[buffer(9)]],
    uint2 tgid                 [[threadgroup_position_in_grid]]
) {
    uint hv = tgid.x;
    uint dv0 = tgid.y * 32u;
    if (hv >= 32u || dv0 >= 128u) return;
    uint in_slot  = p.slot + (((p.in_buf_mask  >> p.slot) & 1u) ? p.max_slots : 0u);
    uint out_slot = p.slot + (((p.out_buf_mask >> p.slot) & 1u) ? p.max_slots : 0u);
    device const float* sin_sub  = ssm_in  + (uint64_t)in_slot  * p.ssm_stride + ((uint64_t)hv * 128u + dv0) * 128u;
    device float*       sout_sub = ssm_out + (uint64_t)out_slot * p.ssm_stride + ((uint64_t)hv * 128u + dv0) * 128u;

    constexpr uint LDS = 136u;
    threadgroup bfloat smS[32u * LDS];   // 8.7 KB padded (zero bank conflicts!)
    threadgroup bfloat smUt[32u * 36u];  // 2.3 KB padded -> 11.0 KB total (still 2-3 TGs/core!)

    auto tSmS  = tensor<threadgroup bfloat, extents<int32_t, (int32_t)LDS, 32>, tensor_inline>(smS,  extents<int32_t, (int32_t)LDS, 32>()).slice<128, 32>(0, 0);
    auto tSmUt = tensor<threadgroup bfloat, extents<int32_t, 36, 32>, tensor_inline>(smUt, extents<int32_t, 36, 32>()).slice<32, 32>(0, 0);

    constexpr auto descWS  = matmul2d_descriptor(32, 32,  128, false, true,  false);
    constexpr auto descPU  = matmul2d_descriptor(32, 32,  32,  false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto descUpd = matmul2d_descriptor(32, 128, 32,  true,  false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<descWS,  execution_simdgroups<4>> opWS;
    matmul2d<descPU,  execution_simdgroups<4>> opPU;
    matmul2d<descUpd, execution_simdgroups<4>> opUpd;

    auto tDummyK = tensor<device bfloat, extents<int32_t, 128, 32>, tensor_inline>(ks_in, extents<int32_t, 128, 32>());
    auto cS = opUpd.get_destination_cooperative_tensor<decltype(tSmUt), decltype(tDummyK), float>();
    #pragma clang loop unroll(full)
    for (uint16_t k = 0; k < cS.get_capacity(); ++k) {
        if (cS.is_valid_element(k)) {
            auto idx = cS.get_multidimensional_index(k);
            cS[k] = sin_sub[(uint)idx[1] * 128u + (uint)idx[0]];
        }
    }

    for (uint c = 0u; c < p.num_chunks; ++c) {
        uint t0 = c * 32u;
        uint len = min(32u, p.B - t0);
        uint64_t ch_idx = (uint64_t)c * 32u + hv;

        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cS.get_capacity(); ++k) {
            if (cS.is_valid_element(k)) {
                auto idx = cS.get_multidimensional_index(k);
                smS[(uint)idx[1] * LDS + (uint)idx[0]] = (bfloat)cS[k];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tW = tensor<device bfloat, extents<int32_t, 128, 32>, tensor_inline>(w_in + ch_idx * 4096u, extents<int32_t, 128, 32>());
        auto cWS = opWS.get_destination_cooperative_tensor<decltype(tW), decltype(tSmS), float>();
        opWS.run(tW, tSmS, cWS);
        device const bfloat* u_ptr = u_in + ch_idx * 4096u;
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cWS.get_capacity(); ++k) {
            if (cWS.is_valid_element(k)) {
                auto idx = cWS.get_multidimensional_index(k);
                uint dvl = (uint)idx[0], i = (uint)idx[1];
                float ut = (i < len) ? ((float)u_ptr[i * 128u + dv0 + dvl] - cWS[k]) : 0.0f;
                smUt[i * 36u + dvl] = (bfloat)ut;
            }
        }

        auto tQs = tensor<device bfloat, extents<int32_t, 128, 32>, tensor_inline>(qs_in + ch_idx * 4096u, extents<int32_t, 128, 32>());
        auto cQS = opWS.get_destination_cooperative_tensor<decltype(tQs), decltype(tSmS), float>();
        opWS.run(tQs, tSmS, cQS);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto tP = tensor<device bfloat, extents<int32_t, 32, 32>, tensor_inline>(p_in + ch_idx * 1024u, extents<int32_t, 32, 32>());
        auto cY = opPU.get_destination_cooperative_tensor<decltype(tP), decltype(tSmUt), float>();
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cY.get_capacity(); ++k) if (cY.is_valid_element(k)) cY[k] = cQS[k];
        opPU.run(tP, tSmUt, cY);
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cY.get_capacity(); ++k) {
            if (cY.is_valid_element(k)) {
                auto idx = cY.get_multidimensional_index(k);
                uint dvl = (uint)idx[0], i = (uint)idx[1];
                if (i < len) y_out[(uint64_t)(t0 + i) * 4096u + hv * 128u + dv0 + dvl] = (bfloat)cY[k];
            }
        }

        float g_end = gend_in[ch_idx];
        #pragma clang loop unroll(full)
        for (uint16_t k = 0; k < cS.get_capacity(); ++k) if (cS.is_valid_element(k)) cS[k] *= g_end;
        auto tKs = tensor<device bfloat, extents<int32_t, 128, 32>, tensor_inline>(ks_in + ch_idx * 4096u, extents<int32_t, 128, 32>());
        opUpd.run(tSmUt, tKs, cS);
        if (p.snap_chunk != 0u && (c + 1u) == p.snap_chunk) {
            uint alt_slot = p.slot + (((p.out_buf_mask >> p.slot) & 1u) ? 0u : p.max_slots);
            device float* salt_sub = ssm_out + (uint64_t)alt_slot * p.ssm_stride + ((uint64_t)hv * 128u + dv0) * 128u;
            #pragma clang loop unroll(full)
            for (uint16_t k = 0; k < cS.get_capacity(); ++k) {
                if (cS.is_valid_element(k)) {
                    auto idx = cS.get_multidimensional_index(k);
                    salt_sub[(uint)idx[1] * 128u + (uint)idx[0]] = cS[k];
                }
            }
        }
    }

    #pragma clang loop unroll(full)
    for (uint16_t k = 0; k < cS.get_capacity(); ++k) {
        if (cS.is_valid_element(k)) {
            auto idx = cS.get_multidimensional_index(k);
            sout_sub[(uint)idx[1] * 128u + (uint)idx[0]] = cS[k];
        }
    }
}

