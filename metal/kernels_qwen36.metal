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
    threadgroup float sbuf[8];
    float total = block_sum<256>(ss, sbuf, lane, sg);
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

    auto tA   = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(smW, extents<int32_t, 128, 32>());

    constexpr auto desc = matmul2d_descriptor(BM, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kw = p.K >> 3;
    uint kg = p.K >> 6;
    uint r_loc = tid >> 2;          // 0..31
    uint c_off = (tid & 3u) * 32u;  // 0, 32, 64, 96 -> 4 threads read 64B = 128 nibbles!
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

kernel void gemm_mlx4_nax_bn32_m8(
    device bfloat* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant MlxParams& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_mlx4_nax_bn32_impl<8>(A, W, S, B_bias, aux, C, p, smW, tgid, tid); }

kernel void gemm_mlx4_nax_bn32_m16(
    device bfloat* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant MlxParams& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_mlx4_nax_bn32_impl<16>(A, W, S, B_bias, aux, C, p, smW, tgid, tid); }

kernel void gemm_mlx4_nax_bn32_m32(
    device bfloat* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device const bfloat* aux [[buffer(4)]], device void* C [[buffer(5)]],
    constant MlxParams& p [[buffer(6)]], uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_mlx4_nax_bn32_impl<32>(A, W, S, B_bias, aux, C, p, smW, tgid, tid); }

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

    auto tA   = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(smW, extents<int32_t, 128, 32>());

    constexpr auto desc = matmul2d_descriptor(BM, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kw = p.K >> 3;
    uint kg = p.K >> 6;
    uint r_loc = tid >> 2;
    uint c_off = (tid & 3u) * 32u;
    uint r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);
    threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW + r_loc * 128u + c_off);

    for (uint k0 = k_start; k0 < k_end; k0 += 128u) {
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
        auto mA = tA.slice((int32_t)k0, 0);
        op.run(mA, tSmW, cC);
        threadgroup_barrier(mem_flags::mem_threadgroup);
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
) { threadgroup bfloat smW[4096]; gemm_mlx4_nax_sk_impl<8>(A, W, S, B_bias, partial, p, smW, tgid, tid); }

kernel void gemm_mlx4_nax_sk_m16(
    device bfloat* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* partial [[buffer(4)]], constant MlxSkParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_mlx4_nax_sk_impl<16>(A, W, S, B_bias, partial, p, smW, tgid, tid); }

kernel void gemm_mlx4_nax_sk_m32(
    device bfloat* A [[buffer(0)]], device const uint32_t* W [[buffer(1)]],
    device const bfloat* S [[buffer(2)]], device const bfloat* B_bias [[buffer(3)]],
    device float* partial [[buffer(4)]], constant MlxSkParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_mlx4_nax_sk_impl<32>(A, W, S, B_bias, partial, p, smW, tgid, tid); }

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
kernel void gdn_conv_silu_qk_norm(
    device const bfloat* qkvzba    [[buffer(0)]], // [B, 12352]
    device const bfloat* conv_in   [[buffer(1)]], // [2*MAX_SLOTS, 3, 8192]
    device bfloat* conv_out        [[buffer(2)]], // [2*MAX_SLOTS, 3, 8192]
    device const bfloat* conv_w    [[buffer(3)]], // [8192, 4]
    device const int32_t* slot_ids [[buffer(4)]], // [B]
    device bfloat* q_out           [[buffer(5)]], // [B, 2048]
    device bfloat* k_out           [[buffer(6)]], // [B, 2048]
    device bfloat* v_out           [[buffer(7)]], // [B, 4096]
    constant GdnParams& p          [[buffer(8)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint ch = tgid.x * 128u + tid;
    if (ch >= p.conv_dim) return;
    uint r_start = p.row_off + tgid.y * p.toks_per_slot;
    uint r_end   = r_start + p.toks_per_slot;
    uint slot = (p.toks_per_slot == p.B) ? p.slot : (uint)slot_ids[r_start];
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
        float x = (float)qkvzba[(uint64_t)r * p.stride_all + ch];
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

// Parallel Prefill Conv-4 + SiLU + QK L2-norm (16 tokens/TG across all 80 cores, 100% race-free!)
// Grid = (64, ceil(B / 16)), TG = (128)
kernel void gdn_conv_silu_qk_norm_pf(
    device const bfloat* qkvzba    [[buffer(0)]],
    device const bfloat* conv_in   [[buffer(1)]],
    device const bfloat* conv_w    [[buffer(2)]],
    device bfloat* q_out           [[buffer(3)]],
    device bfloat* k_out           [[buffer(4)]],
    device bfloat* v_out           [[buffer(5)]],
    constant GdnParams& p          [[buffer(6)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint ch = tgid.x * 128u + tid;
    uint r_start = tgid.y * 16u;
    if (ch >= p.conv_dim || r_start >= p.B) return;
    uint r_end = min(r_start + 16u, p.B);
    uint in_slot = p.slot + (((p.in_buf_mask >> p.slot) & 1u) ? p.max_slots : 0u);
    uint64_t ibase = (uint64_t)in_slot * p.conv_stride;

    float w0 = (float)conv_w[ch * 4u + 0u];
    float w1 = (float)conv_w[ch * 4u + 1u];
    float w2 = (float)conv_w[ch * 4u + 2u];
    float w3 = (float)conv_w[ch * 4u + 3u];

    float s0 = (r_start >= 3u) ? (float)qkvzba[(uint64_t)(r_start - 3u) * p.stride_all + ch] : (float)conv_in[ibase + (uint64_t)r_start * p.conv_dim + ch];
    float s1 = (r_start >= 2u) ? (float)qkvzba[(uint64_t)(r_start - 2u) * p.stride_all + ch] : (float)conv_in[ibase + (uint64_t)(r_start + 1u) * p.conv_dim + ch];
    float s2 = (r_start >= 1u) ? (float)qkvzba[(uint64_t)(r_start - 1u) * p.stride_all + ch] : (float)conv_in[ibase + (uint64_t)(r_start + 2u) * p.conv_dim + ch];

    threadgroup float sbuf[4];
    bool is_q = (tgid.x < 16u);
    bool is_k = (tgid.x >= 16u && tgid.x < 32u);
    const float q_scale = 0.08838834764831845f;

    float sf0 = s0, sf1 = s1, sf2 = s2;
    bool has_fork = (p.b1_start > 0u && p.b1_start != 0xFFFFFFFFu);
    for (uint r = r_start; r < r_end; ++r) {
        if (has_fork && r == r_start + p.b1_start) {
            s0 = sf0; s1 = sf1; s2 = sf2;
        }
        float x = (float)qkvzba[(uint64_t)r * p.stride_all + ch];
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
}

// Grid = (B), TG = (32)
kernel void gdn_precompute_gb(
    device const bfloat* qkvzba [[buffer(0)]], // [B, 12352] (b at +12288, a at +12320)
    device const float* A_log   [[buffer(1)]], // [32] F32
    device const bfloat* dt_bias[[buffer(2)]], // [32] BF16
    device float2* gb_out       [[buffer(3)]], // [B, 32] = (g, beta)
    constant GdnParams& p       [[buffer(4)]],
    uint r                      [[threadgroup_position_in_grid]],
    uint hv                     [[thread_index_in_threadgroup]]
) {
    if (r >= p.B || hv >= 32u) return;
    float neg_exp_A = -metal::precise::exp(A_log[hv]);
    float dtb = (float)dt_bias[hv];
    float b_val = (float)qkvzba[(uint64_t)r * p.stride_all + 12288u + hv];
    float a_val = (float)qkvzba[(uint64_t)r * p.stride_all + 12320u + hv];
    float g = metal::precise::exp(neg_exp_A * softplus_f32(a_val + dtb));
    float beta = sigmoid_f32(b_val);
    gb_out[(uint64_t)r * 32u + hv] = float2(g, beta);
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
    uint r_start = p.row_off + tgid.z * p.toks_per_slot;
    uint r_end   = r_start + p.toks_per_slot;
    uint slot = (p.toks_per_slot == p.B) ? p.slot : (uint)slot_ids[r_start];
    uint in_slot  = slot + (((p.in_buf_mask  >> slot) & 1u) ? p.max_slots : 0u);
    uint out_slot = slot + (((p.out_buf_mask >> slot) & 1u) ? p.max_slots : 0u);

    uint64_t in_off4  = (((uint64_t)in_slot  * p.ssm_stride) + ((uint64_t)hv * 128u + dv) * 128u) >> 2;
    uint64_t out_off4 = (((uint64_t)out_slot * p.ssm_stride) + ((uint64_t)hv * 128u + dv) * 128u) >> 2;
    float4 st = ((device const float4*)ssm_in)[in_off4 + lane];
    float4 st_f = st;
    bool has_fork = (p.b1_start > 0u && p.b1_start != 0xFFFFFFFFu);
    bool use_map  = (p.b1_start == 0xFFFFFFFFu);

    for (uint ri = 0u; ri < p.toks_per_slot; ++ri) {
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
    uint r_start = p.row_off + tgid.z * p.toks_per_slot;
    uint r_end   = r_start + p.toks_per_slot;
    uint slot = (p.toks_per_slot == p.B) ? p.slot : (uint)slot_ids[r_start];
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

// Grid = (32, B), TG = (128)
kernel void gdn_norm_gate(
    device const bfloat* y_in   [[buffer(0)]], // [B, 32, 128]
    device const bfloat* qkvzba [[buffer(1)]], // [B, 12352] (z at +8192)
    device const float* norm_w  [[buffer(2)]], // [128] F32 (1-centered)
    device bfloat* out          [[buffer(3)]], // [B, 4096]
    constant GdnParams& p       [[buffer(4)]],
    uint2 tgid                  [[threadgroup_position_in_grid]],
    uint tid                    [[thread_index_in_threadgroup]],
    uint sg                     [[simdgroup_index_in_threadgroup]],
    uint lane                   [[thread_index_in_simdgroup]]
) {
    uint hv = tgid.x, r = tgid.y;
    if (hv >= 32u || r >= p.B) return;
    uint off = hv * 128u + tid;
    float yv = (float)y_in[(uint64_t)r * 4096u + off];
    float zv = (float)qkvzba[(uint64_t)r * p.stride_all + 8192u + off];
    threadgroup float sbuf[4];
    float ss = block_sum<128>(yv * yv, sbuf, lane, sg);
    float inv = metal::precise::rsqrt(ss / 128.0f + p.eps);
    float res = (yv * inv * norm_w[tid]) * silu_f32(zv);
    out[(uint64_t)r * 4096u + off] = (bfloat)res;
}

// ============================================================================
// 5. Full Attention (16 Q heads, 2 KV heads, HD=256, RoPE=64, output gate)
//    Head-major KV cache: [MAX_SLOTS, 2, max_ctx, 256]
// ============================================================================

struct FaPrepParams {
    uint32_t B, q_heads, kv_heads, head_dim, qkv_dim, max_ctx, q_head_major;
    uint32_t slot_stride; // 2 * max_ctx * 256
    float rope_theta, eps;
    uint32_t tree_base_pos; // 0 = normal (kv_pos = pos_ids[b]); >0 = tree (kv_pos = tree_base_pos + b)
};

// Grid = (18, B), TG = (256)
kernel void fa_qkv_norm_rope_kv_write(
    device const bfloat* qkv       [[buffer(0)]], // [B, 9216]
    device const bfloat* q_norm_w  [[buffer(1)]], // [256] (1-centered)
    device const bfloat* k_norm_w  [[buffer(2)]], // [256] (1-centered)
    device const int32_t* slot_ids [[buffer(3)]],
    device const uint32_t* pos_ids [[buffer(4)]],
    device bfloat* q_out           [[buffer(5)]], // [B, 16, 256] or [16, B, 256]
    device bfloat* gate_out        [[buffer(6)]], // [B, 16, 256]
    device bfloat* k_cache         [[buffer(7)]], // [MAX_SLOTS, 2, max_ctx, 256]
    device bfloat* v_cache         [[buffer(8)]], // [MAX_SLOTS, 2, max_ctx, 256]
    constant FaPrepParams& p       [[buffer(9)]],
    uint2 tgid                     [[threadgroup_position_in_grid]],
    uint tid                       [[thread_index_in_threadgroup]],
    uint sg                        [[simdgroup_index_in_threadgroup]],
    uint lane                      [[thread_index_in_simdgroup]]
) {
    uint hb = tgid.x, b = tgid.y;
    if (b >= p.B || hb >= p.q_heads + p.kv_heads) return;
    uint pos = pos_ids[b];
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
            float ang = (float)pos * metal::precise::pow(p.rope_theta, -(float)(2u * fi) / 64.0f);
            float c = metal::precise::cos(ang), s = metal::precise::sin(ang);
            float x0 = nbuf[fi], x1 = nbuf[fi + 32u];
            ov = (tid < 32u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        uint64_t qrow = p.q_head_major ? ((uint64_t)hb * p.B + b) : ((uint64_t)b * p.q_heads + hb);
        q_out[qrow * 256u + tid] = (bfloat)ov;
    } else {
        uint kvh = hb - p.q_heads;
        uint slot = (uint)slot_ids[b];
        device const bfloat* kp = qkv + (uint64_t)b * p.qkv_dim + 8192u + kvh * 256u;
        device const bfloat* vp = qkv + (uint64_t)b * p.qkv_dim + 8704u + kvh * 256u;
        uint kv_pos = (p.tree_base_pos > 0u) ? (p.tree_base_pos + b) : pos;
        uint64_t kv_off = (uint64_t)slot * p.slot_stride + ((uint64_t)kvh * p.max_ctx + kv_pos) * 256u;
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
            float ang = (float)pos * metal::precise::pow(p.rope_theta, -(float)(2u * fi) / 64.0f);
            float c = metal::precise::cos(ang), s = metal::precise::sin(ang);
            float x0 = nbuf[fi], x1 = nbuf[fi + 32u];
            ov = (tid < 32u) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
        }
        k_cache[kv_off + tid] = (bfloat)ov;
    }
}

struct FaAttnParams {
    uint32_t B, start_pos, slot, q_heads, kv_heads, max_ctx, slot_stride;
    float scale; // 1 / sqrt(256) = 0.0625
    uint32_t tree_base_pos; // 0 = linear causal; >0 = tree verify with base tree_base_pos
    uint32_t tree_mask_lo;  // bytes 0..3 = ancestor bitmasks for tree nodes 0..3
    uint32_t tree_mask_hi;  // bytes 4..7 = ancestor bitmasks for tree nodes 4..7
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
    float4 q0 = float4(qp[lane * 2u + 0u]) * p.scale;
    float4 q1 = float4(qp[lane * 2u + 1u]) * p.scale;

    device const bfloat* kb = k_cache + (uint64_t)slot * p.slot_stride + (uint64_t)kvh * p.max_ctx * 256u;
    device const bfloat* vb = v_cache + (uint64_t)slot * p.slot_stride + (uint64_t)kvh * p.max_ctx * 256u;

    float m = -INFINITY, l = 0.0f;
    float4 o0 = float4(0.0f), o1 = float4(0.0f);
    uint prefix_end = (p.tree_base_pos > 0u) ? p.tree_base_pos : kv_end;
    for (uint pos = sg; pos < prefix_end; pos += 8u) {
        device const bfloat4* kp = (device const bfloat4*)(kb + (uint64_t)pos * 256u);
        float score = simd_sum(dot(q0, float4(kp[lane * 2u + 0u])) + dot(q1, float4(kp[lane * 2u + 1u])));
        float mn = max(m, score);
        float alpha = (m == -INFINITY) ? 0.0f : exp(m - mn);
        float beta = exp(score - mn);
        l = l * alpha + beta; m = mn;
        device const bfloat4* vp = (device const bfloat4*)(vb + (uint64_t)pos * 256u);
        o0 = o0 * alpha + float4(vp[lane * 2u + 0u]) * beta;
        o1 = o1 * alpha + float4(vp[lane * 2u + 1u]) * beta;
    }
    if (p.tree_base_pos > 0u && sg < p.B) {
        uint tmask = ((b < 4u) ? (p.tree_mask_lo >> (b * 8u)) : (p.tree_mask_hi >> ((b - 4u) * 8u))) & 0xFFu;
        if ((tmask >> sg) & 1u) {
            uint pos = p.tree_base_pos + sg;
            device const bfloat4* kp = (device const bfloat4*)(kb + (uint64_t)pos * 256u);
            float score = simd_sum(dot(q0, float4(kp[lane * 2u + 0u])) + dot(q1, float4(kp[lane * 2u + 1u])));
            float mn = max(m, score);
            float alpha = (m == -INFINITY) ? 0.0f : exp(m - mn);
            float beta = exp(score - mn);
            l = l * alpha + beta; m = mn;
            device const bfloat4* vp = (device const bfloat4*)(vb + (uint64_t)pos * 256u);
            o0 = o0 * alpha + float4(vp[lane * 2u + 0u]) * beta;
            o1 = o1 * alpha + float4(vp[lane * 2u + 1u]) * beta;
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
                float w = exp(tg_m[s] - gm);
                gl += tg_l[s] * w;
                go0 += tg_o0[s][lane] * w;
                go1 += tg_o1[s][lane] * w;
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
    device bfloat* k_base = k_cache + (uint64_t)p.slot * p.slot_stride + (uint64_t)kvh * p.max_ctx * 256u;
    device bfloat* v_base = v_cache + (uint64_t)p.slot * p.slot_stride + (uint64_t)kvh * p.max_ctx * 256u;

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
        threadgroup_barrier(mem_flags::mem_threadgroup);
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
    uint tgid                       [[threadgroup_position_in_grid]],
    uint sg                         [[simdgroup_index_in_threadgroup]],
    uint lane                       [[thread_index_in_simdgroup]]
) {
    uint num_tiles = p.H >> 3; // 256
    if (tgid >= num_tiles) return;
    uint h0 = stripe_tile_id(tgid, num_tiles) * 8u + sg * 2u;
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

    for (uint r = 0u; r < p.R; ++r) {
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
    device uint32_t* inv_pos        [[buffer(2)]],
    device uint32_t* tile_exp       [[buffer(3)]],
    device uint32_t* tile_m0        [[buffer(4)]],
    device uint32_t* tile_mc        [[buffer(5)]],
    device uint32_t* ind_up         [[buffer(6)]],
    device uint32_t* ind_dn         [[buffer(7)]],
    constant MoePfSortParams& p     [[buffer(8)]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    threadgroup atomic_uint cnt[256];
    threadgroup uint off[256];
    threadgroup uint t_cnt[256];
    threadgroup uint t_off[256];

    atomic_store_explicit(&cnt[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint total = p.R * p.topk;
    for (uint i = tid; i < total; i += 256u) {
        atomic_fetch_add_explicit(&cnt[indices[i]], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint sum_m = 0u, sum_t = 0u;
        for (uint e = 0u; e < 256u; ++e) {
            uint c = atomic_load_explicit(&cnt[e], memory_order_relaxed);
            off[e] = sum_m; sum_m += c;
            uint nt = (c + 63u) >> 6;
            t_cnt[e] = nt; t_off[e] = sum_t; sum_t += nt;
            atomic_store_explicit(&cnt[e], off[e], memory_order_relaxed);
        }
        ind_up[0] = sum_t * 8u;  ind_up[1] = 1u; ind_up[2] = 1u; // N=512 / 64 = 8
        ind_dn[0] = sum_t * 32u; ind_dn[1] = 1u; ind_dn[2] = 1u; // H=2048 / 64 = 32
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint my_nt = t_cnt[tid];
    uint my_m0 = off[tid];
    uint my_c  = (tid < 255u ? off[tid + 1u] : total) - my_m0;
    uint my_t0 = t_off[tid];
    for (uint ti = 0u; ti < my_nt; ++ti) {
        tile_exp[my_t0 + ti] = tid;
        tile_m0[my_t0 + ti]  = my_m0 + ti * 64u;
        tile_mc[my_t0 + ti]  = min(64u, my_c - ti * 64u);
    }

    for (uint i = tid; i < total; i += 256u) {
        uint e = indices[i];
        uint dst = atomic_fetch_add_explicit(&cnt[e], 1u, memory_order_relaxed);
        sorted_tok[dst] = i / p.topk;
        inv_pos[i] = dst;
    }
}

kernel void moe_pf_gather_x(
    device const bfloat* x          [[buffer(0)]],
    device const uint32_t* sorted_tok [[buffer(1)]],
    device bfloat* x_packed         [[buffer(2)]],
    uint row                        [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    uint tok = sorted_tok[row];
    device const ulong2* src = (device const ulong2*)(x + (uint64_t)tok * 2048u);
    device ulong2* dst       = (device ulong2*)(x_packed + (uint64_t)row * 2048u);
    dst[tid] = src[tid];
}

// Grouped NAX Gate + Up + SwiGLU (double-buffered overlapped MLX Q4 g64 -> BF16 in 16KB TG SRAM + dual-die stripe!)
// Indirect dispatch: grid = (num_tiles * 8), TG = (128)
kernel void moe_pf_up_nax_mlx4(
    device bfloat* x_packed         [[buffer(0)]], // [R * 8, 2048]
    device const uint32_t* Wg       [[buffer(1)]], // [256, 512, 256]
    device const bfloat* Sg         [[buffer(2)]], // [256, 512, 32]
    device const bfloat* Bg         [[buffer(3)]], // [256, 512, 32]
    device const uint32_t* Wu       [[buffer(4)]], // [256, 512, 256]
    device const bfloat* Su         [[buffer(5)]], // [256, 512, 32]
    device const bfloat* Bu         [[buffer(6)]], // [256, 512, 32]
    device const uint32_t* tile_exp [[buffer(7)]],
    device const uint32_t* tile_m0  [[buffer(8)]],
    device const uint32_t* tile_mc  [[buffer(9)]],
    device bfloat* act_packed       [[buffer(10)]],// [R * 8, 512]
    uint tgid                       [[threadgroup_position_in_grid]],
    uint num_tgs                    [[threadgroups_per_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    uint flat = stripe_tile_id(tgid, num_tgs);
    uint m_tile = flat >> 3;
    uint n_tile = flat & 7u;
    uint e  = tile_exp[m_tile];
    uint m0 = tile_m0[m_tile];
    int32_t mc = (int32_t)tile_mc[m_tile];
    uint n0 = n_tile * 64u;

    threadgroup bfloat smW_g[4096]; // 64x64 BF16 = 8 KB
    threadgroup bfloat smW_u[4096]; // 64x64 BF16 = 8 KB -> 16 KB total!

    auto tA   = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(x_packed + (uint64_t)m0 * 2048u, dextents<int32_t, 2>(2048, mc));
    auto tSmG = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW_g, extents<int32_t, 64, 64>());
    auto tSmU = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW_u, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cG = op.get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmG), float>();
    auto cU = op.get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmU), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cG.get_capacity(); ++i) if (cG.is_valid_element(i)) { cG[i] = 0.0f; cU[i] = 0.0f; }

    uint r_loc = tid >> 1;
    uint c_off = (tid & 1u) * 32u;
    uint64_t r_glob = (uint64_t)e * 512ull + n0 + r_loc;

    for (uint k0 = 0u; k0 < 2048u; k0 += 64u) {
        uint g = k0 >> 6;
        float gsc = (float)Sg[r_glob * 32u + g], gbi = (float)Bg[r_glob * 32u + g];
        float usc = (float)Su[r_glob * 32u + g], ubi = (float)Bu[r_glob * 32u + g];
        uint4 qg = *(device const uint4*)(Wg + r_glob * 256u + ((k0 + c_off) >> 3));
        uint4 qu = *(device const uint4*)(Wu + r_glob * 256u + ((k0 + c_off) >> 3));
        threadgroup bfloat4* dg = (threadgroup bfloat4*)(smW_g + r_loc * 64u + c_off);
        threadgroup bfloat4* du = (threadgroup bfloat4*)(smW_u + r_loc * 64u + c_off);
        unpack_u4_8_to_bf4(qg.x, gsc, gbi, dg + 0u);
        unpack_u4_8_to_bf4(qg.y, gsc, gbi, dg + 2u);
        unpack_u4_8_to_bf4(qg.z, gsc, gbi, dg + 4u);
        unpack_u4_8_to_bf4(qg.w, gsc, gbi, dg + 6u);
        unpack_u4_8_to_bf4(qu.x, usc, ubi, du + 0u);
        unpack_u4_8_to_bf4(qu.y, usc, ubi, du + 2u);
        unpack_u4_8_to_bf4(qu.z, usc, ubi, du + 4u);
        unpack_u4_8_to_bf4(qu.w, usc, ubi, du + 6u);

        threadgroup_barrier(mem_flags::mem_threadgroup);
        auto mA = tA.slice((int32_t)k0, 0);
        op.run(mA, tSmG, cG);
        op.run(mA, tSmU, cU);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cG.get_capacity(); ++i) {
        if (cG.is_valid_element(i)) {
            auto idx = cG.get_multidimensional_index(i);
            uint col = n0 + (uint)idx[0];
            int32_t row = (int32_t)idx[1];
            if (row < mc && col < 512u) {
                float gv = (float)(bfloat)cG[i];
                float uv = (float)(bfloat)cU[i];
                act_packed[(uint64_t)(m0 + (uint)row) * 512u + col] = (bfloat)(silu_f32(gv) * uv);
            }
        }
    }
}

// Grouped NAX Down Projection (on-the-fly MLX Q4 g64 -> BF16 double-buffered NAX + dual-die stripe!)
// Indirect dispatch: grid = (num_tiles * 32), TG = (128)
kernel void moe_pf_dn_nax_mlx4(
    device bfloat* act_packed       [[buffer(0)]], // [R * 8, 512]
    device const uint32_t* Wd       [[buffer(1)]], // [256, 2048, 64]
    device const bfloat* Sd         [[buffer(2)]], // [256, 2048, 8]
    device const bfloat* Bd         [[buffer(3)]], // [256, 2048, 8]
    device const uint32_t* tile_exp [[buffer(4)]],
    device const uint32_t* tile_m0  [[buffer(5)]],
    device const uint32_t* tile_mc  [[buffer(6)]],
    device bfloat* y_packed         [[buffer(7)]], // [R * 8, 2048]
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

    threadgroup bfloat smW_pair[8192];
    auto tA    = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(act_packed + (uint64_t)m0 * 512u, dextents<int32_t, 2>(512, mc));
    auto tSmW0 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW_pair, extents<int32_t, 64, 64>());
    auto tSmW1 = tensor<threadgroup bfloat, extents<int32_t, 64, 64>, tensor_inline>(smW_pair + 4096, extents<int32_t, 64, 64>());

    constexpr auto desc = matmul2d_descriptor(64, 64, 64, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cD = op.get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW0), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cD.get_capacity(); ++i) if (cD.is_valid_element(i)) cD[i] = 0.0f;

    uint r_loc = tid >> 1;
    uint c_off = (tid & 1u) * 32u;
    uint64_t r_glob = (uint64_t)e * 2048ull + h0 + r_loc;

    uint buf = 0u;
    for (uint k0 = 0u; k0 < 512u; k0 += 64u) {
        uint g = k0 >> 6;
        float sc = (float)Sd[r_glob * 8u + g];
        float bi = (float)Bd[r_glob * 8u + g];
        uint4 q = *(device const uint4*)(Wd + r_glob * 64u + ((k0 + c_off) >> 3));
        threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW_pair + buf * 4096u + r_loc * 64u + c_off);
        unpack_u4_8_to_bf4(q.x, sc, bi, dst + 0u);
        unpack_u4_8_to_bf4(q.y, sc, bi, dst + 2u);
        unpack_u4_8_to_bf4(q.z, sc, bi, dst + 4u);
        unpack_u4_8_to_bf4(q.w, sc, bi, dst + 6u);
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

// Prefill combine: score-weighted routed + shared + in-place residual add into h_res
// Grid = (R), TG = (256)
kernel void moe_pf_combine_res(
    device const bfloat* y_packed   [[buffer(0)]], // [R * 8, 2048]
    device const uint32_t* inv_pos  [[buffer(1)]], // [R * 8]
    device const bfloat* scores     [[buffer(2)]], // [R * 8]
    device const bfloat* sh_out     [[buffer(3)]], // [R, 2048]
    device const bfloat* sh_gate    [[buffer(4)]], // [R]
    device bfloat* h_res            [[buffer(5)]], // [R, 2048]
    uint r                          [[threadgroup_position_in_grid]],
    uint tid                        [[thread_index_in_threadgroup]]
) {
    uint base_slot = r * 8u;
    float sg_val = (float)sh_gate[r];
    ulong2 sh_raw = ((device const ulong2*)(sh_out + (uint64_t)r * 2048u))[tid];
    float4 acc0 = float4(as_type<bfloat4>(sh_raw.x)) * sg_val;
    float4 acc1 = float4(as_type<bfloat4>(sh_raw.y)) * sg_val;

    for (uint k = 0u; k < 8u; ++k) {
        uint p_row = inv_pos[base_slot + k];
        float sc = (float)scores[base_slot + k];
        ulong2 yr = ((device const ulong2*)(y_packed + (uint64_t)p_row * 2048u))[tid];
        acc0 += float4(as_type<bfloat4>(yr.x)) * sc;
        acc1 += float4(as_type<bfloat4>(yr.y)) * sc;
    }
    device ulong2* hr = (device ulong2*)(h_res + (uint64_t)r * 2048u);
    ulong2 h_old = hr[tid];
    acc0 += float4(as_type<bfloat4>(h_old.x));
    acc1 += float4(as_type<bfloat4>(h_old.y));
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
    for (uint d = tid; d < p.H; d += 256u) {
        uint g = d / p.group_size;
        float c0 = (float)base_kernel[bk0 + d] + (float)proj[p0 + g];
        float v = c0 * (float)x[cur_off + d];
        if (pos_in_blk > 0u) {
            float c1 = (float)base_kernel[bk1 + d] + (float)proj[p1 + g];
            v = fma(c1, (float)x[prv_off + d], v);
        }
        out[cur_off + d] = (bfloat)v;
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
    float ss = 0.0f;
    for (uint d = tid; d < p.H; d += 256u) {
        uint g = d / p.group_size;
        float c0 = (float)base_kernel[bk0 + d] + (float)proj[p0 + g];
        float cv = c0 * (float)x[cur_off + d];
        if (pos_in_blk > 0u) {
            float c1 = (float)base_kernel[bk1 + d] + (float)proj[p1 + g];
            cv = fma(c1, (float)x[prv_off + d], cv);
        }
        float val = (float)res_in[cur_off + d] + (float)(bfloat)cv;
        bfloat rbf = (bfloat)val;
        res_out[cur_off + d] = rbf;
        float rf = (float)rbf;
        ss += rf * rf;
    }
    if (p.has_norm) {
        threadgroup float sbuf[8];
        float inv = metal::precise::rsqrt(block_sum<256>(ss, sbuf, lane, sg) / (float)p.H + p.eps);
        for (uint d = tid; d < p.H; d += 256u) {
            normed_out[cur_off + d] = (bfloat)((float)res_out[cur_off + d] * inv * (float)norm_w[d]);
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
    float ang = (float)pos * metal::precise::pow(p.rope_theta, -(float)(2u * fi) / 128.0f);
    float c = metal::precise::cos(ang), s = metal::precise::sin(ang);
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
    float ang = (float)pos * metal::precise::pow(p.rope_theta, -(float)(2u * fi) / 128.0f);
    float c = metal::precise::cos(ang), s = metal::precise::sin(ang);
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

struct GatherPredParams { uint32_t B_streams, H; };
kernel void dflash2_gather_pred_rows(
    device const bfloat* src     [[buffer(0)]],
    device bfloat* dst           [[buffer(1)]],
    constant GatherPredParams& p [[buffer(2)]],
    uint tgid                    [[threadgroup_position_in_grid]],
    uint tid                     [[thread_index_in_threadgroup]]
) {
    uint total = p.B_streams * 7u;
    if (tgid >= total) return;
    uint blk = tgid / 7u;
    uint k   = tgid % 7u;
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

    auto tA   = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(smW, extents<int32_t, 128, 32>());

    constexpr auto desc = matmul2d_descriptor(BM, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kb = p.K >> 1;
    uint kg = p.K >> 5;
    uint r_loc = tid >> 2;          // 0..31
    uint c_off = (tid & 3u) * 32u;  // 0, 32, 64, 96
    uint r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);
    threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW + r_loc * 128u + c_off);

    for (uint k0 = 0u; k0 < p.K; k0 += 128u) {
        if (valid_r) {
            uint g = (k0 + c_off) >> 5;
            half sc = S[(uint64_t)r_glob * kg + g];
            uint4 q = *(device const uint4*)(W + (uint64_t)r_glob * kb + ((k0 + c_off) >> 1));
            dst[0] = bfloat4((half4(as_type<uchar4>(q.x & 0x0F0F0F0Fu)) - 8.0h) * sc);
            dst[1] = bfloat4((half4(as_type<uchar4>(q.y & 0x0F0F0F0Fu)) - 8.0h) * sc);
            dst[2] = bfloat4((half4(as_type<uchar4>(q.z & 0x0F0F0F0Fu)) - 8.0h) * sc);
            dst[3] = bfloat4((half4(as_type<uchar4>(q.w & 0x0F0F0F0Fu)) - 8.0h) * sc);
            dst[4] = bfloat4((half4(as_type<uchar4>((q.x >> 4) & 0x0F0F0F0Fu)) - 8.0h) * sc);
            dst[5] = bfloat4((half4(as_type<uchar4>((q.y >> 4) & 0x0F0F0F0Fu)) - 8.0h) * sc);
            dst[6] = bfloat4((half4(as_type<uchar4>((q.z >> 4) & 0x0F0F0F0Fu)) - 8.0h) * sc);
            dst[7] = bfloat4((half4(as_type<uchar4>((q.w >> 4) & 0x0F0F0F0Fu)) - 8.0h) * sc);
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
) { threadgroup bfloat smW[4096]; gemm_q4_nax_impl<8>(A, W, S, aux, C, p, smW, tgid, tid); }

kernel void gemm_q4_nax_m16(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const half* S [[buffer(2)]],
    device const bfloat* aux [[buffer(3)]], device void* C [[buffer(4)]], constant Q4GemvParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_q4_nax_impl<16>(A, W, S, aux, C, p, smW, tgid, tid); }

kernel void gemm_q4_nax_m32(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const half* S [[buffer(2)]],
    device const bfloat* aux [[buffer(3)]], device void* C [[buffer(4)]], constant Q4GemvParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_q4_nax_impl<32>(A, W, S, aux, C, p, smW, tgid, tid); }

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

    auto tA   = tensor<device bfloat, dextents<int32_t, 2>, tensor_inline>(A, dextents<int32_t, 2>((int32_t)p.K, (int32_t)p.M));
    auto tSmW = tensor<threadgroup bfloat, extents<int32_t, 128, 32>, tensor_inline>(smW, extents<int32_t, 128, 32>());

    constexpr auto desc = matmul2d_descriptor(BM, 32, 128, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<4>> op;
    auto cC = op.template get_destination_cooperative_tensor<decltype(tA.slice(0, 0)), decltype(tSmW), float>();
    #pragma clang loop unroll(full)
    for (uint16_t i = 0; i < cC.get_capacity(); ++i) if (cC.is_valid_element(i)) cC[i] = 0.0f;

    uint kb = p.K >> 1, kg = p.K >> 5;
    uint r_loc = tid >> 2, c_off = (tid & 3u) * 32u;
    uint r_glob = n0 + r_loc;
    bool valid_r = (r_glob < p.N);
    threadgroup bfloat4* dst = (threadgroup bfloat4*)(smW + r_loc * 128u + c_off);

    for (uint k0 = k_start; k0 < k_end; k0 += 128u) {
        if (valid_r) {
            uint g = (k0 + c_off) >> 5;
            half sc = S[(uint64_t)r_glob * kg + g];
            uint4 q = *(device const uint4*)(W + (uint64_t)r_glob * kb + ((k0 + c_off) >> 1));
            dst[0] = bfloat4((half4(as_type<uchar4>(q.x & 0x0F0F0F0Fu)) - 8.0h) * sc);
            dst[1] = bfloat4((half4(as_type<uchar4>(q.y & 0x0F0F0F0Fu)) - 8.0h) * sc);
            dst[2] = bfloat4((half4(as_type<uchar4>(q.z & 0x0F0F0F0Fu)) - 8.0h) * sc);
            dst[3] = bfloat4((half4(as_type<uchar4>(q.w & 0x0F0F0F0Fu)) - 8.0h) * sc);
            dst[4] = bfloat4((half4(as_type<uchar4>((q.x >> 4) & 0x0F0F0F0Fu)) - 8.0h) * sc);
            dst[5] = bfloat4((half4(as_type<uchar4>((q.y >> 4) & 0x0F0F0F0Fu)) - 8.0h) * sc);
            dst[6] = bfloat4((half4(as_type<uchar4>((q.z >> 4) & 0x0F0F0F0Fu)) - 8.0h) * sc);
            dst[7] = bfloat4((half4(as_type<uchar4>((q.w >> 4) & 0x0F0F0F0Fu)) - 8.0h) * sc);
        } else {
            for (uint i = 0u; i < 8u; ++i) dst[i] = bfloat4(float4(0.0f));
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

kernel void gemm_q4_nax_sk_m8(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const half* S [[buffer(2)]],
    device float* partial [[buffer(3)]], constant MlxSkParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_q4_nax_sk_impl<8>(A, W, S, partial, p, smW, tgid, tid); }

kernel void gemm_q4_nax_sk_m16(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const half* S [[buffer(2)]],
    device float* partial [[buffer(3)]], constant MlxSkParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_q4_nax_sk_impl<16>(A, W, S, partial, p, smW, tgid, tid); }

kernel void gemm_q4_nax_sk_m32(
    device bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]], device const half* S [[buffer(2)]],
    device float* partial [[buffer(3)]], constant MlxSkParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]
) { threadgroup bfloat smW[4096]; gemm_q4_nax_sk_impl<32>(A, W, S, partial, p, smW, tgid, tid); }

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
    float ang = (float)pos * metal::precise::pow(p.rope_theta, -(float)(2u * fi) / 128.0f);
    float c = metal::precise::cos(ang), s = metal::precise::sin(ang);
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
    float ang = (float)pos * metal::precise::pow(p.rope_theta, -(float)(2u * fi) / 128.0f);
    float c = metal::precise::cos(ang), s = metal::precise::sin(ang);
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
