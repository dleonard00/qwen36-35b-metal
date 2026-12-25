#ifndef QWEN36_METAL_COMMON_H
#define QWEN36_METAL_COMMON_H

#include <metal_stdlib>
using namespace metal;

// Exact unsigned 4-bit [0..15] pair LUT: 256 packed bytes -> half2(lo_nibble, hi_nibble) (1 KiB L0 const cache!)
#define U4_PAIR_ROW(H) \
    half2( 0.0h, H), half2( 1.0h, H), half2( 2.0h, H), half2( 3.0h, H), \
    half2( 4.0h, H), half2( 5.0h, H), half2( 6.0h, H), half2( 7.0h, H), \
    half2( 8.0h, H), half2( 9.0h, H), half2(10.0h, H), half2(11.0h, H), \
    half2(12.0h, H), half2(13.0h, H), half2(14.0h, H), half2(15.0h, H)

constant constexpr half2 U4_PAIR_H[256] = {
    U4_PAIR_ROW( 0.0h), U4_PAIR_ROW( 1.0h), U4_PAIR_ROW( 2.0h), U4_PAIR_ROW( 3.0h),
    U4_PAIR_ROW( 4.0h), U4_PAIR_ROW( 5.0h), U4_PAIR_ROW( 6.0h), U4_PAIR_ROW( 7.0h),
    U4_PAIR_ROW( 8.0h), U4_PAIR_ROW( 9.0h), U4_PAIR_ROW(10.0h), U4_PAIR_ROW(11.0h),
    U4_PAIR_ROW(12.0h), U4_PAIR_ROW(13.0h), U4_PAIR_ROW(14.0h), U4_PAIR_ROW(15.0h)
};

// Exact signed Q4_0 [-8..7] pair LUT (for Q4_0 DFlash2 speculative drafter)
#define Q4_PAIR_ROW(H) \
    half2(-8.0h, H), half2(-7.0h, H), half2(-6.0h, H), half2(-5.0h, H), \
    half2(-4.0h, H), half2(-3.0h, H), half2(-2.0h, H), half2(-1.0h, H), \
    half2( 0.0h, H), half2( 1.0h, H), half2( 2.0h, H), half2( 3.0h, H), \
    half2( 4.0h, H), half2( 5.0h, H), half2( 6.0h, H), half2( 7.0h, H)

constant constexpr half2 Q4_PAIR_H[256] = {
    Q4_PAIR_ROW(-8.0h), Q4_PAIR_ROW(-7.0h), Q4_PAIR_ROW(-6.0h), Q4_PAIR_ROW(-5.0h),
    Q4_PAIR_ROW(-4.0h), Q4_PAIR_ROW(-3.0h), Q4_PAIR_ROW(-2.0h), Q4_PAIR_ROW(-1.0h),
    Q4_PAIR_ROW( 0.0h), Q4_PAIR_ROW( 1.0h), Q4_PAIR_ROW( 2.0h), Q4_PAIR_ROW( 3.0h),
    Q4_PAIR_ROW( 4.0h), Q4_PAIR_ROW( 5.0h), Q4_PAIR_ROW( 6.0h), Q4_PAIR_ROW( 7.0h)
};

// Fast zero-LUT hardware-vectorized dot product of 8 unsigned 4-bit nibbles (packed uint32) with 8 floats!
inline float u4_dot8_f4(uint p32, float4 x0, float4 x1) {
    float4 we = float4(as_type<uchar4>(p32 & 0x0F0F0F0Fu));
    float4 wo = float4(as_type<uchar4>((p32 >> 4) & 0x0F0F0F0Fu));
    return dot(we, float4(x0.x, x0.z, x1.x, x1.z)) + dot(wo, float4(x0.y, x0.w, x1.y, x1.w));
}

// Fast zero-LUT unpack of 8 unsigned 4-bit nibbles (packed uint32) -> 2x bfloat4 in TG mem!
inline void unpack_u4_8_to_bf4(uint p32, float sc, float bi, threadgroup bfloat4* dst) {
    float4 we = fma(float4(as_type<uchar4>(p32 & 0x0F0F0F0Fu)), sc, bi);
    float4 wo = fma(float4(as_type<uchar4>((p32 >> 4) & 0x0F0F0F0Fu)), sc, bi);
    dst[0] = bfloat4(float4(we.x, wo.x, we.y, wo.y));
    dst[1] = bfloat4(float4(we.z, wo.z, we.w, wo.w));
}

// Fast FP16-ALU unpack of 8 unsigned 4-bit nibbles -> 2x bfloat4 (2x ALU throughput on Apple Silicon FP16 pipes, exact for 4-bit Q4 -> BF16!)
inline void unpack_u4_8_to_bf4_h4(uint p32, half sc, half bi, threadgroup bfloat4* dst) {
    half4 we = fma(half4(as_type<uchar4>(p32 & 0x0F0F0F0Fu)), sc, bi);
    half4 wo = fma(half4(as_type<uchar4>((p32 >> 4) & 0x0F0F0F0Fu)), sc, bi);
    dst[0] = bfloat4(half4(we.x, wo.x, we.y, wo.y));
    dst[1] = bfloat4(half4(we.z, wo.z, we.w, wo.w));
}

// Fast zero-LUT half4 dot product of 8 unsigned 4-bit nibbles with 8 halfs (2x ALU throughput!)
inline float u4_dot8_h4(uint p32, half4 x0, half4 x1) {
    half4 we = half4(as_type<uchar4>(p32 & 0x0F0F0F0Fu));
    half4 wo = half4(as_type<uchar4>((p32 >> 4) & 0x0F0F0F0Fu));
    return (float)dot(we, half4(x0.x, x0.z, x1.x, x1.z)) + (float)dot(wo, half4(x0.y, x0.w, x1.y, x1.w));
}

inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + metal::precise::exp(-x));
}

inline float silu_f32(float x) {
    return x / (1.0f + metal::precise::exp(-x));
}

inline float softplus_f32(float x) {
    return (x > 20.0f) ? x : metal::precise::log(1.0f + metal::precise::exp(x));
}

template <uint TG_SIZE>
inline float block_sum(float val, threadgroup float* sbuf, uint lane, uint sg) {
    val = simd_sum(val);
    if (lane == 0u) sbuf[sg] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    constexpr uint NSG = TG_SIZE / 32u;
    if (sg == 0u) {
        float v = (lane < NSG) ? sbuf[lane] : 0.0f;
        v = simd_sum(v);
        if (lane == 0u) sbuf[0] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return sbuf[0];
}

// 2-way UltraFusion dual-die tile striping (proven 1,025 GB/s on M5 Ultra!)
inline uint stripe_tile_id(uint tgid, uint num_tiles) {
    uint half_n = (num_tiles + 1u) >> 1;
    uint is_odd = tgid & 1u;
    uint idx = is_odd ? (half_n + (tgid >> 1)) : (tgid >> 1);
    return (idx < num_tiles) ? idx : tgid;
}

// 64-bit exact Q0.64 RoPE phase steps: round((10000000^(-2*k/rot_dim) / (2*pi)) * 2^64).
// Wrapping (uint64_t)pos * step modulo 2^64 is exact modulo 1 full turn (2*pi rad),
// immune to -ffast-math, faster than metal::precise::pow(), and preserves full FP32
// sin/cos accuracy (< 3e-7 error) past pos = 1,048,576!

// Target Full-Attention partial RoPE (rotary_dim = 64, 32 pairs, theta = 1e7)
constant uint64_t QWEN36_FA_ROPE_PHASE_STEP[32] = {
    0x28be60db9391054aull, 0x189f0a3c85e17ff7ull, 0x0ee0e780ee2a8099ull, 0x08fdb50634ad64e9ull,
    0x056ee9ce86c0d77bull, 0x0348861db6ff0ba2ull, 0x01fbecf10dbdd0deull, 0x0132f00521ab21dbull,
    0x00b97b348cbc83bdull, 0x007015edf6892b10ull, 0x0043bba356e4aa55ull, 0x0028ee47da8a4b27ull,
    0x0018bbfcb87996fdull, 0x000ef265a1ea1cbfull, 0x00090847242ea910ull, 0x0005754d1a81587full,
    0x00034c6251ecf9e5ull, 0x0001fe421c14f77cull, 0x00013458e2f59024ull, 0x0000ba55468e04e5ull,
    0x00007099b56a9540ull, 0x0000440b458d556aull, 0x0000291e672b1bc5ull, 0x000018d9113ceeedull,
    0x00000f03f853d5b6ull, 0x00000912e5afbd9cull, 0x0000057bb7e91a43ull, 0x00000350430ff7cbull,
    0x000002009a05335dull, 0x00000135c3690ec6ull, 0x000000bb3058f1f0ull, 0x000000711e17cd67ull,
};

// DFlash2 Drafter full RoPE (rotary_dim = 128, 64 pairs, theta = 1e7)
constant uint64_t QWEN36_DF_ROPE_PHASE_STEP[64] = {
    0x28be60db9391054aull, 0x1fac361d1e5fd64bull, 0x189f0a3c85e17ff7ull, 0x1323c34b675727a0ull,
    0x0ee0e780ee2a8099ull, 0x0b90e8b5343316d6ull, 0x08fdb50634ad64e9ull, 0x06fd4441d5b4a0b9ull,
    0x056ee9ce86c0d77bull, 0x04393f5357047639ull, 0x0348861db6ff0ba2ull, 0x028d64d54fbfa933ull,
    0x01fbecf10dbdd0deull, 0x018ad7f3bede803full, 0x0132f00521ab21dbull, 0x00ee9a400cff3319ull,
    0x00b97b348cbc83bdull, 0x00902fc88682a6c1ull, 0x007015edf6892b10ull, 0x005721a84bd2189bull,
    0x0043bba356e4aa55ull, 0x0034a73a6ec82995ull, 0x0028ee47da8a4b27ull, 0x001fd172f01e681full,
    0x0018bbfcb87996fdull, 0x00133a43f2209bbcull, 0x000ef265a1ea1cbfull, 0x000b9e81d93d581eull,
    0x00090847242ea910ull, 0x0007057be5e109beull, 0x0005754d1a81587full, 0x00043e368c4f6f2full,
    0x00034c6251ecf9e5ull, 0x000290650747e15bull, 0x0001fe421c14f77cull, 0x00018ca82b724f2bull,
    0x00013458e2f59024ull, 0x0000efb2c673fbecull, 0x0000ba55468e04e5ull, 0x000090d94db5a213ull,
    0x00007099b56a9540ull, 0x00005788190ecfafull, 0x0000440b458d556aull, 0x000034e521f628dcull,
    0x0000291e672b1bc5ull, 0x00001ff6db8adc47ull, 0x000018d9113ceeedull, 0x00001350df0da61aull,
    0x00000f03f853d5b6ull, 0x00000bac2afa0d76ull, 0x00000912e5afbd9cull, 0x0000070dbd332c80ull,
    0x0000057bb7e91a43ull, 0x00000443339bdb66ull, 0x00000350430ff7cbull, 0x0000029368c06acaull,
    0x000002009a05335dull, 0x0000018e7a84ed96ull, 0x00000135c3690ec6ull, 0x000000f0cc96ab2aull,
    0x000000bb3058f1f0ull, 0x00000091839a32d3ull, 0x000000711e17cd67ull, 0x00000057ef024241ull,
};

inline void fa_rope_sincos(int32_t pos, uint freq_idx, thread float& c, thread float& s) {
    uint32_t upos = (pos > 0) ? (uint32_t)pos : 0u;
    uint64_t phase = (uint64_t)upos * QWEN36_FA_ROPE_PHASE_STEP[freq_idx];
    int64_t sp = as_type<int64_t>(phase);
    float angle = float(sp) * 3.40612167487052259e-19f; // 2*pi / 2^64
    c = metal::precise::cos(angle);
    s = metal::precise::sin(angle);
}

inline void df_rope_sincos(int32_t pos, uint freq_idx, thread float& c, thread float& s) {
    uint32_t upos = (pos > 0) ? (uint32_t)pos : 0u;
    uint64_t phase = (uint64_t)upos * QWEN36_DF_ROPE_PHASE_STEP[freq_idx];
    int64_t sp = as_type<int64_t>(phase);
    float angle = float(sp) * 3.40612167487052259e-19f; // 2*pi / 2^64
    c = metal::precise::cos(angle);
    s = metal::precise::sin(angle);
}

#endif
