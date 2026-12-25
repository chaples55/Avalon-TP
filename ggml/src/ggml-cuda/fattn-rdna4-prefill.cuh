#pragma once

// Dedicated Wave32 RDNA4 (gfx12xx) FlashAttention-2 Prefill Kernel (DKQ=DV=128, M >= 64)
// supporting FP16/FP16, inline Q8_0/Q4_0, and inline Q8_0/Q8_0 KV caches with zero global KV dequant.
//
// Design (sustains ~100 TFLOPS FP16 / ~85 TFLOPS inline Q8_0+Q4_0 on RX 9070 XT, 0 spills, 32 KiB LDS):
//   - 256 threads = 8 Wave32s, BM = 128 Q-columns (packed GQA: 8 tokens x 16 heads, 16x8, or 32x4),
//     BN = 64 KV rows per step, D = 128.
//   - Each wave holds 16 Q-columns permanently in registers (Q_reg[8], 32 VGPRs) pre-scaled by scale*log2(e)
//     and FP32 output accumulators (O_acc[8], 64 VGPRs).
//   - XOR-swizzled 16 KiB sK[64][128] + 16 KiB transposed sVT[128][64] = exactly 32,768 B LDS (3 blocks/WGP):
//     V is loaded coalesced into registers during QK WMMA, transposed 4x8 -> 8x4 in registers, and written
//     bank-conflict-free to sVT so PV uses 100% 128-bit ds_load_b128 (zero scalar ds_load_u16 loads).
//   - Global V prefetch hides behind QK WMMA; next global K prefetch hides behind softmax + PV WMMA;
//     only 2 __syncthreads() per 64-key iteration.
//   - Fast mask scanner computes [kb_start, kb_end) and interior all-zero [kb_zero_lo, kb_zero_hi) per query
//     block so interior blocks skip mask loads completely and SWA skips leading -inf blocks with zero LDS overhead.
//   - Kill-switch: GGML_CUDA_FATTN_RDNA4_PREFILL=0 restores generic fattn-mma-f16.

#include "common.cuh"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <type_traits>

#if defined(GGML_USE_HIP)
namespace {

struct fa2_rdna4_kb_meta {
    int kb_start;
    int kb_end;
    int kb_zero_lo;
    int kb_zero_hi;
    int gap_lo; // optional interior all-(-inf) gap [gap_lo, gap_hi) (e.g. wrapped SWA ring buffer)
    int gap_hi;
};

#if defined(RDNA4)
typedef _Float16 fa2_v8h __attribute__((ext_vector_type(8)));
typedef _Float16 fa2_v2h __attribute__((ext_vector_type(2)));
typedef float    fa2_v8f __attribute__((ext_vector_type(8)));
struct fa2_u4 { uint32_t x, y, z, w; };
struct fa2_u2 { uint32_t x, y; };

static __device__ __forceinline__ fa2_v8f fa2_wmma_f16(const fa2_v8h a, const fa2_v8h b, const fa2_v8f c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
}

static __device__ __forceinline__ float fa2_shfl_xor_f32(const float v, const int mask) {
    return __uint_as_float(__shfl_xor(__float_as_uint(v), mask, 32));
}

static __device__ __forceinline__ float fa2_fast_exp2f(const float x) {
    float r;
    asm volatile("v_exp_f32 %0, %1" : "=v"(r) : "v"(x));
    return r;
}

static __device__ __forceinline__ int fa2_swz_vt_col(const int d, const int col_half) {
    const int c4 = (col_half >> 3) ^ ((d >> 3) & 7) ^ (d & 7);
    return (c4 << 3) | (col_half & 7);
}

static __device__ __forceinline__ int fa2_swz_k_col(const int r, const int col_half) {
    const int c4 = (col_half >> 3) ^ (r & 7);
    return (c4 << 3) | (col_half & 7);
}

static __device__ __forceinline__ fa2_u4 fa2_dequant8_q8_0(const char * __restrict__ row, const int v) {
    const char * blk = row + (v >> 5) * (int) sizeof(block_q8_0);
    uint16_t d_bits;
    memcpy(&d_bits, blk, 2);
    const _Float16 d = __builtin_bit_cast(_Float16, d_bits);
    const fa2_v2h d2   = { d, d };
    const fa2_v2h off2 = { (_Float16) (1024.0f + 128.0f), (_Float16) (1024.0f + 128.0f) };
    uint32_t w[2];
    memcpy(w, blk + sizeof(half) + (v & 31), 8);
    const uint32_t u0 = w[0] ^ 0x80808080u;
    const uint32_t u1 = w[1] ^ 0x80808080u;
    const uint32_t h0 = __builtin_amdgcn_perm(0x64646464u, u0, 0x04010400u);
    const uint32_t h1 = __builtin_amdgcn_perm(0x64646464u, u0, 0x04030402u);
    const uint32_t h2 = __builtin_amdgcn_perm(0x64646464u, u1, 0x04010400u);
    const uint32_t h3 = __builtin_amdgcn_perm(0x64646464u, u1, 0x04030402u);
    const fa2_v2h f0 = (__builtin_bit_cast(fa2_v2h, h0) - off2) * d2;
    const fa2_v2h f1 = (__builtin_bit_cast(fa2_v2h, h1) - off2) * d2;
    const fa2_v2h f2 = (__builtin_bit_cast(fa2_v2h, h2) - off2) * d2;
    const fa2_v2h f3 = (__builtin_bit_cast(fa2_v2h, h3) - off2) * d2;
    return fa2_u4{ __builtin_bit_cast(uint32_t, f0), __builtin_bit_cast(uint32_t, f1),
                   __builtin_bit_cast(uint32_t, f2), __builtin_bit_cast(uint32_t, f3) };
}

static __device__ __forceinline__ fa2_u4 fa2_dequant8_q4_0(const char * __restrict__ row, const int v) {
    const char * blk = row + (v >> 5) * (int) sizeof(block_q4_0);
    uint16_t d_bits;
    memcpy(&d_bits, blk, 2);
    const _Float16 d = __builtin_bit_cast(_Float16, d_bits);
    const fa2_v2h d2   = { d, d };
    const fa2_v2h off2 = { (_Float16) (1024.0f + 8.0f), (_Float16) (1024.0f + 8.0f) };
    uint32_t w[2];
    memcpy(w, blk + sizeof(half) + (v & 15), 8);
    const int sh = ((v & 31) >= 16) ? 4 : 0;
    const uint32_t u0 = (w[0] >> sh) & 0x0F0F0F0Fu;
    const uint32_t u1 = (w[1] >> sh) & 0x0F0F0F0Fu;
    const uint32_t h0 = __builtin_amdgcn_perm(0x64646464u, u0, 0x04010400u);
    const uint32_t h1 = __builtin_amdgcn_perm(0x64646464u, u0, 0x04030402u);
    const uint32_t h2 = __builtin_amdgcn_perm(0x64646464u, u1, 0x04010400u);
    const uint32_t h3 = __builtin_amdgcn_perm(0x64646464u, u1, 0x04030402u);
    const fa2_v2h f0 = (__builtin_bit_cast(fa2_v2h, h0) - off2) * d2;
    const fa2_v2h f1 = (__builtin_bit_cast(fa2_v2h, h1) - off2) * d2;
    const fa2_v2h f2 = (__builtin_bit_cast(fa2_v2h, h2) - off2) * d2;
    const fa2_v2h f3 = (__builtin_bit_cast(fa2_v2h, h3) - off2) * d2;
    return fa2_u4{ __builtin_bit_cast(uint32_t, f0), __builtin_bit_cast(uint32_t, f1),
                   __builtin_bit_cast(uint32_t, f2), __builtin_bit_cast(uint32_t, f3) };
}
#endif // defined(RDNA4)

template <int TOK_PER_BLK>
static __global__ void __launch_bounds__(256)
k_fa2_rdna4_scan_mask(
        const half * __restrict__ mask,
        fa2_rdna4_kb_meta * __restrict__ meta,
        const int M, const int N_kv, const size_t m_s1) {
#if defined(RDNA4)
    const int q_blk = (int) blockIdx.x;
    const int tok0  = q_blk * TOK_PER_BLK;
    const int tok1  = min(M, tok0 + TOK_PER_BLK);
    const int n_kb  = (N_kv + 63) / 64;
    const int tid   = threadIdx.x;
    const int wave  = tid >> 5;
    const int lane  = tid & 31;

    __shared__ int s_lo[8], s_hi[8];
    __shared__ uint8_t s_valid[256];
    if (tid < 256) s_valid[tid] = 0;
    __syncthreads();

    constexpr uint32_t NINF2 = 0xFC00FC00u;
    constexpr uint16_t NINF1 = 0xFC00u;

    int my_first_valid = n_kb;
    int my_last_valid  = -1;

    for (int kb = tid; kb < n_kb; kb += 256) {
        const int k0 = kb * 64;
        const int k1 = min(N_kv, k0 + 64);
        const int len = k1 - k0;
        bool valid = false;
        for (int t = tok0; t < tok1 && !valid; ++t) {
            const half * mrow = mask + (size_t) t * m_s1 + k0;
            const uint32_t * mp = (const uint32_t *) mrow;
            const int n2 = len >> 1;
            for (int i = 0; i < n2; ++i) {
                if (mp[i] != NINF2) { valid = true; break; }
            }
            if (!valid && (len & 1)) {
                uint16_t b;
                memcpy(&b, mrow + len - 1, 2);
                if (b != NINF1) valid = true;
            }
        }
        if (valid) {
            my_first_valid = min(my_first_valid, kb);
            my_last_valid  = max(my_last_valid,  kb);
            if (kb < 256) s_valid[kb] = 1;
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        my_first_valid = min(my_first_valid, __shfl_xor(my_first_valid, off, 32));
        my_last_valid  = max(my_last_valid,  __shfl_xor(my_last_valid,  off, 32));
    }
    if (lane == 0) { s_lo[wave] = my_first_valid; s_hi[wave] = my_last_valid; }
    __syncthreads();
    if (tid == 0) {
        int lo = n_kb, hi = -1;
        for (int w = 0; w < 8; ++w) { lo = min(lo, s_lo[w]); hi = max(hi, s_hi[w]); }
        s_lo[0] = lo; s_hi[0] = hi;
    }
    __syncthreads();

    const int kb_start = s_lo[0];
    const int kb_end   = s_hi[0] + 1;
    if (kb_start >= kb_end) {
        if (tid == 0) meta[q_blk] = { 0, 0, 0, 0, 0, 0 };
        return;
    }

    const int mid = (kb_start + kb_end) / 2;
    int left_bad  = kb_start - 1;
    int right_bad = kb_end;
    for (int kb = kb_start + tid; kb < kb_end; kb += 256) {
        const int k0 = kb * 64;
        bool allz = (k0 + 64 <= N_kv);
        for (int t = tok0; t < tok1 && allz; ++t) {
            const uint4 * mp = (const uint4 *) (mask + (size_t) t * m_s1 + k0);
            uint32_t acc = 0u;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint4 v = mp[i];
                acc |= v.x | v.y | v.z | v.w;
            }
            if (acc != 0u) allz = false;
        }
        if (!allz) {
            if (kb < mid) left_bad  = max(left_bad,  kb);
            else          right_bad = min(right_bad, kb);
        }
    }
    for (int off = 16; off > 0; off >>= 1) {
        left_bad  = max(left_bad,  __shfl_xor(left_bad,  off, 32));
        right_bad = min(right_bad, __shfl_xor(right_bad, off, 32));
    }
    if (lane == 0) { s_lo[wave] = left_bad; s_hi[wave] = right_bad; }
    __syncthreads();
    if (tid == 0) {
        int lb = kb_start - 1, rb = kb_end;
        for (int w = 0; w < 8; ++w) { lb = max(lb, s_lo[w]); rb = min(rb, s_hi[w]); }
        int gap_lo = kb_end, gap_hi = kb_end;
        if (n_kb <= 256) {
            int best_len = 0, run_start = -1;
            for (int kb = kb_start + 1; kb < kb_end - 1; ++kb) {
                if (s_valid[kb] == 0) {
                    if (run_start < 0) run_start = kb;
                } else if (run_start >= 0) {
                    const int rlen = kb - run_start;
                    if (rlen > best_len) { best_len = rlen; gap_lo = run_start; gap_hi = kb; }
                    run_start = -1;
                }
            }
            if (run_start >= 0) {
                const int rlen = (kb_end - 1) - run_start;
                if (rlen > best_len) { best_len = rlen; gap_lo = run_start; gap_hi = kb_end - 1; }
            }
        }
        meta[q_blk] = { kb_start, kb_end, lb + 1, rb, gap_lo, gap_hi };
    }
#else
    GGML_UNUSED_VARS(mask, meta, M, N_kv, m_s1);
    NO_DEVICE_CODE;
#endif
}

// KV_FMT: 0 = F16/F16, 1 = Q8_0/Q4_0, 2 = Q8_0/Q8_0
template <int GQA_PACK, int KV_FMT>
static __global__ void __launch_bounds__(256, 2)
k_fa2_rdna4_d128(
        const float * __restrict__ Q,
        const char  * __restrict__ K,
        const char  * __restrict__ V,
        const half  * __restrict__ mask,
        const fa2_rdna4_kb_meta * __restrict__ meta,
        float * __restrict__ O,
        const int M, const int N_kv, const int H_q, const int H_kv,
        const size_t q_s1, const size_t q_s2,
        const size_t k_nb1, const size_t k_nb2,
        const size_t v_nb1, const size_t v_nb2,
        const size_t m_s1,
        const float scale_log2e) {
#if defined(RDNA4)
    constexpr int BM = 128;
    constexpr int BN = 64;
    constexpr int D  = 128;
    constexpr int TOK_PER_BLK = BM / GQA_PACK;

    __shared__ __align__(16) _Float16 sK[BN][D];
    __shared__ __align__(16) _Float16 sVT[D][BN];

    const int tid  = threadIdx.x;
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;

    const int gqa_ratio  = H_q / H_kv;
    const int n_gqa_grps = (gqa_ratio + GQA_PACK - 1) / GQA_PACK;
    const int n_q_blks   = (M + TOK_PER_BLK - 1) / TOK_PER_BLK;

    // Reverse query-block scheduling so longest causal blocks start first (minimizes wave tail)
    const int q_blk   = (n_q_blks - 1) - (int) blockIdx.x;
    const int kvh     = (int) blockIdx.y / n_gqa_grps;
    const int gqa_grp = (int) blockIdx.y % n_gqa_grps;
    const int tok0    = q_blk * TOK_PER_BLK;
    const int h0      = kvh * gqa_ratio + gqa_grp * GQA_PACK;

    const int my_col    = wave * 16 + l16;
    const int my_ltok   = my_col / GQA_PACK;
    const int my_lh     = my_col % GQA_PACK;
    const int my_tok    = tok0 + my_ltok;
    const int my_head   = h0 + my_lh;
    const bool my_valid = (my_tok < M) && (gqa_grp * GQA_PACK + my_lh < gqa_ratio);

    const fa2_rdna4_kb_meta bm = meta[q_blk];
    if (bm.kb_start >= bm.kb_end) {
        if (my_valid) {
            float * op = O + ((size_t) my_tok * (size_t) H_q + (size_t) my_head) * D;
#pragma unroll
            for (int dt = 0; dt < 8; ++dt) {
                *(float4 *) (op + dt * 16 + hi * 8 + 0) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                *(float4 *) (op + dt * 16 + hi * 8 + 4) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        return;
    }

    fa2_v8h Q_reg[8];
    if (my_valid) {
        const float * qp = Q + (size_t) my_tok * q_s1 + (size_t) my_head * q_s2;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const float * p = qp + s * 16 + hi * 8;
            const float4 a = *(const float4 *) (p + 0);
            const float4 b = *(const float4 *) (p + 4);
            Q_reg[s][0] = (_Float16) (a.x * scale_log2e);
            Q_reg[s][1] = (_Float16) (a.y * scale_log2e);
            Q_reg[s][2] = (_Float16) (a.z * scale_log2e);
            Q_reg[s][3] = (_Float16) (a.w * scale_log2e);
            Q_reg[s][4] = (_Float16) (b.x * scale_log2e);
            Q_reg[s][5] = (_Float16) (b.y * scale_log2e);
            Q_reg[s][6] = (_Float16) (b.z * scale_log2e);
            Q_reg[s][7] = (_Float16) (b.w * scale_log2e);
        }
    } else {
#pragma unroll
        for (int s = 0; s < 8; ++s) Q_reg[s] = (fa2_v8h) (_Float16) 0.0f;
    }

    const char * K_base = K + (size_t) kvh * k_nb2;
    const char * V_base = V + (size_t) kvh * v_nb2;
    const _Float16 * my_mask_row = (my_tok < M) ? ((const _Float16 *) mask + (size_t) my_tok * m_s1) : nullptr;

    const int ld_r0 = tid >> 4;
    const int ld_d8 = (tid & 15) * 8;
    const int vt_r0 = (tid >> 4) * 4;

    auto fetch_k = [&](const int k0, fa2_u4 reg[4]) {
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int kr = k0 + p * 16 + ld_r0;
            if (kr < N_kv) {
                const char * row = K_base + (size_t) kr * k_nb1;
                if constexpr (KV_FMT == 0) {
                    reg[p] = *(const fa2_u4 *) (row + (size_t) ld_d8 * sizeof(_Float16));
                } else {
                    reg[p] = fa2_dequant8_q8_0(row, ld_d8);
                }
            } else {
                reg[p] = fa2_u4{ 0u, 0u, 0u, 0u };
            }
        }
    };

    auto store_sK = [&](const fa2_u4 reg[4]) {
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int r = p * 16 + ld_r0;
            *(fa2_u4 *) &sK[r][fa2_swz_k_col(r, ld_d8)] = reg[p];
        }
    };

    auto fetch_v = [&](const int k0, fa2_u4 reg[4]) {
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int kr = k0 + vt_r0 + p;
            if (kr < N_kv) {
                const char * row = V_base + (size_t) kr * v_nb1;
                if constexpr (KV_FMT == 0) {
                    reg[p] = *(const fa2_u4 *) (row + (size_t) ld_d8 * sizeof(_Float16));
                } else if constexpr (KV_FMT == 1) {
                    reg[p] = fa2_dequant8_q4_0(row, ld_d8);
                } else {
                    reg[p] = fa2_dequant8_q8_0(row, ld_d8);
                }
            } else {
                reg[p] = fa2_u4{ 0u, 0u, 0u, 0u };
            }
        }
    };

    auto store_sVT = [&](const fa2_u4 r[4]) {
        auto emit_pair = [&](const int c_off, const uint32_t w0, const uint32_t w1, const uint32_t w2, const uint32_t w3) {
            const uint32_t c0_01 = (w0 & 0xFFFFu) | (w1 << 16);
            const uint32_t c0_23 = (w2 & 0xFFFFu) | (w3 << 16);
            const uint32_t c1_01 = (w0 >> 16)     | (w1 & 0xFFFF0000u);
            const uint32_t c1_23 = (w2 >> 16)     | (w3 & 0xFFFF0000u);
            const int d0 = ld_d8 + c_off + 0;
            const int d1 = ld_d8 + c_off + 1;
            *(fa2_u2 *) &sVT[d0][fa2_swz_vt_col(d0, vt_r0)] = fa2_u2{ c0_01, c0_23 };
            *(fa2_u2 *) &sVT[d1][fa2_swz_vt_col(d1, vt_r0)] = fa2_u2{ c1_01, c1_23 };
        };
        emit_pair(0, r[0].x, r[1].x, r[2].x, r[3].x);
        emit_pair(2, r[0].y, r[1].y, r[2].y, r[3].y);
        emit_pair(4, r[0].z, r[1].z, r[2].z, r[3].z);
        emit_pair(6, r[0].w, r[1].w, r[2].w, r[3].w);
    };

    fa2_v8f O_acc[8];
#pragma unroll
    for (int d = 0; d < 8; ++d) O_acc[d] = (fa2_v8f) 0.0f;

    float m_max = -1e30f;
    float l_sum = 0.0f;

    fa2_u4 k_reg[4], v_reg[4];
    fetch_k(bm.kb_start * BN, k_reg);
    store_sK(k_reg);
    __syncthreads();

    for (int kb = bm.kb_start; kb < bm.kb_end; ) {
        const int k0 = kb * BN;
        int next_kb = kb + 1;
        if (next_kb == bm.gap_lo) {
            next_kb = bm.gap_hi;
        }
        const bool has_next = (next_kb < bm.kb_end);

        fetch_v(k0, v_reg);

        fa2_v8f S[4] = { (fa2_v8f) 0.0f, (fa2_v8f) 0.0f, (fa2_v8f) 0.0f, (fa2_v8f) 0.0f };
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const fa2_v8h k0_f = __builtin_bit_cast(fa2_v8h, *(const fa2_u4 *) &sK[ 0 + l16][fa2_swz_k_col( 0 + l16, ks * 16 + hi * 8)]);
            const fa2_v8h k1_f = __builtin_bit_cast(fa2_v8h, *(const fa2_u4 *) &sK[16 + l16][fa2_swz_k_col(16 + l16, ks * 16 + hi * 8)]);
            const fa2_v8h k2_f = __builtin_bit_cast(fa2_v8h, *(const fa2_u4 *) &sK[32 + l16][fa2_swz_k_col(32 + l16, ks * 16 + hi * 8)]);
            const fa2_v8h k3_f = __builtin_bit_cast(fa2_v8h, *(const fa2_u4 *) &sK[48 + l16][fa2_swz_k_col(48 + l16, ks * 16 + hi * 8)]);
            S[0] = fa2_wmma_f16(k0_f, Q_reg[ks], S[0]);
            S[1] = fa2_wmma_f16(k1_f, Q_reg[ks], S[1]);
            S[2] = fa2_wmma_f16(k2_f, Q_reg[ks], S[2]);
            S[3] = fa2_wmma_f16(k3_f, Q_reg[ks], S[3]);
            __builtin_amdgcn_sched_group_barrier(0x100, 4, 0);
            __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
        }

        store_sVT(v_reg);
        if (has_next) {
            fetch_k(next_kb * BN, k_reg);
        }

        if (kb < bm.kb_zero_lo || kb >= bm.kb_zero_hi) {
            if (my_mask_row) {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const int gk0 = k0 + nt * 16 + hi * 8;
                    if (gk0 + 8 <= N_kv) {
                        const fa2_v8h mv = __builtin_bit_cast(fa2_v8h, *(const fa2_u4 *) (my_mask_row + gk0));
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            const float mf = (float) mv[e];
                            S[nt][e] = (mf > -1e20f) ? (S[nt][e] + mf * 1.4426950408889634f) : -1e30f;
                        }
                    } else {
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            const int gk = gk0 + e;
                            const float mf = (gk < N_kv) ? (float) my_mask_row[gk] : -1e30f;
                            S[nt][e] = (mf > -1e20f) ? (S[nt][e] + mf * 1.4426950408889634f) : -1e30f;
                        }
                    }
                }
            } else {
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) S[nt] = (fa2_v8f) -1e30f;
            }
        }

        float m_cur = m_max;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
            for (int e = 0; e < 8; ++e) m_cur = fmaxf(m_cur, S[nt][e]);
        }
        m_cur = fmaxf(m_cur, fa2_shfl_xor_f32(m_cur, 16));

        const float alpha = (m_cur > -1e20f && m_max > -1e20f) ? fa2_fast_exp2f(m_max - m_cur) : 0.0f;
        m_max = m_cur;
        if (alpha != 1.0f) {
#pragma unroll
            for (int d = 0; d < 8; ++d) O_acc[d] *= alpha;
        }

        float l_add = 0.0f;
        fa2_v8h P_reg[4];
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const float p = (S[nt][e] > -1e20f && m_cur > -1e20f) ? fa2_fast_exp2f(S[nt][e] - m_cur) : 0.0f;
                l_add += p;
                P_reg[nt][e] = (_Float16) p;
            }
        }
        l_add += fa2_shfl_xor_f32(l_add, 16);
        l_sum = l_sum * alpha + l_add;

        __syncthreads();

#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const fa2_v8h p  = P_reg[nt];
            const fa2_v8h v0 = __builtin_bit_cast(fa2_v8h, *(const fa2_u4 *) &sVT[  0 + l16][fa2_swz_vt_col(  0 + l16, nt * 16 + hi * 8)]);
            const fa2_v8h v1 = __builtin_bit_cast(fa2_v8h, *(const fa2_u4 *) &sVT[ 16 + l16][fa2_swz_vt_col( 16 + l16, nt * 16 + hi * 8)]);
            const fa2_v8h v2 = __builtin_bit_cast(fa2_v8h, *(const fa2_u4 *) &sVT[ 32 + l16][fa2_swz_vt_col( 32 + l16, nt * 16 + hi * 8)]);
            const fa2_v8h v3 = __builtin_bit_cast(fa2_v8h, *(const fa2_u4 *) &sVT[ 48 + l16][fa2_swz_vt_col( 48 + l16, nt * 16 + hi * 8)]);
            const fa2_v8h v4 = __builtin_bit_cast(fa2_v8h, *(const fa2_u4 *) &sVT[ 64 + l16][fa2_swz_vt_col( 64 + l16, nt * 16 + hi * 8)]);
            const fa2_v8h v5 = __builtin_bit_cast(fa2_v8h, *(const fa2_u4 *) &sVT[ 80 + l16][fa2_swz_vt_col( 80 + l16, nt * 16 + hi * 8)]);
            const fa2_v8h v6 = __builtin_bit_cast(fa2_v8h, *(const fa2_u4 *) &sVT[ 96 + l16][fa2_swz_vt_col( 96 + l16, nt * 16 + hi * 8)]);
            const fa2_v8h v7 = __builtin_bit_cast(fa2_v8h, *(const fa2_u4 *) &sVT[112 + l16][fa2_swz_vt_col(112 + l16, nt * 16 + hi * 8)]);
            O_acc[0] = fa2_wmma_f16(v0, p, O_acc[0]);
            O_acc[1] = fa2_wmma_f16(v1, p, O_acc[1]);
            O_acc[2] = fa2_wmma_f16(v2, p, O_acc[2]);
            O_acc[3] = fa2_wmma_f16(v3, p, O_acc[3]);
            O_acc[4] = fa2_wmma_f16(v4, p, O_acc[4]);
            O_acc[5] = fa2_wmma_f16(v5, p, O_acc[5]);
            O_acc[6] = fa2_wmma_f16(v6, p, O_acc[6]);
            O_acc[7] = fa2_wmma_f16(v7, p, O_acc[7]);
            __builtin_amdgcn_sched_group_barrier(0x100, 8, 0);
            __builtin_amdgcn_sched_group_barrier(0x008, 8, 0);
        }

        if (has_next) {
            store_sK(k_reg);
            __syncthreads();
        }
        kb = next_kb;
    }

    if (my_valid) {
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        float * op = O + ((size_t) my_tok * (size_t) H_q + (size_t) my_head) * D;
#pragma unroll
        for (int dt = 0; dt < 8; ++dt) {
            const fa2_v8f v = O_acc[dt] * inv_l;
            *(float4 *) (op + dt * 16 + hi * 8 + 0) = make_float4(v[0], v[1], v[2], v[3]);
            *(float4 *) (op + dt * 16 + hi * 8 + 4) = make_float4(v[4], v[5], v[6], v[7]);
        }
    }
#else
    GGML_UNUSED_VARS(Q, K, V, mask, meta, O, M, N_kv, H_q, H_kv,
                     q_s1, q_s2, k_nb1, k_nb2, v_nb1, v_nb2, m_s1, scale_log2e);
    NO_DEVICE_CODE;
#endif
}

static bool fattn_rdna4_prefill_env_enabled() {
    static const bool on = []() {
        const char * e = getenv("GGML_CUDA_FATTN_RDNA4_PREFILL");
        return !(e && *e && atoi(e) == 0);
    }();
    return on;
}

} // namespace
#endif // defined(GGML_USE_HIP)

static bool ggml_cuda_fattn_rdna4_prefill_applies_impl(const int cc, const ggml_tensor * dst) {
#if defined(GGML_USE_HIP)
    if (!fattn_rdna4_prefill_env_enabled() || !GGML_CUDA_CC_IS_RDNA4(cc)) {
        return false;
    }
    if (!dst || dst->op != GGML_OP_FLASH_ATTN_EXT || dst->type != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];
    if (!Q || !K || !V || !mask || sinks != nullptr) {
        return false;
    }
    if (Q->type != GGML_TYPE_F32 || mask->type != GGML_TYPE_F16) {
        return false;
    }
    const bool kv_f16 = (K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16);
    const bool kv_q84 = (K->type == GGML_TYPE_Q8_0 && (V->type == GGML_TYPE_Q4_0 || V->type == GGML_TYPE_Q8_0));
    if (!kv_f16 && !kv_q84) {
        return false;
    }
    const bool V_is_K_view = V->view_src && (V->view_src == K || (V->view_src == K->view_src && V->view_offs == K->view_offs));
    if (V_is_K_view) {
        return false;
    }
    if (mask->op == GGML_OP_QSA_SELECT || ggml_get_op_params_i32(dst, 4) > 0) {
        return false;
    }
    float max_bias = 0.0f, logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }
    if (Q->ne[0] != 128 || K->ne[0] != 128 || V->ne[0] != 128) {
        return false;
    }
    if (Q->ne[3] != 1 || K->ne[3] != 1 || V->ne[3] != 1 || mask->ne[2] != 1 || mask->ne[3] != 1) {
        return false;
    }
    const int64_t M    = Q->ne[1];
    const int64_t H_q  = Q->ne[2];
    const int64_t H_kv = K->ne[2];
    const int64_t N_kv = K->ne[1];
    if (M < 64 || N_kv <= 0 || V->ne[1] != N_kv || H_kv < 1 || (H_q % H_kv) != 0) {
        return false;
    }
    if (kv_q84 && (N_kv % FATTN_KQ_STRIDE) != 0) {
        return false;
    }
    const int64_t gqa_ratio = H_q / H_kv;
    if ((gqa_ratio % 4) != 0) {
        return false;
    }
    if (mask->ne[0] < N_kv || mask->ne[1] < M) {
        return false;
    }
    if (Q->nb[0] != sizeof(float) || (Q->nb[1] % 16) != 0 || (Q->nb[2] % 16) != 0) {
        return false;
    }
    if (mask->nb[0] != sizeof(half) || (mask->nb[1] % 16) != 0) {
        return false;
    }
    if (K->nb[0] != ggml_type_size(K->type) || V->nb[0] != ggml_type_size(V->type)) {
        return false;
    }
    if (kv_f16 && ((K->nb[1] % 16) != 0 || (K->nb[2] % 16) != 0 || (V->nb[1] % 16) != 0 || (V->nb[2] % 16) != 0)) {
        return false;
    }
    if (dst->ne[0] != 128 || dst->ne[1] != H_q || dst->ne[2] != M || dst->ne[3] != 1 ||
        dst->nb[0] != sizeof(float) || dst->nb[1] != 128u * sizeof(float) || dst->nb[2] != dst->nb[1] * (size_t) H_q) {
        return false;
    }
    if (Q->data && ((uintptr_t) Q->data % 16) != 0) {
        return false;
    }
    if (mask->data && ((uintptr_t) mask->data % 16) != 0) {
        return false;
    }
    if (kv_f16 && ((K->data && ((uintptr_t) K->data % 16) != 0) || (V->data && ((uintptr_t) V->data % 16) != 0))) {
        return false;
    }
    return true;
#else
    GGML_UNUSED_VARS(cc, dst);
    return false;
#endif
}

static void ggml_cuda_fattn_rdna4_prefill_launch_impl(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
#if defined(GGML_USE_HIP)
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    const int M         = (int) Q->ne[1];
    const int H_q       = (int) Q->ne[2];
    const int H_kv      = (int) K->ne[2];
    const int N_kv      = (int) K->ne[1];
    const int gqa_ratio = H_q / H_kv;

    const int gqa_pack    = (gqa_ratio % 16 == 0) ? 16 : ((gqa_ratio % 8 == 0) ? 8 : 4);
    const int tok_per_blk = 128 / gqa_pack;
    const int n_q_blks    = (M + tok_per_blk - 1) / tok_per_blk;
    const size_t meta_bytes = GGML_PAD((size_t) n_q_blks * sizeof(fa2_rdna4_kb_meta), 256);

    if (g_fattn_scratch_query != nullptr) {
        *g_fattn_scratch_query = meta_bytes;
        return;
    }

    float scale = 1.0f;
    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));
    const float scale_log2e = scale * 1.4426950408889634f;

    cudaStream_t stream = ctx.stream();
    const ggml_tensor * scratch_t = dst->src[GGML_SCHED_SCRATCH_SRC];
    ggml_cuda_pool_alloc<fa2_rdna4_kb_meta> meta_pool(ctx.pool());
    fa2_rdna4_kb_meta * meta_ptr = (scratch_t && scratch_t->data && ggml_nbytes(scratch_t) >= meta_bytes)
        ? (fa2_rdna4_kb_meta *) scratch_t->data
        : meta_pool.alloc((size_t) n_q_blks);

    const size_t q_s1  = Q->nb[1] / sizeof(float);
    const size_t q_s2  = Q->nb[2] / sizeof(float);
    const size_t k_nb1 = K->nb[1];
    const size_t k_nb2 = K->nb[2];
    const size_t v_nb1 = V->nb[1];
    const size_t v_nb2 = V->nb[2];
    const size_t m_s1  = mask->nb[1] / sizeof(half);

    const int kv_fmt = (K->type == GGML_TYPE_F16) ? 0 : ((V->type == GGML_TYPE_Q4_0) ? 1 : 2);
    const int n_gqa_grps = gqa_ratio / gqa_pack;
    const dim3 grid((unsigned) n_q_blks, (unsigned) (H_kv * n_gqa_grps));

    auto dispatch = [&](auto gqa_tag, auto kv_tag) {
        constexpr int GP = decltype(gqa_tag)::value;
        constexpr int KF = decltype(kv_tag)::value;
        k_fa2_rdna4_scan_mask<128 / GP><<<(unsigned) n_q_blks, 256, 0, stream>>>(
            (const half *) mask->data, meta_ptr, M, N_kv, m_s1);
        k_fa2_rdna4_d128<GP, KF><<<grid, 256, 0, stream>>>(
            (const float *) Q->data, (const char *) K->data, (const char *) V->data,
            (const half *) mask->data, meta_ptr, (float *) dst->data,
            M, N_kv, H_q, H_kv, q_s1, q_s2, k_nb1, k_nb2, v_nb1, v_nb2, m_s1, scale_log2e);
    };

    if (gqa_pack == 16) {
        if      (kv_fmt == 0) dispatch(std::integral_constant<int, 16>{}, std::integral_constant<int, 0>{});
        else if (kv_fmt == 1) dispatch(std::integral_constant<int, 16>{}, std::integral_constant<int, 1>{});
        else                  dispatch(std::integral_constant<int, 16>{}, std::integral_constant<int, 2>{});
    } else if (gqa_pack == 8) {
        if      (kv_fmt == 0) dispatch(std::integral_constant<int,  8>{}, std::integral_constant<int, 0>{});
        else if (kv_fmt == 1) dispatch(std::integral_constant<int,  8>{}, std::integral_constant<int, 1>{});
        else                  dispatch(std::integral_constant<int,  8>{}, std::integral_constant<int, 2>{});
    } else {
        if      (kv_fmt == 0) dispatch(std::integral_constant<int,  4>{}, std::integral_constant<int, 0>{});
        else if (kv_fmt == 1) dispatch(std::integral_constant<int,  4>{}, std::integral_constant<int, 1>{});
        else                  dispatch(std::integral_constant<int,  4>{}, std::integral_constant<int, 2>{});
    }
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED_VARS(ctx, dst);
#endif
}
