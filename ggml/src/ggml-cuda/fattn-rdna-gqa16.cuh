#pragma once

// Dedicated Wave32 RDNA3 (gfx11xx) / RDNA4 (gfx12xx) FP16 GQA-8/16 decode FlashAttention (DKQ=DV=128, T<=16)
// with split-KV reduction and optional fused sigmoid(gate) * out epilogue.
//
// Design:
//   - 64 threads (2 Wave32s, each owning 64 of the 128 head dims) per WG, 8 Q-heads per WG (1 KV head),
//     1 query token per WG, FA_SPLIT KV splits along grid.x -> high CU occupancy on small T (T = 1..16).
//   - Two-part FP16 (hi + residual lo) packed into the 16-row WMMA operand for both Q and softmax P,
//     giving ~22-bit FP32-equivalent attention accuracy with zero extra WMMA instructions.
//   - 16-key mask pre-check skips all-masked blocks (SWA windows / causal tail) without loading K or V.
//   - Optional fused sigmoid(gate) * out epilogue inside k_fattn_rdna_f16_reduce eliminates the separate
//     unary_gated_op_kernel launch and memory pass.

#include "common.cuh"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>

#if defined(GGML_USE_HIP) && (defined(RDNA3) || defined(RDNA4))
#define FATTN_RDNA_GQA16_DEVICE 1
#endif

#if defined(GGML_USE_HIP)
namespace {

typedef _Float16 fa_v16h __attribute__((ext_vector_type(16)));
typedef _Float16 fa_v8h  __attribute__((ext_vector_type(8)));
typedef float    fa_v8f  __attribute__((ext_vector_type(8)));
#if defined(RDNA4)
using fa_vfrag = fa_v8h;
constexpr int FA_OP = 8;
#else
using fa_vfrag = fa_v16h;
constexpr int FA_OP = 16;
#endif
struct fa_u4 { uint32_t x, y, z, w; };

static __device__ __forceinline__ fa_v8f fa_wmma_f16(const fa_vfrag a, const fa_vfrag b, const fa_v8f c) {
#if defined(RDNA4)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#elif defined(RDNA3)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    GGML_UNUSED_VARS(a, b);
    return c;
#endif
}

static __device__ __forceinline__ int fa_col(const int hi, const int j) {
#if defined(RDNA4)
    return hi * 8 + j;
#else
    GGML_UNUSED(hi);
    return j;
#endif
}

static __device__ __forceinline__ int fa_row(const int hi, const int e) {
#if defined(RDNA4)
    return hi * 8 + e;
#else
    return 2 * e + hi;
#endif
}

static __device__ __forceinline__ fa_vfrag fa_load_frag(const _Float16 * p, const int hi) {
#if defined(RDNA4)
    return __builtin_bit_cast(fa_v8h, *(const fa_u4 *) (p + 8 * hi));
#else
    GGML_UNUSED(hi);
    struct { fa_u4 a, b; } t{ *(const fa_u4 *) p, *(const fa_u4 *) (p + 8) };
    return __builtin_bit_cast(fa_v16h, t);
#endif
}

static __device__ __forceinline__ float fa_two_pow(const int e) {
    return __uint_as_float((uint32_t) (e + 127) << 23);
}

static __device__ __forceinline__ float fa_shfl_xor_f32(const float v, const int mask) {
    return __uint_as_float(__shfl_xor(__float_as_uint(v), mask, 32));
}

struct fattn_rdna_gqa16_args {
    const char * Q;
    const char * K;
    const char * V;
    const char * mask;
    float      * part;   // [T][n_splits][H][128]
    float      * dots;   // [T][n_splits][H][2] -> (m, sum)
    size_t       nb_q1;  // token stride of Q (bytes)
    size_t       nb_q2;  // head stride of Q (bytes)
    size_t       nb_k1;  // kv-pos stride of K (bytes)
    size_t       nb_k2;  // kv-head stride of K (bytes)
    size_t       nb_v1;  // kv-pos stride of V (bytes)
    size_t       nb_v2;  // kv-head stride of V (bytes)
    size_t       nb_m1;  // token stride of mask (bytes)
    int          T;
    int          n_kv;
    int          H;
    int          gqa_groups_per_kvh; // (H / H_kv) / 8 (1 for GQA-8, 2 for GQA-16)
    int          n_splits;
    float        scale;
};

static __global__ void __launch_bounds__(64)
k_fattn_rdna_f16_gqa16(const fattn_rdna_gqa16_args a) {
    constexpr int HD   = 128;
    constexpr int FA_W = 2;
    constexpr int FA_S = HD / FA_W / 16; // 4

    // Single-buffered LDS (6.5 KiB total -> 10 WGs/WGP = 5 WGs/CU on RDNA3/4 for high occupancy!).
    __shared__ __align__(16) float    sEx[FA_W][32][8]; // 2,048 B
    __shared__ __align__(16) _Float16 sV[16][HD + 8];   // 4,352 B (16B-aligned rows)
    __shared__               float    sMask[16];        //    64 B
    __shared__               int      sRange[4];        //    16 B (per-wave [lo, hi] active 16-key bounds)

    const int n_hg = a.H >> 3;                          // H / 8
    const int g    = (int) blockIdx.x % n_hg;           // 8-head group index (0 .. n_hg - 1)
    const int sp   = (int) blockIdx.x / n_hg;           // KV split index (0 .. n_splits - 1)
    const int t    = (int) blockIdx.y;                  // token index (0 .. T - 1)
    const int tid  = threadIdx.x;                       // 0 .. 63
    const int w    = tid >> 5;                          // 0 .. 1
    const int lane = tid & 31;                          // 0 .. 31
    const int r    = lane & 15;                         // 0 .. 15
    const int h16  = lane >> 4;                         // 0 .. 1
    const int d0   = w * (HD / FA_W);                   // 0 or 64

    const int kvh  = g / a.gqa_groups_per_kvh;
    const __half * mask_row = (const __half *) (a.mask + (size_t) t * a.nb_m1);

    // Zero-atomic warp-ballot active-window scan for long/SWA rings (n_kv > 512) so splits distribute evenly.
    int k_lo = 0;
    int k_hi = a.n_kv;
    if (a.n_kv > 512) {
        const int n_blk16 = a.n_kv >> 4;
        int lo_w = n_blk16;
        int hi_w = -1;
        // Each wave scans blocks strided by 64 (wave 0: [b0..b0+31], wave 1: [b0+32..b0+63]).
        for (int base = w * 32; base < n_blk16; base += 64) {
            const int b = base + lane;
            bool any = false;
            if (b < n_blk16) {
                // FP16 -INFINITY is 0xFC00 (0xFC00FC00u per half2). Any non-(-inf) half makes block active (100% exact).
                const uint4 * mp = (const uint4 *) (mask_row + b * 16);
                const uint4 m0 = mp[0];
                const uint4 m1 = mp[1];
                constexpr uint32_t NINF2 = 0xFC00FC00u;
                any = ((m0.x != NINF2) | (m0.y != NINF2) | (m0.z != NINF2) | (m0.w != NINF2) |
                       (m1.x != NINF2) | (m1.y != NINF2) | (m1.z != NINF2) | (m1.w != NINF2)) != 0;
            }
            const uint64_t bm = __ballot(any);
            if (bm != 0ULL) {
                const int first_lane = __ffsll((long long) bm) - 1;
                const int last_lane  = 63 - __clzll((long long) bm);
                lo_w = min(lo_w, base + first_lane);
                hi_w = max(hi_w, base + last_lane);
            }
        }
        if (lane == 0) {
            sRange[w * 2 + 0] = lo_w;
            sRange[w * 2 + 1] = hi_w;
        }
        ggml_cuda_lds_barrier();
        const int blo = min(sRange[0], sRange[2]);
        const int bhi = max(sRange[1], sRange[3]);
        k_lo = blo * 16;
        k_hi = (bhi >= 0) ? ((bhi + 1) * 16) : 0;
    }

    const int active_kv = max(0, k_hi - k_lo);
    const int span      = (((active_kv + a.n_splits - 1) / a.n_splits) + 15) & ~15;
    const int k0        = k_lo + sp * span;
    const int nk        = min(k_hi, k0 + span);

    const size_t at = ((size_t) t * (size_t) a.n_splits + (size_t) sp) * (size_t) a.H + (size_t) (g * 8);

    // Fast exit for empty splits (avoids loading Q when k0 >= nk).
    if (k0 >= nk) {
        if (w == 0 && lane < 8) {
            a.dots[(at + (size_t) lane) * 2u + 0u] = -3.4e38f;
            a.dots[(at + (size_t) lane) * 2u + 1u] = 0.0f;
        }
        return;
    }

    // Load 8 Q heads (rows 0..7 = hi, rows 8..15 = residual lo) with dynamic power-of-2 scaling.
    const int q_head = g * 8 + (r & 7);
    const float * q_ptr = (const float *) (a.Q + (size_t) t * a.nb_q1 + (size_t) q_head * a.nb_q2) + d0;
    float big = 0.0f;
#pragma unroll
    for (int s = 0; s < FA_S; ++s) {
#pragma unroll
        for (int j = 0; j < FA_OP; ++j) {
            big = fmaxf(big, fabsf(q_ptr[s * 16 + fa_col(h16, j)]));
        }
    }
#if defined(RDNA4)
    big = fmaxf(big, fa_shfl_xor_f32(big, 16));
#endif
    const int ex2 = (int) ((__float_as_uint(big) >> 23) & 255u) - 126;
    int e = (big > 0.0f) ? (15 - ex2) : 0;
    e = max(-100, min(100, e));
    const float up   = fa_two_pow(e);
    const float down = fa_two_pow(-e) * a.scale;

    fa_vfrag qo[FA_S];
#pragma unroll
    for (int s = 0; s < FA_S; ++s) {
#pragma unroll
        for (int j = 0; j < FA_OP; ++j) {
            const float    v  = q_ptr[s * 16 + fa_col(h16, j)] * up;
            const _Float16 hi = (_Float16) v;
            qo[s][j] = (r < 8) ? hi : (_Float16) (v - (float) hi);
        }
    }

    const fa_v8f zero8 = (fa_v8f) 0.0f;
    fa_v8f acc[FA_S];
#pragma unroll
    for (int s = 0; s < FA_S; ++s) {
        acc[s] = zero8;
    }

    float m   = -3.4e38f;
    float sum = 0.0f;

    const char * K_head   = a.K + (size_t) kvh * a.nb_k2;
    const char * V_head   = a.V + (size_t) kvh * a.nb_v2;

    const int v_r0   = tid >> 4;        // 0..3
    const int v_col8 = (tid & 15) * 8;  // 0, 8, ..., 120

    int st = 0;
    for (int i0 = k0; i0 < nk; i0 += 16) {
        const float mv_r = __half2float(mask_row[i0 + r]);
        const bool  ok_r = (mv_r > -1e30f);
        if (__ballot(ok_r) == 0ULL) {
            continue;
        }
        if (st > 0) {
            ggml_cuda_lds_barrier();
        }
        ++st;
        if (tid < 16) {
            sMask[tid] = ok_r ? mv_r : -3.4e38f;
        }

        // Load K[i0 + r, d0..d0+63] into registers (zeroed if key r is masked to avoid NaN in uninitialized KV).
        fa_vfrag ko[FA_S];
        if (ok_r) {
            const _Float16 * kr = (const _Float16 *) (K_head + (size_t) (i0 + r) * a.nb_k1) + d0;
#pragma unroll
            for (int s = 0; s < FA_S; ++s) {
                ko[s] = fa_load_frag(kr + s * 16, h16);
            }
        } else {
#pragma unroll
            for (int s = 0; s < FA_S; ++s) {
                ko[s] = (fa_vfrag) (_Float16) 0.0f;
            }
        }

        // Issue coalesced V loads in parallel with Q*K WMMA.
        fa_u4 v_reg[4];
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int row = v_r0 + rr * 4;
            if (__half2float(mask_row[i0 + row]) > -1e30f) {
                const _Float16 * vr = (const _Float16 *) (V_head + (size_t) (i0 + row) * a.nb_v1) + v_col8;
                v_reg[rr] = *(const fa_u4 *) vr;
            } else {
                v_reg[rr] = fa_u4{ 0u, 0u, 0u, 0u };
            }
        }

        // Compute Q * K^T (16 keys x 8 heads hi/lo).
        fa_v8f sc = zero8;
#pragma unroll
        for (int s = 0; s < FA_S; ++s) {
            sc = fa_wmma_f16(ko[s], qo[s], sc);
        }

        // Store partial QK scores and V tile to LDS.
        float * mine = sEx[w][lane];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            mine[i] = sc[i] * down;
        }
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            *(fa_u4 *) &sV[v_r0 + rr * 4][v_col8] = v_reg[rr];
        }
        ggml_cuda_lds_barrier();

        // Combine wave 0 + wave 1 and hi + lo (lane ^ 8), apply mask, online softmax.
        float sv[8];
        float mx = -3.4e38f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float hsum = sEx[0][lane][i] + sEx[1][lane][i];
            const float full = hsum + fa_shfl_xor_f32(hsum, 8);
            const float mk   = sMask[fa_row(h16, i)];
            sv[i] = (mk > -1e30f) ? (full + mk) : -3.4e38f;
            mx = fmaxf(mx, sv[i]);
        }
        mx = fmaxf(mx, fa_shfl_xor_f32(mx, 16));

        const float mn    = fmaxf(m, mx);
        const float alpha = (m > -1e30f) ? expf(m - mn) : 0.0f;
        float ps = 0.0f;
        _Float16 pv[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float p = (sv[i] > -1e30f) ? expf(sv[i] - mn) : 0.0f;
            ps += p;
            const float    vp = p * 16384.0f;
            const _Float16 hi = (_Float16) vp;
            pv[i] = (r < 8) ? hi : (_Float16) (vp - (float) hi);
        }
        ps += fa_shfl_xor_f32(ps, 16);
        sum = sum * alpha + ps;
        m   = mn;

        fa_vfrag po;
#if defined(RDNA4)
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            po[j] = pv[j];
        }
#else
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t p_u = (uint32_t) __builtin_bit_cast(uint16_t, pv[i]);
            const _Float16 oth = __builtin_bit_cast(_Float16, (uint16_t) __shfl_xor(p_u, 16, 32));
            po[2 * i + 0] = h16 ? oth : pv[i];
            po[2 * i + 1] = h16 ? pv[i] : oth;
        }
#endif

        float al[8];
        bool all_one = true;
#pragma unroll
        for (int h = 0; h < 8; ++h) {
            al[h] = __uint_as_float(__shfl(__float_as_uint(alpha), h, 32));
            all_one = all_one && (al[h] == 1.0f);
        }
        if (!all_one) {
#pragma unroll
            for (int s2 = 0; s2 < FA_S; ++s2) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
#if defined(RDNA4)
                    acc[s2][i] *= al[i];
#else
                    acc[s2][i] *= al[2 * (i & 3) + h16];
#endif
                }
            }
        }

        // Read transposed V slices from sV and accumulate P * V via WMMA.
#pragma unroll
        for (int s2 = 0; s2 < FA_S; ++s2) {
            const int d = d0 + s2 * 16 + r;
            fa_vfrag vo;
#pragma unroll
            for (int j = 0; j < FA_OP; ++j) {
                vo[j] = sV[fa_col(h16, j)][d];
            }
            acc[s2] = fa_wmma_f16(po, vo, acc[s2]);
        }
    }

    if (w == 0 && lane < 8) {
        a.dots[(at + (size_t) lane) * 2u + 0u] = m;
        a.dots[(at + (size_t) lane) * 2u + 1u] = sum;
    }
#pragma unroll
    for (int s2 = 0; s2 < FA_S; ++s2) {
        const int d = d0 + s2 * 16 + r;
#if defined(RDNA4)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float o = acc[s2][i] + fa_shfl_xor_f32(acc[s2][i], 16);
            if (h16 == 0) {
                a.part[(at + (size_t) i) * (size_t) HD + (size_t) d] = o;
            }
        }
#else
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            a.part[(at + (size_t) (2 * i + h16)) * (size_t) HD + (size_t) d] = acc[s2][i] + acc[s2][i + 4];
        }
#endif
    }
}

static __global__ void __launch_bounds__(128)
k_fattn_rdna_f16_reduce(
        const float * __restrict__ part,
        const float * __restrict__ dots,
        const float * __restrict__ gate,
        float * __restrict__ out,
        const int H, const int n_splits,
        const size_t gate_nb_t, const size_t out_nb_t) {
    constexpr int HD = 128;
    const int h = (int) blockIdx.x;
    const int t = (int) blockIdx.y;
    const int d = threadIdx.x;
    const size_t base = (size_t) t * (size_t) n_splits * (size_t) H + (size_t) h;

    float mx = -3.4e38f;
    for (int s = 0; s < n_splits; ++s) {
        mx = fmaxf(mx, dots[(base + (size_t) s * (size_t) H) * 2u]);
    }
    float sum = 0.0f;
    float o   = 0.0f;
    if (mx > -1e30f) {
        for (int s = 0; s < n_splits; ++s) {
            const size_t idx = base + (size_t) s * (size_t) H;
            const float ms   = dots[idx * 2u + 0u];
            if (ms > -1e30f) {
                const float w = expf(ms - mx);
                sum += w * dots[idx * 2u + 1u];
                o   += w * part[idx * (size_t) HD + (size_t) d];
            }
        }
    }
    float res = (sum > 0.0f) ? (o * (1.0f / 16384.0f) / sum) : 0.0f;
    if (gate) {
        const float gv = gate[(size_t) t * gate_nb_t + (size_t) h * (size_t) HD + (size_t) d];
        res *= 1.0f / (1.0f + expf(-gv));
    }
    out[(size_t) t * out_nb_t + (size_t) h * (size_t) HD + (size_t) d] = res;
}

static bool fattn_rdna_gqa16_env_enabled() {
    static const bool on = []() {
        const char * e = getenv("GGML_CUDA_FATTN_RDNA_GQA16");
        return !(e && *e && atoi(e) == 0);
    }();
    return on;
}

} // namespace
#endif // defined(GGML_USE_HIP)

static bool ggml_cuda_fattn_rdna_gqa16_applies_impl(const int cc, const ggml_tensor * dst) {
#if defined(GGML_USE_HIP)
    if (!fattn_rdna_gqa16_env_enabled()) {
        return false;
    }
    if (!(GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc))) {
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
    if (Q->type != GGML_TYPE_F32 || K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16 || mask->type != GGML_TYPE_F16) {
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
    const int64_t T    = Q->ne[1];
    const int64_t H    = Q->ne[2];
    const int64_t H_kv = K->ne[2];
    const int64_t n_kv = K->ne[1];
    if (T < 1 || T > 16 || H < 8 || (H % 8) != 0 || H_kv < 1 || (H % H_kv) != 0) {
        return false;
    }
    const int64_t gqa_ratio = H / H_kv;
    if (gqa_ratio < 8 || (gqa_ratio % 8) != 0) {
        return false;
    }
    if (n_kv <= 0 || (n_kv % 16) != 0 || V->ne[1] != n_kv || mask->ne[0] < n_kv || mask->ne[1] < T) {
        return false;
    }
    static const int max_kv_cap = []() {
        const char * e = getenv("GGML_CUDA_FATTN_RDNA_GQA16_MAX_KV");
        return (e && *e) ? atoi(e) : 3584;
    }();
    // Per-token WG kernel excels for all SWA-1024 rings (allocated at n_swa + ubatch <= 3584 at any context)
    // and full-attn up to ~3.5k; beyond that, multi-token tile MMA shares K/V across 8 tokens with less HBM traffic.
    if (max_kv_cap > 0 && n_kv > max_kv_cap) {
        return false;
    }
    if (Q->nb[0] != sizeof(float) || K->nb[0] != sizeof(half) || V->nb[0] != sizeof(half) || mask->nb[0] != sizeof(half)) {
        return false;
    }
    if ((K->nb[1] % 16) != 0 || (V->nb[1] % 16) != 0 || ((uintptr_t) K->data % 16) != 0 || ((uintptr_t) V->data % 16) != 0 ||
            ((uintptr_t) mask->data % 16) != 0 || (mask->nb[1] % 16) != 0) {
        return false;
    }
    if (dst->ne[0] != 128 || dst->ne[1] != H || dst->ne[2] != T || dst->ne[3] != 1 ||
            dst->nb[0] != sizeof(float) || dst->nb[1] != 128u * sizeof(float) || (dst->nb[2] % sizeof(float)) != 0) {
        return false;
    }
    return true;
#else
    GGML_UNUSED_VARS(cc, dst);
    return false;
#endif
}

static void ggml_cuda_fattn_rdna_gqa16_launch_impl(
        ggml_backend_cuda_context & ctx, const ggml_tensor * fa,
        const ggml_tensor * gate_opt, ggml_tensor * out) {
#if defined(GGML_USE_HIP)
    const ggml_tensor * Q    = fa->src[0];
    const ggml_tensor * K    = fa->src[1];
    const ggml_tensor * V    = fa->src[2];
    const ggml_tensor * mask = fa->src[3];

    const int T    = (int) Q->ne[1];
    const int H    = (int) Q->ne[2];
    const int H_kv = (int) K->ne[2];
    const int n_kv = (int) K->ne[1];
    float scale = 1.0f;
    memcpy(&scale, fa->op_params, sizeof(float));

    // Choose split-KV count so grid=(H/8 * n_splits, T) keeps all CUs busy while keeping span >= 16 keys.
    int n_splits = 8;
    if (T <= 2) {
        n_splits = 16;
    } else if (T <= 4) {
        n_splits = 12;
    }
    const int max_splits = std::max(1, n_kv / 16);
    n_splits = std::min(n_splits, max_splits);

    const size_t n_part = (size_t) T * (size_t) n_splits * (size_t) H * 128u;
    const size_t n_dots = (size_t) T * (size_t) n_splits * (size_t) H * 2u;
    ggml_cuda_pool_alloc<float> scratch(ctx.pool(), n_part + n_dots);
    float * d_part = scratch.get();
    float * d_dots = d_part + n_part;

    fattn_rdna_gqa16_args args{};
    args.Q                  = (const char *) Q->data;
    args.K                  = (const char *) K->data;
    args.V                  = (const char *) V->data;
    args.mask               = (const char *) mask->data;
    args.part               = d_part;
    args.dots               = d_dots;
    args.nb_q1              = Q->nb[1];
    args.nb_q2              = Q->nb[2];
    args.nb_k1              = K->nb[1];
    args.nb_k2              = K->nb[2];
    args.nb_v1              = V->nb[1];
    args.nb_v2              = V->nb[2];
    args.nb_m1              = mask->nb[1];
    args.T                  = T;
    args.n_kv               = n_kv;
    args.H                  = H;
    args.gqa_groups_per_kvh = (H / H_kv) / 8;
    args.n_splits           = n_splits;
    args.scale              = scale;

    cudaStream_t stream = ctx.stream();
    const dim3 grid_fa((unsigned) ((H / 8) * n_splits), (unsigned) T);
    k_fattn_rdna_f16_gqa16<<<grid_fa, 64, 0, stream>>>(args);

    const size_t gate_nb_t = gate_opt ? (gate_opt->nb[1] / sizeof(float)) : 0u;
    const size_t out_nb_t  = (out == fa) ? (fa->nb[2] / sizeof(float)) : (out->nb[1] / sizeof(float));
    const dim3 grid_red((unsigned) H, (unsigned) T);
    k_fattn_rdna_f16_reduce<<<grid_red, 128, 0, stream>>>(
        d_part, d_dots, gate_opt ? (const float *) gate_opt->data : nullptr,
        (float *) out->data, H, n_splits, gate_nb_t, out_nb_t);
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED_VARS(ctx, fa, gate_opt, out);
#endif
}
