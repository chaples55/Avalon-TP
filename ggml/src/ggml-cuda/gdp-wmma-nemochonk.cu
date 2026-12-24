#include "gdp-wmma-nemochonk.cuh"
#include "../ggml-dev-config.h"

#include <algorithm>
#include <cstdlib>

// Chunked RDNA3 (gfx11xx) & RDNA4 (gfx12xx) dual-FP16 WMMA prefill for NemoChonk's
// rectangular rank-3 Householder Gated Delta Product:
//   S_k = 128, S_v = 64, R = 3 Householder steps per token.
//   Each chunk processes C = 16 tokens = M = 48 Householder steps (3 WMMA 16x16 tiles).
//
// Within a chunk (token t = 0..15, Householder step p = 3*t + u in 0..47):
//   G_tok[t] = sum_{tau=0..t} g_{t0+tau},  G[p] = G_tok[p / 3]
//   A[p, j]  = beta_p * exp(G[p] - G[j]) * (k_p . k_j)   for 0 <= j < p < 48, else 0
//   T_b      = (I + A)^-1 diag(beta)                     (48x48 lower triangular, FP32 solve)
//   T_dec[p, j] = exp(G_last - G[p]) * T_b[p, j]         (stored as dual-FP16 hi/lo * GT)
//   PT[t, j]    = sum_{i=j}^{3t+2} P[t, i] * T_b[i, j]   (stored as dual-FP16 hi/lo * GP)
//   Y[p, :]     = V[p, :] - exp(G[p]) * (K S0)[p, :]     (48x64, scaled by GS)
//   O           = scale * (exp(G_tok) * (Q S0) + PT Y)   (16x64)
//   S           = exp(G_last) * S0 + K^T (T_dec Y)       (128x64)
//
// Dual-FP16 (hi, lo) Dekker splitting of S, Y, T_dec, PT, and D delivers ~22-bit FP32 accuracy
// across long prompts while keeping 4-wave cooperative scan under 32 KiB LDS (2 WGs/WGP).
//
// Controls: GGML_CUDA_GDP_WMMA=0 disables (falls back to scalar FP32 Householder kernel).
//           GGML_CUDA_GDP_WMMA_MIN_T=N overrides the minimum token count (default 32).

#if defined(GGML_USE_HIP)
#if defined(RDNA3) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx11_generic__) || defined(__GFX11__)
#define GDP_WMMA_DEVICE 1
#elif defined(RDNA4) || defined(__gfx1200__) || defined(__gfx1201__) || defined(__gfx12_generic__) || defined(__GFX12__)
#define GDP_WMMA_DEVICE 1
#define GDP_WMMA_GFX12  1
#endif
#endif

namespace {

constexpr int GDP_SK = 128;              // key head dimension (8 WMMA tiles, 2 per wave in 4-wave scan)
constexpr int GDP_SV = 64;               // value head dimension (4 WMMA tiles)
constexpr int GDP_R  = 3;                // Householder reflections per token
constexpr int GDP_CK = 16;               // tokens per chunk (1 WMMA tile)
constexpr int GDP_M  = GDP_CK * GDP_R;   // 48 Householder steps per chunk (3 WMMA tiles)
constexpr int GDP_KP = GDP_SK + 8;       // 136 halves (272 B, 16-byte aligned, bank-friendly)

// Power-of-two scaling constants keep both (hi, lo) FP16 halves inside normal FP16 range.
constexpr float GDP_GS = 64.0f;          // S and Y scaling
constexpr float GDP_GT = 32.0f;          // T_dec scaling
constexpr float GDP_GP = 256.0f;         // PT scaling

// Per (chunk, head) scratch:
//   6 lower-tri tiles of T_dec: (0,0),(1,0),(1,1),(2,0),(2,1),(2,2) -> tiles 0..5
//   3 tiles of PT:              (0),(1),(2)                         -> tiles 6..8
// Dual-FP16: 256 hi + 256 lo = 512 halves/tile (4608 halves = 9 KiB per chunk,head).
// Single-FP16: 256 halves/tile (2304 halves = 4.5 KiB per chunk,head).
constexpr int GDP_N_TILES        = 9;
constexpr int GDP_TILE_H_DUAL    = 512;
constexpr int GDP_TILE_H_SINGLE  = 256;
constexpr int GDP_TP_HALVES_DUAL = GDP_N_TILES * GDP_TILE_H_DUAL;   // 4608 halves
constexpr int GDP_TP_HALVES_SGL  = GDP_N_TILES * GDP_TILE_H_SINGLE; // 2304 halves

static inline bool gdp_wmma_dual_enabled() {
    GGML_DEV_ENV_BOOL(dual, "GGML_CUDA_GDP_WMMA_DUAL", false);
    return dual;
}

#ifdef GGML_USE_HIP

typedef _Float16 gdp_h16 __attribute__((ext_vector_type(16)));
typedef _Float16 gdp_h8  __attribute__((ext_vector_type(8)));
typedef _Float16 gdp_h2  __attribute__((ext_vector_type(2)));
typedef float    gdp_f8  __attribute__((ext_vector_type(8)));
typedef float    gdp_f4  __attribute__((ext_vector_type(4)));

#if defined(GDP_WMMA_GFX12)
using gdp_frag = gdp_h8;
#else
using gdp_frag = gdp_h16;
#endif

static __device__ __forceinline__ int gdp_row(int v, int hi) {
#if defined(GDP_WMMA_GFX12)
    return 8 * hi + v;
#else
    return 2 * v + hi;
#endif
}

static __device__ __forceinline__ gdp_f8 gdp_mma(gdp_frag a, gdp_frag b, gdp_f8 c) {
#if defined(GDP_WMMA_GFX12)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#elif defined(GDP_WMMA_DEVICE)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    (void) a; (void) b;
    __builtin_trap();
    return c;
#endif
}

struct gdp_sel_t { unsigned even, odd; };

static __device__ __forceinline__ gdp_sel_t gdp_sel(int hi) {
    return hi ? gdp_sel_t{0x01000504u, 0x03020706u} : gdp_sel_t{0x05040100u, 0x07060302u};
}

static __device__ __forceinline__ gdp_frag gdp_h8_to_b(gdp_h8 hv, gdp_sel_t ps) {
#if defined(GDP_WMMA_GFX12)
    (void) ps;
    return hv;
#else
    unsigned wd[8];
#pragma unroll
    for (int m = 0; m < 4; ++m) {
        const gdp_h2 p = {hv[2 * m], hv[2 * m + 1]};
        const unsigned own = __builtin_bit_cast(unsigned, p);
#ifdef GDP_WMMA_DEVICE
        const unsigned other = __builtin_amdgcn_permlanex16(own, own, 0x76543210u, 0xfedcba98u, false, false);
#else
        const unsigned other = own;
#endif
        wd[2 * m]     = __builtin_amdgcn_perm(other, own, ps.even);
        wd[2 * m + 1] = __builtin_amdgcn_perm(other, own, ps.odd);
    }
    return __builtin_bit_cast(gdp_h16, wd);
#endif
}

static __device__ __forceinline__ gdp_frag gdp_acc_to_b(gdp_f8 x, gdp_sel_t ps) {
    gdp_h8 fh;
#pragma unroll
    for (int v = 0; v < 8; ++v) {
        fh[v] = (_Float16) x[v];
    }
    return gdp_h8_to_b(fh, ps);
}

static __device__ __forceinline__ void gdp_acc_to_b_split(gdp_f8 x, gdp_sel_t ps, gdp_frag & b_hi, gdp_frag & b_lo) {
    gdp_h8 fh, fl;
#pragma unroll
    for (int v = 0; v < 8; ++v) {
        const _Float16 h = (_Float16) x[v];
        fh[v] = h;
        fl[v] = (_Float16) (x[v] - (float) h);
    }
    b_hi = gdp_h8_to_b(fh, ps);
    b_lo = gdp_h8_to_b(fl, ps);
}

static __device__ __forceinline__ gdp_frag gdp_ld(const _Float16 * p, int hi) {
#if defined(GDP_WMMA_GFX12)
    const uint4 a = *reinterpret_cast<const uint4 *>(p + 8 * hi);
    return __builtin_bit_cast(gdp_h8, a);
#else
    (void) hi;
    const uint4 a = *reinterpret_cast<const uint4 *>(p);
    const uint4 b = *reinterpret_cast<const uint4 *>(p + 8);
    const uint4 ab[2] = {a, b};
    return __builtin_bit_cast(gdp_h16, ab);
#endif
}

static __device__ __forceinline__ gdp_frag gdp_ldT(const _Float16 * src, int pitch, int col_base, int row_base, int lo, int hi) {
#if defined(GDP_WMMA_GFX12)
    gdp_h8 r;
#pragma unroll
    for (int e = 0; e < 8; ++e) {
        r[e] = src[(row_base + 8 * hi + e) * pitch + col_base + lo];
    }
    return r;
#else
    (void) hi;
    gdp_h16 r;
#pragma unroll
    for (int e = 0; e < 16; ++e) {
        r[e] = src[(row_base + e) * pitch + col_base + lo];
    }
    return r;
#endif
}

static __device__ __forceinline__ void gdp_lds_wait() {
#if defined(GDP_WMMA_GFX12)
    __asm__ volatile("s_wait_dscnt 0x0" ::: "memory");
#elif defined(GDP_WMMA_DEVICE)
    __asm__ volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
#endif
}

static __device__ __forceinline__ void gdp_lds_barrier() {
    ggml_lds_barrier();
}

// Prep kernel: 1 block per (head h, chunk ch), 4 waves (128 threads).
// Computes A (48x48 lower-tri) and P (16x48) via WMMA, solves T_b = (I + A)^-1 diag(beta) in FP32
// inside LDS (zero VGPR/scratch spills via union over sk+sq), and writes T_dec (6 tiles) and PT (3 tiles).
template <bool DUAL>
__global__ void __launch_bounds__(128) gdp_wmma_prep_kernel(
        const ggml_cuda_gdp_wmma_args a, _Float16 * __restrict__ tp) {
    __shared__ __attribute__((aligned(16))) union {
        struct {
            _Float16 sk[GDP_M * GDP_KP];
            _Float16 sq[GDP_CK * GDP_KP];
        } kq;
        float sT[GDP_M][GDP_M]; // 9,216 B, reuses dead sk+sq (17,408 B); bank-conflict-free for sT[tid+k][tid]
    } u;
    __shared__ float sA[GDP_M][GDP_M];
    __shared__ float sP[GDP_CK][GDP_M];
    __shared__ float sg[GDP_CK];
    __shared__ float s_exp_gl[GDP_CK];
    __shared__ float sb[GDP_M];

    _Float16 * const sk = u.kq.sk;
    _Float16 * const sq = u.kq.sq;

    const int h   = blockIdx.x;
    const int ch  = blockIdx.y;
    const int tid = threadIdx.x;
    const int w   = tid >> 5;
    const int l   = tid & 31;
    const int lo  = l & 15;
    const int hi  = l >> 4;

    const int64_t H          = a.H;
    const int64_t t0         = (int64_t) ch * GDP_CK;
    const int     rows       = (int) min((int64_t) GDP_CK, a.n_tokens - t0);
    const int     live_steps = rows * GDP_R;

    // 1. Stage K (48 x 128) and Q (16 x 128) into LDS as FP16.
#pragma unroll
    for (int u_k = 0; u_k < 6; ++u_k) {
        const int idx = tid + 128 * u_k;
        const int p   = idx >> 4;
        const int c   = (idx & 15) * 8;
        const int t   = (unsigned) p / 3u;
        const int r_u = p - 3 * t;
        if (t < rows) {
            const float * kp = a.k + (t0 + t) * a.sk2 + (r_u * H + h) * a.sk1 + c;
            const gdp_f4 x0 = *reinterpret_cast<const gdp_f4 *>(kp);
            const gdp_f4 x1 = *reinterpret_cast<const gdp_f4 *>(kp + 4);
            gdp_h8 hv;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                hv[i]     = (_Float16) x0[i];
                hv[i + 4] = (_Float16) x1[i];
            }
            *reinterpret_cast<uint4 *>(&sk[p * GDP_KP + c]) = __builtin_bit_cast(uint4, hv);
        } else {
            *reinterpret_cast<uint4 *>(&sk[p * GDP_KP + c]) = make_uint4(0, 0, 0, 0);
        }
    }
#pragma unroll
    for (int u_q = 0; u_q < 2; ++u_q) {
        const int idx = tid + 128 * u_q;
        const int t   = idx >> 4;
        const int c   = (idx & 15) * 8;
        if (t < rows) {
            const float * qp = a.q + (t0 + t) * a.sq2 + h * a.sq1 + c;
            const gdp_f4 x0 = *reinterpret_cast<const gdp_f4 *>(qp);
            const gdp_f4 x1 = *reinterpret_cast<const gdp_f4 *>(qp + 4);
            gdp_h8 hv;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                hv[i]     = (_Float16) x0[i];
                hv[i + 4] = (_Float16) x1[i];
            }
            *reinterpret_cast<uint4 *>(&sq[t * GDP_KP + c]) = __builtin_bit_cast(uint4, hv);
        } else {
            *reinterpret_cast<uint4 *>(&sq[t * GDP_KP + c]) = make_uint4(0, 0, 0, 0);
        }
    }
    if (tid < GDP_CK) {
        float g = tid < rows ? a.g[(t0 + tid) * a.sg2 + h * a.sg1] : 0.0f;
#pragma unroll
        for (int o = 1; o < GDP_CK; o <<= 1) {
            const float uv = __shfl_up(g, o, GDP_CK);
            if (tid >= o) {
                g += uv;
            }
        }
        sg[tid] = g;
        const float gl = __shfl(g, GDP_CK - 1, GDP_CK);
        s_exp_gl[tid] = __expf(gl - g) * GDP_GT;
    }
    if (tid < GDP_M) {
        const int t   = (unsigned) tid / 3u;
        const int r_u = tid - 3 * t;
        sb[tid] = t < rows ? a.beta[(t0 + t) * a.sb2 + (r_u * H + h) * a.sb1] : 0.0f;
    }
    gdp_lds_barrier();

    // 2. Compute the 6 lower-triangle 16x16 tiles of K K^T -> sA (FP32).
    static constexpr int tile_mt[6] = { 0, 1, 1, 2, 2, 2 };
    static constexpr int tile_nt[6] = { 0, 0, 1, 0, 1, 2 };
    for (int ti = w; ti < 6; ti += 4) {
        const int mt = tile_mt[ti];
        const int nt = tile_nt[ti];
        gdp_f8 kk = {};
#pragma unroll
        for (int s = 0; s < GDP_SK / 16; ++s) {
            kk = gdp_mma(gdp_ld(sk + (mt * 16 + lo) * GDP_KP + 16 * s, hi),
                         gdp_ld(sk + (nt * 16 + lo) * GDP_KP + 16 * s, hi), kk);
        }
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int r    = gdp_row(v, hi);
            const int p    = mt * 16 + r;
            const int j    = nt * 16 + lo;
            const bool live = (j < p) && (p < live_steps);
            sA[p][j] = live ? sb[p] * __expf(sg[(unsigned) p / 3u] - sg[(unsigned) j / 3u]) * kk[v] : 0.0f;
        }
    }

    // 3. Compute the 3 tiles of Q K^T -> sP (16 x 48 FP32).
    if (w < 3) {
        gdp_f8 qk = {};
#pragma unroll
        for (int s = 0; s < GDP_SK / 16; ++s) {
            qk = gdp_mma(gdp_ld(sq + lo * GDP_KP + 16 * s, hi),
                         gdp_ld(sk + (w * 16 + lo) * GDP_KP + 16 * s, hi), qk);
        }
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int t = gdp_row(v, hi);
            const int j = w * 16 + lo;
            const bool live = (t < rows) && (j <= 3 * t + 2);
            sP[t][j] = live ? __expf(sg[t] - sg[(unsigned) j / 3u]) * qk[v] : 0.0f;
        }
    }
    gdp_lds_barrier();

    // 4. Exact FP32 triangular solve for all 48 columns of T_b = (I + A)^-1 diag(beta)
    //    and PT = P @ T_b using LDS sT[48][48] (zero scratch spills).
    constexpr int TILE_H    = DUAL ? GDP_TILE_H_DUAL : GDP_TILE_H_SINGLE;
    constexpr int TP_HALVES = DUAL ? GDP_TP_HALVES_DUAL : GDP_TP_HALVES_SGL;
    _Float16 * const out_base = tp + ((int64_t) ch * H + h) * TP_HALVES;
    if (tid < GDP_M) {
        const int col_q = tid >> 4;
        const int col_c = tid & 15;
        const int m_beg = col_q << 4;
        for (int m = m_beg; m < GDP_M; ++m) {
            float val = (m == tid) ? sb[tid] : 0.0f;
            if (m > tid) {
                float acc = 0.0f;
                for (int i = tid; i < m; ++i) {
                    acc = fmaf(sA[m][i], u.sT[i][tid], acc);
                }
                val = -acc;
            }
            u.sT[m][tid] = val;
            const int row_p    = m >> 4;
            const int tile_idx = row_p * (row_p + 1) / 2 + col_q;
            _Float16 * o       = out_base + tile_idx * TILE_H + (m & 15) * 16 + col_c;
            const float y      = val * s_exp_gl[(unsigned) m / 3u];
            if constexpr (DUAL) {
                const _Float16 hi_v = (_Float16) y;
                o[0]   = hi_v;
                o[256] = (_Float16) (y - (float) hi_v);
            } else {
                o[0] = (_Float16) y;
            }
        }
        const int t_beg = (unsigned) tid / 3u;
#pragma unroll
        for (int t = 0; t < GDP_CK; ++t) {
            float sum = 0.0f;
            if (t >= t_beg) {
                const int lim = 3 * t + 3;
                for (int i = tid; i < lim; ++i) {
                    sum = fmaf(sP[t][i], u.sT[i][tid], sum);
                }
            }
            const float y = sum * GDP_GP;
            _Float16 * o  = out_base + (6 + col_q) * TILE_H + t * 16 + col_c;
            if constexpr (DUAL) {
                const _Float16 hi_v = (_Float16) y;
                o[0]   = hi_v;
                o[256] = (_Float16) (y - (float) hi_v);
            } else {
                o[0] = (_Float16) y;
            }
        }
    }
}

// 4-wave (128-thread) cooperative WMMA scan kernel (single-FP16 or dual-FP16 tiles, FP32 state S):
//   Grid: (H, 4, 1) -> 96 blocks x 4 waves = 384 waves for H=24.
//   Each wave w in 0..3 owns 32 of the 128 key columns (2 WMMA state tiles s[0], s[1] -> 16 VGPRs).
//   Total LDS = ~30.5 KiB (<= 32 KiB -> 2 WGs/WGP = 8 waves/WGP on RDNA3/4).
constexpr int GDP_WKP = 36; // 32 halves + 4 pad (72 B, bank-friendly) per wave's K slice

template <bool DUAL>
__global__ void __launch_bounds__(128, 2) gdp_wmma_scan_kernel(
        const ggml_cuda_gdp_wmma_args a, const _Float16 * __restrict__ tp) {
    __shared__ __attribute__((aligned(16))) _Float16 sk[4][GDP_M * GDP_WKP]; // 13,824 B
    __shared__ __attribute__((aligned(16))) union {
        float    ex[4][4][32][8]; // [wave][k0,k1,k2,q][lane][v] = 16,384 B
        _Float16 ds[3][2][16][16]; // [tile 0..2][hi,lo][col_lo][row_k] = 3,072 B
    } u;
    __shared__ float s_eg[GDP_CK];

    const int h   = blockIdx.x;
    const int vt  = blockIdx.y;
    const int tid = threadIdx.x;
    const int w   = tid >> 5;
    const int l   = tid & 31;
    const int lo  = l & 15;
    const int hi  = l >> 4;
    const int col = vt * 16 + lo;
    const gdp_sel_t ps = gdp_sel(hi);

    const int64_t H = a.H;
    const int64_t T = a.n_tokens;
    const float out_scale = a.scale * (1.0f / (GDP_GS * GDP_GP));

    // Load wave w's 32 key rows of initial state S[128 x 16] into 2 WMMA tiles (scaled by GS).
    const int64_t state_in_off = (a.state_ids ? (int64_t) a.state_ids[0] * a.state_row_stride : 0) + (int64_t) h * GDP_SK * GDP_SV;
    const float * s_in = a.curr_state + state_in_off + col * GDP_SK + w * 32;
    gdp_f8 s[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            s[j][v] = s_in[16 * j + gdp_row(v, hi)] * GDP_GS;
        }
    }

    _Float16 * const sk_w = sk[w];
    constexpr int TILE_H    = DUAL ? GDP_TILE_H_DUAL : GDP_TILE_H_SINGLE;
    constexpr int TP_HALVES = DUAL ? GDP_TP_HALVES_DUAL : GDP_TP_HALVES_SGL;

    for (int64_t t0 = 0, ch = 0; t0 < T; t0 += GDP_CK, ++ch) {
        const int rows = (int) min((int64_t) GDP_CK, T - t0);

        // 1. Wave w stages its 48 x 32 slice of K into sk_w (6 iterations of 8 rows x 32 cols = 48 rows).
#pragma unroll
        for (int u_k = 0; u_k < 6; ++u_k) {
            const int idx = l + 32 * u_k;       // 0..191 (48 rows * 4 chunks of 8 halves)
            const int p   = idx >> 2;           // 0..47
            const int c   = (idx & 3) * 8;      // 0, 8, 16, 24
            const int t   = (unsigned) p / 3u;
            const int r_u = p - 3 * t;
            if (t < rows) {
                const float * kp = a.k + (t0 + t) * a.sk2 + (r_u * H + h) * a.sk1 + w * 32 + c;
                const gdp_f4 x0 = *reinterpret_cast<const gdp_f4 *>(kp);
                const gdp_f4 x1 = *reinterpret_cast<const gdp_f4 *>(kp + 4);
                gdp_h8 hv;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    hv[i]     = (_Float16) x0[i];
                    hv[i + 4] = (_Float16) x1[i];
                }
                *reinterpret_cast<uint4 *>(&sk_w[p * GDP_WKP + c]) = __builtin_bit_cast(uint4, hv);
            } else {
                *reinterpret_cast<uint4 *>(&sk_w[p * GDP_WKP + c]) = make_uint4(0, 0, 0, 0);
            }
        }

        // Load wave w's 16 x 32 slice of Q directly into registers (0 LDS).
        gdp_frag q0, q1;
        if (lo < rows) {
#if defined(GDP_WMMA_GFX12)
            const float * qp = a.q + (t0 + lo) * a.sq2 + h * a.sq1 + w * 32 + 8 * hi;
            const gdp_f4 a0 = *reinterpret_cast<const gdp_f4 *>(qp + 0);
            const gdp_f4 a1 = *reinterpret_cast<const gdp_f4 *>(qp + 4);
            const gdp_f4 b0 = *reinterpret_cast<const gdp_f4 *>(qp + 16);
            const gdp_f4 b1 = *reinterpret_cast<const gdp_f4 *>(qp + 20);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                q0[i]     = (_Float16) a0[i];
                q0[i + 4] = (_Float16) a1[i];
                q1[i]     = (_Float16) b0[i];
                q1[i + 4] = (_Float16) b1[i];
            }
#else
            const float * qp = a.q + (t0 + lo) * a.sq2 + h * a.sq1 + w * 32;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const gdp_f4 va = *reinterpret_cast<const gdp_f4 *>(qp + 4 * i);
                const gdp_f4 vb = *reinterpret_cast<const gdp_f4 *>(qp + 16 + 4 * i);
                q0[4 * i + 0] = (_Float16) va[0]; q0[4 * i + 1] = (_Float16) va[1];
                q0[4 * i + 2] = (_Float16) va[2]; q0[4 * i + 3] = (_Float16) va[3];
                q1[4 * i + 0] = (_Float16) vb[0]; q1[4 * i + 1] = (_Float16) vb[1];
                q1[4 * i + 2] = (_Float16) vb[2]; q1[4 * i + 3] = (_Float16) vb[3];
            }
#endif
        } else {
            q0 = (gdp_frag) 0.0f;
            q1 = (gdp_frag) 0.0f;
        }

        if (tid < GDP_CK) {
            float g = tid < rows ? a.g[(t0 + tid) * a.sg2 + h * a.sg1] : 0.0f;
#pragma unroll
            for (int o = 1; o < GDP_CK; o <<= 1) {
                const float uv = __shfl_up(g, o, GDP_CK);
                if (tid >= o) {
                    g += uv;
                }
            }
            s_eg[tid] = __expf(g);
        }

        // Wait for wave w's own LDS stores to sk_w (single-wave wait before WMMAs)
        gdp_lds_wait();

        // 2. Partial X = K S0 (48 x 16) and QS = Q S0 (16 x 16) across wave w's 32 key cols.
        gdp_f8 x0 = {}, x1 = {}, x2 = {}, qs = {};
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const gdp_frag k0 = gdp_ld(sk_w + ( 0 + lo) * GDP_WKP + 16 * j, hi);
            const gdp_frag k1 = gdp_ld(sk_w + (16 + lo) * GDP_WKP + 16 * j, hi);
            const gdp_frag k2 = gdp_ld(sk_w + (32 + lo) * GDP_WKP + 16 * j, hi);
            const gdp_frag qj = (j == 0) ? q0 : q1;
            if constexpr (DUAL) {
                gdp_frag sh, sl;
                gdp_acc_to_b_split(s[j], ps, sh, sl);
                x0 = gdp_mma(k0, sh, gdp_mma(k0, sl, x0));
                x1 = gdp_mma(k1, sh, gdp_mma(k1, sl, x1));
                x2 = gdp_mma(k2, sh, gdp_mma(k2, sl, x2));
                qs = gdp_mma(qj, sh, gdp_mma(qj, sl, qs));
            } else {
                const gdp_frag sh = gdp_acc_to_b(s[j], ps);
                x0 = gdp_mma(k0, sh, x0);
                x1 = gdp_mma(k1, sh, x1);
                x2 = gdp_mma(k2, sh, x2);
                qs = gdp_mma(qj, sh, qs);
            }
        }

        *reinterpret_cast<gdp_f8 *>(u.ex[w][0][l]) = x0;
        *reinterpret_cast<gdp_f8 *>(u.ex[w][1][l]) = x1;
        *reinterpret_cast<gdp_f8 *>(u.ex[w][2][l]) = x2;
        *reinterpret_cast<gdp_f8 *>(u.ex[w][3][l]) = qs;
        gdp_lds_barrier();

        // 3. Waves 0, 1, 2 cooperatively compute dd0/dd1, dd2, and O in parallel.
        const _Float16 * const tp_base = tp + ((int64_t) ch * H + h) * TP_HALVES;
        auto load_tile = [&](int idx, int is_lo) -> gdp_frag {
            return gdp_ld(tp_base + idx * TILE_H + is_lo * 256 + lo * 16, hi);
        };

        auto sum4 = [&](int p) -> gdp_f8 {
            return (*reinterpret_cast<const gdp_f8 *>(u.ex[0][p][l]) + *reinterpret_cast<const gdp_f8 *>(u.ex[1][p][l]))
                 + (*reinterpret_cast<const gdp_f8 *>(u.ex[2][p][l]) + *reinterpret_cast<const gdp_f8 *>(u.ex[3][p][l]));
        };

        gdp_f8 dd_a = {}, dd_b = {};
        if (w < 3) {
            gdp_frag yh[3], yl[3];
#pragma unroll
            for (int p = 0; p < 3; ++p) {
                if (w == 0 && p == 2) {
                    break;
                }
                const gdp_f8 xp = sum4(p);
                gdp_f8 yp;
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const int idx_p = p * 16 + gdp_row(v, hi);
                    const int t     = (unsigned) idx_p / 3u;
                    const int r_u   = idx_p - 3 * t;
                    const float vv  = t < rows ? a.v[(t0 + t) * a.sv2 + (r_u * H + h) * a.sv1 + col] : 0.0f;
                    yp[v] = vv * GDP_GS - s_eg[t] * xp[v];
                }
                if constexpr (DUAL) {
                    gdp_acc_to_b_split(yp, ps, yh[p], yl[p]);
                } else {
                    yh[p] = gdp_acc_to_b(yp, ps);
                }
            }

            auto mma_tp = [&](int tile_idx, int p, gdp_f8 acc) -> gdp_f8 {
                const gdp_frag th = load_tile(tile_idx, 0);
                if constexpr (DUAL) {
                    const gdp_frag tl = load_tile(tile_idx, 1);
                    return gdp_mma(th, yh[p], gdp_mma(th, yl[p], gdp_mma(tl, yh[p], acc)));
                } else {
                    return gdp_mma(th, yh[p], acc);
                }
            };

            if (w == 0) {
                dd_a = mma_tp(0, 0, gdp_f8{}) * (1.0f / GDP_GT);
                dd_b = mma_tp(2, 1, mma_tp(1, 0, gdp_f8{})) * (1.0f / GDP_GT);
            } else if (w == 1) {
                dd_a = mma_tp(5, 2, mma_tp(4, 1, mma_tp(3, 0, gdp_f8{}))) * (1.0f / GDP_GT);
            } else {
                const gdp_f8 qs_tot = sum4(3);
                gdp_f8 o;
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    o[v] = s_eg[gdp_row(v, hi)] * GDP_GP * qs_tot[v];
                }
                o = mma_tp(8, 2, mma_tp(7, 1, mma_tp(6, 0, o)));
#pragma unroll
                for (int v = 0; v < 8; ++v) {
                    const int64_t t = t0 + gdp_row(v, hi);
                    if (t < T) {
                        a.dst[(t * H + h) * GDP_SV + col] = o[v] * out_scale;
                    }
                }
            }
        }
        // Barrier before reusing u.ex storage as u.ds!
        gdp_lds_barrier();

        auto store_ds = [&](int slot, gdp_f8 dd) {
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                const int r = gdp_row(v, hi);
                const _Float16 vh = (_Float16) dd[v];
                u.ds[slot][0][lo][r] = vh;
                if constexpr (DUAL) {
                    u.ds[slot][1][lo][r] = (_Float16) (dd[v] - (float) vh);
                }
            }
        };
        if (w == 0) {
            store_ds(0, dd_a);
            store_ds(1, dd_b);
        } else if (w == 1) {
            store_ds(2, dd_a);
        }
        gdp_lds_barrier();

        // 4. All 4 waves update their 2 state tiles S = exp(G_last) * S + K^T @ dd.
        gdp_frag dh[3], dl[3];
#pragma unroll
        for (int p = 0; p < 3; ++p) {
            dh[p] = gdp_ld(u.ds[p][0][lo], hi);
            if constexpr (DUAL) {
                dl[p] = gdp_ld(u.ds[p][1][lo], hi);
            }
        }
        const float eg = s_eg[GDP_CK - 1];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            gdp_f8 upd = {};
#pragma unroll
            for (int p = 0; p < 3; ++p) {
                const gdp_frag kt = gdp_ldT(sk_w, GDP_WKP, 16 * j, 16 * p, lo, hi);
                if constexpr (DUAL) {
                    upd = gdp_mma(kt, dh[p], gdp_mma(kt, dl[p], upd));
                } else {
                    upd = gdp_mma(kt, dh[p], upd);
                }
            }
#pragma unroll
            for (int v = 0; v < 8; ++v) {
                s[j][v] = fmaf(s[j][v], eg, upd[v]);
            }
        }
        gdp_lds_barrier();
    }

    // Store final state S[128 x 16] (column contiguous, unscaled by 1/GS).
    float * s_out = a.state + (int64_t) h * GDP_SK * GDP_SV + col * GDP_SK + w * 32;
    constexpr float inv_gs = 1.0f / GDP_GS;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            s_out[16 * j + gdp_row(v, hi)] = s[j][v] * inv_gs;
        }
    }
}

#endif // GGML_USE_HIP

} // namespace

bool ggml_cuda_gdp_wmma_usable(const ggml_tensor * dst) {
#ifndef GGML_USE_HIP
    (void) dst;
    return false;
#else
    // Live-reloadable via POST /dev/reconfigure. Opt-in (default 0): the register-resident warp-only
    // FP32 Householder kernel (gated_delta_net_householder_cuda) outperforms 2-pass WMMA+LDS on RDNA3
    // and matches on RDNA4 while avoiding scratch traffic and LDS barriers.
    GGML_DEV_ENV_BOOL(enabled, "GGML_CUDA_GDP_WMMA", false);
    GGML_DEV_ENV_INT(min_t_raw, "GGML_CUDA_GDP_WMMA_MIN_T", 32);
    const int min_t = std::max(1, min_t_raw);
    if (!enabled) {
        return false;
    }
    const int dev = ggml_cuda_get_device();
    const int cc  = ggml_cuda_info().devices[dev].cc;
    if (!(GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc))) {
        return false;
    }
    const ggml_tensor * q  = dst->src[0];
    const ggml_tensor * k  = dst->src[1];
    const ggml_tensor * v  = dst->src[2];
    const ggml_tensor * g  = dst->src[3];
    const ggml_tensor * b  = dst->src[4];
    const ggml_tensor * st = dst->src[5];
    const int K    = ggml_get_op_params_i32(dst, 0);
    const int r_hh = ggml_get_op_params_i32(dst, 2);
    const int64_t tail = K > 1 ? (int64_t) K : 0;
    if (r_hh != GDP_R) {
        return false;
    }
    if (q->ne[0] != GDP_SK || v->ne[0] != GDP_SV || v->ne[3] != 1 || v->ne[2] - tail < min_t) {
        return false;
    }
    if (q->ne[1] != st->ne[2] || q->nb[0] != sizeof(float) || k->nb[0] != sizeof(float) ||
        v->nb[0] != sizeof(float) || g->nb[0] != sizeof(float) || b->nb[0] != sizeof(float)) {
        return false;
    }
    // 16-byte alignment required for vectorized float4 loads in prep & scan kernels.
    if ((((uintptr_t) q->data | (uintptr_t) k->data | q->nb[1] | q->nb[2] | k->nb[1] | k->nb[2]) & 15u) != 0) {
        return false;
    }
    return true;
#endif
}

size_t ggml_cuda_gdp_wmma_scratch_size(int64_t n_tokens, int64_t H) {
    const int64_t n_chunks = (n_tokens + GDP_CK - 1) / GDP_CK;
    const int64_t tp_halves = gdp_wmma_dual_enabled() ? GDP_TP_HALVES_DUAL : GDP_TP_HALVES_SGL;
    return (size_t) n_chunks * (size_t) H * (size_t) tp_halves * sizeof(uint16_t);
}

void ggml_cuda_gdp_wmma_launch(const ggml_cuda_gdp_wmma_args & args, cudaStream_t stream) {
#ifdef GGML_USE_HIP
    const bool dual = gdp_wmma_dual_enabled();
    static int logged_mode = -1;
    if (logged_mode != (int) dual) {
        logged_mode = (int) dual;
        fprintf(stderr, "[gdp-wmma] RDNA3/4 %s-FP16 WMMA rank-3 Householder prefill active (S_k=%d, S_v=%d, C=%d, M=%d)\n",
                dual ? "dual" : "single", GDP_SK, GDP_SV, GDP_CK, GDP_M);
    }
    const int64_t n_chunks = (args.n_tokens + GDP_CK - 1) / GDP_CK;
    _Float16 * tp = reinterpret_cast<_Float16 *>(args.scratch);
    if (dual) {
        gdp_wmma_prep_kernel<true><<<dim3((unsigned) args.H, (unsigned) n_chunks, 1), dim3(128, 1, 1), 0, stream>>>(args, tp);
        gdp_wmma_scan_kernel<true><<<dim3((unsigned) args.H, GDP_SV / 16, 1), dim3(128, 1, 1), 0, stream>>>(args, tp);
    } else {
        gdp_wmma_prep_kernel<false><<<dim3((unsigned) args.H, (unsigned) n_chunks, 1), dim3(128, 1, 1), 0, stream>>>(args, tp);
        gdp_wmma_scan_kernel<false><<<dim3((unsigned) args.H, GDP_SV / 16, 1), dim3(128, 1, 1), 0, stream>>>(args, tp);
    }
#else
    (void) args;
    (void) stream;
    GGML_ABORT("ggml_cuda_gdp_wmma_launch called on non-HIP target");
#endif
}
