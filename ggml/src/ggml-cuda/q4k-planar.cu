// In-place 32-row tiled planar Q4_K FP16 WMMA engine for AMD RDNA3 (gfx11xx) and RDNA4 (gfx12xx).
//
// Zero extra VRAM: each 32-row band x 256-column superblock occupies the exact same 32 * 144 = 4,608 bytes
// (36 x 128B cache lines) as standard interleaved Q4_K, repacked in-place using a small <= 32 MiB chunk buffer:
//   - [0 .. 511]          : 32 x uint4 superblock headers (dm[4B] + scales[12B], one per row r = 0..31)
//   - [512 + sb8*512 .. ] : 8 sub-blocks (sb8 = 0..7) of 32 x uint4 nibbles (bit-interleaved so each uint32
//                           decodes 4 packed FP16 pairs via (w >> 4*t) & 0x000F000F | 0x64006400, minus 1024.0h,
//                           then FMA with sub-block (d*sc, -dmin*m)).
//
// Kernels:
//   1. Decode (T = 1..16): 2-wave (64-thread) Wave32 FP16 WMMA with 64-col double-buffered 4.6 KiB LDS sX,
//      pipelined sub-block loads, zero quantize_q8_1 pass, CU-aware deterministic split-K across single,
//      fused SwiGLU (gate+up), and multi-mat (Q+K+V+gate) projections.
//   2. Prefill (T >= 17): 8-wave (256-thread) on-the-fly planar Q4_K -> LDS FP16 WMMA (BM=128, BN=256, BK=64),
//      zero weight scratch memory and zero quantize_q8_1 pass.

#include "q4k-planar.cuh"
#include "common.cuh"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#if defined(GGML_USE_HIP)
#define Q4K_PLANAR_HIP 1
#if defined(RDNA3)
#define Q4K_PLANAR_DEVICE 1
#elif defined(RDNA4)
#define Q4K_PLANAR_DEVICE 1
#define Q4K_PLANAR_GFX12 1
#endif

namespace {

typedef _Float16 v16h __attribute__((ext_vector_type(16)));
typedef _Float16 v8h  __attribute__((ext_vector_type(8)));
typedef _Float16 v2h  __attribute__((ext_vector_type(2)));
typedef float    v8f  __attribute__((ext_vector_type(8)));
#if defined(Q4K_PLANAR_GFX12)
using vfrag = v8h;
#else
using vfrag = v16h;
#endif
struct u4 { uint32_t x, y, z, w; };

constexpr size_t Q4K_TILE_BYTES = 32u * sizeof(block_q4_K); // 4,608 bytes (128B aligned)

static __device__ __forceinline__ v8f wmma_f16(const vfrag a, const vfrag b, const v8f c) {
#if defined(Q4K_PLANAR_GFX12)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#elif defined(Q4K_PLANAR_DEVICE)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    GGML_UNUSED_VARS(a, b);
    return c;
#endif
}

static __device__ __forceinline__ vfrag load_a_frag(const _Float16 * p, const int hi) {
#if defined(Q4K_PLANAR_GFX12)
    return __builtin_bit_cast(v8h, *(const u4 *) (p + 8 * hi));
#else
    GGML_UNUSED(hi);
    struct { u4 a, b; } t{ *(const u4 *) p, *(const u4 *) (p + 8) };
    return __builtin_bit_cast(v16h, t);
#endif
}

static __device__ __forceinline__ uint32_t pack_f16x2(const float a, const float b) {
#if defined(Q4K_PLANAR_GFX12)
    return ggml_cuda_pack_f16x2_rtz(a, b);
#else
    const v2h v = { (_Float16) a, (_Float16) b };
    return __builtin_bit_cast(uint32_t, v);
#endif
}

static __device__ __forceinline__ void unpack_scales_q4k(
        const uint4 meta, float & d, float & dmin,
        uint32_t & sc03, uint32_t & mn03, uint32_t & sc47, uint32_t & mn47) {
    const half2 dm = __builtin_bit_cast(half2, meta.x);
    d    = __half2float(dm.x);
    dmin = __half2float(dm.y);
    const uint32_t s0 = meta.y;
    const uint32_t s1 = meta.z;
    const uint32_t s2 = meta.w;
    sc03 = s0 & 0x3F3F3F3Fu;
    mn03 = s1 & 0x3F3F3F3Fu;
    sc47 = (s2 & 0x0F0F0F0Fu) | ((s0 >> 2) & 0x30303030u);
    mn47 = ((s2 >> 4) & 0x0F0F0F0Fu) | ((s1 >> 2) & 0x30303030u);
}

static __device__ __forceinline__ void get_sb8_sc_nm(
        const int sb8, const float d, const float dmin,
        const uint32_t sc03, const uint32_t mn03, const uint32_t sc47, const uint32_t mn47,
        v2h & sc2, v2h & nm2) {
    const int sh = (sb8 & 3) * 8;
    const uint32_t sc_u = ((sb8 < 4 ? sc03 : sc47) >> sh) & 0xFFu;
    const uint32_t mn_u = ((sb8 < 4 ? mn03 : mn47) >> sh) & 0xFFu;
    const _Float16 sc_h = (_Float16) (d * (float) sc_u);
    const _Float16 nm_h = (_Float16) (-dmin * (float) mn_u);
    sc2 = { sc_h, sc_h };
    nm2 = { nm_h, nm_h };
}

// Decode 8 interleaved 4-bit nibbles in w into 4 packed FP16 pairs:
// Subtract 1024.0h first (exact integer 0..15 in FP16), then FMA with (sc, -m) for full 11-bit precision & zero overflow.
static __device__ __forceinline__ void decode_8_nibbles(
        const uint32_t w, const v2h sc2, const v2h nm2, v2h out[4]) {
    const v2h bias = { (_Float16) -1024.0f, (_Float16) -1024.0f };
    const v2h u0 = __builtin_bit_cast(v2h, (w & 0x000F000Fu) | 0x64006400u);
    const v2h u1 = __builtin_bit_cast(v2h, ((w >> 4) & 0x000F000Fu) | 0x64006400u);
    const v2h u2 = __builtin_bit_cast(v2h, ((w >> 8) & 0x000F000Fu) | 0x64006400u);
    const v2h u3 = __builtin_bit_cast(v2h, ((w >> 12) & 0x000F000Fu) | 0x64006400u);
    out[0] = (u0 + bias) * sc2 + nm2;
    out[1] = (u1 + bias) * sc2 + nm2;
    out[2] = (u2 + bias) * sc2 + nm2;
    out[3] = (u3 + bias) * sc2 + nm2;
}

static __device__ __forceinline__ vfrag decode_b_frag(
        const uint32_t w_lo, const uint32_t w_hi, const v2h sc2, const v2h nm2, const int hi) {
#if defined(Q4K_PLANAR_GFX12)
    v2h h[4];
    decode_8_nibbles(hi ? w_hi : w_lo, sc2, nm2, h);
    return __builtin_bit_cast(v8h, h);
#else
    GGML_UNUSED(hi);
    v2h h[8];
    decode_8_nibbles(w_lo, sc2, nm2, h);
    decode_8_nibbles(w_hi, sc2, nm2, h + 4);
    return __builtin_bit_cast(v16h, h);
#endif
}

// One-time in-place repack kernel for a chunk of 32-row bands.
static __global__ void __launch_bounds__(256)
k_q4k_to_planar(const char * __restrict__ src, char * __restrict__ dst, const int64_t n_bands, const int64_t n_sb) {
    const int64_t total = n_bands * n_sb * 32;
    for (int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (int64_t) gridDim.x * blockDim.x) {
        const int     r    = (int) (idx & 31);
        const int64_t t    = idx >> 5;
        const int64_t sb   = t % n_sb;
        const int64_t band = t / n_sb;

        const block_q4_K * blk = (const block_q4_K *) (src + ((size_t) (band * 32 + r) * (size_t) n_sb + (size_t) sb) * sizeof(block_q4_K));
        char * tile = dst + ((size_t) band * (size_t) n_sb + (size_t) sb) * Q4K_TILE_BYTES;

        uint4 hdr;
        memcpy(&hdr, blk, sizeof(uint4));
        reinterpret_cast<uint4 *>(tile)[r] = hdr;

#pragma unroll
        for (int sb8 = 0; sb8 < 8; ++sb8) {
            const uint8_t * qs_ptr = blk->qs + (sb8 >> 1) * 32;
            const int sh = (sb8 & 1) * 4;
            auto pack8 = [&](const int base) -> uint32_t {
                uint32_t w = 0u;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t q0 = (uint32_t) ((qs_ptr[base + 2 * j + 0] >> sh) & 0xFu);
                    const uint32_t q1 = (uint32_t) ((qs_ptr[base + 2 * j + 1] >> sh) & 0xFu);
                    w |= (q0 << (4 * j)) | (q1 << (16 + 4 * j));
                }
                return w;
            };
            const uint4 qv = make_uint4(pack8(0), pack8(8), pack8(16), pack8(24));
            reinterpret_cast<uint4 *>(tile + 512 + sb8 * 512)[r] = qv;
        }
    }
}

// Universal safe fallback dequantizer (planar Q4_K -> dense FP16 [N][K]).
static __global__ void __launch_bounds__(256)
k_q4k_planar_dequant_f16(const char * __restrict__ src, half * __restrict__ dst, const int64_t n_bands, const int64_t n_sb) {
    const int64_t total = n_bands * n_sb * 32;
    const int64_t K = n_sb * 256;
    for (int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (int64_t) gridDim.x * blockDim.x) {
        const int     r    = (int) (idx & 31);
        const int64_t t    = idx >> 5;
        const int64_t sb   = t % n_sb;
        const int64_t band = t / n_sb;

        const char * tile = src + ((size_t) band * (size_t) n_sb + (size_t) sb) * Q4K_TILE_BYTES;
        const uint4 meta  = reinterpret_cast<const uint4 *>(tile)[r];
        float d, dmin;
        uint32_t sc03, mn03, sc47, mn47;
        unpack_scales_q4k(meta, d, dmin, sc03, mn03, sc47, mn47);

        _Float16 * out_row = (_Float16 *) (dst + (size_t) (band * 32 + r) * (size_t) K + (size_t) sb * 256u);
#pragma unroll
        for (int sb8 = 0; sb8 < 8; ++sb8) {
            const uint4 q = reinterpret_cast<const uint4 *>(tile + 512 + sb8 * 512)[r];
            v2h sc2, nm2;
            get_sb8_sc_nm(sb8, d, dmin, sc03, mn03, sc47, mn47, sc2, nm2);
            v2h h[4];
            decode_8_nibbles(q.x, sc2, nm2, h); *(u4 *) (out_row + sb8 * 32 +  0) = __builtin_bit_cast(u4, h);
            decode_8_nibbles(q.y, sc2, nm2, h); *(u4 *) (out_row + sb8 * 32 +  8) = __builtin_bit_cast(u4, h);
            decode_8_nibbles(q.z, sc2, nm2, h); *(u4 *) (out_row + sb8 * 32 + 16) = __builtin_bit_cast(u4, h);
            decode_8_nibbles(q.w, sc2, nm2, h); *(u4 *) (out_row + sb8 * 32 + 24) = __builtin_bit_cast(u4, h);
        }
    }
}

// =========================================================================================================
// Decode Kernels (T = 1..16): 2 waves (64 threads) per 32-row band, 64-col double-buffered 4.6 KiB LDS sX
// =========================================================================================================

static __device__ __forceinline__ u4 fetch_x8_f16(
        const char * __restrict__ X, const size_t nbx, const int tok, const int T, const int k_col) {
    if (tok < T) {
        const float4 * p = (const float4 *) (X + (size_t) tok * nbx + (size_t) k_col * sizeof(float));
        const float4 a = p[0], c = p[1];
        return u4{ pack_f16x2(a.x, a.y), pack_f16x2(a.z, a.w), pack_f16x2(c.x, c.y), pack_f16x2(c.z, c.w) };
    }
    return u4{ 0u, 0u, 0u, 0u };
}

static __device__ __forceinline__ void store_glc_f32(float * p, const float v) {
#if defined(Q4K_PLANAR_DEVICE)
    __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
    *p = v;
#endif
}

static __device__ __forceinline__ float load_glc_f32(const float * p) {
#if defined(Q4K_PLANAR_DEVICE)
    return __hip_atomic_load(const_cast<float *>(p), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
#else
    return *p;
#endif
}

static __device__ __forceinline__ float q4k_apply_epilogue(const float v, const float pre_scale, const float softcap) {
    if (softcap > 0.0f) {
        return softcap * tanhf(v * pre_scale);
    }
    return (pre_scale != 1.0f) ? (v * pre_scale) : v;
}

template <int M_TILES>
static __global__ void __launch_bounds__(64)
k_q4k_decode_wmma(
        const char * __restrict__ W,
        const char * __restrict__ X,
        float * __restrict__ Y,
        float * __restrict__ partial,
        uint32_t * __restrict__ done_cnt,
        const int T, const int N, const int n_sb,
        const size_t nbx, const size_t ldy, const int split_k,
        const float pre_scale = 1.0f, const float softcap = 0.0f) {
    constexpr int BM = 16 * M_TILES;
    __shared__ __align__(16) _Float16 sX[2][BM][72];
    __shared__ int s_is_last;

    const int tid  = threadIdx.x; // 0..63
    const int wave = tid >> 5;    // 0..1
    const int lane = tid & 31;    // 0..31
    const int l16  = lane & 15;   // 0..15
    const int hi   = lane >> 4;   // 0..1
    const int r_in_band = wave * 16 + l16; // 0..31

    const int band   = (int) blockIdx.x;
    const int sk     = (int) blockIdx.y;
    const int mblk   = (int) blockIdx.z;
    const int m_base = mblk * BM;
    const int T_blk  = min(BM, T - m_base);
    const int sb0    = (sk * n_sb) / split_k;
    const int sb1    = ((sk + 1) * n_sb) / split_k;
    if (sb0 >= sb1 || T_blk <= 0) {
        return;
    }

    const int x_tok = tid >> 2;        // 0..15
    const int x_q4  = (tid & 3) * 8;   // 0, 8, 16, 24

    // Prologue: load first 64 K-cols into sX[0]
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        *(u4 *) &sX[0][mt * 16 + x_tok][x_q4 +  0] = fetch_x8_f16(X, nbx, m_base + mt * 16 + x_tok, T, sb0 * 256 + x_q4 +  0);
        *(u4 *) &sX[0][mt * 16 + x_tok][x_q4 + 32] = fetch_x8_f16(X, nbx, m_base + mt * 16 + x_tok, T, sb0 * 256 + x_q4 + 32);
    }
    ggml_cuda_lds_barrier();

    v8f acc[M_TILES];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        acc[mt] = (v8f) 0.0f;
    }
    const char * tile = W + ((size_t) band * (size_t) n_sb + (size_t) sb0) * Q4K_TILE_BYTES;

    for (int sb = sb0; sb < sb1; ++sb, tile += Q4K_TILE_BYTES) {
        const uint4 meta = reinterpret_cast<const uint4 *>(tile)[r_in_band];
        float d, dmin;
        uint32_t sc03, mn03, sc47, mn47;
        unpack_scales_q4k(meta, d, dmin, sc03, mn03, sc47, mn47);

#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int sb8_0 = p * 2;
            const int sb8_1 = p * 2 + 1;
            const int buf   = p & 1;
            const int nbuf  = buf ^ 1;
            const bool has_next = (p < 3) || (sb + 1 < sb1);

            const uint4 q0 = reinterpret_cast<const uint4 *>(tile + 512 + sb8_0 * 512)[r_in_band];
            const uint4 q1 = reinterpret_cast<const uint4 *>(tile + 512 + sb8_1 * 512)[r_in_band];
            u4 rx0[M_TILES], rx1[M_TILES];
            if (has_next) {
                const int next_k = (p < 3) ? (sb * 256 + (p + 1) * 64 + x_q4) : ((sb + 1) * 256 + x_q4);
#pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    rx0[mt] = fetch_x8_f16(X, nbx, m_base + mt * 16 + x_tok, T, next_k +  0);
                    rx1[mt] = fetch_x8_f16(X, nbx, m_base + mt * 16 + x_tok, T, next_k + 32);
                }
            }

            v2h sc2, nm2;
            get_sb8_sc_nm(sb8_0, d, dmin, sc03, mn03, sc47, mn47, sc2, nm2);
            {
                const vfrag b0 = decode_b_frag(q0.x, q0.y, sc2, nm2, hi);
                const vfrag b1 = decode_b_frag(q0.z, q0.w, sc2, nm2, hi);
#pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    acc[mt] = wmma_f16(load_a_frag(&sX[buf][mt * 16 + l16][ 0], hi), b0, acc[mt]);
                    acc[mt] = wmma_f16(load_a_frag(&sX[buf][mt * 16 + l16][16], hi), b1, acc[mt]);
                }
            }

            get_sb8_sc_nm(sb8_1, d, dmin, sc03, mn03, sc47, mn47, sc2, nm2);
            {
                const vfrag b2 = decode_b_frag(q1.x, q1.y, sc2, nm2, hi);
                const vfrag b3 = decode_b_frag(q1.z, q1.w, sc2, nm2, hi);
#pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    acc[mt] = wmma_f16(load_a_frag(&sX[buf][mt * 16 + l16][32], hi), b2, acc[mt]);
                    acc[mt] = wmma_f16(load_a_frag(&sX[buf][mt * 16 + l16][48], hi), b3, acc[mt]);
                }
            }

            if (has_next) {
#pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    *(u4 *) &sX[nbuf][mt * 16 + x_tok][x_q4 +  0] = rx0[mt];
                    *(u4 *) &sX[nbuf][mt * 16 + x_tok][x_q4 + 32] = rx1[mt];
                }
                ggml_cuda_lds_barrier();
            }
        }
    }

    const int row = band * 32 + r_in_band;
    if (split_k <= 1) {
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
#if defined(Q4K_PLANAR_GFX12)
                const int lm = mt * 16 + 8 * hi + e;
#else
                const int lm = mt * 16 + 2 * e + hi;
#endif
                if (lm < T_blk) {
                    Y[(size_t) (m_base + lm) * ldy + row] = q4k_apply_epilogue(acc[mt][e], pre_scale, softcap);
                }
            }
        }
        return;
    }

    // Single-launch L2-coherent self-reducing split-K: each split stores its tile to L2 (glc),
    // and the last split reduces deterministically in order s = 0..split_k-1 into Y.
    const int    done_idx    = band * (int) gridDim.z + mblk;
    const size_t band_stride = (size_t) BM * 32u;
    float * p_band = partial + (size_t) done_idx * (size_t) split_k * band_stride;
    float * p_sk   = p_band  + (size_t) sk * band_stride;
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
#if defined(Q4K_PLANAR_GFX12)
            const int lm = mt * 16 + 8 * hi + e;
#else
            const int lm = mt * 16 + 2 * e + hi;
#endif
            if (lm < T_blk) {
                store_glc_f32(p_sk + (size_t) lm * 32u + r_in_band, acc[mt][e]);
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
#if defined(Q4K_PLANAR_DEVICE)
        const uint32_t prev = __hip_atomic_fetch_add(&done_cnt[done_idx], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
#else
        const uint32_t prev = atomicAdd(&done_cnt[done_idx], 1u);
#endif
        s_is_last = ((int) (prev + 1u) == split_k) ? 1 : 0;
    }
    __syncthreads();
    if (s_is_last) {
        const int n_out = T_blk * 32;
        for (int idx = tid; idx < n_out; idx += 64) {
            const int lm = idx >> 5;
            const int r  = idx & 31;
            float sum = load_glc_f32(p_band + idx);
            for (int s = 1; s < split_k; ++s) {
                sum += load_glc_f32(p_band + (size_t) s * band_stride + idx);
            }
            Y[(size_t) (m_base + lm) * ldy + (band * 32 + r)] = q4k_apply_epilogue(sum, pre_scale, softcap);
        }
        __syncthreads();
        if (tid == 0) {
#if defined(Q4K_PLANAR_DEVICE)
            __hip_atomic_store(&done_cnt[done_idx], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
#else
            done_cnt[done_idx] = 0u;
#endif
        }
    }
}

// Fused gate + up + SwiGLU decode/short-prompt kernel (T = 1..64) with single-launch L2-coherent split-K.
template <int M_TILES>
static __global__ void __launch_bounds__(64)
k_q4k_glu_wmma(
        const char * __restrict__ W_gate,
        const char * __restrict__ W_up,
        const char * __restrict__ X,
        float * __restrict__ Y,
        float * __restrict__ partial,
        uint32_t * __restrict__ done_cnt,
        const int T, const int N, const int n_sb,
        const size_t nbx, const size_t ldy, const int split_k) {
    constexpr int BM = 16 * M_TILES;
    __shared__ __align__(16) _Float16 sX[2][BM][72];
    __shared__ int s_is_last;

    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int r_in_band = wave * 16 + l16;

    const int band   = (int) blockIdx.x;
    const int sk     = (int) blockIdx.y;
    const int mblk   = (int) blockIdx.z;
    const int m_base = mblk * BM;
    const int T_blk  = min(BM, T - m_base);
    const int sb0    = (sk * n_sb) / split_k;
    const int sb1    = ((sk + 1) * n_sb) / split_k;
    if (sb0 >= sb1 || T_blk <= 0) {
        return;
    }

    const int x_tok = tid >> 2;
    const int x_q4  = (tid & 3) * 8;

#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        *(u4 *) &sX[0][mt * 16 + x_tok][x_q4 +  0] = fetch_x8_f16(X, nbx, m_base + mt * 16 + x_tok, T, sb0 * 256 + x_q4 +  0);
        *(u4 *) &sX[0][mt * 16 + x_tok][x_q4 + 32] = fetch_x8_f16(X, nbx, m_base + mt * 16 + x_tok, T, sb0 * 256 + x_q4 + 32);
    }
    ggml_cuda_lds_barrier();

    v8f acc_g[M_TILES];
    v8f acc_u[M_TILES];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        acc_g[mt] = (v8f) 0.0f;
        acc_u[mt] = (v8f) 0.0f;
    }
    const size_t band_off = ((size_t) band * (size_t) n_sb + (size_t) sb0) * Q4K_TILE_BYTES;
    const char * tile_g = W_gate + band_off;
    const char * tile_u = W_up   + band_off;

    for (int sb = sb0; sb < sb1; ++sb, tile_g += Q4K_TILE_BYTES, tile_u += Q4K_TILE_BYTES) {
        const uint4 mg = reinterpret_cast<const uint4 *>(tile_g)[r_in_band];
        const uint4 mu = reinterpret_cast<const uint4 *>(tile_u)[r_in_band];
        float dg, dming, du, dminu;
        uint32_t scg03, mng03, scg47, mng47;
        uint32_t scu03, mnu03, scu47, mnu47;
        unpack_scales_q4k(mg, dg, dming, scg03, mng03, scg47, mng47);
        unpack_scales_q4k(mu, du, dminu, scu03, mnu03, scu47, mnu47);

#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int sb8_0 = p * 2;
            const int sb8_1 = p * 2 + 1;
            const int buf   = p & 1;
            const int nbuf  = buf ^ 1;
            const bool has_next = (p < 3) || (sb + 1 < sb1);

            const uint4 qg0 = reinterpret_cast<const uint4 *>(tile_g + 512 + sb8_0 * 512)[r_in_band];
            const uint4 qu0 = reinterpret_cast<const uint4 *>(tile_u + 512 + sb8_0 * 512)[r_in_band];
            const uint4 qg1 = reinterpret_cast<const uint4 *>(tile_g + 512 + sb8_1 * 512)[r_in_band];
            const uint4 qu1 = reinterpret_cast<const uint4 *>(tile_u + 512 + sb8_1 * 512)[r_in_band];
            u4 rx0[M_TILES], rx1[M_TILES];
            if (has_next) {
                const int next_k = (p < 3) ? (sb * 256 + (p + 1) * 64 + x_q4) : ((sb + 1) * 256 + x_q4);
#pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    rx0[mt] = fetch_x8_f16(X, nbx, m_base + mt * 16 + x_tok, T, next_k +  0);
                    rx1[mt] = fetch_x8_f16(X, nbx, m_base + mt * 16 + x_tok, T, next_k + 32);
                }
            }

            v2h scg2, nmg2, scu2, nmu2;
            get_sb8_sc_nm(sb8_0, dg, dming, scg03, mng03, scg47, mng47, scg2, nmg2);
            get_sb8_sc_nm(sb8_0, du, dminu, scu03, mnu03, scu47, mnu47, scu2, nmu2);
            {
                const vfrag bg0 = decode_b_frag(qg0.x, qg0.y, scg2, nmg2, hi);
                const vfrag bu0 = decode_b_frag(qu0.x, qu0.y, scu2, nmu2, hi);
                const vfrag bg1 = decode_b_frag(qg0.z, qg0.w, scg2, nmg2, hi);
                const vfrag bu1 = decode_b_frag(qu0.z, qu0.w, scu2, nmu2, hi);
#pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const vfrag a0 = load_a_frag(&sX[buf][mt * 16 + l16][ 0], hi);
                    const vfrag a1 = load_a_frag(&sX[buf][mt * 16 + l16][16], hi);
                    acc_g[mt] = wmma_f16(a0, bg0, acc_g[mt]);
                    acc_u[mt] = wmma_f16(a0, bu0, acc_u[mt]);
                    acc_g[mt] = wmma_f16(a1, bg1, acc_g[mt]);
                    acc_u[mt] = wmma_f16(a1, bu1, acc_u[mt]);
                }
            }

            get_sb8_sc_nm(sb8_1, dg, dming, scg03, mng03, scg47, mng47, scg2, nmg2);
            get_sb8_sc_nm(sb8_1, du, dminu, scu03, mnu03, scu47, mnu47, scu2, nmu2);
            {
                const vfrag bg2 = decode_b_frag(qg1.x, qg1.y, scg2, nmg2, hi);
                const vfrag bu2 = decode_b_frag(qu1.x, qu1.y, scu2, nmu2, hi);
                const vfrag bg3 = decode_b_frag(qg1.z, qg1.w, scg2, nmg2, hi);
                const vfrag bu3 = decode_b_frag(qu1.z, qu1.w, scu2, nmu2, hi);
#pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    const vfrag a2 = load_a_frag(&sX[buf][mt * 16 + l16][32], hi);
                    const vfrag a3 = load_a_frag(&sX[buf][mt * 16 + l16][48], hi);
                    acc_g[mt] = wmma_f16(a2, bg2, acc_g[mt]);
                    acc_u[mt] = wmma_f16(a2, bu2, acc_u[mt]);
                    acc_g[mt] = wmma_f16(a3, bg3, acc_g[mt]);
                    acc_u[mt] = wmma_f16(a3, bu3, acc_u[mt]);
                }
            }

            if (has_next) {
#pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    *(u4 *) &sX[nbuf][mt * 16 + x_tok][x_q4 +  0] = rx0[mt];
                    *(u4 *) &sX[nbuf][mt * 16 + x_tok][x_q4 + 32] = rx1[mt];
                }
                ggml_cuda_lds_barrier();
            }
        }
    }

    const int row = band * 32 + r_in_band;
    if (split_k <= 1) {
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
#if defined(Q4K_PLANAR_GFX12)
                const int lm = mt * 16 + 8 * hi + e;
#else
                const int lm = mt * 16 + 2 * e + hi;
#endif
                if (lm < T_blk) {
                    const float g = acc_g[mt][e];
                    const float u = acc_u[mt][e];
                    Y[(size_t) (m_base + lm) * ldy + row] = (g / (1.0f + expf(-g))) * u;
                }
            }
        }
        return;
    }

    const int    done_idx    = band * (int) gridDim.z + mblk;
    const size_t band_stride = (size_t) BM * 32u;
    float * pg_band = partial + (size_t) done_idx * (size_t) (2 * split_k) * band_stride;
    float * pu_band = pg_band + (size_t) split_k * band_stride;
    float * pg_sk   = pg_band + (size_t) sk * band_stride;
    float * pu_sk   = pu_band + (size_t) sk * band_stride;
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
#if defined(Q4K_PLANAR_GFX12)
            const int lm = mt * 16 + 8 * hi + e;
#else
            const int lm = mt * 16 + 2 * e + hi;
#endif
            if (lm < T_blk) {
                store_glc_f32(pg_sk + (size_t) lm * 32u + r_in_band, acc_g[mt][e]);
                store_glc_f32(pu_sk + (size_t) lm * 32u + r_in_band, acc_u[mt][e]);
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
#if defined(Q4K_PLANAR_DEVICE)
        const uint32_t prev = __hip_atomic_fetch_add(&done_cnt[done_idx], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
#else
        const uint32_t prev = atomicAdd(&done_cnt[done_idx], 1u);
#endif
        s_is_last = ((int) (prev + 1u) == split_k) ? 1 : 0;
    }
    __syncthreads();
    if (s_is_last) {
        const int n_out = T_blk * 32;
        for (int idx = tid; idx < n_out; idx += 64) {
            const int lm = idx >> 5;
            const int r  = idx & 31;
            float g = load_glc_f32(pg_band + idx);
            float u = load_glc_f32(pu_band + idx);
            for (int s = 1; s < split_k; ++s) {
                g += load_glc_f32(pg_band + (size_t) s * band_stride + idx);
                u += load_glc_f32(pu_band + (size_t) s * band_stride + idx);
            }
            Y[(size_t) (m_base + lm) * ldy + (band * 32 + r)] = (g / (1.0f + expf(-g))) * u;
        }
        __syncthreads();
        if (tid == 0) {
#if defined(Q4K_PLANAR_DEVICE)
            __hip_atomic_store(&done_cnt[done_idx], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
#else
            done_cnt[done_idx] = 0u;
#endif
        }
    }
}

// Multi-matrix decode/short-prompt fusion (e.g. Q + K + V + gate in 1 launch for T = 1..64) with single-launch L2-coherent split-K.
struct q4k_multi_args {
    const char * w[8];
    float      * dst[8];
    size_t       ldy[8];
    int          band_end[8];
    int          n_mats;
    int          total_n;
};

template <int M_TILES>
static __global__ void __launch_bounds__(64)
k_q4k_multi_wmma(
        const q4k_multi_args args,
        const char * __restrict__ X,
        float * __restrict__ partial,
        uint32_t * __restrict__ done_cnt,
        const int T, const int n_sb, const size_t nbx, const int split_k) {
    constexpr int BM = 16 * M_TILES;
    __shared__ __align__(16) _Float16 sX[2][BM][72];
    __shared__ int s_is_last;

    const int gband  = (int) blockIdx.x;
    const int sk     = (int) blockIdx.y;
    const int mblk   = (int) blockIdx.z;
    const int m_base = mblk * BM;
    const int T_blk  = min(BM, T - m_base);
    const int sb0    = (sk * n_sb) / split_k;
    const int sb1    = ((sk + 1) * n_sb) / split_k;
    if (sb0 >= sb1 || T_blk <= 0) {
        return;
    }

    int mat = 0;
    int band_off = 0;
    while (mat + 1 < args.n_mats && gband >= args.band_end[mat]) {
        band_off = args.band_end[mat];
        ++mat;
    }
    const int band = gband - band_off;
    const char * W = args.w[mat];

    const int tid  = threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int r_in_band = wave * 16 + l16;

    const int x_tok = tid >> 2;
    const int x_q4  = (tid & 3) * 8;

#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        *(u4 *) &sX[0][mt * 16 + x_tok][x_q4 +  0] = fetch_x8_f16(X, nbx, m_base + mt * 16 + x_tok, T, sb0 * 256 + x_q4 +  0);
        *(u4 *) &sX[0][mt * 16 + x_tok][x_q4 + 32] = fetch_x8_f16(X, nbx, m_base + mt * 16 + x_tok, T, sb0 * 256 + x_q4 + 32);
    }
    ggml_cuda_lds_barrier();

    v8f acc[M_TILES];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        acc[mt] = (v8f) 0.0f;
    }
    const char * tile = W + ((size_t) band * (size_t) n_sb + (size_t) sb0) * Q4K_TILE_BYTES;

    for (int sb = sb0; sb < sb1; ++sb, tile += Q4K_TILE_BYTES) {
        const uint4 meta = reinterpret_cast<const uint4 *>(tile)[r_in_band];
        float d, dmin;
        uint32_t sc03, mn03, sc47, mn47;
        unpack_scales_q4k(meta, d, dmin, sc03, mn03, sc47, mn47);

#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int sb8_0 = p * 2;
            const int sb8_1 = p * 2 + 1;
            const int buf   = p & 1;
            const int nbuf  = buf ^ 1;
            const bool has_next = (p < 3) || (sb + 1 < sb1);

            const uint4 q0 = reinterpret_cast<const uint4 *>(tile + 512 + sb8_0 * 512)[r_in_band];
            const uint4 q1 = reinterpret_cast<const uint4 *>(tile + 512 + sb8_1 * 512)[r_in_band];
            u4 rx0[M_TILES], rx1[M_TILES];
            if (has_next) {
                const int next_k = (p < 3) ? (sb * 256 + (p + 1) * 64 + x_q4) : ((sb + 1) * 256 + x_q4);
#pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    rx0[mt] = fetch_x8_f16(X, nbx, m_base + mt * 16 + x_tok, T, next_k +  0);
                    rx1[mt] = fetch_x8_f16(X, nbx, m_base + mt * 16 + x_tok, T, next_k + 32);
                }
            }

            v2h sc2, nm2;
            get_sb8_sc_nm(sb8_0, d, dmin, sc03, mn03, sc47, mn47, sc2, nm2);
            {
                const vfrag b0 = decode_b_frag(q0.x, q0.y, sc2, nm2, hi);
                const vfrag b1 = decode_b_frag(q0.z, q0.w, sc2, nm2, hi);
#pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    acc[mt] = wmma_f16(load_a_frag(&sX[buf][mt * 16 + l16][ 0], hi), b0, acc[mt]);
                    acc[mt] = wmma_f16(load_a_frag(&sX[buf][mt * 16 + l16][16], hi), b1, acc[mt]);
                }
            }

            get_sb8_sc_nm(sb8_1, d, dmin, sc03, mn03, sc47, mn47, sc2, nm2);
            {
                const vfrag b2 = decode_b_frag(q1.x, q1.y, sc2, nm2, hi);
                const vfrag b3 = decode_b_frag(q1.z, q1.w, sc2, nm2, hi);
#pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    acc[mt] = wmma_f16(load_a_frag(&sX[buf][mt * 16 + l16][32], hi), b2, acc[mt]);
                    acc[mt] = wmma_f16(load_a_frag(&sX[buf][mt * 16 + l16][48], hi), b3, acc[mt]);
                }
            }

            if (has_next) {
#pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    *(u4 *) &sX[nbuf][mt * 16 + x_tok][x_q4 +  0] = rx0[mt];
                    *(u4 *) &sX[nbuf][mt * 16 + x_tok][x_q4 + 32] = rx1[mt];
                }
                ggml_cuda_lds_barrier();
            }
        }
    }

    float      * Y   = args.dst[mat];
    const size_t ldy = args.ldy[mat];
    if (split_k <= 1) {
        const int row = band * 32 + r_in_band;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
#if defined(Q4K_PLANAR_GFX12)
                const int lm = mt * 16 + 8 * hi + e;
#else
                const int lm = mt * 16 + 2 * e + hi;
#endif
                if (lm < T_blk) {
                    Y[(size_t) (m_base + lm) * ldy + row] = acc[mt][e];
                }
            }
        }
        return;
    }

    const int    done_idx    = gband * (int) gridDim.z + mblk;
    const size_t band_stride = (size_t) BM * 32u;
    float * p_band = partial + (size_t) done_idx * (size_t) split_k * band_stride;
    float * p_sk   = p_band  + (size_t) sk * band_stride;
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
#if defined(Q4K_PLANAR_GFX12)
            const int lm = mt * 16 + 8 * hi + e;
#else
            const int lm = mt * 16 + 2 * e + hi;
#endif
            if (lm < T_blk) {
                store_glc_f32(p_sk + (size_t) lm * 32u + r_in_band, acc[mt][e]);
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
#if defined(Q4K_PLANAR_DEVICE)
        const uint32_t prev = __hip_atomic_fetch_add(&done_cnt[done_idx], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
#else
        const uint32_t prev = atomicAdd(&done_cnt[done_idx], 1u);
#endif
        s_is_last = ((int) (prev + 1u) == split_k) ? 1 : 0;
    }
    __syncthreads();
    if (s_is_last) {
        const int n_out = T_blk * 32;
        for (int idx = tid; idx < n_out; idx += 64) {
            const int lm = idx >> 5;
            const int r  = idx & 31;
            float sum = load_glc_f32(p_band + idx);
            for (int s = 1; s < split_k; ++s) {
                sum += load_glc_f32(p_band + (size_t) s * band_stride + idx);
            }
            Y[(size_t) (m_base + lm) * ldy + (band * 32 + r)] = sum;
        }
        __syncthreads();
        if (tid == 0) {
#if defined(Q4K_PLANAR_DEVICE)
            __hip_atomic_store(&done_cnt[done_idx], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
#else
            done_cnt[done_idx] = 0u;
#endif
        }
    }
}

// =========================================================================================================
// 512-Thread (16-Wave, 8-Subblock-Parallel) LDS Split-K Decode Kernels (T = 1..16):
//   Zero global partial buffer traffic and zero global done_cnt atomics.
//   Each of the 8 wave-pairs owns one 32-col sub-block (sb8 = 0..7) of every 256-col superblock,
//   cooperatively loads the 16x256 FP16 activation tile (1 fetch_x8 per thread), and reduces
//   all 8 partial accumulators in 16 KiB LDS (reusing sX via union -> 17-18.5 KiB total -> 2 WGs/WGP).
// =========================================================================================================

static __global__ void __launch_bounds__(512, 2)
k_q4k_decode_wmma_512(
        const char * __restrict__ W,
        const char * __restrict__ X,
        float * __restrict__ Y,
        const int T, const int n_sb,
        const size_t nbx, const size_t ldy,
        const float pre_scale, const float softcap) {
    __shared__ __align__(16) union {
        _Float16 sX[2][16][264]; // 16,896 B (264 halves = 528 B, 16B aligned)
        float    sRed[8][16][32]; // 16,384 B
    } u;
    __shared__ __align__(16) uint4 sMeta[2][32]; // 1,024 B (double-buffered headers)

    const int tid          = threadIdx.x;        // 0..511
    const int sb8          = tid >> 6;           // 0..7
    const int pair_tid     = tid & 63;           // 0..63
    const int wave_in_pair = pair_tid >> 5;      // 0..1
    const int lane         = pair_tid & 31;      // 0..31
    const int l16          = lane & 15;          // 0..15
    const int hi           = lane >> 4;          // 0..1
    const int r_in_band    = wave_in_pair * 16 + l16; // 0..31

    const int band  = (int) blockIdx.x;
    const int x_tok = tid >> 5;                  // 0..15
    const int x_col = (tid & 31) * 8;            // 0, 8, ..., 248

    const char * tile = W + (size_t) band * (size_t) n_sb * Q4K_TILE_BYTES;

    *(u4 *) &u.sX[0][x_tok][x_col] = fetch_x8_f16(X, nbx, x_tok, T, x_col);
    if (tid < 32) {
        sMeta[0][tid] = reinterpret_cast<const uint4 *>(tile)[tid];
    }
    ggml_cuda_lds_barrier();

    v8f acc = (v8f) 0.0f;

    for (int sb = 0; sb < n_sb; ++sb, tile += Q4K_TILE_BYTES) {
        const int  buf      = sb & 1;
        const int  nbuf     = buf ^ 1;
        const bool has_next = (sb + 1 < n_sb);

        const uint4 q = reinterpret_cast<const uint4 *>(tile + 512 + sb8 * 512)[r_in_band];
        u4 rx;
        uint4 next_meta;
        if (has_next) {
            rx = fetch_x8_f16(X, nbx, x_tok, T, (sb + 1) * 256 + x_col);
            if (tid < 32) {
                next_meta = reinterpret_cast<const uint4 *>(tile + Q4K_TILE_BYTES)[tid];
            }
        }

        const uint4 meta = sMeta[buf][r_in_band];
        float d, dmin;
        uint32_t sc03, mn03, sc47, mn47;
        unpack_scales_q4k(meta, d, dmin, sc03, mn03, sc47, mn47);
        v2h sc2, nm2;
        get_sb8_sc_nm(sb8, d, dmin, sc03, mn03, sc47, mn47, sc2, nm2);

        const vfrag b0 = decode_b_frag(q.x, q.y, sc2, nm2, hi);
        const vfrag b1 = decode_b_frag(q.z, q.w, sc2, nm2, hi);
        acc = wmma_f16(load_a_frag(&u.sX[buf][l16][sb8 * 32 +  0], hi), b0, acc);
        acc = wmma_f16(load_a_frag(&u.sX[buf][l16][sb8 * 32 + 16], hi), b1, acc);

        if (has_next) {
            *(u4 *) &u.sX[nbuf][x_tok][x_col] = rx;
            if (tid < 32) {
                sMeta[nbuf][tid] = next_meta;
            }
            ggml_cuda_lds_barrier();
        }
    }

    ggml_cuda_lds_barrier();
#pragma unroll
    for (int e = 0; e < 8; ++e) {
#if defined(Q4K_PLANAR_GFX12)
        const int lm = 8 * hi + e;
#else
        const int lm = 2 * e + hi;
#endif
        if (lm < T) {
            u.sRed[sb8][lm][r_in_band] = acc[e];
        }
    }
    ggml_cuda_lds_barrier();

    const int out_lm = tid >> 5;
    const int out_r  = tid & 31;
    if (out_lm < T) {
        const float sum = (u.sRed[0][out_lm][out_r] + u.sRed[1][out_lm][out_r])
                        + (u.sRed[2][out_lm][out_r] + u.sRed[3][out_lm][out_r])
                        + (u.sRed[4][out_lm][out_r] + u.sRed[5][out_lm][out_r])
                        + (u.sRed[6][out_lm][out_r] + u.sRed[7][out_lm][out_r]);
        Y[(size_t) out_lm * ldy + (band * 32 + out_r)] = q4k_apply_epilogue(sum, pre_scale, softcap);
    }
}

static __global__ void __launch_bounds__(512, 2)
k_q4k_glu_wmma_512(
        const char * __restrict__ W_gate,
        const char * __restrict__ W_up,
        const char * __restrict__ X,
        float * __restrict__ Y,
        const int T, const int n_sb,
        const size_t nbx, const size_t ldy) {
    __shared__ __align__(16) union {
        _Float16 sX[2][16][264];
        float    sRed[8][16][32];
    } u;
    __shared__ __align__(16) uint4 sMetaG[2][32];
    __shared__ __align__(16) uint4 sMetaU[2][32];

    const int tid          = threadIdx.x;
    const int sb8          = tid >> 6;
    const int pair_tid     = tid & 63;
    const int wave_in_pair = pair_tid >> 5;
    const int lane         = pair_tid & 31;
    const int l16          = lane & 15;
    const int hi           = lane >> 4;
    const int r_in_band    = wave_in_pair * 16 + l16;

    const int band  = (int) blockIdx.x;
    const int x_tok = tid >> 5;
    const int x_col = (tid & 31) * 8;

    const size_t band_off = (size_t) band * (size_t) n_sb * Q4K_TILE_BYTES;
    const char * tile_g   = W_gate + band_off;
    const char * tile_u   = W_up   + band_off;

    *(u4 *) &u.sX[0][x_tok][x_col] = fetch_x8_f16(X, nbx, x_tok, T, x_col);
    if (tid < 32) {
        sMetaG[0][tid] = reinterpret_cast<const uint4 *>(tile_g)[tid];
        sMetaU[0][tid] = reinterpret_cast<const uint4 *>(tile_u)[tid];
    }
    ggml_cuda_lds_barrier();

    v8f acc_g = (v8f) 0.0f;
    v8f acc_u = (v8f) 0.0f;

    for (int sb = 0; sb < n_sb; ++sb, tile_g += Q4K_TILE_BYTES, tile_u += Q4K_TILE_BYTES) {
        const int  buf      = sb & 1;
        const int  nbuf     = buf ^ 1;
        const bool has_next = (sb + 1 < n_sb);

        const uint4 qg = reinterpret_cast<const uint4 *>(tile_g + 512 + sb8 * 512)[r_in_band];
        const uint4 qu = reinterpret_cast<const uint4 *>(tile_u + 512 + sb8 * 512)[r_in_band];
        u4 rx;
        uint4 next_mg, next_mu;
        if (has_next) {
            rx = fetch_x8_f16(X, nbx, x_tok, T, (sb + 1) * 256 + x_col);
            if (tid < 32) {
                next_mg = reinterpret_cast<const uint4 *>(tile_g + Q4K_TILE_BYTES)[tid];
                next_mu = reinterpret_cast<const uint4 *>(tile_u + Q4K_TILE_BYTES)[tid];
            }
        }

        const uint4 mg = sMetaG[buf][r_in_band];
        const uint4 mu = sMetaU[buf][r_in_band];
        float dg, dming, du, dminu;
        uint32_t scg03, mng03, scg47, mng47;
        uint32_t scu03, mnu03, scu47, mnu47;
        unpack_scales_q4k(mg, dg, dming, scg03, mng03, scg47, mng47);
        unpack_scales_q4k(mu, du, dminu, scu03, mnu03, scu47, mnu47);
        v2h scg2, nmg2, scu2, nmu2;
        get_sb8_sc_nm(sb8, dg, dming, scg03, mng03, scg47, mng47, scg2, nmg2);
        get_sb8_sc_nm(sb8, du, dminu, scu03, mnu03, scu47, mnu47, scu2, nmu2);

        const vfrag bg0 = decode_b_frag(qg.x, qg.y, scg2, nmg2, hi);
        const vfrag bu0 = decode_b_frag(qu.x, qu.y, scu2, nmu2, hi);
        const vfrag bg1 = decode_b_frag(qg.z, qg.w, scg2, nmg2, hi);
        const vfrag bu1 = decode_b_frag(qu.z, qu.w, scu2, nmu2, hi);
        const vfrag a0  = load_a_frag(&u.sX[buf][l16][sb8 * 32 +  0], hi);
        const vfrag a1  = load_a_frag(&u.sX[buf][l16][sb8 * 32 + 16], hi);
        acc_g = wmma_f16(a0, bg0, acc_g);
        acc_u = wmma_f16(a0, bu0, acc_u);
        acc_g = wmma_f16(a1, bg1, acc_g);
        acc_u = wmma_f16(a1, bu1, acc_u);

        if (has_next) {
            *(u4 *) &u.sX[nbuf][x_tok][x_col] = rx;
            if (tid < 32) {
                sMetaG[nbuf][tid] = next_mg;
                sMetaU[nbuf][tid] = next_mu;
            }
            ggml_cuda_lds_barrier();
        }
    }

    const int out_lm = tid >> 5;
    const int out_r  = tid & 31;

    ggml_cuda_lds_barrier();
#pragma unroll
    for (int e = 0; e < 8; ++e) {
#if defined(Q4K_PLANAR_GFX12)
        const int lm = 8 * hi + e;
#else
        const int lm = 2 * e + hi;
#endif
        if (lm < T) {
            u.sRed[sb8][lm][r_in_band] = acc_g[e];
        }
    }
    ggml_cuda_lds_barrier();
    float g_val = 0.0f;
    if (out_lm < T) {
        g_val = (u.sRed[0][out_lm][out_r] + u.sRed[1][out_lm][out_r])
              + (u.sRed[2][out_lm][out_r] + u.sRed[3][out_lm][out_r])
              + (u.sRed[4][out_lm][out_r] + u.sRed[5][out_lm][out_r])
              + (u.sRed[6][out_lm][out_r] + u.sRed[7][out_lm][out_r]);
    }
    ggml_cuda_lds_barrier();

#pragma unroll
    for (int e = 0; e < 8; ++e) {
#if defined(Q4K_PLANAR_GFX12)
        const int lm = 8 * hi + e;
#else
        const int lm = 2 * e + hi;
#endif
        if (lm < T) {
            u.sRed[sb8][lm][r_in_band] = acc_u[e];
        }
    }
    ggml_cuda_lds_barrier();
    if (out_lm < T) {
        const float u_val = (u.sRed[0][out_lm][out_r] + u.sRed[1][out_lm][out_r])
                          + (u.sRed[2][out_lm][out_r] + u.sRed[3][out_lm][out_r])
                          + (u.sRed[4][out_lm][out_r] + u.sRed[5][out_lm][out_r])
                          + (u.sRed[6][out_lm][out_r] + u.sRed[7][out_lm][out_r]);
        Y[(size_t) out_lm * ldy + (band * 32 + out_r)] = (g_val / (1.0f + expf(-g_val))) * u_val;
    }
}

static __global__ void __launch_bounds__(512, 2)
k_q4k_multi_wmma_512(
        const q4k_multi_args args,
        const char * __restrict__ X,
        const int T, const int n_sb, const size_t nbx) {
    __shared__ __align__(16) union {
        _Float16 sX[2][16][264];
        float    sRed[8][16][32];
    } u;
    __shared__ __align__(16) uint4 sMeta[2][32];

    const int gband = (int) blockIdx.x;
    int mat = 0;
    int band_off = 0;
    while (mat + 1 < args.n_mats && gband >= args.band_end[mat]) {
        band_off = args.band_end[mat];
        ++mat;
    }
    const int band = gband - band_off;
    const char * W = args.w[mat];

    const int tid          = threadIdx.x;
    const int sb8          = tid >> 6;
    const int pair_tid     = tid & 63;
    const int wave_in_pair = pair_tid >> 5;
    const int lane         = pair_tid & 31;
    const int l16          = lane & 15;
    const int hi           = lane >> 4;
    const int r_in_band    = wave_in_pair * 16 + l16;

    const int x_tok = tid >> 5;
    const int x_col = (tid & 31) * 8;

    const char * tile = W + (size_t) band * (size_t) n_sb * Q4K_TILE_BYTES;

    *(u4 *) &u.sX[0][x_tok][x_col] = fetch_x8_f16(X, nbx, x_tok, T, x_col);
    if (tid < 32) {
        sMeta[0][tid] = reinterpret_cast<const uint4 *>(tile)[tid];
    }
    ggml_cuda_lds_barrier();

    v8f acc = (v8f) 0.0f;

    for (int sb = 0; sb < n_sb; ++sb, tile += Q4K_TILE_BYTES) {
        const int  buf      = sb & 1;
        const int  nbuf     = buf ^ 1;
        const bool has_next = (sb + 1 < n_sb);

        const uint4 q = reinterpret_cast<const uint4 *>(tile + 512 + sb8 * 512)[r_in_band];
        u4 rx;
        uint4 next_meta;
        if (has_next) {
            rx = fetch_x8_f16(X, nbx, x_tok, T, (sb + 1) * 256 + x_col);
            if (tid < 32) {
                next_meta = reinterpret_cast<const uint4 *>(tile + Q4K_TILE_BYTES)[tid];
            }
        }

        const uint4 meta = sMeta[buf][r_in_band];
        float d, dmin;
        uint32_t sc03, mn03, sc47, mn47;
        unpack_scales_q4k(meta, d, dmin, sc03, mn03, sc47, mn47);
        v2h sc2, nm2;
        get_sb8_sc_nm(sb8, d, dmin, sc03, mn03, sc47, mn47, sc2, nm2);

        const vfrag b0 = decode_b_frag(q.x, q.y, sc2, nm2, hi);
        const vfrag b1 = decode_b_frag(q.z, q.w, sc2, nm2, hi);
        acc = wmma_f16(load_a_frag(&u.sX[buf][l16][sb8 * 32 +  0], hi), b0, acc);
        acc = wmma_f16(load_a_frag(&u.sX[buf][l16][sb8 * 32 + 16], hi), b1, acc);

        if (has_next) {
            *(u4 *) &u.sX[nbuf][x_tok][x_col] = rx;
            if (tid < 32) {
                sMeta[nbuf][tid] = next_meta;
            }
            ggml_cuda_lds_barrier();
        }
    }

    ggml_cuda_lds_barrier();
#pragma unroll
    for (int e = 0; e < 8; ++e) {
#if defined(Q4K_PLANAR_GFX12)
        const int lm = 8 * hi + e;
#else
        const int lm = 2 * e + hi;
#endif
        if (lm < T) {
            u.sRed[sb8][lm][r_in_band] = acc[e];
        }
    }
    ggml_cuda_lds_barrier();

    const int out_lm = tid >> 5;
    const int out_r  = tid & 31;
    if (out_lm < T) {
        const float sum = (u.sRed[0][out_lm][out_r] + u.sRed[1][out_lm][out_r])
                        + (u.sRed[2][out_lm][out_r] + u.sRed[3][out_lm][out_r])
                        + (u.sRed[4][out_lm][out_r] + u.sRed[5][out_lm][out_r])
                        + (u.sRed[6][out_lm][out_r] + u.sRed[7][out_lm][out_r]);
        args.dst[mat][(size_t) out_lm * args.ldy[mat] + (band * 32 + out_r)] = sum;
    }
}

static bool q4k_planar_use_lds_sk(const int T, const int n_bands) {
    // GGML_CUDA_Q4K_PLANAR_LDS_SK: 0 = 64-thread WMMA decode (default, fastest on RDNA3/4);
    //                              1 = 512-thread LDS split-K for all T <= 16 (opt-in);
    //                              2 = 512-thread only when n_bands < 1024 (opt-in).
    static const int mode = []() {
        const char * e = getenv("GGML_CUDA_Q4K_PLANAR_LDS_SK");
        return (e && *e) ? atoi(e) : 0;
    }();
    if (T > 16 || mode == 0) {
        return false;
    }
    if (mode == 2 && n_bands >= 1024) {
        return false;
    }
    return true;
}
// =========================================================================================================

constexpr int PBM = 128, PBN = 256, PBK = 64, PLDK = PBK + 8, PGM = 8;

static __global__ void __launch_bounds__(256)
k_q4k_f32_to_f16(const float * __restrict__ src, _Float16 * __restrict__ dst, const int64_t n4) {
    const float4 * s4 = (const float4 *) src;
    uint2        * d4 = (uint2 *) dst;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (int64_t) gridDim.x * blockDim.x) {
        const float4 v = s4[i];
        d4[i] = make_uint2(pack_f16x2(v.x, v.y), pack_f16x2(v.z, v.w));
    }
}

static __global__ void __launch_bounds__(256)
k_q4k_swiglu_f32_to_f16(
        const float * __restrict__ gate,
        const float * __restrict__ up,
        _Float16 * __restrict__ dst,
        const int64_t n4) {
    const float4 * g4 = (const float4 *) gate;
    const float4 * u4p = (const float4 *) up;
    uint2        * d4 = (uint2 *) dst;
    for (int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (int64_t) gridDim.x * blockDim.x) {
        const float4 g = g4[i];
        const float4 u = u4p[i];
        const float r0 = (g.x / (1.0f + expf(-g.x))) * u.x;
        const float r1 = (g.y / (1.0f + expf(-g.y))) * u.y;
        const float r2 = (g.z / (1.0f + expf(-g.z))) * u.z;
        const float r3 = (g.w / (1.0f + expf(-g.w))) * u.w;
        d4[i] = make_uint2(pack_f16x2(r0, r1), pack_f16x2(r2, r3));
    }
}

template <bool X_IS_F16>
static __global__ void __launch_bounds__(256)
k_dense_f16_q4k_planar(
        const char * __restrict__ X,
        const char * __restrict__ W,
        float * __restrict__ Y,
        const int M, const int N, const int K,
        const size_t ldy, const size_t nbx) {
    __shared__ __align__(16) _Float16 sA[PBM][PLDK];
    __shared__ __align__(16) _Float16 sB[PBN][PLDK];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
#if defined(Q4K_PLANAR_GFX12)
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
#else
    const int wave = tid >> 5;
#endif
    const int l16   = lane & 15, hi = lane >> 4;
    const int wm    = wave & 1,  wn = wave >> 1;
    const int num_m = (M + PBM - 1) / PBM, num_n = (N + PBN - 1) / PBN, b = blockIdx.x;
    const int group = b / (PGM * num_n), first_m = group * PGM, gsize = min(PGM, num_m - first_m);
    const int m0    = (first_m + (b % (PGM * num_n)) % gsize) * PBM;
    const int n0    = ((b % (PGM * num_n)) / gsize) * PBN;

    // A loader: 32 rows/pass x 8 values/thread (4 passes = 128 rows)
    const int sr = tid >> 3, sq = tid & 7;
    // B loader: 1 thread per row (256 threads = 256 rows = 8 bands x 32 rows!)
    const int row_b    = min(n0 + tid, N - 1);
    const int band_b   = row_b >> 5;
    const int r_band_b = row_b & 31;
    const int n_sb     = K >> 8;
    const char * W_band_base = W + (size_t) band_b * (size_t) n_sb * Q4K_TILE_BYTES;

    const auto ldA = [&](const int k0, const int r) -> u4 {
        if constexpr (X_IS_F16) {
            return *(const u4 *) (X + (size_t) min(m0 + r, M - 1) * nbx + (size_t) (k0 + 8 * sq) * sizeof(_Float16));
        } else {
            const float4 * p = (const float4 *) (X + (size_t) min(m0 + r, M - 1) * nbx + (size_t) (k0 + 8 * sq) * sizeof(float));
            const float4 a = p[0], c = p[1];
            return u4{ pack_f16x2(a.x, a.y), pack_f16x2(a.z, a.w), pack_f16x2(c.x, c.y), pack_f16x2(c.z, c.w) };
        }
    };

    u4 ra0, ra1, ra2, ra3;
    uint4 rmeta = make_uint4(0u, 0u, 0u, 0u), rq0, rq1;
    int   rsb8_even = 0;
    float d_sb = 0.0f, dmin_sb = 0.0f;
    uint32_t sc03 = 0u, mn03 = 0u, sc47 = 0u, mn47 = 0u;

    const auto load = [&](const int k0) {
        ra0 = ldA(k0, sr); ra1 = ldA(k0, sr + 32); ra2 = ldA(k0, sr + 64); ra3 = ldA(k0, sr + 96);
        const int sb = k0 >> 8;
        rsb8_even    = (k0 >> 5) & 7; // 0, 2, 4, 6
        const char * tile = W_band_base + (size_t) sb * Q4K_TILE_BYTES;
        if (rsb8_even == 0) {
            rmeta = reinterpret_cast<const uint4 *>(tile)[r_band_b];
        }
        rq0 = reinterpret_cast<const uint4 *>(tile + 512 + (rsb8_even + 0) * 512)[r_band_b];
        rq1 = reinterpret_cast<const uint4 *>(tile + 512 + (rsb8_even + 1) * 512)[r_band_b];
    };

    const auto store = [&]() {
        *(u4 *) &sA[sr +  0][8 * sq] = ra0;
        *(u4 *) &sA[sr + 32][8 * sq] = ra1;
        *(u4 *) &sA[sr + 64][8 * sq] = ra2;
        *(u4 *) &sA[sr + 96][8 * sq] = ra3;

        if (rsb8_even == 0) {
            unpack_scales_q4k(rmeta, d_sb, dmin_sb, sc03, mn03, sc47, mn47);
        }
        v2h sc2, nm2;
        v2h h[4];

        get_sb8_sc_nm(rsb8_even + 0, d_sb, dmin_sb, sc03, mn03, sc47, mn47, sc2, nm2);
        decode_8_nibbles(rq0.x, sc2, nm2, h); *(u4 *) &sB[tid][ 0] = __builtin_bit_cast(u4, h);
        decode_8_nibbles(rq0.y, sc2, nm2, h); *(u4 *) &sB[tid][ 8] = __builtin_bit_cast(u4, h);
        decode_8_nibbles(rq0.z, sc2, nm2, h); *(u4 *) &sB[tid][16] = __builtin_bit_cast(u4, h);
        decode_8_nibbles(rq0.w, sc2, nm2, h); *(u4 *) &sB[tid][24] = __builtin_bit_cast(u4, h);

        get_sb8_sc_nm(rsb8_even + 1, d_sb, dmin_sb, sc03, mn03, sc47, mn47, sc2, nm2);
        decode_8_nibbles(rq1.x, sc2, nm2, h); *(u4 *) &sB[tid][32] = __builtin_bit_cast(u4, h);
        decode_8_nibbles(rq1.y, sc2, nm2, h); *(u4 *) &sB[tid][40] = __builtin_bit_cast(u4, h);
        decode_8_nibbles(rq1.z, sc2, nm2, h); *(u4 *) &sB[tid][48] = __builtin_bit_cast(u4, h);
        decode_8_nibbles(rq1.w, sc2, nm2, h); *(u4 *) &sB[tid][56] = __builtin_bit_cast(u4, h);
    };

    v8f acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc[i][j] = (v8f) 0.0f;
        }
    }

    load(0);
    store();
    ggml_cuda_lds_barrier();

    const int ar = 64 * wm + l16, br = 64 * wn + l16;
    for (int k0 = 0; k0 < K; k0 += PBK) {
        const bool more = k0 + PBK < K;
        if (more) {
            load(k0 + PBK);
        }
#pragma unroll
        for (int ks = 0; ks < PBK; ks += 16) {
            const vfrag a0 = load_a_frag(&sA[ar +  0][ks], hi);
            const vfrag a1 = load_a_frag(&sA[ar + 16][ks], hi);
            const vfrag a2 = load_a_frag(&sA[ar + 32][ks], hi);
            const vfrag a3 = load_a_frag(&sA[ar + 48][ks], hi);
            const vfrag b0 = load_a_frag(&sB[br +  0][ks], hi);
            const vfrag b1 = load_a_frag(&sB[br + 16][ks], hi);
            const vfrag b2 = load_a_frag(&sB[br + 32][ks], hi);
            const vfrag b3 = load_a_frag(&sB[br + 48][ks], hi);
#define Q4KP_ROW(i, a)                      \
    acc[i][0] = wmma_f16(a, b0, acc[i][0]); \
    acc[i][1] = wmma_f16(a, b1, acc[i][1]); \
    acc[i][2] = wmma_f16(a, b2, acc[i][2]); \
    acc[i][3] = wmma_f16(a, b3, acc[i][3]);
            Q4KP_ROW(0, a0) Q4KP_ROW(1, a1) Q4KP_ROW(2, a2) Q4KP_ROW(3, a3)
#undef Q4KP_ROW
#if defined(Q4K_PLANAR_GFX12)
            __builtin_amdgcn_sched_group_barrier(0x100, 8, 0);
            __builtin_amdgcn_sched_group_barrier(0x008, 16, 0);
#endif
        }
#if defined(Q4K_PLANAR_GFX12)
        __builtin_amdgcn_sched_barrier(0);
#endif
        if (more) {
            ggml_cuda_lds_barrier();
            store();
            ggml_cuda_lds_barrier();
        }
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int n = n0 + 64 * wn + 16 * j + l16;
            if (n >= N) {
                continue;
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
#if defined(Q4K_PLANAR_GFX12)
                const int m = m0 + 64 * wm + 16 * i + 8 * hi + e;
#else
                const int m = m0 + 64 * wm + 16 * i + 2 * e + hi;
#endif
                if (m < M) {
                    Y[(size_t) m * ldy + n] = acc[i][j][e];
                }
            }
        }
    }
}

// Small-N prefill tile (BM=128, BN=64, BK=64) for narrow matrices (e.g. wk/wv N=256):
// 4x more workgroups across CUs than BN=256, saturating RDNA3/4 compute units.
template <bool X_IS_F16>
static __global__ void __launch_bounds__(256)
k_dense_f16_q4k_planar_small_n(
        const char * __restrict__ X,
        const char * __restrict__ W,
        float * __restrict__ Y,
        const int M, const int N, const int K,
        const size_t ldy, const size_t nbx) {
    constexpr int SBM = 128, SBN = 64, SBK = 64, SLDK = SBK + 8;
    __shared__ __align__(16) _Float16 sA[SBM][SLDK];
    __shared__ __align__(16) _Float16 sB[SBN][SLDK];

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
#if defined(Q4K_PLANAR_GFX12)
    const int wave = __builtin_amdgcn_readfirstlane(tid >> 5);
#else
    const int wave = tid >> 5;
#endif
    const int l16   = lane & 15, hi = lane >> 4;
    const int wm    = wave & 3,  wn = wave >> 2; // 4 waves along M (32 each = 128), 2 along N (32 each = 64)
    const int num_n = (N + SBN - 1) / SBN;
    const int m0    = ((int) blockIdx.x / num_n) * SBM;
    const int n0    = ((int) blockIdx.x % num_n) * SBN;

    const int sr = tid >> 3, sq = tid & 7;
    const int row_local = tid & 63;
    const int sb_half   = (tid >> 6) & 1; // 0 -> sb8+0, 1 -> sb8+1
    const int pair      = tid >> 7;       // 0 -> cols 0..15, 1 -> cols 16..31
    const int row_b     = min(n0 + row_local, N - 1);
    const int band_b    = row_b >> 5;
    const int r_band_b  = row_b & 31;
    const int n_sb      = K >> 8;
    const char * W_band_base = W + (size_t) band_b * (size_t) n_sb * Q4K_TILE_BYTES;

    const auto ldA = [&](const int k0, const int r) -> u4 {
        if constexpr (X_IS_F16) {
            return *(const u4 *) (X + (size_t) min(m0 + r, M - 1) * nbx + (size_t) (k0 + 8 * sq) * sizeof(_Float16));
        } else {
            const float4 * p = (const float4 *) (X + (size_t) min(m0 + r, M - 1) * nbx + (size_t) (k0 + 8 * sq) * sizeof(float));
            const float4 a = p[0], c = p[1];
            return u4{ pack_f16x2(a.x, a.y), pack_f16x2(a.z, a.w), pack_f16x2(c.x, c.y), pack_f16x2(c.z, c.w) };
        }
    };

    u4 ra0, ra1, ra2, ra3;
    uint4 rmeta = make_uint4(0u, 0u, 0u, 0u);
    uint2 rq_pair = make_uint2(0u, 0u);
    int   rsb8_even = 0;
    float d_sb = 0.0f, dmin_sb = 0.0f;
    uint32_t sc03 = 0u, mn03 = 0u, sc47 = 0u, mn47 = 0u;

    const auto load = [&](const int k0) {
        ra0 = ldA(k0, sr); ra1 = ldA(k0, sr + 32); ra2 = ldA(k0, sr + 64); ra3 = ldA(k0, sr + 96);
        const int sb = k0 >> 8;
        rsb8_even    = (k0 >> 5) & 7;
        const char * tile = W_band_base + (size_t) sb * Q4K_TILE_BYTES;
        if (rsb8_even == 0) {
            rmeta = reinterpret_cast<const uint4 *>(tile)[r_band_b];
        }
        const uint4 * q_ptr = reinterpret_cast<const uint4 *>(tile + 512 + (rsb8_even + sb_half) * 512) + r_band_b;
        rq_pair = reinterpret_cast<const uint2 *>(q_ptr)[pair];
    };

    const auto store = [&]() {
        *(u4 *) &sA[sr +  0][8 * sq] = ra0;
        *(u4 *) &sA[sr + 32][8 * sq] = ra1;
        *(u4 *) &sA[sr + 64][8 * sq] = ra2;
        *(u4 *) &sA[sr + 96][8 * sq] = ra3;

        if (rsb8_even == 0) {
            unpack_scales_q4k(rmeta, d_sb, dmin_sb, sc03, mn03, sc47, mn47);
        }
        v2h sc2, nm2, h[4];
        get_sb8_sc_nm(rsb8_even + sb_half, d_sb, dmin_sb, sc03, mn03, sc47, mn47, sc2, nm2);
        decode_8_nibbles(rq_pair.x, sc2, nm2, h);
        *(u4 *) &sB[row_local][sb_half * 32 + pair * 16 + 0] = __builtin_bit_cast(u4, h);
        decode_8_nibbles(rq_pair.y, sc2, nm2, h);
        *(u4 *) &sB[row_local][sb_half * 32 + pair * 16 + 8] = __builtin_bit_cast(u4, h);
    };

    v8f acc[2][2];
    acc[0][0] = (v8f) 0.0f; acc[0][1] = (v8f) 0.0f;
    acc[1][0] = (v8f) 0.0f; acc[1][1] = (v8f) 0.0f;

    load(0);
    store();
    ggml_cuda_lds_barrier();

    const int ar = 32 * wm + l16, br = 32 * wn + l16;
    for (int k0 = 0; k0 < K; k0 += SBK) {
        const bool more = k0 + SBK < K;
        if (more) {
            load(k0 + SBK);
        }
#pragma unroll
        for (int ks = 0; ks < SBK; ks += 16) {
            const vfrag a0 = load_a_frag(&sA[ar +  0][ks], hi);
            const vfrag a1 = load_a_frag(&sA[ar + 16][ks], hi);
            const vfrag b0 = load_a_frag(&sB[br +  0][ks], hi);
            const vfrag b1 = load_a_frag(&sB[br + 16][ks], hi);
            acc[0][0] = wmma_f16(a0, b0, acc[0][0]);
            acc[0][1] = wmma_f16(a0, b1, acc[0][1]);
            acc[1][0] = wmma_f16(a1, b0, acc[1][0]);
            acc[1][1] = wmma_f16(a1, b1, acc[1][1]);
#if defined(Q4K_PLANAR_GFX12)
            __builtin_amdgcn_sched_group_barrier(0x100, 4, 0);
            __builtin_amdgcn_sched_group_barrier(0x008, 4, 0);
#endif
        }
#if defined(Q4K_PLANAR_GFX12)
        __builtin_amdgcn_sched_barrier(0);
#endif
        if (more) {
            ggml_cuda_lds_barrier();
            store();
            ggml_cuda_lds_barrier();
        }
    }

#pragma unroll
    for (int i = 0; i < 2; ++i) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int n = n0 + 32 * wn + 16 * j + l16;
            if (n >= N) {
                continue;
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
#if defined(Q4K_PLANAR_GFX12)
                const int m = m0 + 32 * wm + 16 * i + 8 * hi + e;
#else
                const int m = m0 + 32 * wm + 16 * i + 2 * e + hi;
#endif
                if (m < M) {
                    Y[(size_t) m * ldy + n] = acc[i][j][e];
                }
            }
        }
    }
}

// Host-side bit-exact in-place repack of 32-row planar Q4_K bands (matches k_q4k_to_planar).
static void q4k_repack_host_inplace(char * data, const int64_t N, const int64_t K) {
    const int64_t n_sb       = K / 256;
    const int64_t n_bands    = N / 32;
    const size_t  band_bytes = (size_t) n_sb * Q4K_TILE_BYTES;
    const int hw_thr = (int) std::thread::hardware_concurrency();
    const int n_thr  = (n_bands >= 16) ? std::max(1, std::min(8, hw_thr > 0 ? hw_thr / 2 : 4)) : 1;

    auto worker = [&](const int64_t b_lo, const int64_t b_hi) {
        std::vector<char> tmp(band_bytes);
        for (int64_t band = b_lo; band < b_hi; ++band) {
            char * src_band = data + (size_t) band * band_bytes;
            for (int64_t sb = 0; sb < n_sb; ++sb) {
                char * tile = tmp.data() + (size_t) sb * Q4K_TILE_BYTES;
                for (int r = 0; r < 32; ++r) {
                    const block_q4_K * blk = (const block_q4_K *) (src_band + ((size_t) r * (size_t) n_sb + (size_t) sb) * sizeof(block_q4_K));
                    std::memcpy(tile + (size_t) r * 16u, blk, 16u);
                    for (int sb8 = 0; sb8 < 8; ++sb8) {
                        const uint8_t * qs_ptr = blk->qs + (sb8 >> 1) * 32;
                        const int sh = (sb8 & 1) * 4;
                        auto pack8 = [&](const int base) -> uint32_t {
                            uint32_t w = 0u;
                            for (int j = 0; j < 4; ++j) {
                                const uint32_t q0 = (uint32_t) ((qs_ptr[base + 2 * j + 0] >> sh) & 0xFu);
                                const uint32_t q1 = (uint32_t) ((qs_ptr[base + 2 * j + 1] >> sh) & 0xFu);
                                w |= (q0 << (4 * j)) | (q1 << (16 + 4 * j));
                            }
                            return w;
                        };
                        uint32_t qv[4] = { pack8(0), pack8(8), pack8(16), pack8(24) };
                        std::memcpy(tile + 512u + (size_t) sb8 * 512u + (size_t) r * 16u, qv, 16u);
                    }
                }
            }
            std::memcpy(src_band, tmp.data(), band_bytes);
        }
    };

    if (n_thr <= 1) {
        worker(0, n_bands);
    } else {
        std::vector<std::thread> threads;
        threads.reserve((size_t) n_thr);
        for (int t = 0; t < n_thr; ++t) {
            const int64_t b0 = (n_bands * t) / n_thr;
            const int64_t b1 = (n_bands * (t + 1)) / n_thr;
            if (b0 < b1) {
                threads.emplace_back(worker, b0, b1);
            }
        }
        for (auto & th : threads) {
            th.join();
        }
    }
}

struct q4k_planar_dev_cache {
    std::mutex mu;
    std::unordered_map<const void *, ggml_cuda_q4k_planar_info> map;
    std::unordered_set<const void *> rejected;
    size_t     host_tensor_count = 0;
    uint32_t * d_done_cnt        = nullptr;
    size_t     done_cap          = 0;

    // Reusable 32 MiB VRAM scratch: used as repack tmp in prepare(), then as prefill F16-X activation cache (0 extra VRAM).
    char     * d_scratch         = nullptr;
    size_t     scratch_cap       = 0;
    bool       x16_valid         = false;
    uintptr_t  x16_src_begin     = 0;
    uintptr_t  x16_src_end       = 0;
    int64_t    x16_K             = 0;
    int64_t    x16_M             = 0;
    size_t     x16_nbx           = 0;

    // Async double-buffered ping-pong H2D state for host-streamed planar Q4_K weights during prefill.
    char       * hs_staging[2]    = { nullptr, nullptr };
    size_t       hs_staging_cap   = 0;
    cudaStream_t hs_stream        = nullptr;
    cudaEvent_t  hs_ev_h2d[2]     = { nullptr, nullptr };
    cudaEvent_t  hs_ev_comp[2]    = { nullptr, nullptr };
    struct hs_entry {
        const void * host_ptr;
        size_t       bytes;
    };
    std::vector<hs_entry> hs_queue;
    size_t       hs_cursor        = 0;
    bool         hs_active        = false;
    bool         hs_comp_pending[2] = { false, false };
};

static q4k_planar_dev_cache g_q4k_planar_cache[GGML_CUDA_MAX_DEVICES];
static std::mutex g_q4k_host_repacked_mu;
static std::unordered_set<const void *> g_q4k_host_repacked;

static bool q4k_planar_ensure_scratch(const int device, const size_t min_bytes) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES || min_bytes == 0) {
        return false;
    }
    const size_t want = (min_bytes + 255u) & ~size_t(255u);
    auto & cache = g_q4k_planar_cache[device];
    if (cache.d_scratch && cache.scratch_cap >= want) {
        return true;
    }
    char * p = nullptr;
    if (cudaMalloc((void **) &p, want) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (cache.d_scratch) {
        (void) cudaFree(cache.d_scratch);
    }
    cache.d_scratch   = p;
    cache.scratch_cap = want;
    cache.x16_valid   = false;
    return true;
}

static bool q4k_host_stream_ensure_staging(const int device, const size_t min_bytes) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES || min_bytes == 0) {
        return false;
    }
    const size_t want = (min_bytes + 255u) & ~size_t(255u);
    auto & cache = g_q4k_planar_cache[device];
    if (!cache.hs_stream) {
        if (cudaStreamCreateWithFlags(&cache.hs_stream, cudaStreamNonBlocking) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    for (int s = 0; s < 2; ++s) {
        if (!cache.hs_ev_h2d[s]) {
            if (cudaEventCreateWithFlags(&cache.hs_ev_h2d[s], cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
        }
        if (!cache.hs_ev_comp[s]) {
            if (cudaEventCreateWithFlags(&cache.hs_ev_comp[s], cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
        }
    }
    if (cache.hs_staging[0] && cache.hs_staging[1] && cache.hs_staging_cap >= want) {
        return true;
    }
    // Wait for any in-flight compute or H2D before reallocating staging buffers.
    if (cache.hs_stream) {
        (void) cudaStreamSynchronize(cache.hs_stream);
    }
    if (cache.hs_comp_pending[0] || cache.hs_comp_pending[1]) {
        (void) cudaDeviceSynchronize();
        cache.hs_comp_pending[0] = false;
        cache.hs_comp_pending[1] = false;
    }
    char * p0 = nullptr;
    char * p1 = nullptr;
    if (cudaMalloc((void **) &p0, want) != cudaSuccess ||
        cudaMalloc((void **) &p1, want) != cudaSuccess) {
        (void) cudaGetLastError();
        if (p0) (void) cudaFree(p0);
        if (p1) (void) cudaFree(p1);
        return false;
    }
    if (cache.hs_staging[0]) (void) cudaFree(cache.hs_staging[0]);
    if (cache.hs_staging[1]) (void) cudaFree(cache.hs_staging[1]);
    cache.hs_staging[0]  = p0;
    cache.hs_staging[1]  = p1;
    cache.hs_staging_cap = want;
    return true;
}

static uint32_t * q4k_planar_get_done_cnt(const int device, const size_t n_bands) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES || n_bands == 0) {
        return nullptr;
    }
    auto & cache = g_q4k_planar_cache[device];
    std::lock_guard<std::mutex> lk(cache.mu);
    if (cache.d_done_cnt && cache.done_cap >= n_bands) {
        return cache.d_done_cnt;
    }
    return nullptr;
}

static void q4k_planar_ensure_done_cnt(const int device, const size_t min_bands) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return;
    }
    const size_t want = std::max<size_t>(min_bands, 8192u);
    auto & cache = g_q4k_planar_cache[device];
    std::lock_guard<std::mutex> lk(cache.mu);
    if (cache.d_done_cnt && cache.done_cap >= want) {
        return;
    }
    uint32_t * p = nullptr;
    if (cudaMalloc(&p, want * sizeof(uint32_t)) == cudaSuccess) {
        if (cudaMemset(p, 0, want * sizeof(uint32_t)) == cudaSuccess && cudaStreamSynchronize(0) == cudaSuccess) {
            if (cache.d_done_cnt) {
                (void) cudaFree(cache.d_done_cnt);
            }
            cache.d_done_cnt = p;
            cache.done_cap   = want;
        } else {
            (void) cudaFree(p);
            (void) cudaGetLastError();
        }
    } else {
        (void) cudaGetLastError();
    }
}

static int q4k_planar_choose_splitk(const int device, const int64_t n_bands, const int64_t n_sb, const bool is_glu = false) {
    static const int sk_env = []() {
        const char * e = getenv("GGML_CUDA_Q4K_PLANAR_SPLITK");
        return (e && *e) ? atoi(e) : -1; // -1 = auto, 0/1 = off, 2..16 = force
    }();
    static const int twg_env = []() {
        const char * e = getenv("GGML_CUDA_Q4K_PLANAR_TWG");
        return (e && *e) ? atoi(e) : 24; // target WGs per WGP (12 per CU on RDNA3/4 -> ~1008 WGs on 7900 XT)
    }();
    if (sk_env == 0 || sk_env == 1) {
        return 1;
    }
    const int max_by_sb = std::max<int>(1, (int) (n_sb / 2));
    if (sk_env >= 2) {
        return std::min<int>(sk_env, max_by_sb);
    }
    const int n_sm = std::max(1, ggml_cuda_info().devices[device].nsm);
    // On RDNA3/4, HIP multiProcessorCount reports WGP count (42 on 7900 XT = 84 CUs = 168 SIMDs).
    // Fused GLU reads 2x weight tensors per WG (gate+up), so 624 bands on 1x GPU already saturates HBM at sk=1,
    // while 312 bands on 2x TP benefits from sk=2.
    const int64_t target_wgs = is_glu ? (int64_t) n_sm * 14
                                      : (int64_t) n_sm * std::max(8, twg_env);
    if (n_bands >= target_wgs || n_sb < 4) {
        return 1;
    }
    int sk = (int) ((target_wgs + n_bands - 1) / n_bands);
    sk = std::min<int>(sk, 8);
    sk = std::min<int>(sk, max_by_sb);
    return std::max(1, sk);
}

} // namespace
#endif // defined(GGML_USE_HIP)

bool ggml_cuda_q4k_planar_enabled() {
#if defined(Q4K_PLANAR_HIP)
    static const bool on = getenv("GGML_CUDA_Q4K_PLANAR") && atoi(getenv("GGML_CUDA_Q4K_PLANAR")) != 0;
    return on;
#else
    return false;
#endif
}

bool ggml_cuda_q4k_host_stream_enabled() {
#if defined(Q4K_PLANAR_HIP)
    static const bool on = getenv("GGML_CUDA_Q4K_HOST_STREAM") && atoi(getenv("GGML_CUDA_Q4K_HOST_STREAM")) != 0;
    return on && ggml_cuda_q4k_planar_enabled();
#else
    return false;
#endif
}

int ggml_cuda_q4k_planar_max_decode_t() {
#if defined(Q4K_PLANAR_HIP)
    static const int max_t = []() {
        const char * e = getenv("GGML_CUDA_Q4K_PLANAR_MAX_DECODE_T");
        const int v = (e && *e) ? atoi(e) : 128;
        return std::max(16, std::min(v, 128));
    }();
    return max_t;
#else
    return 16;
#endif
}

bool ggml_cuda_q4k_planar_lookup(int device, const void * ptr, ggml_cuda_q4k_planar_info * out) {
#if defined(Q4K_PLANAR_HIP)
    if (!ggml_cuda_q4k_planar_enabled() || !ptr || device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    auto & cache = g_q4k_planar_cache[device];
    std::lock_guard<std::mutex> lk(cache.mu);
    const auto it = cache.map.find(ptr);
    if (it == cache.map.end()) {
        return false;
    }
    if (out) {
        *out = it->second;
    }
    return true;
#else
    GGML_UNUSED_VARS(device, ptr, out);
    return false;
#endif
}

void ggml_cuda_q4k_planar_release(int device, const void * base, size_t size) {
#if defined(Q4K_PLANAR_HIP)
    if (!base || size == 0 || device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return;
    }
    const uintptr_t lo = (uintptr_t) base;
    const uintptr_t hi = lo + size;
    char * free_hs0 = nullptr;
    char * free_hs1 = nullptr;
    char * free_scr = nullptr;
    cudaStream_t sync_hs = nullptr;
    bool need_dev_sync = false;
    {
        auto & cache = g_q4k_planar_cache[device];
        std::lock_guard<std::mutex> lk(cache.mu);
        for (auto it = cache.map.begin(); it != cache.map.end(); ) {
            const uintptr_t p = (uintptr_t) it->first;
            if (p >= lo && p < hi) {
                if (it->second.is_host && cache.host_tensor_count > 0) {
                    --cache.host_tensor_count;
                }
                it = cache.map.erase(it);
            } else {
                ++it;
            }
        }
        for (auto it = cache.rejected.begin(); it != cache.rejected.end(); ) {
            const uintptr_t p = (uintptr_t) *it;
            if (p >= lo && p < hi) {
                it = cache.rejected.erase(it);
            } else {
                ++it;
            }
        }
        cache.x16_valid = false;
        if (cache.host_tensor_count == 0 && (cache.hs_staging[0] || cache.hs_staging[1])) {
            free_hs0 = cache.hs_staging[0];
            free_hs1 = cache.hs_staging[1];
            cache.hs_staging[0]  = nullptr;
            cache.hs_staging[1]  = nullptr;
            cache.hs_staging_cap = 0;
            cache.hs_active      = false;
            cache.hs_queue.clear();
            cache.hs_cursor      = 0;
            sync_hs = cache.hs_stream;
            if (cache.hs_comp_pending[0] || cache.hs_comp_pending[1]) {
                need_dev_sync = true;
                cache.hs_comp_pending[0] = false;
                cache.hs_comp_pending[1] = false;
            }
        }
        if (cache.map.empty() && cache.d_scratch) {
            free_scr = cache.d_scratch;
            cache.d_scratch   = nullptr;
            cache.scratch_cap = 0;
        }
    }
    {
        std::lock_guard<std::mutex> lk(g_q4k_host_repacked_mu);
        for (auto it = g_q4k_host_repacked.begin(); it != g_q4k_host_repacked.end(); ) {
            const uintptr_t p = (uintptr_t) *it;
            if (p >= lo && p < hi) {
                it = g_q4k_host_repacked.erase(it);
            } else {
                ++it;
            }
        }
    }
    if (free_hs0 || free_hs1 || free_scr) {
        ggml_cuda_set_device(device);
        if (sync_hs) {
            (void) cudaStreamSynchronize(sync_hs);
        }
        if (need_dev_sync) {
            (void) cudaDeviceSynchronize();
        }
        if (free_hs0) (void) cudaFree(free_hs0);
        if (free_hs1) (void) cudaFree(free_hs1);
        if (free_scr) (void) cudaFree(free_scr);
        (void) cudaGetLastError();
    }
#else
    GGML_UNUSED_VARS(device, base, size);
#endif
}

void ggml_cuda_q4k_planar_prepare(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph) {
#if defined(Q4K_PLANAR_HIP)
    if (!ggml_cuda_q4k_planar_enabled() || !cgraph || ctx.device < 0 || ctx.device >= GGML_CUDA_MAX_DEVICES) {
        return;
    }
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!(GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc))) {
        return;
    }
    cudaStream_t stream = ctx.stream();
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return;
    }
    (void) cudaGetLastError();

    static const bool allow_head = !getenv("GGML_CUDA_Q4K_PLANAR_HEAD") || atoi(getenv("GGML_CUDA_Q4K_PLANAR_HEAD")) != 0;
    const bool host_stream_on = ggml_cuda_q4k_host_stream_enabled();

    std::unordered_set<const void *> forbidden;
    std::vector<const ggml_tensor *> candidates;
    std::unordered_set<const void *> cand_seen;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * n = cgraph->nodes[i];
        if (!n) {
            continue;
        }
        if (n->view_src && n->view_src->type == GGML_TYPE_Q4_K && n->view_src->data) {
            forbidden.insert(n->view_src->data);
        }
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * src = n->src[s];
            if (!src) {
                continue;
            }
            if (src->view_src && src->view_src->type == GGML_TYPE_Q4_K && src->view_src->data) {
                forbidden.insert(src->view_src->data);
            }
            if (src->type == GGML_TYPE_Q4_K && src->data) {
                const ggml_prec acc_p = (ggml_prec) ggml_get_op_params_i32(n, 0);
                const ggml_prec src_p = (ggml_prec) ggml_get_op_params_i32(n, 3);
                const bool is_standard_mm_w = (n->op == GGML_OP_MUL_MAT && s == 0 &&
                        n->src[1] && n->src[1]->type == GGML_TYPE_F32 && n->type == GGML_TYPE_F32 &&
                        (acc_p == GGML_PREC_DEFAULT || acc_p == GGML_PREC_F16) &&
                        (src_p == GGML_PREC_DEFAULT || src_p == GGML_PREC_F16) &&
                        src->ne[2] == 1 && src->ne[3] == 1 &&
                        n->src[1]->ne[2] == 1 && n->src[1]->ne[3] == 1);
                if (!is_standard_mm_w) {
                    forbidden.insert(src->data);
                }
            }
        }
        if (n->op == GGML_OP_MUL_MAT && n->src[0] && n->src[0]->type == GGML_TYPE_Q4_K) {
            const ggml_tensor * w = n->src[0];
            const bool is_head = (std::strcmp(w->name, "output.weight") == 0 || std::strstr(w->name, "output_head") != nullptr);
            const bool is_host_buf = w->buffer && ggml_backend_buffer_is_host(w->buffer);
            bool host_ok = false;
            if (is_host_buf && host_stream_on && w->data &&
                    ggml_cuda_mapped_host_is_registered(w->data) &&
                    ggml_cuda_mapped_host_resolve(w->data) != nullptr) {
                const char * bname = ggml_backend_buffer_name(w->buffer);
                host_ok = !(bname && std::strstr(bname, "Mapped") != nullptr);
            }
            if (w->op == GGML_OP_NONE && w->view_src == nullptr && w->data &&
                    w->buffer && (!is_host_buf || host_ok) &&
                    ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                    w->ne[2] == 1 && w->ne[3] == 1 &&
                    w->ne[0] >= 256 && (w->ne[0] % 256) == 0 &&
                    w->ne[1] >= 32  && (w->ne[1] % 32)  == 0 &&
                    w->nb[0] == sizeof(block_q4_K) && w->nb[1] == ggml_row_size(GGML_TYPE_Q4_K, w->ne[0]) &&
                    ((uintptr_t) w->data % 16) == 0 &&
                    std::strstr(w->name, "embd") == nullptr &&
                    (!is_head || allow_head)) {
                if (cand_seen.insert(w->data).second) {
                    candidates.push_back(w);
                }
            }
        }
    }

    if (candidates.empty()) {
        return;
    }

    auto & cache = g_q4k_planar_cache[ctx.device];
    std::vector<const ggml_tensor *> to_convert_vram;
    std::vector<const ggml_tensor *> to_convert_host;
    size_t max_chunk_bytes = 0;
    constexpr size_t kCapChunkBytes = 32u * 1024u * 1024u;
    {
        std::lock_guard<std::mutex> lk(cache.mu);
        for (const void * fp : forbidden) {
            if (cache.map.find(fp) == cache.map.end()) {
                cache.rejected.insert(fp);
            }
        }
        for (const ggml_tensor * w : candidates) {
            if (cache.map.find(w->data) != cache.map.end() || cache.rejected.find(w->data) != cache.rejected.end()) {
                continue;
            }
            if (forbidden.find(w->data) != forbidden.end()) {
                cache.rejected.insert(w->data);
                continue;
            }
            if (ggml_backend_buffer_is_host(w->buffer)) {
                to_convert_host.push_back(w);
            } else {
                const size_t band_bytes = (size_t) (w->ne[0] / 256) * Q4K_TILE_BYTES;
                const size_t n_bands    = (size_t) (w->ne[1] / 32);
                const size_t c_bands    = std::min<size_t>(n_bands, std::max<size_t>(1u, kCapChunkBytes / band_bytes));
                max_chunk_bytes = std::max(max_chunk_bytes, c_bands * band_bytes);
                to_convert_vram.push_back(w);
            }
        }
    }

    if (to_convert_vram.empty() && to_convert_host.empty()) {
        return;
    }

    // Persistent 32 MiB VRAM scratch replaces the old 32 MiB ctx.pool() repack temp and is reused
    // during prefill as the F16 activation cache (0 extra VRAM vs baseline).
    const size_t want_scratch = std::max<size_t>(max_chunk_bytes, kCapChunkBytes);
    const bool has_scratch = q4k_planar_ensure_scratch(ctx.device, want_scratch);

    size_t total_vram_bytes = 0;
    if (!to_convert_vram.empty()) {
        char * tmp_ptr = has_scratch ? cache.d_scratch : nullptr;
        ggml_cuda_pool_alloc<char> tmp_pool;
        if (!tmp_ptr) {
            tmp_pool.alloc(ctx.pool(), max_chunk_bytes);
            tmp_ptr = tmp_pool.get();
        }
        for (const ggml_tensor * w : to_convert_vram) {
            const int64_t K          = w->ne[0];
            const int64_t N          = w->ne[1];
            const int64_t n_sb       = K / 256;
            const int64_t n_bands    = N / 32;
            const size_t  band_bytes = (size_t) n_sb * Q4K_TILE_BYTES;
            const int64_t c_bands    = (int64_t) std::min<size_t>((size_t) n_bands, std::max<size_t>(1u, kCapChunkBytes / band_bytes));

            for (int64_t b0 = 0; b0 < n_bands; b0 += c_bands) {
                const int64_t nb = std::min<int64_t>(c_bands, n_bands - b0);
                const size_t  chunk_bytes = (size_t) nb * band_bytes;
                char * w_chunk = (char *) w->data + (size_t) b0 * band_bytes;
                const unsigned grid = (unsigned) std::min<int64_t>((nb * n_sb * 32 + 255) / 256, 8192);
                k_q4k_to_planar<<<grid, 256, 0, stream>>>(w_chunk, tmp_ptr, nb, n_sb);
                CUDA_CHECK(cudaMemcpyAsync(w_chunk, tmp_ptr, chunk_bytes, cudaMemcpyDeviceToDevice, stream));
            }
            total_vram_bytes += ggml_nbytes(w);
        }
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(stream));
    }

    size_t total_host_bytes = 0;
    std::vector<std::pair<const ggml_tensor *, const void *>> ready_host;
    if (!to_convert_host.empty()) {
        ready_host.reserve(to_convert_host.size());
        for (const ggml_tensor * w : to_convert_host) {
            void * dev_ptr = nullptr;
            if (cudaHostGetDevicePointer(&dev_ptr, (void *) w->data, 0) != cudaSuccess || !dev_ptr) {
                (void) cudaGetLastError();
                dev_ptr = const_cast<void *>(ggml_cuda_mapped_host_resolve(w->data));
            }
            if (!dev_ptr) {
                continue;
            }
            bool need_repack = false;
            {
                std::lock_guard<std::mutex> lk(g_q4k_host_repacked_mu);
                need_repack = g_q4k_host_repacked.insert(w->data).second;
            }
            if (need_repack) {
                q4k_repack_host_inplace((char *) w->data, w->ne[1], w->ne[0]);
            }
            ready_host.emplace_back(w, (const void *) dev_ptr);
            total_host_bytes += ggml_nbytes(w);
        }
    }

    {
        std::lock_guard<std::mutex> lk(cache.mu);
        for (const ggml_tensor * w : to_convert_vram) {
            cache.map[w->data] = ggml_cuda_q4k_planar_info{ w->ne[0], w->ne[1], false, w->data };
        }
        for (const auto & hp : ready_host) {
            const ggml_tensor * w = hp.first;
            cache.map[w->data] = ggml_cuda_q4k_planar_info{ w->ne[0], w->ne[1], true, hp.second };
            ++cache.host_tensor_count;
        }
        cache.x16_valid = false;
    }
    q4k_planar_ensure_done_cnt(ctx.device, 8192u);
    if (!to_convert_vram.empty()) {
        GGML_LOG_INFO("[q4k-planar] dev=%d converted %zu VRAM Q4_K weight tensors in-place (%.1f MiB, 0 extra VRAM)\n",
                ctx.device, to_convert_vram.size(), (double) total_vram_bytes / (1024.0 * 1024.0));
    }
    if (!ready_host.empty()) {
        GGML_LOG_INFO("[q4k-planar] dev=%d converted %zu mapped-host Q4_K weight tensors in-place (%.1f MiB, PCIe host-stream ready)\n",
                ctx.device, ready_host.size(), (double) total_host_bytes / (1024.0 * 1024.0));
    }
#else
    GGML_UNUSED_VARS(ctx, cgraph);
#endif
}

bool ggml_cuda_q4k_planar_needs_host_stream_prefill(int device, const ggml_cgraph * cgraph) {
#if defined(Q4K_PLANAR_HIP)
    if (!cgraph || device < 0 || device >= GGML_CUDA_MAX_DEVICES || !ggml_cuda_q4k_host_stream_enabled()) {
        return false;
    }
    auto & cache = g_q4k_planar_cache[device];
    std::lock_guard<std::mutex> lk(cache.mu);
    if (cache.host_tensor_count == 0) {
        return false;
    }
    const int max_decode_t = ggml_cuda_q4k_planar_max_decode_t();
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * n = cgraph->nodes[i];
        if (!n || (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        if (n->op == GGML_OP_MUL_MAT && n->src[0] && n->src[1] &&
                n->src[0]->type == GGML_TYPE_Q4_K && n->src[1]->ne[1] > max_decode_t) {
            const auto it = cache.map.find(n->src[0]->data);
            if (it != cache.map.end() && it->second.is_host) {
                return true;
            }
        }
    }
    return false;
#else
    GGML_UNUSED_VARS(device, cgraph);
    return false;
#endif
}

void ggml_cuda_q4k_planar_begin_graph(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, bool use_cuda_graph) {
#if defined(Q4K_PLANAR_HIP)
    if (!ggml_cuda_q4k_planar_enabled() || !cgraph || ctx.device < 0 || ctx.device >= GGML_CUDA_MAX_DEVICES) {
        return;
    }
    auto & cache = g_q4k_planar_cache[ctx.device];
    cache.x16_valid = false;
    cache.hs_active = false;
    cache.hs_queue.clear();
    cache.hs_cursor = 0;

    if (use_cuda_graph || !ggml_cuda_q4k_host_stream_enabled()) {
        return;
    }
    size_t n_host = 0;
    {
        std::lock_guard<std::mutex> lk(cache.mu);
        n_host = cache.host_tensor_count;
    }
    if (n_host == 0) {
        return;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(ctx.stream(), &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        return;
    }
    (void) cudaGetLastError();

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const int max_decode_t = ggml_cuda_q4k_planar_max_decode_t();
    size_t max_bytes = 0;
    {
        std::lock_guard<std::mutex> lk(cache.mu);
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            const ggml_tensor * n = cgraph->nodes[i];
            if (!n || (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                continue;
            }
            if (n->op != GGML_OP_MUL_MAT || !n->src[0] || !n->src[1] ||
                    n->src[0]->type != GGML_TYPE_Q4_K || n->src[1]->ne[1] <= max_decode_t) {
                continue;
            }
            const auto it = cache.map.find(n->src[0]->data);
            if (it == cache.map.end() || !it->second.is_host) {
                continue;
            }
            if (!ggml_cuda_q4k_planar_prefill_applies(cc, n->src[0], n->src[1], n, it->second)) {
                continue;
            }
            const size_t nb = ggml_nbytes(n->src[0]);
            max_bytes = std::max(max_bytes, nb);
            cache.hs_queue.push_back({ n->src[0]->data, nb });
        }
    }

    if (cache.hs_queue.empty()) {
        return;
    }
    if (!q4k_host_stream_ensure_staging(ctx.device, max_bytes)) {
        cache.hs_queue.clear();
        return;
    }
    // Wait for any previous graph's compute on slot 0 before overwriting hs_staging[0].
    if (cache.hs_comp_pending[0]) {
        CUDA_CHECK(cudaStreamWaitEvent(cache.hs_stream, cache.hs_ev_comp[0], 0));
        cache.hs_comp_pending[0] = false;
    }
    CUDA_CHECK(cudaMemcpyAsync(cache.hs_staging[0], cache.hs_queue[0].host_ptr,
            cache.hs_queue[0].bytes, cudaMemcpyHostToDevice, cache.hs_stream));
    CUDA_CHECK(cudaEventRecord(cache.hs_ev_h2d[0], cache.hs_stream));
    cache.hs_cursor = 0;
    cache.hs_active = true;
#else
    GGML_UNUSED_VARS(ctx, cgraph, use_cuda_graph);
#endif
}

void ggml_cuda_q4k_planar_written(int device, const ggml_tensor * node) {
#if defined(Q4K_PLANAR_HIP)
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES || !node) {
        return;
    }
    auto & cache = g_q4k_planar_cache[device];
    if (!cache.x16_valid) {
        return;
    }
    const ggml_tensor * root = node->view_src ? node->view_src : node;
    if (!root->data) {
        cache.x16_valid = false;
        return;
    }
    const uintptr_t w0 = (uintptr_t) root->data;
    const uintptr_t w1 = w0 + ggml_nbytes(root);
    if (w0 < cache.x16_src_end && cache.x16_src_begin < w1) {
        cache.x16_valid = false;
    }
#else
    GGML_UNUSED_VARS(device, node);
#endif
}

void ggml_cuda_q4k_planar_end_graph(ggml_backend_cuda_context & ctx) {
#if defined(Q4K_PLANAR_HIP)
    if (ctx.device < 0 || ctx.device >= GGML_CUDA_MAX_DEVICES) {
        return;
    }
    auto & cache = g_q4k_planar_cache[ctx.device];
    cache.x16_valid = false;
    if (cache.hs_active) {
        if (cache.hs_cursor < cache.hs_queue.size() && cache.hs_stream) {
            (void) cudaStreamSynchronize(cache.hs_stream);
        }
        cache.hs_active = false;
        cache.hs_queue.clear();
        cache.hs_cursor = 0;
    }
#else
    GGML_UNUSED_VARS(ctx);
#endif
}

bool ggml_cuda_q4k_planar_decode_applies(
        int cc, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst,
        const ggml_cuda_q4k_planar_info & info) {
#if defined(Q4K_PLANAR_HIP)
    if (!dst) {
        return false;
    }
    const ggml_prec acc_p = (ggml_prec) ggml_get_op_params_i32(dst, 0);
    const ggml_prec src_p = (ggml_prec) ggml_get_op_params_i32(dst, 3);
    if ((acc_p != GGML_PREC_DEFAULT && acc_p != GGML_PREC_F16) ||
        (src_p != GGML_PREC_DEFAULT && src_p != GGML_PREC_F16)) {
        return false;
    }
    return (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc)) &&
        src0 && src1 && dst &&
        src0->ne[0] == info.K && src0->ne[1] == info.N &&
        src0->ne[2] == 1 && src0->ne[3] == 1 &&
        src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        src1->ne[0] == info.K && src1->ne[1] >= 1 && src1->ne[1] <= ggml_cuda_q4k_planar_max_decode_t() &&
        src1->ne[2] == 1 && src1->ne[3] == 1 &&
        dst->ne[0] == info.N && dst->ne[1] == src1->ne[1] &&
        dst->ne[2] == 1 && dst->ne[3] == 1 &&
        src1->nb[0] == sizeof(float) && (src1->nb[1] % 16) == 0 && ((uintptr_t) src1->data % 16) == 0 &&
        dst->nb[0] == sizeof(float) && (dst->nb[1] % sizeof(float)) == 0;
#else
    GGML_UNUSED_VARS(cc, src0, src1, dst, info);
    return false;
#endif
}

void ggml_cuda_q4k_planar_decode_f32(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        ggml_tensor * dst, const ggml_cuda_q4k_planar_info & info,
        float pre_scale, float softcap) {
#if defined(Q4K_PLANAR_HIP)
    const int    T         = (int) src1->ne[1];
    const int    N         = (int) info.N;
    const int    n_sb      = (int) (info.K / 256);
    const int    n_bands   = N / 32;
    const size_t ldy       = dst->nb[1] / sizeof(float);
    const char * w_ptr     = (const char *) (info.dev_ptr ? info.dev_ptr : src0->data);
    cudaStream_t stream    = ctx.stream();

    if (q4k_planar_use_lds_sk(T, n_bands)) {
        k_q4k_decode_wmma_512<<<(unsigned) n_bands, 512, 0, stream>>>(
            w_ptr, (const char *) src1->data, (float *) dst->data,
            T, n_sb, src1->nb[1], ldy, pre_scale, softcap);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const bool   use_mt2   = (T > 16);
    const int    bm        = use_mt2 ? 32 : 16;
    const int    n_mblocks = use_mt2 ? ((T + 31) / 32) : 1;
    const size_t n_done    = (size_t) n_bands * (size_t) n_mblocks;
    uint32_t *   d_cnt     = q4k_planar_get_done_cnt(ctx.device, n_done);
    const int    split_k   = d_cnt ? q4k_planar_choose_splitk(ctx.device, (int64_t) n_done, n_sb, false) : 1;

    if (split_k <= 1) {
        const dim3 grid((unsigned) n_bands, 1u, (unsigned) n_mblocks);
        if (!use_mt2) {
            k_q4k_decode_wmma<1><<<grid, 64, 0, stream>>>(
                w_ptr, (const char *) src1->data, (float *) dst->data,
                nullptr, nullptr, T, N, n_sb, src1->nb[1], ldy, 1, pre_scale, softcap);
        } else {
            k_q4k_decode_wmma<2><<<grid, 64, 0, stream>>>(
                w_ptr, (const char *) src1->data, (float *) dst->data,
                nullptr, nullptr, T, N, n_sb, src1->nb[1], ldy, 1, pre_scale, softcap);
        }
    } else {
        const size_t p_elems = n_done * (size_t) split_k * (size_t) bm * 32u;
        ggml_cuda_pool_alloc<float> partial(ctx.pool(), p_elems);
        const dim3 grid((unsigned) n_bands, (unsigned) split_k, (unsigned) n_mblocks);
        if (!use_mt2) {
            k_q4k_decode_wmma<1><<<grid, 64, 0, stream>>>(
                w_ptr, (const char *) src1->data, (float *) dst->data,
                partial.get(), d_cnt, T, N, n_sb, src1->nb[1], ldy, split_k, pre_scale, softcap);
        } else {
            k_q4k_decode_wmma<2><<<grid, 64, 0, stream>>>(
                w_ptr, (const char *) src1->data, (float *) dst->data,
                partial.get(), d_cnt, T, N, n_sb, src1->nb[1], ldy, split_k, pre_scale, softcap);
        }
    }
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED_VARS(ctx, src0, src1, dst, info, pre_scale, softcap);
#endif
}

bool ggml_cuda_q4k_planar_glu_applies(
        int cc, const ggml_tensor * w_gate, const ggml_tensor * w_up, const ggml_tensor * src1,
        const ggml_tensor * glu) {
#if defined(Q4K_PLANAR_HIP)
    if (!(GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc))) {
        return false;
    }
    if (!w_gate || !w_up || !src1 || !glu || w_gate->type != GGML_TYPE_Q4_K || w_up->type != GGML_TYPE_Q4_K) {
        return false;
    }
    if (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || ggml_get_op_params_i32(glu, 1) != 0) {
        return false;
    }
    const int dev = ggml_cuda_get_device();
    ggml_cuda_q4k_planar_info ig, iu;
    if (!ggml_cuda_q4k_planar_lookup(dev, w_gate->data, &ig) || !ggml_cuda_q4k_planar_lookup(dev, w_up->data, &iu)) {
        return false;
    }
    return ig.K == iu.K && ig.N == iu.N &&
        w_gate->ne[0] == ig.K && w_gate->ne[1] == ig.N && w_gate->ne[2] == 1 && w_gate->ne[3] == 1 &&
        w_up->ne[0]   == iu.K && w_up->ne[1]   == iu.N && w_up->ne[2]   == 1 && w_up->ne[3]   == 1 &&
        src1->type == GGML_TYPE_F32 && glu->type == GGML_TYPE_F32 &&
        src1->ne[0] == ig.K && src1->ne[1] >= 1 && src1->ne[1] <= ggml_cuda_q4k_planar_max_decode_t() &&
        src1->ne[2] == 1 && src1->ne[3] == 1 &&
        glu->ne[0] == ig.N && glu->ne[1] == src1->ne[1] && glu->ne[2] == 1 && glu->ne[3] == 1 &&
        src1->nb[0] == sizeof(float) && (src1->nb[1] % 16) == 0 && ((uintptr_t) src1->data % 16) == 0 &&
        glu->nb[0] == sizeof(float) && (glu->nb[1] % sizeof(float)) == 0;
#else
    GGML_UNUSED_VARS(cc, w_gate, w_up, src1, glu);
    return false;
#endif
}

void ggml_cuda_q4k_planar_glu_f32(
        ggml_backend_cuda_context & ctx, const ggml_tensor * w_gate, const ggml_tensor * w_up,
        const ggml_tensor * src1, ggml_tensor * glu) {
#if defined(Q4K_PLANAR_HIP)
    ggml_cuda_q4k_planar_info ig{}, iu{};
    const bool has_g = ggml_cuda_q4k_planar_lookup(ctx.device, w_gate->data, &ig);
    const bool has_u = ggml_cuda_q4k_planar_lookup(ctx.device, w_up->data, &iu);
    const char * wg_ptr    = (const char *) ((has_g && ig.dev_ptr) ? ig.dev_ptr : w_gate->data);
    const char * wu_ptr    = (const char *) ((has_u && iu.dev_ptr) ? iu.dev_ptr : w_up->data);
    const int    T         = (int) src1->ne[1];
    const int    N         = (int) w_gate->ne[1];
    const int    n_sb      = (int) (w_gate->ne[0] / 256);
    const int    n_bands   = N / 32;
    const size_t ldy       = glu->nb[1] / sizeof(float);
    cudaStream_t stream    = ctx.stream();

    if (q4k_planar_use_lds_sk(T, n_bands)) {
        k_q4k_glu_wmma_512<<<(unsigned) n_bands, 512, 0, stream>>>(
            wg_ptr, wu_ptr,
            (const char *) src1->data, (float *) glu->data,
            T, n_sb, src1->nb[1], ldy);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const bool   use_mt2   = (T > 16);
    const int    bm        = use_mt2 ? 32 : 16;
    const int    n_mblocks = use_mt2 ? ((T + 31) / 32) : 1;
    const size_t n_done    = (size_t) n_bands * (size_t) n_mblocks;
    uint32_t *   d_cnt     = q4k_planar_get_done_cnt(ctx.device, n_done);
    const int    split_k   = d_cnt ? q4k_planar_choose_splitk(ctx.device, (int64_t) n_done, n_sb, true) : 1;

    if (split_k <= 1) {
        const dim3 grid((unsigned) n_bands, 1u, (unsigned) n_mblocks);
        if (!use_mt2) {
            k_q4k_glu_wmma<1><<<grid, 64, 0, stream>>>(
                wg_ptr, wu_ptr,
                (const char *) src1->data, (float *) glu->data,
                nullptr, nullptr, T, N, n_sb, src1->nb[1], ldy, 1);
        } else {
            k_q4k_glu_wmma<2><<<grid, 64, 0, stream>>>(
                wg_ptr, wu_ptr,
                (const char *) src1->data, (float *) glu->data,
                nullptr, nullptr, T, N, n_sb, src1->nb[1], ldy, 1);
        }
    } else {
        const size_t p_elems = n_done * (size_t) (2 * split_k) * (size_t) bm * 32u;
        ggml_cuda_pool_alloc<float> partial(ctx.pool(), p_elems);
        const dim3 grid((unsigned) n_bands, (unsigned) split_k, (unsigned) n_mblocks);
        if (!use_mt2) {
            k_q4k_glu_wmma<1><<<grid, 64, 0, stream>>>(
                wg_ptr, wu_ptr,
                (const char *) src1->data, (float *) glu->data,
                partial.get(), d_cnt, T, N, n_sb, src1->nb[1], ldy, split_k);
        } else {
            k_q4k_glu_wmma<2><<<grid, 64, 0, stream>>>(
                wg_ptr, wu_ptr,
                (const char *) src1->data, (float *) glu->data,
                partial.get(), d_cnt, T, N, n_sb, src1->nb[1], ldy, split_k);
        }
    }
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED_VARS(ctx, w_gate, w_up, src1, glu);
#endif
}

void ggml_cuda_q4k_planar_multi_f32(
        ggml_backend_cuda_context & ctx, const ggml_tensor * const * w, ggml_tensor * const * d,
        int n, const ggml_tensor * src1) {
#if defined(Q4K_PLANAR_HIP)
    GGML_ASSERT(n >= 1 && n <= 8);
    q4k_multi_args args{};
    args.n_mats = n;
    int total_bands = 0;
    for (int i = 0; i < n; ++i) {
        ggml_cuda_q4k_planar_info inf{};
        const bool has_i = ggml_cuda_q4k_planar_lookup(ctx.device, w[i]->data, &inf);
        args.w[i]   = (const char *) ((has_i && inf.dev_ptr) ? inf.dev_ptr : w[i]->data);
        args.dst[i] = (float *) d[i]->data;
        args.ldy[i] = d[i]->nb[1] / sizeof(float);
        total_bands += (int) (w[i]->ne[1] / 32);
        args.band_end[i] = total_bands;
    }
    args.total_n = total_bands * 32;
    const int    T         = (int) src1->ne[1];
    const int    n_sb      = (int) (w[0]->ne[0] / 256);
    cudaStream_t stream    = ctx.stream();

    if (q4k_planar_use_lds_sk(T, total_bands)) {
        k_q4k_multi_wmma_512<<<(unsigned) total_bands, 512, 0, stream>>>(
            args, (const char *) src1->data, T, n_sb, src1->nb[1]);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const bool   use_mt2   = (T > 16);
    const int    bm        = use_mt2 ? 32 : 16;
    const int    n_mblocks = use_mt2 ? ((T + 31) / 32) : 1;
    const size_t n_done    = (size_t) total_bands * (size_t) n_mblocks;
    uint32_t *   d_cnt     = q4k_planar_get_done_cnt(ctx.device, n_done);
    const int    split_k   = d_cnt ? q4k_planar_choose_splitk(ctx.device, (int64_t) n_done, n_sb, false) : 1;

    if (split_k <= 1) {
        const dim3 grid((unsigned) total_bands, 1u, (unsigned) n_mblocks);
        if (!use_mt2) {
            k_q4k_multi_wmma<1><<<grid, 64, 0, stream>>>(
                args, (const char *) src1->data, nullptr, nullptr, T, n_sb, src1->nb[1], 1);
        } else {
            k_q4k_multi_wmma<2><<<grid, 64, 0, stream>>>(
                args, (const char *) src1->data, nullptr, nullptr, T, n_sb, src1->nb[1], 1);
        }
    } else {
        const size_t p_elems = n_done * (size_t) split_k * (size_t) bm * 32u;
        ggml_cuda_pool_alloc<float> partial(ctx.pool(), p_elems);
        const dim3 grid((unsigned) total_bands, (unsigned) split_k, (unsigned) n_mblocks);
        if (!use_mt2) {
            k_q4k_multi_wmma<1><<<grid, 64, 0, stream>>>(
                args, (const char *) src1->data, partial.get(), d_cnt, T, n_sb, src1->nb[1], split_k);
        } else {
            k_q4k_multi_wmma<2><<<grid, 64, 0, stream>>>(
                args, (const char *) src1->data, partial.get(), d_cnt, T, n_sb, src1->nb[1], split_k);
        }
    }
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED_VARS(ctx, w, d, n, src1);
#endif
}

bool ggml_cuda_q4k_planar_prefill_applies(
        int cc, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst,
        const ggml_cuda_q4k_planar_info & info) {
#if defined(Q4K_PLANAR_HIP)
    if (!dst) {
        return false;
    }
    const ggml_prec acc_p = (ggml_prec) ggml_get_op_params_i32(dst, 0);
    const ggml_prec src_p = (ggml_prec) ggml_get_op_params_i32(dst, 3);
    if ((acc_p != GGML_PREC_DEFAULT && acc_p != GGML_PREC_F16) ||
        (src_p != GGML_PREC_DEFAULT && src_p != GGML_PREC_F16)) {
        return false;
    }
    return (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc)) &&
        src0 && src1 && dst &&
        src0->ne[0] == info.K && src0->ne[1] == info.N &&
        src0->ne[2] == 1 && src0->ne[3] == 1 &&
        src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        src1->ne[0] == info.K && src1->ne[1] > ggml_cuda_q4k_planar_max_decode_t() &&
        src1->ne[2] == 1 && src1->ne[3] == 1 &&
        dst->ne[0] == info.N && dst->ne[1] == src1->ne[1] &&
        dst->ne[2] == 1 && dst->ne[3] == 1 &&
        src1->nb[0] == sizeof(float) && (src1->nb[1] % 16) == 0 && ((uintptr_t) src1->data % 16) == 0 &&
        dst->nb[0] == sizeof(float) && (dst->nb[1] % sizeof(float)) == 0;
#else
    GGML_UNUSED_VARS(cc, src0, src1, dst, info);
    return false;
#endif
}

void ggml_cuda_q4k_planar_prefill_f16(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        ggml_tensor * dst, const ggml_cuda_q4k_planar_info & info,
        const half * x_f16_opt) {
#if defined(Q4K_PLANAR_HIP)
    const int    M      = (int) src1->ne[1];
    const int    N      = (int) info.N;
    const int    K      = (int) info.K;
    const size_t ldy    = dst->nb[1] / sizeof(float);
    cudaStream_t stream = ctx.stream();
    auto &       cache  = g_q4k_planar_cache[ctx.device];

    // 1) Resolve activation input: caller-provided F16 (e.g. fused SwiGLU), cached F16 in persistent 32 MiB
    //    scratch (reused across wq/wk/wv and ffn_gate/ffn_up), or direct F32 fallback.
    //    Run F32->F16 conversion BEFORE waiting on host-stream H2D so it overlaps with PCIe transfer.
    const char * x_ptr   = (const char *) src1->data;
    size_t       x_nbx   = src1->nb[1];
    bool         x_is_f16 = false;
    if (x_f16_opt != nullptr) {
        x_ptr    = (const char *) x_f16_opt;
        x_nbx    = (size_t) K * sizeof(half);
        x_is_f16 = true;
    } else if (ctx.curr_stream_no == 0 && M >= 256 && cache.d_scratch != nullptr &&
            src1->nb[1] == (size_t) K * sizeof(float) &&
            ((int64_t) K * (int64_t) M % 4) == 0 &&
            (size_t) K * (size_t) M * sizeof(half) <= cache.scratch_cap) {
        const uintptr_t s_begin = (uintptr_t) src1->data;
        if (cache.x16_valid && cache.x16_src_begin == s_begin &&
                cache.x16_K == K && cache.x16_M == M && cache.x16_nbx == src1->nb[1]) {
            x_ptr    = cache.d_scratch;
            x_nbx    = (size_t) K * sizeof(half);
            x_is_f16 = true;
        } else {
            const int64_t n4 = ((int64_t) K * (int64_t) M) / 4;
            const unsigned grid_c = (unsigned) std::min<int64_t>((n4 + 255) / 256, 4096);
            k_q4k_f32_to_f16<<<grid_c, 256, 0, stream>>>(
                (const float *) src1->data, (_Float16 *) cache.d_scratch, n4);
            cache.x16_valid     = true;
            cache.x16_src_begin = s_begin;
            cache.x16_src_end   = s_begin + ggml_nbytes(src1);
            cache.x16_K         = K;
            cache.x16_M         = M;
            cache.x16_nbx       = src1->nb[1];
            x_ptr    = cache.d_scratch;
            x_nbx    = (size_t) K * sizeof(half);
            x_is_f16 = true;
        }
    }

    // 2) Resolve weight pointer: async double-buffered ping-pong VRAM staging for host-streamed weights
    //    (100% hidden behind GEMM compute on PCIe 5.0 x16 at M>=2048), else VRAM or direct mapped-host ptr.
    const char * w_ptr = (const char *) (info.dev_ptr ? info.dev_ptr : src0->data);
    int staged_slot = -1;
    if (info.is_host && cache.hs_active && cache.hs_cursor < cache.hs_queue.size() &&
            cache.hs_queue[cache.hs_cursor].host_ptr == src0->data) {
        const size_t k   = cache.hs_cursor++;
        const int    cur = (int) (k & 1u);
        const int    nxt = cur ^ 1;
        CUDA_CHECK(cudaStreamWaitEvent(stream, cache.hs_ev_h2d[cur], 0));
        if (k + 1 < cache.hs_queue.size()) {
            if (cache.hs_comp_pending[nxt]) {
                CUDA_CHECK(cudaStreamWaitEvent(cache.hs_stream, cache.hs_ev_comp[nxt], 0));
                cache.hs_comp_pending[nxt] = false;
            }
            CUDA_CHECK(cudaMemcpyAsync(cache.hs_staging[nxt], cache.hs_queue[k + 1].host_ptr,
                    cache.hs_queue[k + 1].bytes, cudaMemcpyHostToDevice, cache.hs_stream));
            CUDA_CHECK(cudaEventRecord(cache.hs_ev_h2d[nxt], cache.hs_stream));
        }
        w_ptr       = cache.hs_staging[cur];
        staged_slot = cur;
    }

    // 3) Dispatch small-N (128x64x64) for narrow matrices (e.g. wk/wv N<=512) else large (128x256x64).
    if (N <= 512) {
        const unsigned grid = (unsigned) (((M + 127) / 128) * ((N + 63) / 64));
        if (x_is_f16) {
            k_dense_f16_q4k_planar_small_n<true><<<grid, 256, 0, stream>>>(
                x_ptr, w_ptr, (float *) dst->data, M, N, K, ldy, x_nbx);
        } else {
            k_dense_f16_q4k_planar_small_n<false><<<grid, 256, 0, stream>>>(
                x_ptr, w_ptr, (float *) dst->data, M, N, K, ldy, x_nbx);
        }
    } else {
        const unsigned grid = (unsigned) (((M + PBM - 1) / PBM) * ((N + PBN - 1) / PBN));
        if (x_is_f16) {
            k_dense_f16_q4k_planar<true><<<grid, 256, 0, stream>>>(
                x_ptr, w_ptr, (float *) dst->data, M, N, K, ldy, x_nbx);
        } else {
            k_dense_f16_q4k_planar<false><<<grid, 256, 0, stream>>>(
                x_ptr, w_ptr, (float *) dst->data, M, N, K, ldy, x_nbx);
        }
    }
    CUDA_CHECK(cudaGetLastError());

    if (staged_slot >= 0) {
        CUDA_CHECK(cudaEventRecord(cache.hs_ev_comp[staged_slot], stream));
        cache.hs_comp_pending[staged_slot] = true;
    }
#else
    GGML_UNUSED_VARS(ctx, src0, src1, dst, info, x_f16_opt);
#endif
}

void ggml_cuda_q4k_planar_glu_prefill_f16(
        ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up,
        ggml_tensor * glu, const ggml_tensor * w_down, ggml_tensor * dst,
        const ggml_cuda_q4k_planar_info & info) {
#if defined(Q4K_PLANAR_HIP)
    const int64_t ne = ggml_nelements(glu);
    GGML_ASSERT((ne % 4) == 0);
    const int64_t n4 = ne / 4;
    const unsigned grid_g = (unsigned) std::min<int64_t>((n4 + 255) / 256, 8192);
    k_q4k_swiglu_f32_to_f16<<<grid_g, 256, 0, ctx.stream()>>>(
        (const float *) gate->data, (const float *) up->data, (_Float16 *) glu->data, n4);
    CUDA_CHECK(cudaGetLastError());
    ggml_cuda_q4k_planar_prefill_f16(ctx, w_down, glu, dst, info, (const half *) glu->data);
#else
    GGML_UNUSED_VARS(ctx, gate, up, glu, w_down, dst, info);
#endif
}

void ggml_cuda_q4k_planar_dequant_f16(
        cudaStream_t stream, const void * src, const ggml_cuda_q4k_planar_info & info, half * dst) {
#if defined(Q4K_PLANAR_HIP)
    const int64_t n_sb    = info.K / 256;
    const int64_t n_bands = info.N / 32;
    const unsigned grid   = (unsigned) std::min<int64_t>((n_bands * n_sb * 32 + 255) / 256, 8192);
    k_q4k_planar_dequant_f16<<<grid, 256, 0, stream>>>((const char *) src, dst, n_bands, n_sb);
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED_VARS(stream, src, info, dst);
#endif
}

bool ggml_cuda_q4k_planar_supported_dev(int device) {
#if defined(Q4K_PLANAR_HIP)
    if (!ggml_cuda_q4k_planar_enabled() || device < 0 || device >= GGML_CUDA_MAX_DEVICES) {
        return false;
    }
    const int cc = ggml_cuda_info().devices[device].cc;
    return GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc);
#else
    GGML_UNUSED(device);
    return false;
#endif
}

void ggml_cuda_q4k_planar_init_dev(int device) {
#if defined(Q4K_PLANAR_HIP)
    if (ggml_cuda_q4k_planar_supported_dev(device)) {
        q4k_planar_ensure_done_cnt(device, 8192u);
    }
#else
    GGML_UNUSED(device);
#endif
}

bool ggml_cuda_q4k_planar_ensure_tensor(int device, const ggml_tensor * w) {
#if defined(Q4K_PLANAR_HIP)
    if (!ggml_cuda_q4k_planar_supported_dev(device) || !w || !w->data || w->type != GGML_TYPE_Q4_K) {
        return false;
    }
    if (w->view_src != nullptr || !w->buffer || ggml_backend_buffer_is_host(w->buffer) ||
        ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        return false;
    }
    if (w->ne[2] != 1 || w->ne[3] != 1 ||
        w->ne[0] < 256 || (w->ne[0] % 256) != 0 ||
        w->ne[1] < 32  || (w->ne[1] % 32)  != 0 ||
        w->nb[0] != sizeof(block_q4_K) || w->nb[1] != ggml_row_size(GGML_TYPE_Q4_K, w->ne[0]) ||
        ((uintptr_t) w->data % 16) != 0) {
        return false;
    }
    auto & cache = g_q4k_planar_cache[device];
    {
        std::lock_guard<std::mutex> lk(cache.mu);
        if (cache.map.find(w->data) != cache.map.end()) {
            return true;
        }
        if (cache.rejected.find(w->data) != cache.rejected.end()) {
            return false;
        }
    }
    ggml_cuda_set_device(device);
    const int64_t K          = w->ne[0];
    const int64_t N          = w->ne[1];
    const int64_t n_sb       = K / 256;
    const int64_t n_bands    = N / 32;
    const size_t  band_bytes = (size_t) n_sb * Q4K_TILE_BYTES;
    constexpr size_t kCapChunkBytes = 32u * 1024u * 1024u;
    const int64_t c_bands    = (int64_t) std::min<size_t>((size_t) n_bands, std::max<size_t>(1u, kCapChunkBytes / band_bytes));
    const size_t  tmp_bytes  = (size_t) c_bands * band_bytes;
    char * tmp = nullptr;
    if (cudaMalloc((void **) &tmp, tmp_bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    for (int64_t b0 = 0; b0 < n_bands; b0 += c_bands) {
        const int64_t nb = std::min<int64_t>(c_bands, n_bands - b0);
        const size_t  chunk_bytes = (size_t) nb * band_bytes;
        char * w_chunk = (char *) w->data + (size_t) b0 * band_bytes;
        const unsigned grid = (unsigned) std::min<int64_t>((nb * n_sb * 32 + 255) / 256, 8192);
        k_q4k_to_planar<<<grid, 256, 0, nullptr>>>(w_chunk, tmp, nb, n_sb);
        CUDA_CHECK(cudaMemcpyAsync(w_chunk, tmp, chunk_bytes, cudaMemcpyDeviceToDevice, nullptr));
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaFree(tmp));
    {
        std::lock_guard<std::mutex> lk(cache.mu);
        cache.map[w->data] = ggml_cuda_q4k_planar_info{ K, N, false, w->data };
    }
    q4k_planar_ensure_done_cnt(device, 8192u);
    GGML_LOG_INFO("[q4k-planar] dev=%d eagerly converted shared Q4_K tensor '%s' in-place (%.1f MiB, 0 extra VRAM)\n",
            device, w->name, (double) ggml_nbytes(w) / (1024.0 * 1024.0));
    return true;
#else
    GGML_UNUSED_VARS(device, w);
    return false;
#endif
}

void ggml_cuda_q4k_planar_repack_raw(
        cudaStream_t stream, const void * src_q4k, void * dst_planar, int64_t N, int64_t K) {
#if defined(Q4K_PLANAR_HIP)
    GGML_ASSERT((K % 256) == 0 && (N % 32) == 0);
    const int64_t n_sb    = K / 256;
    const int64_t n_bands = N / 32;
    const unsigned grid   = (unsigned) std::min<int64_t>((n_bands * n_sb * 32 + 255) / 256, 8192);
    k_q4k_to_planar<<<grid, 256, 0, stream>>>((const char *) src_q4k, (char *) dst_planar, n_bands, n_sb);
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED_VARS(stream, src_q4k, dst_planar, N, K);
#endif
}

void ggml_cuda_q4k_planar_gemm_raw(
        int device, cudaStream_t stream,
        const void * W_planar, const float * X_f32, float * Y_f32,
        int T, int N, int K, size_t nbx_bytes, size_t ldy_elems,
        float * partial_opt, size_t partial_elems) {
#if defined(Q4K_PLANAR_HIP)
    if (T <= 0 || N <= 0 || K <= 0) {
        return;
    }
    const int    n_sb      = K / 256;
    const int    n_bands   = N / 32;
    if (q4k_planar_use_lds_sk(T, n_bands)) {
        k_q4k_decode_wmma_512<<<(unsigned) n_bands, 512, 0, stream>>>(
            (const char *) W_planar, (const char *) X_f32, Y_f32,
            T, n_sb, nbx_bytes, ldy_elems, 1.0f, 0.0f);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const bool   use_mt2   = (T > 16);
    const int    bm        = use_mt2 ? 32 : 16;
    const int    n_mblocks = use_mt2 ? ((T + 31) / 32) : 1;
    const size_t n_done    = (size_t) n_bands * (size_t) n_mblocks;
    uint32_t *   d_cnt     = partial_opt ? q4k_planar_get_done_cnt(device, n_done) : nullptr;
    int          split_k   = d_cnt ? q4k_planar_choose_splitk(device, (int64_t) n_done, n_sb, false) : 1;
    if (split_k > 1) {
        const size_t need = n_done * (size_t) split_k * (size_t) bm * 32u;
        if (need > partial_elems) {
            split_k = std::max(1, (int) (partial_elems / std::max<size_t>(1u, n_done * (size_t) bm * 32u)));
        }
    }
    if (split_k <= 1) {
        const dim3 grid((unsigned) n_bands, 1u, (unsigned) n_mblocks);
        if (!use_mt2) {
            k_q4k_decode_wmma<1><<<grid, 64, 0, stream>>>(
                (const char *) W_planar, (const char *) X_f32, Y_f32,
                nullptr, nullptr, T, N, n_sb, nbx_bytes, ldy_elems, 1);
        } else {
            k_q4k_decode_wmma<2><<<grid, 64, 0, stream>>>(
                (const char *) W_planar, (const char *) X_f32, Y_f32,
                nullptr, nullptr, T, N, n_sb, nbx_bytes, ldy_elems, 1);
        }
    } else {
        const dim3 grid((unsigned) n_bands, (unsigned) split_k, (unsigned) n_mblocks);
        if (!use_mt2) {
            k_q4k_decode_wmma<1><<<grid, 64, 0, stream>>>(
                (const char *) W_planar, (const char *) X_f32, Y_f32,
                partial_opt, d_cnt, T, N, n_sb, nbx_bytes, ldy_elems, split_k);
        } else {
            k_q4k_decode_wmma<2><<<grid, 64, 0, stream>>>(
                (const char *) W_planar, (const char *) X_f32, Y_f32,
                partial_opt, d_cnt, T, N, n_sb, nbx_bytes, ldy_elems, split_k);
        }
    }
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED_VARS(device, stream, W_planar, X_f32, Y_f32, T, N, K, nbx_bytes, ldy_elems, partial_opt, partial_elems);
#endif
}

void ggml_cuda_q4k_planar_glu_raw(
        int device, cudaStream_t stream,
        const void * W_gate_planar, const void * W_up_planar, const float * X_f32, float * Y_f32,
        int T, int N, int K, size_t nbx_bytes, size_t ldy_elems,
        float * partial_opt, size_t partial_elems) {
#if defined(Q4K_PLANAR_HIP)
    if (T <= 0 || N <= 0 || K <= 0) {
        return;
    }
    const int    n_sb      = K / 256;
    const int    n_bands   = N / 32;
    if (q4k_planar_use_lds_sk(T, n_bands)) {
        k_q4k_glu_wmma_512<<<(unsigned) n_bands, 512, 0, stream>>>(
            (const char *) W_gate_planar, (const char *) W_up_planar,
            (const char *) X_f32, Y_f32,
            T, n_sb, nbx_bytes, ldy_elems);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const bool   use_mt2   = (T > 16);
    const int    bm        = use_mt2 ? 32 : 16;
    const int    n_mblocks = use_mt2 ? ((T + 31) / 32) : 1;
    const size_t n_done    = (size_t) n_bands * (size_t) n_mblocks;
    uint32_t *   d_cnt     = partial_opt ? q4k_planar_get_done_cnt(device, n_done) : nullptr;
    int          split_k   = d_cnt ? q4k_planar_choose_splitk(device, (int64_t) n_done, n_sb, true) : 1;
    if (split_k > 1) {
        const size_t need = n_done * (size_t) (2 * split_k) * (size_t) bm * 32u;
        if (need > partial_elems) {
            split_k = std::max(1, (int) (partial_elems / std::max<size_t>(1u, n_done * 2u * (size_t) bm * 32u)));
        }
    }
    if (split_k <= 1) {
        const dim3 grid((unsigned) n_bands, 1u, (unsigned) n_mblocks);
        if (!use_mt2) {
            k_q4k_glu_wmma<1><<<grid, 64, 0, stream>>>(
                (const char *) W_gate_planar, (const char *) W_up_planar,
                (const char *) X_f32, Y_f32,
                nullptr, nullptr, T, N, n_sb, nbx_bytes, ldy_elems, 1);
        } else {
            k_q4k_glu_wmma<2><<<grid, 64, 0, stream>>>(
                (const char *) W_gate_planar, (const char *) W_up_planar,
                (const char *) X_f32, Y_f32,
                nullptr, nullptr, T, N, n_sb, nbx_bytes, ldy_elems, 1);
        }
    } else {
        const dim3 grid((unsigned) n_bands, (unsigned) split_k, (unsigned) n_mblocks);
        if (!use_mt2) {
            k_q4k_glu_wmma<1><<<grid, 64, 0, stream>>>(
                (const char *) W_gate_planar, (const char *) W_up_planar,
                (const char *) X_f32, Y_f32,
                partial_opt, d_cnt, T, N, n_sb, nbx_bytes, ldy_elems, split_k);
        } else {
            k_q4k_glu_wmma<2><<<grid, 64, 0, stream>>>(
                (const char *) W_gate_planar, (const char *) W_up_planar,
                (const char *) X_f32, Y_f32,
                partial_opt, d_cnt, T, N, n_sb, nbx_bytes, ldy_elems, split_k);
        }
    }
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED_VARS(device, stream, W_gate_planar, W_up_planar, X_f32, Y_f32, T, N, K, nbx_bytes, ldy_elems, partial_opt, partial_elems);
#endif
}

void ggml_cuda_q4k_planar_multi_raw(
        int device, cudaStream_t stream,
        const void * const * W_planar, float * const * Y_f32, const size_t * ldy_elems,
        const int * N_rows, int n_mats,
        const float * X_f32, int T, int K, size_t nbx_bytes,
        float * partial_opt, size_t partial_elems) {
#if defined(Q4K_PLANAR_HIP)
    if (T <= 0 || n_mats <= 0 || K <= 0) {
        return;
    }
    GGML_ASSERT(n_mats <= 8);
    q4k_multi_args args{};
    args.n_mats = n_mats;
    int total_bands = 0;
    for (int i = 0; i < n_mats; ++i) {
        args.w[i]   = (const char *) W_planar[i];
        args.dst[i] = Y_f32[i];
        args.ldy[i] = ldy_elems[i];
        total_bands += N_rows[i] / 32;
        args.band_end[i] = total_bands;
    }
    args.total_n = total_bands * 32;
    const int    n_sb      = K / 256;
    if (q4k_planar_use_lds_sk(T, total_bands)) {
        k_q4k_multi_wmma_512<<<(unsigned) total_bands, 512, 0, stream>>>(
            args, (const char *) X_f32, T, n_sb, nbx_bytes);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    const bool   use_mt2   = (T > 16);
    const int    bm        = use_mt2 ? 32 : 16;
    const int    n_mblocks = use_mt2 ? ((T + 31) / 32) : 1;
    const size_t n_done    = (size_t) total_bands * (size_t) n_mblocks;
    uint32_t *   d_cnt     = partial_opt ? q4k_planar_get_done_cnt(device, n_done) : nullptr;
    int          split_k   = d_cnt ? q4k_planar_choose_splitk(device, (int64_t) n_done, n_sb, false) : 1;
    if (split_k > 1) {
        const size_t need = n_done * (size_t) split_k * (size_t) bm * 32u;
        if (need > partial_elems) {
            split_k = std::max(1, (int) (partial_elems / std::max<size_t>(1u, n_done * (size_t) bm * 32u)));
        }
    }
    if (split_k <= 1) {
        const dim3 grid((unsigned) total_bands, 1u, (unsigned) n_mblocks);
        if (!use_mt2) {
            k_q4k_multi_wmma<1><<<grid, 64, 0, stream>>>(
                args, (const char *) X_f32, nullptr, nullptr, T, n_sb, nbx_bytes, 1);
        } else {
            k_q4k_multi_wmma<2><<<grid, 64, 0, stream>>>(
                args, (const char *) X_f32, nullptr, nullptr, T, n_sb, nbx_bytes, 1);
        }
    } else {
        const dim3 grid((unsigned) total_bands, (unsigned) split_k, (unsigned) n_mblocks);
        if (!use_mt2) {
            k_q4k_multi_wmma<1><<<grid, 64, 0, stream>>>(
                args, (const char *) X_f32, partial_opt, d_cnt, T, n_sb, nbx_bytes, split_k);
        } else {
            k_q4k_multi_wmma<2><<<grid, 64, 0, stream>>>(
                args, (const char *) X_f32, partial_opt, d_cnt, T, n_sb, nbx_bytes, split_k);
        }
    }
    CUDA_CHECK(cudaGetLastError());
#else
    GGML_UNUSED_VARS(device, stream, W_planar, Y_f32, ldy_elems, N_rows, n_mats, X_f32, T, K, nbx_bytes, partial_opt, partial_elems);
#endif
}
