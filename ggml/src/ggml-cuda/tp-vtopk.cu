// Tensor-parallel vocab split (LLAMA_TP_VOCAB_SPLIT=1, LLAMA_TP_VOCAB_TOPK, plan 2P.3): each rank holds the logits of
// its half of the vocabulary. Instead of copying every row of them to the host (5 rows x 124,160 floats a rank at
// n_max = 4) and scanning them there, a kernel reads each row once on the device and writes a summary of it: the row's
// maximum and its first index, its log-sum-exp, and the K largest logits with their token ids, sorted, together with
// the K-th largest value (every token not in the list has a logit <= that value). The host merges the two ranks'
// summaries exactly. The kernel also keeps a copy of the rows on the device, so a consumer that needs the full row
// (n_probs, a grammar's resampling, a chain that is not a top-k) still gets the exact logits on demand.

#include "common.cuh"
#include "ggml-backend-impl.h"
#include "ggml-cuda.h"

#include <climits>
#include <cstdio>
#include <mutex>

#define VTK_THREADS 1024

#define VTK_CAP     2048   // most candidates collected before the sort
#define VTK_NTH     8      // thresholds counted in one pass

static_assert(GGML_CUDA_VTOPK_K <= VTK_THREADS, "one thread per candidate in the output");
static_assert(VTK_CAP == 2 * VTK_THREADS, "one compare-exchange a thread in each step of the sort");

// order-preserving map of a float to an unsigned key (larger float -> larger key); NaN below everything, as the host
// scans (`v > best`) never take it
static __device__ __forceinline__ uint32_t vtk_key(float f) {
    const uint32_t u = __float_as_uint(f);
    if (f != f) {
        return 0u;
    }
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

static __device__ __forceinline__ uint32_t vtk_shfl_xor_u32(uint32_t v, int off) {
#if defined(GGML_USE_HIP)
    return __shfl_xor(v, off, WARP_SIZE);
#else
    return __shfl_xor_sync(0xFFFFFFFFu, v, off);
#endif
}

static __device__ __forceinline__ float vtk_shfl_xor_f(float v, int off) {
#if defined(GGML_USE_HIP)
    return __shfl_xor(v, off, WARP_SIZE);
#else
    return __shfl_xor_sync(0xFFFFFFFFu, v, off);
#endif
}

static __device__ __forceinline__ int32_t vtk_shfl_xor_i(int32_t v, int off) {
#if defined(GGML_USE_HIP)
    return __shfl_xor(v, off, WARP_SIZE);
#else
    return __shfl_xor_sync(0xFFFFFFFFu, v, off);
#endif
}

static __device__ __forceinline__ uint32_t vtk_wsum(uint32_t x) {
#pragma unroll
    for (int o = WARP_SIZE / 2; o > 0; o >>= 1) {
        x += vtk_shfl_xor_u32(x, o);
    }
    return x;
}

// A row whose candidates cannot be found this way is written with n = 0 (the host then copies it in full).
// A threshold t with K <= #{v >= t} <= VTK_CAP is found by counting VTK_NTH thresholds below the maximum at a time (no
// contended atomics: a logit histogram puts most of the row in a few bins); the elements >= t are then sorted.
static __global__ void __launch_bounds__(VTK_THREADS) k_vtopk(
        const float * __restrict__ x, const int64_t ncols, const int64_t stride, float * __restrict__ copy,
        const int32_t id_off, ggml_cuda_vtopk_row * __restrict__ out) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float * xr = x + (int64_t) row * stride;
    float * cr = copy ? copy + (int64_t) row * ncols : nullptr;

    __shared__ float    rm[VTK_THREADS];
    __shared__ float    rs[VTK_THREADS];
    __shared__ int      ra[VTK_THREADS];
    __shared__ uint32_t s_key[VTK_CAP];
    __shared__ int32_t  s_id[VTK_CAP];
    __shared__ uint32_t s_cnt[VTK_NTH];
    __shared__ float    s_th[VTK_NTH];
    __shared__ float    s_t;
    __shared__ float    s_hi;
    __shared__ int      s_state;   // 0: searching, 1: found s_t, 2: give up, 3: sparse finite <= VTK_CAP
    __shared__ uint32_t s_n;
    __shared__ uint32_t s_fin;

    if (tid == 0) {
        s_fin = 0;
    }
    ggml_lds_barrier();

    // pass 0: copy; online maximum, sum of exp, finite count, and first argmax
    float    m   = -INFINITY;
    float    s   = 0.0f;
    int      a   = INT_MAX;
    uint32_t fin = 0;
    for (int64_t i = tid; i < ncols; i += VTK_THREADS) {
        const float v = xr[i];
        if (cr) {
            cr[i] = v;
        }
        if (v > -INFINITY) {
            ++fin;
        }
        if (v > m) {
            s = s * expf(m - v) + 1.0f;   // m = -inf: s is 0
            m = v;
            a = (int) i;                  // i grows: the first index of a value equal to the maximum stays
        } else if (v > -INFINITY) {       // NaN and -inf add nothing
            s += expf(v - m);
        }
    }
    {
        const uint32_t wf = vtk_wsum(fin);
        if ((tid & 31) == 0) {
            atomicAdd(&s_fin, wf);
        }
    }
    rm[tid] = m;
    rs[tid] = s;
    ra[tid] = a;
    ggml_lds_barrier();
    for (int off = VTK_THREADS / 2; off > 0; off >>= 1) {
        if (tid < off) {
            const float m1 = rm[tid], m2 = rm[tid + off];
            const float s1 = rs[tid], s2 = rs[tid + off];
            const int   a1 = ra[tid], a2 = ra[tid + off];
            const float M  = fmaxf(m1, m2);
            rs[tid] = M == -INFINITY ? 0.0f : s1 * expf(m1 - M) + s2 * expf(m2 - M);
            ra[tid] = m1 > m2 ? a1 : (m2 > m1 ? a2 : min(a1, a2));
            rm[tid] = M;
        }
        ggml_lds_barrier();
    }
    const float M = rm[0];
    const uint32_t k_want = ncols < GGML_CUDA_VTOPK_K ? (uint32_t) ncols : (uint32_t) GGML_CUDA_VTOPK_K;

    const uint32_t n_fin = s_fin;
    // the search for t: thresholds M - d for d = 1, 2, 4, ..., 128; then VTK_NTH steps between the last two that
    // bracket [K, CAP], up to three times. Sparse outputs (e.g. head-screen with <= VTK_CAP finite values) skip search.
    if (tid == 0) {
        if (M == -INFINITY || M != M || n_fin == 0) {
            s_state = 2;
        } else if (n_fin <= VTK_CAP) {
            s_state = 3;
            s_t     = -INFINITY;
        } else {
            s_state = 0;
        }
        s_hi = M;
        for (int j = 0; j < VTK_NTH; ++j) {
            s_th[j] = M - (float) (1 << j);
        }
    }
    ggml_lds_barrier();
    for (int round = 0; round < 4 && s_state == 0; ++round) {
        if (tid < VTK_NTH) {
            s_cnt[tid] = 0;
        }
        ggml_lds_barrier();
        float th[VTK_NTH];
#pragma unroll
        for (int j = 0; j < VTK_NTH; ++j) {
            th[j] = s_th[j];
        }
        uint32_t c[VTK_NTH] = {0};
        for (int64_t i = tid; i < ncols; i += VTK_THREADS) {
            const float v = xr[i];
#pragma unroll
            for (int j = 0; j < VTK_NTH; ++j) {
                c[j] += v >= th[j] ? 1u : 0u;
            }
        }
#pragma unroll
        for (int j = 0; j < VTK_NTH; ++j) {
            const uint32_t w = vtk_wsum(c[j]);
            if ((tid & 31) == 0) {
                atomicAdd(&s_cnt[j], w);
            }
        }
        ggml_lds_barrier();
        if (tid == 0) {
            // thresholds decrease, counts grow
            int found = -1;
            for (int j = 0; j < VTK_NTH; ++j) {
                if (s_cnt[j] >= k_want) {
                    found = j;
                    break;
                }
            }
            if (found < 0) {
                s_state = 2;              // fewer than K values within 128 of the maximum: the host copies the row
            } else if (s_cnt[found] <= VTK_CAP) {
                s_t     = s_th[found];
                s_state = 1;
            } else {
                // between the threshold above (fewer than K values, or the maximum) and this one (too many)
                const float hi = found == 0 ? s_hi : s_th[found - 1];
                const float lo = s_th[found];
                if (round == 3 || !(hi > lo)) {
                    s_state = 2;          // ties or a dense cluster the search does not split: the host copies the row
                } else {
                    s_hi = hi;
                    for (int j = 0; j < VTK_NTH - 1; ++j) {
                        s_th[j] = hi - (hi - lo) * (float) (j + 1) / (float) VTK_NTH;
                    }
                    s_th[VTK_NTH - 1] = lo;
                }
            }
        }
        ggml_lds_barrier();
    }

    ggml_cuda_vtopk_row * o = out + row;
    if (s_state != 1 && s_state != 3) {
        if (tid == 0) {
            o->max_logit = M;
            o->argmax    = ra[0] == INT_MAX ? -1 : ra[0] + id_off;
            o->lse       = M == -INFINITY ? -INFINITY : M + logf(rs[0]);
            o->kth       = M == -INFINITY ? -INFINITY : INFINITY;
            o->n         = 0;
        }
        return;
    }

    // collect the elements >= t (or all finite elements for s_state == 3), pad with keys below everything, sort descending
    if (tid == 0) {
        s_n = 0;
    }
    ggml_lds_barrier();
    const float t = s_t;
    const bool sparse = (s_state == 3);
    for (int64_t i = tid; i < ncols; i += VTK_THREADS) {
        const float v = xr[i];
        if (sparse ? (v > -INFINITY) : (v >= t)) {
            const uint32_t slot = atomicAdd(&s_n, 1u);
            if (slot < VTK_CAP) {
                s_key[slot] = vtk_key(v);
                s_id[slot]  = (int32_t) i;
            }
        }
    }
    ggml_lds_barrier();
    const uint32_t n_c = s_n < VTK_CAP ? s_n : VTK_CAP;
    uint32_t n2 = 64;
    while (n2 < n_c) {
        n2 <<= 1;
    }
    for (uint32_t i = n_c + tid; i < n2; i += VTK_THREADS) {
        s_key[i] = 0u;
        s_id[i]  = INT_MAX;
    }
    ggml_lds_barrier();
    // bitonic sort, descending: a before b when a's key is larger, or equal with a smaller id
    for (uint32_t k = 2; k <= n2; k <<= 1) {
        for (uint32_t j = k >> 1; j > 0; j >>= 1) {
            for (uint32_t p = tid; p < n2 / 2; p += VTK_THREADS) {
                const uint32_t i0 = 2 * j * (p / j) + (p % j);
                const uint32_t i1 = i0 + j;
                const bool desc = (i0 & k) == 0;
                const uint32_t k0 = s_key[i0], k1 = s_key[i1];
                const int32_t  d0 = s_id[i0],  d1 = s_id[i1];
                const bool first_is_0 = k0 > k1 || (k0 == k1 && d0 < d1);
                if (first_is_0 != desc) {
                    s_key[i0] = k1; s_key[i1] = k0;
                    s_id[i0]  = d1; s_id[i1]  = d0;
                }
            }
            ggml_lds_barrier();
        }
    }
    const uint32_t k_out = (sparse && n_c < k_want) ? n_c : k_want;
    if ((uint32_t) tid < k_out) {
        o->ids[tid]    = s_id[tid] + id_off;
        o->logits[tid] = xr[s_id[tid]];
    }
    if (tid == 0) {
        o->max_logit = M;
        o->argmax    = ra[0] == INT_MAX ? -1 : ra[0] + id_off;
        o->lse       = M + logf(rs[0]);
        // Exact upper bound on all omitted tokens: use the (k_out+1)-th largest logit when available so
        // top_k == k_out (e.g. top_k=64/128 on single-GPU) strictly satisfies (eff > bound) without fallback.
        o->kth       = (sparse && n_c <= k_want) ? -INFINITY : xr[s_id[n_c > k_out ? k_out : (k_out - 1)]];
        o->n         = (int32_t) k_out;
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Fast 2-stage split-row vocab top-k (GGML_CUDA_VTOPK_FAST=1):
//   Stage 1 (k_vtopk_split_pass0): splits each row across S CTAs (S*n_rows = 64..128 CTAs saturating all CUs),
//     copies xr -> copy via float4, computes (max, sum_exp, argmax, n_fin) with native exp2f, and extracts each
//     split's exact local top-K (K=128) plus exact (K+1)-th value via a single-pass 256-bin LDS histogram while
//     the split is hot in L1/L2 cache.
//   Stage 2 (k_vtopk_merge): merges S*K (<= VTK_CAP = 2048) candidates in LDS with zero full-vocab reads (or runs
//     the exact multi-round threshold fallback on any split that overflowed a single histogram bin).
// ---------------------------------------------------------------------------------------------------------------------

#define VTK_SPLIT_THREADS 256
#define VTK_SPLIT_CAP     1024
#define VTK_MAX_SPLITS    16
#define VTK_HIST_BINS     256

static_assert(VTK_MAX_SPLITS * GGML_CUDA_VTOPK_K <= VTK_CAP, "merged split candidates must fit in VTK_CAP");
static_assert(VTK_SPLIT_THREADS == VTK_HIST_BINS, "one thread per histogram bin");

struct alignas(16) vtk_split_meta {
    float    m;
    float    s;
    int32_t  a;
    uint32_t fin;
    float    v_next;
    uint32_t n_cand;
    uint32_t fallback;
    uint32_t pad;
};

static __device__ __forceinline__ int vtk_hist_bin(float m_sp, float v) {
    const float d = m_sp - v;
    if (d < 48.0f) {
        const int b = (int) (d * 4.0f);
        return b < 0 ? 0 : (b > 191 ? 191 : b);
    }
    if (d < 174.0f) {
        const int b = 192 + (int) ((d - 48.0f) * 0.5f);
        return b > 254 ? 254 : b;
    }
    return 255;
}

static __global__ void __launch_bounds__(VTK_SPLIT_THREADS) k_vtopk_split_pass0(
        const float * __restrict__ x, const int64_t ncols, const int64_t stride, float * __restrict__ copy,
        const int n_splits, const int64_t chunk,
        vtk_split_meta * __restrict__ meta_out,
        uint32_t * __restrict__ cand_key_out,
        int32_t  * __restrict__ cand_id_out) {
    constexpr float LOG2E   = 1.4426950408889634074f;
    constexpr int   N_WAVES = VTK_SPLIT_THREADS / WARP_SIZE;

    const int sp   = (int) blockIdx.x;
    const int row  = (int) blockIdx.y;
    const int tid  = (int) threadIdx.x;
    const int lane = tid & (WARP_SIZE - 1);
    const int wave = tid / WARP_SIZE;

    const int64_t c0 = (int64_t) sp * chunk;
    const int64_t c1 = c0 + chunk < ncols ? (c0 + chunk) : ncols;
    const int slot_meta = row * VTK_MAX_SPLITS + sp;

    if (c0 >= c1) {
        if (tid == 0) {
            meta_out[slot_meta] = { -INFINITY, 0.0f, INT_MAX, 0u, -INFINITY, 0u, 0u, 0u };
        }
        return;
    }

    const float * xr = x + (int64_t) row * stride;
    float * cr       = copy ? (copy + (int64_t) row * ncols) : nullptr;

    __shared__ float    sm[N_WAVES];
    __shared__ float    ss[N_WAVES];
    __shared__ int32_t  sa[N_WAVES];
    __shared__ uint32_t sf[N_WAVES];
    __shared__ uint32_t s_hist[4][VTK_HIST_BINS];
    __shared__ uint32_t s_key[VTK_SPLIT_CAP];
    __shared__ int32_t  s_id[VTK_SPLIT_CAP];
    __shared__ uint32_t s_n;
    __shared__ int      s_bcut; // >= 0: histogram cutoff bin; -1: sparse collect all finite; -2: fallback

    const bool vec_ok = (((uintptr_t) (xr + c0) & 15u) == 0u) && (!cr || (((uintptr_t) (cr + c0) & 15u) == 0u));
    const int64_t i4_end = vec_ok ? (c0 + ((c1 - c0) & ~3LL)) : c0;

    float    m   = -INFINITY;
    float    s   = 0.0f;
    int32_t  a   = INT_MAX;
    uint32_t fin = 0u;

    auto accum = [&](float v, int32_t idx) {
        if (v > -INFINITY) {
            ++fin;
            if (v > m) {
                s = (m > -INFINITY) ? (s * exp2f((m - v) * LOG2E) + 1.0f) : 1.0f;
                m = v;
                a = idx;
            } else {
                s += exp2f((v - m) * LOG2E);
            }
        }
    };

    if (vec_ok) {
        for (int64_t i = c0 + (int64_t) tid * 4; i < i4_end; i += (int64_t) VTK_SPLIT_THREADS * 4) {
            const float4 v4 = *(const float4 *) (xr + i);
            if (cr) {
                *(float4 *) (cr + i) = v4;
            }
            accum(v4.x, (int32_t) (i + 0));
            accum(v4.y, (int32_t) (i + 1));
            accum(v4.z, (int32_t) (i + 2));
            accum(v4.w, (int32_t) (i + 3));
        }
    }
    for (int64_t i = i4_end + tid; i < c1; i += VTK_SPLIT_THREADS) {
        const float v = xr[i];
        if (cr) {
            cr[i] = v;
        }
        accum(v, (int32_t) i);
    }

    // Wave-level reduction of (m, s, a, fin)
#pragma unroll
    for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
        const float    om = vtk_shfl_xor_f(m, off);
        const float    os = vtk_shfl_xor_f(s, off);
        const int32_t  oa = vtk_shfl_xor_i(a, off);
        const uint32_t of = vtk_shfl_xor_u32(fin, off);
        const float    M  = fmaxf(m, om);
        s   = (M == -INFINITY) ? 0.0f : (s * exp2f((m - M) * LOG2E) + os * exp2f((om - M) * LOG2E));
        a   = m > om ? a : (om > m ? oa : min(a, oa));
        m   = M;
        fin += of;
    }
    if (lane == 0) {
        sm[wave] = m;
        ss[wave] = s;
        sa[wave] = a;
        sf[wave] = fin;
    }
    s_hist[0][tid] = 0u;
    s_hist[1][tid] = 0u;
    s_hist[2][tid] = 0u;
    s_hist[3][tid] = 0u;
    ggml_lds_barrier();

    if (wave == 0) {
        float    wm = lane < N_WAVES ? sm[lane] : -INFINITY;
        float    ws = lane < N_WAVES ? ss[lane] : 0.0f;
        int32_t  wa = lane < N_WAVES ? sa[lane] : INT_MAX;
        uint32_t wf = lane < N_WAVES ? sf[lane] : 0u;
#pragma unroll
        for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
            const float    om = vtk_shfl_xor_f(wm, off);
            const float    os = vtk_shfl_xor_f(ws, off);
            const int32_t  oa = vtk_shfl_xor_i(wa, off);
            const uint32_t of = vtk_shfl_xor_u32(wf, off);
            const float    M  = fmaxf(wm, om);
            ws  = (M == -INFINITY) ? 0.0f : (ws * exp2f((wm - M) * LOG2E) + os * exp2f((om - M) * LOG2E));
            wa  = wm > om ? wa : (om > wm ? oa : min(wa, oa));
            wm  = M;
            wf += of;
        }
        if (lane == 0) {
            sm[0] = wm;
            ss[0] = ws;
            sa[0] = wa;
            sf[0] = wf;
            s_n   = 0u;
        }
    }
    ggml_lds_barrier();

    const float    m_sp   = sm[0];
    const float    s_sp   = ss[0];
    const int32_t  a_sp   = sa[0];
    const uint32_t fin_sp = sf[0];

    if (fin_sp == 0u || m_sp == -INFINITY || m_sp != m_sp) {
        if (tid == 0) {
            meta_out[slot_meta] = { m_sp, s_sp, a_sp, fin_sp, -INFINITY, 0u, 0u, 0u };
        }
        return;
    }
    if (!isfinite(m_sp)) {
        if (tid == 0) {
            meta_out[slot_meta] = { m_sp, s_sp, a_sp, fin_sp, -INFINITY, 0u, 1u, 0u };
        }
        return;
    }

    const uint32_t k_need = GGML_CUDA_VTOPK_K + 1u; // 129 -> top-128 + exact 129th upper bound
    int bcut = -1; // sparse path: collect all finite elements when fin_sp <= VTK_SPLIT_CAP

    if (fin_sp > VTK_SPLIT_CAP) {
        // Single vectorized L1/L2-hot 4-way banked histogram pass over [c0, c1) (cuts LDS atomic contention 4x)
        const int hbank = tid & 3;
        auto hist_one = [&](float v) {
            if (v > -INFINITY) {
                const int b = vtk_hist_bin(m_sp, v);
                if (b < VTK_HIST_BINS - 1) {
                    atomicAdd(&s_hist[hbank][b], 1u);
                }
            }
        };
        if (vec_ok) {
            for (int64_t i = c0 + (int64_t) tid * 4; i < i4_end; i += (int64_t) VTK_SPLIT_THREADS * 4) {
                const float4 v4 = *(const float4 *) (xr + i);
                hist_one(v4.x);
                hist_one(v4.y);
                hist_one(v4.z);
                hist_one(v4.w);
            }
        }
        for (int64_t i = i4_end + tid; i < c1; i += VTK_SPLIT_THREADS) {
            hist_one(xr[i]);
        }
        ggml_lds_barrier();

        // Merge 4 histogram banks in parallel across all 256 threads
        s_hist[0][tid] = s_hist[0][tid] + s_hist[1][tid] + s_hist[2][tid] + s_hist[3][tid];
        ggml_lds_barrier();

        if (tid == 0) {
            uint32_t cum = 0u;
            int found = -2;
            for (int b = 0; b < VTK_HIST_BINS - 1; ++b) {
                cum += s_hist[0][b];
                if (cum >= k_need) {
                    found = (cum <= VTK_SPLIT_CAP) ? b : -2;
                    break;
                }
            }
            s_bcut = found;
        }
        ggml_lds_barrier();
        bcut = s_bcut;
        if (bcut < 0) {
            if (tid == 0) {
                meta_out[slot_meta] = { m_sp, s_sp, a_sp, fin_sp, -INFINITY, 0u, 1u, 0u };
            }
            return;
        }
    }

    // Collect candidates (exact monotone level set: v > -inf && (bcut < 0 || vtk_hist_bin(m_sp, v) <= bcut))
    auto maybe_collect = [&](float v, int32_t idx) {
        if (v > -INFINITY && (bcut < 0 || vtk_hist_bin(m_sp, v) <= bcut)) {
            const uint32_t slot = atomicAdd(&s_n, 1u);
            if (slot < VTK_SPLIT_CAP) {
                s_key[slot] = vtk_key(v);
                s_id[slot]  = idx;
            }
        }
    };
    if (vec_ok) {
        for (int64_t i = c0 + (int64_t) tid * 4; i < i4_end; i += (int64_t) VTK_SPLIT_THREADS * 4) {
            const float4 v4 = *(const float4 *) (xr + i);
            maybe_collect(v4.x, (int32_t) (i + 0));
            maybe_collect(v4.y, (int32_t) (i + 1));
            maybe_collect(v4.z, (int32_t) (i + 2));
            maybe_collect(v4.w, (int32_t) (i + 3));
        }
    }
    for (int64_t i = i4_end + tid; i < c1; i += VTK_SPLIT_THREADS) {
        maybe_collect(xr[i], (int32_t) i);
    }
    ggml_lds_barrier();

    const uint32_t n_c = s_n;
    if (n_c > VTK_SPLIT_CAP || (fin_sp >= k_need && n_c < k_need)) {
        if (tid == 0) {
            meta_out[slot_meta] = { m_sp, s_sp, a_sp, fin_sp, -INFINITY, 0u, 1u, 0u };
        }
        return;
    }

    uint32_t n2 = 32u;
    while (n2 < n_c) {
        n2 <<= 1;
    }
    for (uint32_t i = n_c + (uint32_t) tid; i < n2; i += VTK_SPLIT_THREADS) {
        s_key[i] = 0u;
        s_id[i]  = INT_MAX;
    }
    ggml_lds_barrier();

    for (uint32_t k = 2u; k <= n2; k <<= 1) {
        for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
            for (uint32_t p = (uint32_t) tid; p < n2 / 2u; p += VTK_SPLIT_THREADS) {
                const uint32_t i0 = 2u * j * (p / j) + (p % j);
                const uint32_t i1 = i0 + j;
                const bool desc = (i0 & k) == 0u;
                const uint32_t k0 = s_key[i0], k1 = s_key[i1];
                const int32_t  d0 = s_id[i0],  d1 = s_id[i1];
                const bool first_is_0 = k0 > k1 || (k0 == k1 && d0 < d1);
                if (first_is_0 != desc) {
                    s_key[i0] = k1; s_key[i1] = k0;
                    s_id[i0]  = d1; s_id[i1]  = d0;
                }
            }
            ggml_lds_barrier();
        }
    }

    const uint32_t n_emit = n_c < GGML_CUDA_VTOPK_K ? n_c : (uint32_t) GGML_CUDA_VTOPK_K;
    const size_t cand_base = (size_t) slot_meta * (size_t) GGML_CUDA_VTOPK_K;
    if ((uint32_t) tid < n_emit) {
        cand_key_out[cand_base + tid] = s_key[tid];
        cand_id_out[cand_base + tid]  = s_id[tid];
    }
    if (tid == 0) {
        const float v_next = (n_c > (uint32_t) GGML_CUDA_VTOPK_K) ? xr[s_id[GGML_CUDA_VTOPK_K]] : -INFINITY;
        meta_out[slot_meta] = { m_sp, s_sp, a_sp, fin_sp, v_next, n_emit, 0u, 0u };
    }
    (void) n_splits;
}

static __global__ void __launch_bounds__(VTK_THREADS) k_vtopk_merge(
        const float * __restrict__ x, const int64_t ncols, const int64_t stride,
        const int n_splits, const int32_t id_off,
        const vtk_split_meta * __restrict__ meta_in,
        const uint32_t * __restrict__ cand_key_in,
        const int32_t  * __restrict__ cand_id_in,
        ggml_cuda_vtopk_row * __restrict__ out) {
    constexpr float LOG2E = 1.4426950408889634074f;
    const int row = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const float * xr = x + (int64_t) row * stride;

    __shared__ uint32_t s_key[VTK_CAP];
    __shared__ int32_t  s_id[VTK_CAP];
    __shared__ uint32_t s_off[VTK_MAX_SPLITS];
    __shared__ uint32_t s_cnt[VTK_NTH];
    __shared__ float    s_th[VTK_NTH];
    __shared__ float    s_M;
    __shared__ float    s_S;
    __shared__ int32_t  s_A;
    __shared__ uint32_t s_fin;
    __shared__ float    s_vnext;
    __shared__ uint32_t s_total;
    __shared__ uint32_t s_fallback;
    __shared__ float    s_t;
    __shared__ float    s_hi;
    __shared__ int      s_state;
    __shared__ uint32_t s_n;

    if (tid == 0) {
        float    M     = -INFINITY;
        float    S     = 0.0f;
        int32_t  A     = INT_MAX;
        uint32_t fin   = 0u;
        float    vnext = -INFINITY;
        uint32_t tot   = 0u;
        uint32_t fb    = 0u;
        const int base = row * VTK_MAX_SPLITS;
        for (int sp = 0; sp < n_splits; ++sp) {
            const vtk_split_meta mt = meta_in[base + sp];
            const float M2 = fmaxf(M, mt.m);
            S     = (M2 == -INFINITY) ? 0.0f : (S * exp2f((M - M2) * LOG2E) + mt.s * exp2f((mt.m - M2) * LOG2E));
            A     = M > mt.m ? A : (mt.m > M ? mt.a : min(A, mt.a));
            M     = M2;
            fin  += mt.fin;
            vnext = fmaxf(vnext, mt.v_next);
            s_off[sp] = tot;
            tot  += mt.n_cand;
            fb   |= mt.fallback;
        }
        s_M        = M;
        s_S        = S;
        s_A        = A;
        s_fin      = fin;
        s_vnext    = vnext;
        s_total    = tot;
        s_fallback = fb;
    }
    ggml_lds_barrier();

    const float    M      = s_M;
    const float    S_exp  = s_S;
    const int32_t  A_idx  = s_A;
    const uint32_t n_fin  = s_fin;
    const uint32_t k_want = ncols < GGML_CUDA_VTOPK_K ? (uint32_t) ncols : (uint32_t) GGML_CUDA_VTOPK_K;
    ggml_cuda_vtopk_row * o = out + row;

    if (M == -INFINITY || M != M || n_fin == 0u) {
        if (tid == 0) {
            o->max_logit = M;
            o->argmax    = A_idx == INT_MAX ? -1 : A_idx + id_off;
            o->lse       = M == -INFINITY ? -INFINITY : M + logf(S_exp);
            o->kth       = M == -INFINITY ? -INFINITY : INFINITY;
            o->n         = 0;
        }
        __syncthreads();
        if (tid == 0) {
            __threadfence_system();
        }
        return;
    }

    if (s_fallback == 0u) {
        const uint32_t n_c = s_total;
        const int base = row * VTK_MAX_SPLITS;
        // Parallel gather of all S splits' candidates (<= 2048 total) into s_key/s_id
        for (int sp = 0; sp < n_splits; ++sp) {
            const uint32_t nc = meta_in[base + sp].n_cand;
            if ((uint32_t) tid < nc) {
                const uint32_t dst_i = s_off[sp] + (uint32_t) tid;
                const size_t   src_i = (size_t) (base + sp) * (size_t) GGML_CUDA_VTOPK_K + (size_t) tid;
                s_key[dst_i] = cand_key_in[src_i];
                s_id[dst_i]  = cand_id_in[src_i];
            }
        }
        uint32_t n2 = 64u;
        while (n2 < n_c) {
            n2 <<= 1;
        }
        for (uint32_t i = n_c + (uint32_t) tid; i < n2; i += VTK_THREADS) {
            s_key[i] = 0u;
            s_id[i]  = INT_MAX;
        }
        ggml_lds_barrier();

        for (uint32_t k = 2u; k <= n2; k <<= 1) {
            for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
                for (uint32_t p = (uint32_t) tid; p < n2 / 2u; p += VTK_THREADS) {
                    const uint32_t i0 = 2u * j * (p / j) + (p % j);
                    const uint32_t i1 = i0 + j;
                    const bool desc = (i0 & k) == 0u;
                    const uint32_t k0 = s_key[i0], k1 = s_key[i1];
                    const int32_t  d0 = s_id[i0],  d1 = s_id[i1];
                    const bool first_is_0 = k0 > k1 || (k0 == k1 && d0 < d1);
                    if (first_is_0 != desc) {
                        s_key[i0] = k1; s_key[i1] = k0;
                        s_id[i0]  = d1; s_id[i1]  = d0;
                    }
                }
                ggml_lds_barrier();
            }
        }

        const uint32_t k_out = n_c < k_want ? n_c : k_want;
        if ((uint32_t) tid < k_out) {
            o->ids[tid]    = s_id[tid] + id_off;
            o->logits[tid] = xr[s_id[tid]];
        }
        if (tid == 0) {
            o->max_logit = M;
            o->argmax    = A_idx == INT_MAX ? -1 : A_idx + id_off;
            o->lse       = M + logf(S_exp);
            float kth    = s_vnext;
            if (n_c > k_out) {
                kth = fmaxf(kth, xr[s_id[k_out]]);
            }
            o->kth       = (n_fin <= k_want) ? -INFINITY : kth;
            o->n         = (int32_t) k_out;
        }
        __syncthreads();
        if (tid == 0) {
            __threadfence_system();
        }
        return;
    }

    // Exact fallback path (rare: >1024 values in one 0.25-wide logit bin or non-finite max)
    if (tid == 0) {
        if (n_fin <= VTK_CAP) {
            s_state = 3;
            s_t     = -INFINITY;
        } else {
            s_state = 0;
        }
        s_hi = M;
        for (int j = 0; j < VTK_NTH; ++j) {
            s_th[j] = M - (float) (1 << j);
        }
    }
    ggml_lds_barrier();
    for (int round = 0; round < 4 && s_state == 0; ++round) {
        if (tid < VTK_NTH) {
            s_cnt[tid] = 0u;
        }
        ggml_lds_barrier();
        float th[VTK_NTH];
#pragma unroll
        for (int j = 0; j < VTK_NTH; ++j) {
            th[j] = s_th[j];
        }
        uint32_t c[VTK_NTH] = {0};
        for (int64_t i = tid; i < ncols; i += VTK_THREADS) {
            const float v = xr[i];
#pragma unroll
            for (int j = 0; j < VTK_NTH; ++j) {
                c[j] += v >= th[j] ? 1u : 0u;
            }
        }
#pragma unroll
        for (int j = 0; j < VTK_NTH; ++j) {
            const uint32_t w = vtk_wsum(c[j]);
            if ((tid & (WARP_SIZE - 1)) == 0) {
                atomicAdd(&s_cnt[j], w);
            }
        }
        ggml_lds_barrier();
        if (tid == 0) {
            int found = -1;
            for (int j = 0; j < VTK_NTH; ++j) {
                if (s_cnt[j] >= k_want) {
                    found = j;
                    break;
                }
            }
            if (found < 0) {
                s_state = 2;
            } else if (s_cnt[found] <= VTK_CAP) {
                s_t     = s_th[found];
                s_state = 1;
            } else {
                const float hi = found == 0 ? s_hi : s_th[found - 1];
                const float lo = s_th[found];
                if (round == 3 || !(hi > lo)) {
                    s_state = 2;
                } else {
                    s_hi = hi;
                    for (int j = 0; j < VTK_NTH - 1; ++j) {
                        s_th[j] = hi - (hi - lo) * (float) (j + 1) / (float) VTK_NTH;
                    }
                    s_th[VTK_NTH - 1] = lo;
                }
            }
        }
        ggml_lds_barrier();
    }

    if (s_state != 1 && s_state != 3) {
        if (tid == 0) {
            o->max_logit = M;
            o->argmax    = A_idx == INT_MAX ? -1 : A_idx + id_off;
            o->lse       = M + logf(S_exp);
            o->kth       = INFINITY;
            o->n         = 0;
        }
        __syncthreads();
        if (tid == 0) {
            __threadfence_system();
        }
        return;
    }

    if (tid == 0) {
        s_n = 0u;
    }
    ggml_lds_barrier();
    const float t = s_t;
    const bool sparse = (s_state == 3);
    for (int64_t i = tid; i < ncols; i += VTK_THREADS) {
        const float v = xr[i];
        if (sparse ? (v > -INFINITY) : (v >= t)) {
            const uint32_t slot = atomicAdd(&s_n, 1u);
            if (slot < VTK_CAP) {
                s_key[slot] = vtk_key(v);
                s_id[slot]  = (int32_t) i;
            }
        }
    }
    ggml_lds_barrier();
    const uint32_t n_c = s_n < VTK_CAP ? s_n : VTK_CAP;
    uint32_t n2 = 64u;
    while (n2 < n_c) {
        n2 <<= 1;
    }
    for (uint32_t i = n_c + (uint32_t) tid; i < n2; i += VTK_THREADS) {
        s_key[i] = 0u;
        s_id[i]  = INT_MAX;
    }
    ggml_lds_barrier();
    for (uint32_t k = 2u; k <= n2; k <<= 1) {
        for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
            for (uint32_t p = (uint32_t) tid; p < n2 / 2u; p += VTK_THREADS) {
                const uint32_t i0 = 2u * j * (p / j) + (p % j);
                const uint32_t i1 = i0 + j;
                const bool desc = (i0 & k) == 0u;
                const uint32_t k0 = s_key[i0], k1 = s_key[i1];
                const int32_t  d0 = s_id[i0],  d1 = s_id[i1];
                const bool first_is_0 = k0 > k1 || (k0 == k1 && d0 < d1);
                if (first_is_0 != desc) {
                    s_key[i0] = k1; s_key[i1] = k0;
                    s_id[i0]  = d1; s_id[i1]  = d0;
                }
            }
            ggml_lds_barrier();
        }
    }
    const uint32_t k_out = (sparse && n_c < k_want) ? n_c : k_want;
    if ((uint32_t) tid < k_out) {
        o->ids[tid]    = s_id[tid] + id_off;
        o->logits[tid] = xr[s_id[tid]];
    }
    if (tid == 0) {
        o->max_logit = M;
        o->argmax    = A_idx == INT_MAX ? -1 : A_idx + id_off;
        o->lse       = M + logf(S_exp);
        o->kth       = (sparse && n_c <= k_want) ? -INFINITY : xr[s_id[n_c > k_out ? k_out : (k_out - 1)]];
        o->n         = (int32_t) k_out;
    }
    __syncthreads();
    if (tid == 0) {
        __threadfence_system();
    }
}

#if defined(GGML_USE_HIP)
// Kernel-based 2D row copy from device copy buffer to mapped pinned host memory so vtopk_fetch
// never enqueues an SDMA packet behind a hosted MoE graph (k_moe_split_wait ABBA deadlock).
static __global__ void k_vtopk_fetch_rows(const float * __restrict__ src, float * __restrict__ dst,
                                          int64_t ncols, int64_t dst_stride, int32_t n_rows) {
    const int64_t total = (int64_t) n_rows * ncols;
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    for (int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += stride) {
        const int64_t r = idx / ncols;
        const int64_t c = idx - r * ncols;
        dst[r * dst_stride + c] = src[idx];
    }
}
#endif

// ---------------------------------------------------------------------------------------------------------------------
// WP 6.2 (GGML_CUDA_GUMBEL_SAMPLE=1): Single-pass exact GPU Gumbel-Max full-vocab sampling
// ---------------------------------------------------------------------------------------------------------------------

static __device__ __forceinline__ float gumbel_noise_deterministic(uint64_t seed, uint64_t pos, uint32_t token_id) {
    // SplitMix64 counter hash -> uniform u in (2^-24, 1 - 2^-24) -> -log(-log(u))
    uint64_t z = seed ^ (pos * 0x9E3779B97F4A7C15ULL) ^ ((uint64_t) token_id * 0xBF58476D1CE4E5B9ULL);
    z += 0x9E3779B97F4A7C15ULL;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    const uint32_t mant = (uint32_t) (z >> 40); // 24-bit uniform integer in [0, 2^24 - 1]
    const float u = ((float) mant + 0.5f) * (1.0f / 16777216.0f);
    return -logf(-logf(u));
}

static __global__ void __launch_bounds__(VTK_THREADS)
k_vtopk_gumbel_max(
        const float * __restrict__ logits,
        const int64_t ncols,
        const int64_t stride,
        const int32_t id_off,
        const float temp,
        const float min_p,
        const uint64_t seed,
        const int64_t pos_base,
        ggml_cuda_gumbel_row * __restrict__ out) {
    const int row  = (int) blockIdx.x;
    const int tid  = (int) threadIdx.x;
    const int lane = tid & (WARP_SIZE - 1);
    const int wave = tid / WARP_SIZE;
    constexpr int N_WAVES = VTK_THREADS / WARP_SIZE;

    const float * xr = logits + (int64_t) row * stride;
    const uint64_t pos = (uint64_t) (pos_base + row);
    const bool greedy = (temp <= 0.0f);
    const float inv_temp = greedy ? 1.0f : (1.0f / temp);

    __shared__ float   s_val[N_WAVES];
    __shared__ int32_t s_idx[N_WAVES];

    // Pass 1: always find exact max_logit & argmax; if min_p <= 0, also find Gumbel-Max in this single pass!
    float   local_max  = -INFINITY;
    int32_t local_arg  = INT_MAX;
    float   local_best = -INFINITY;
    int32_t local_tok  = INT_MAX;

    const bool single_pass = (min_p <= 0.0f) || greedy;
    for (int64_t c = tid; c < ncols; c += VTK_THREADS) {
        const float v = xr[c];
        if (!isnan(v)) {
            if (v > local_max || (v == local_max && (int32_t) c < local_arg)) {
                local_max = v;
                local_arg = (int32_t) c;
            }
            if (single_pass && isfinite(v)) {
                const float sc = greedy ? v : (v * inv_temp + gumbel_noise_deterministic(seed, pos, (uint32_t) (c + id_off)));
                if (sc > local_best || (sc == local_best && (int32_t) c < local_tok)) {
                    local_best = sc;
                    local_tok  = (int32_t) c;
                }
            }
        }
    }

    // Reduce max_logit / argmax across block
    for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
        const float   om = vtk_shfl_xor_f(local_max, off);
        const int32_t oa = vtk_shfl_xor_i(local_arg, off);
        if (om > local_max || (om == local_max && oa < local_arg)) {
            local_max = om;
            local_arg = oa;
        }
    }
    if (lane == 0) {
        s_val[wave] = local_max;
        s_idx[wave] = local_arg;
    }
    ggml_lds_barrier();
    if (wave == 0) {
        float   wm = lane < N_WAVES ? s_val[lane] : -INFINITY;
        int32_t wa = lane < N_WAVES ? s_idx[lane] : INT_MAX;
        for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
            const float   om = vtk_shfl_xor_f(wm, off);
            const int32_t oa = vtk_shfl_xor_i(wa, off);
            if (om > wm || (om == wm && oa < wa)) {
                wm = om;
                wa = oa;
            }
        }
        if (lane == 0) {
            s_val[0] = wm;
            s_idx[0] = wa;
        }
    }
    ggml_lds_barrier();
    const float   global_max = s_val[0];
    const int32_t global_arg = s_idx[0];

    if (!single_pass) {
        // Optional min_p filter pass: keep only tokens with logit >= global_max + temp * log(min_p)
        const float thresh = global_max + temp * logf(min_p);
        for (int64_t c = tid; c < ncols; c += VTK_THREADS) {
            const float v = xr[c];
            if (isfinite(v) && v >= thresh) {
                const float sc = v * inv_temp + gumbel_noise_deterministic(seed, pos, (uint32_t) (c + id_off));
                if (sc > local_best || (sc == local_best && (int32_t) c < local_tok)) {
                    local_best = sc;
                    local_tok  = (int32_t) c;
                }
            }
        }
    }

    // Reduce Gumbel-Max (local_best, local_tok) across block
    for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
        const float   ob = vtk_shfl_xor_f(local_best, off);
        const int32_t ot = vtk_shfl_xor_i(local_tok, off);
        if (ob > local_best || (ob == local_best && ot < local_tok)) {
            local_best = ob;
            local_tok  = ot;
        }
    }
    if (lane == 0) {
        s_val[wave] = local_best;
        s_idx[wave] = local_tok;
    }
    ggml_lds_barrier();
    if (wave == 0) {
        float   wb = lane < N_WAVES ? s_val[lane] : -INFINITY;
        int32_t wt = lane < N_WAVES ? s_idx[lane] : INT_MAX;
        for (int off = WARP_SIZE / 2; off > 0; off >>= 1) {
            const float   ob = vtk_shfl_xor_f(wb, off);
            const int32_t ot = vtk_shfl_xor_i(wt, off);
            if (ob > wb || (ob == wb && ot < wt)) {
                wb = ob;
                wt = ot;
            }
        }
        if (lane == 0) {
            ggml_cuda_gumbel_row * o = out + row;
            o->best_score = wb;
            o->max_logit  = global_max;
            o->token_id   = wt == INT_MAX ? -1 : wt + id_off;
            o->argmax     = global_arg == INT_MAX ? -1 : global_arg + id_off;
            __threadfence_system();
        }
    }
}


namespace {
struct vtk_dev_state {
    bool                  reserved = false;
    bool                  failed   = false;
    int64_t               ncols    = 0;      // the row length the copy buffer holds
    int32_t               max_rows = 0;      // max rows the copy/summary buffers hold
    float               * copy     = nullptr;
    ggml_cuda_vtopk_row * d_out     = nullptr;
    ggml_cuda_vtopk_row * h_out     = nullptr;
    ggml_cuda_vtopk_row * h_out_dev = nullptr;
    ggml_cuda_gumbel_row * d_gumbel     = nullptr;
    ggml_cuda_gumbel_row * h_gumbel     = nullptr;
    ggml_cuda_gumbel_row * h_gumbel_dev = nullptr;
    vtk_split_meta       * d_part_meta  = nullptr;
    uint32_t             * d_part_key   = nullptr;
    int32_t              * d_part_id    = nullptr;
};
}

static std::mutex    g_vtk_mu;
static vtk_dev_state g_vtk[GGML_CUDA_MAX_DEVICES];

struct vtk_device_guard {
    int prev = -1;
    explicit vtk_device_guard(int dev) {
        if (cudaGetDevice(&prev) != cudaSuccess) {
            prev = -1;
        }
        const int phys = (dev >= 0 && dev < ggml_cuda_info().device_count) ? ggml_cuda_info().devices[dev].physical_device : dev;
        CUDA_CHECK(cudaSetDevice(phys));
    }
    ~vtk_device_guard() {
        if (prev >= 0) {
            (void) cudaSetDevice(prev);
        }
    }
};

static ggml_backend_cuda_context * vtk_ctx(ggml_backend_t backend) {
    if (!backend || !ggml_backend_is_cuda(backend)) {
        return nullptr;
    }
    return (ggml_backend_cuda_context *) backend->context;
}

bool ggml_backend_cuda_vtopk_reserve_rows(ggml_backend_t backend, int64_t ncols, int32_t max_rows) {
    ggml_backend_cuda_context * ctx = vtk_ctx(backend);
    if (!ctx || ncols <= 0 || ncols > INT_MAX) {
        return false;
    }
    if (max_rows <= 0) {
        max_rows = 16;
    }
    if (max_rows > GGML_CUDA_VTOPK_MAX_ROWS) {
        max_rows = GGML_CUDA_VTOPK_MAX_ROWS;
    }
    std::lock_guard<std::mutex> lk(g_vtk_mu);
    vtk_dev_state & st = g_vtk[ctx->device];
    if (st.failed) {
        return false;
    }
    if (st.reserved && st.ncols >= ncols && st.max_rows >= max_rows) {
        return true;
    }
    const int64_t alloc_ncols = std::max(st.ncols, ncols);
    const int32_t alloc_rows  = std::max(st.max_rows, max_rows);
    vtk_device_guard dg(ctx->device);
    const size_t n_copy = (size_t) alloc_rows * (size_t) alloc_ncols;
    float * copy = nullptr;
    ggml_cuda_vtopk_row * d_out     = nullptr;
    ggml_cuda_vtopk_row * h_out     = nullptr;
    ggml_cuda_vtopk_row * h_out_dev = nullptr;
    vtk_split_meta      * d_pmeta   = nullptr;
    uint32_t            * d_pkey    = nullptr;
    int32_t             * d_pid     = nullptr;
    const size_t out_bytes   = (size_t) alloc_rows * sizeof(ggml_cuda_vtopk_row);
    const size_t pmeta_bytes = (size_t) alloc_rows * (size_t) VTK_MAX_SPLITS * sizeof(vtk_split_meta);
    const size_t pcand_cnt   = (size_t) alloc_rows * (size_t) VTK_MAX_SPLITS * (size_t) GGML_CUDA_VTOPK_K;
#if defined(GGML_USE_HIP)
    const bool host_ok =
        hipHostMalloc((void **) &h_out, out_bytes, hipHostMallocMapped | hipHostMallocPortable | hipHostMallocCoherent) == hipSuccess &&
        hipHostGetDevicePointer((void **) &h_out_dev, h_out, 0) == hipSuccess;
#else
    const bool host_ok = cudaMallocHost((void **) &h_out, out_bytes) == cudaSuccess;
#endif
    if (cudaMalloc((void **) &copy, n_copy * sizeof(float)) != cudaSuccess ||
        cudaMalloc((void **) &d_out, out_bytes) != cudaSuccess ||
        cudaMalloc((void **) &d_pmeta, pmeta_bytes) != cudaSuccess ||
        cudaMalloc((void **) &d_pkey,  pcand_cnt * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc((void **) &d_pid,   pcand_cnt * sizeof(int32_t)) != cudaSuccess ||
        !host_ok) {
        (void) cudaGetLastError();
        if (copy)    { (void) cudaFree(copy); }
        if (d_out)   { (void) cudaFree(d_out); }
        if (d_pmeta) { (void) cudaFree(d_pmeta); }
        if (d_pkey)  { (void) cudaFree(d_pkey); }
        if (d_pid)   { (void) cudaFree(d_pid); }
        if (h_out)   { (void) cudaFreeHost(h_out); }
        if (!st.reserved) {
            st.failed = true;
        }
        GGML_LOG_WARN("%s: device %d: could not allocate %.1f MiB for the vocab top-k (%d rows x %lld logits)\n",
                __func__, ctx->device, n_copy * sizeof(float) / 1048576.0, alloc_rows, (long long) alloc_ncols);
        return false;
    }
    if (st.copy)        { (void) cudaFree(st.copy); }
    if (st.d_out)       { (void) cudaFree(st.d_out); }
    if (st.d_part_meta) { (void) cudaFree(st.d_part_meta); }
    if (st.d_part_key)  { (void) cudaFree(st.d_part_key); }
    if (st.d_part_id)   { (void) cudaFree(st.d_part_id); }
    if (st.h_out)       { (void) cudaFreeHost(st.h_out); }
    st.copy        = copy;
    st.d_out       = d_out;
    st.d_part_meta = d_pmeta;
    st.d_part_key  = d_pkey;
    st.d_part_id   = d_pid;
    st.h_out       = h_out;
    st.h_out_dev   = h_out_dev;
    st.ncols     = alloc_ncols;
    st.max_rows  = alloc_rows;
    st.reserved  = true;
    GGML_LOG_INFO("%s: device %d: vocab top-k K=%d, %d rows x %lld logits (%.1f MiB)\n", __func__, ctx->device,
            GGML_CUDA_VTOPK_K, alloc_rows, (long long) alloc_ncols, n_copy * sizeof(float) / 1048576.0);
    return true;
}

bool ggml_backend_cuda_vtopk_reserve(ggml_backend_t backend, int64_t ncols) {
    return ggml_backend_cuda_vtopk_reserve_rows(backend, ncols, 16);
}

const ggml_cuda_vtopk_row * ggml_backend_cuda_vtopk_async(ggml_backend_t backend, const struct ggml_tensor * t,
                                                          int32_t n_rows, int32_t id_off) {
    ggml_backend_cuda_context * ctx = vtk_ctx(backend);
    if (!ctx || !t || t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float) || n_rows <= 0 ||
        n_rows > GGML_CUDA_VTOPK_MAX_ROWS || t->ne[1] < n_rows || t->ne[2] != 1 || t->ne[3] != 1 ||
        t->nb[1] % sizeof(float) != 0 || t->data == nullptr) {
        return nullptr;
    }
    vtk_dev_state * st;
    {
        std::lock_guard<std::mutex> lk(g_vtk_mu);
        st = &g_vtk[ctx->device];
        if (!st->reserved || st->failed || st->ncols < t->ne[0] || st->max_rows < n_rows) {
            return nullptr;
        }
    }
    vtk_device_guard dg(ctx->device);
    cudaStream_t stream = ctx->stream();
    static const bool vtopk_fast = []() {
        const char * e = getenv("GGML_CUDA_VTOPK_FAST");
        return !(e && *e && atoi(e) == 0);
    }();
    const int64_t ncols  = t->ne[0];
    const int64_t stride = (int64_t) (t->nb[1] / sizeof(float));
    const bool use_split = vtopk_fast && st->d_part_meta != nullptr && ncols >= 8192;
    auto launch_vtopk = [&](ggml_cuda_vtopk_row * out_ptr) {
        if (use_split) {
            int n_splits = (n_rows <= 16) ? 16 : (n_rows <= 32 ? 4 : 2);
            const int max_s = (int) (ncols / 2048);
            if (n_splits > max_s) {
                n_splits = max_s;
            }
            if (n_splits < 1) {
                n_splits = 1;
            }
            const int64_t chunk = (((ncols + n_splits - 1) / n_splits) + 3) & ~3LL;
            const dim3 grid_p0((unsigned) n_splits, (unsigned) n_rows);
            k_vtopk_split_pass0<<<grid_p0, VTK_SPLIT_THREADS, 0, stream>>>(
                    (const float *) t->data, ncols, stride, st->copy, n_splits, chunk,
                    st->d_part_meta, st->d_part_key, st->d_part_id);
            k_vtopk_merge<<<(unsigned) n_rows, VTK_THREADS, 0, stream>>>(
                    (const float *) t->data, ncols, stride, n_splits, id_off,
                    st->d_part_meta, st->d_part_key, st->d_part_id, out_ptr);
        } else {
            k_vtopk<<<(unsigned) n_rows, VTK_THREADS, 0, stream>>>(
                    (const float *) t->data, ncols, stride, st->copy, id_off, out_ptr);
        }
        CUDA_CHECK(cudaGetLastError());
    };
#if defined(GGML_USE_HIP)
    if (st->h_out_dev) {
        // Write the small top-K summary directly to mapped host memory from the kernel so we NEVER enqueue
        // an SDMA D2H copy on ctx->stream() behind a hosted MoE graph (prevents ROCr SDMA-ring ABBA deadlock
        // with moe_cache_worker's fill_stream when k_moe_split_wait is waiting for a moved expert).
        launch_vtopk(st->h_out_dev);
    } else
#endif
    {
        launch_vtopk(st->d_out);
        CUDA_CHECK(cudaMemcpyAsync(st->h_out, st->d_out, (size_t) n_rows * sizeof(ggml_cuda_vtopk_row), cudaMemcpyDeviceToHost,
                                   stream));
    }
    return st->h_out;   // rows of t->ne[0] logits each, packed at that stride in the copy (see _fetch)
}

bool ggml_backend_cuda_vtopk_fetch(ggml_backend_t backend, int32_t n_rows, int64_t ncols, float * dst, int64_t dst_stride) {
    ggml_backend_cuda_context * ctx = vtk_ctx(backend);
    if (!ctx || n_rows <= 0 || n_rows > GGML_CUDA_VTOPK_MAX_ROWS || !dst) {
        return false;
    }
    vtk_dev_state * st;
    {
        std::lock_guard<std::mutex> lk(g_vtk_mu);
        st = &g_vtk[ctx->device];
        if (!st->reserved || st->failed || st->ncols < ncols || st->max_rows < n_rows) {
            return false;
        }
    }
    vtk_device_guard dg(ctx->device);
    cudaStream_t stream = ctx->stream();
#if defined(GGML_USE_HIP)
    if (ctx->split_wait_queued) {
        hipPointerAttribute_t attr;
        if (hipPointerGetAttributes(&attr, dst) == hipSuccess && attr.type == hipMemoryTypeHost && attr.devicePointer) {
            float * dst_dev = (float *) ((char *) attr.devicePointer + ((const char *) dst - (const char *) attr.hostPointer));
            k_vtopk_fetch_rows<<<64, 256, 0, stream>>>(st->copy, dst_dev, ncols, dst_stride, n_rows);
            CUDA_CHECK(cudaGetLastError());
            return true;
        }
        (void) hipGetLastError();
    }
#endif
    // the kernel packs row r at r * ncols (its own row length)
    CUDA_CHECK(cudaMemcpy2DAsync(dst, (size_t) dst_stride * sizeof(float), st->copy, (size_t) ncols * sizeof(float),
                                 (size_t) ncols * sizeof(float), (size_t) n_rows, cudaMemcpyDeviceToHost, stream));
    return true;
}

const ggml_cuda_gumbel_row * ggml_backend_cuda_gumbel_sample_async(
        ggml_backend_t backend, const struct ggml_tensor * t,
        int32_t n_rows, int32_t id_off,
        float temp, float min_p, uint64_t seed, int64_t pos_base) {
    static const bool enabled = (!getenv("LLAMA_CUDA_GPU_SAMPLER") || atoi(getenv("LLAMA_CUDA_GPU_SAMPLER")) != 0) &&
                                (!getenv("GGML_CUDA_GUMBEL_SAMPLE") || atoi(getenv("GGML_CUDA_GUMBEL_SAMPLE")) != 0);
    if (!enabled) {
        return nullptr;
    }
    ggml_backend_cuda_context * ctx = vtk_ctx(backend);
    if (!ctx || !t || t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float) || n_rows <= 0 ||
        n_rows > GGML_CUDA_VTOPK_MAX_ROWS || t->ne[1] < n_rows || t->ne[2] != 1 || t->ne[3] != 1 ||
        t->nb[1] % sizeof(float) != 0 || t->data == nullptr) {
        return nullptr;
    }
    vtk_dev_state * st = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_vtk_mu);
        st = &g_vtk[ctx->device];
        if (!st->h_gumbel) {
            vtk_device_guard dg(ctx->device);
            const size_t bytes = GGML_CUDA_VTOPK_MAX_ROWS * sizeof(ggml_cuda_gumbel_row);
#if defined(GGML_USE_HIP)
            const bool host_ok =
                hipHostMalloc((void **) &st->h_gumbel, bytes, hipHostMallocMapped | hipHostMallocPortable | hipHostMallocCoherent) == hipSuccess &&
                hipHostGetDevicePointer((void **) &st->h_gumbel_dev, st->h_gumbel, 0) == hipSuccess;
#else
            const bool host_ok = cudaMallocHost((void **) &st->h_gumbel, bytes) == cudaSuccess;
#endif
            if (!host_ok || cudaMalloc((void **) &st->d_gumbel, bytes) != cudaSuccess) {
                (void) cudaGetLastError();
                if (st->h_gumbel) { (void) cudaFreeHost(st->h_gumbel); st->h_gumbel = nullptr; }
                if (st->d_gumbel) { (void) cudaFree(st->d_gumbel);     st->d_gumbel = nullptr; }
                st->h_gumbel_dev = nullptr;
                return nullptr;
            }
        }
    }
    vtk_device_guard dg(ctx->device);
    cudaStream_t stream = ctx->stream();
#if defined(GGML_USE_HIP)
    if (st->h_gumbel_dev) {
        k_vtopk_gumbel_max<<<(unsigned) n_rows, VTK_THREADS, 0, stream>>>(
                (const float *) t->data, t->ne[0], (int64_t) (t->nb[1] / sizeof(float)),
                id_off, temp, min_p, seed, pos_base, st->h_gumbel_dev);
        CUDA_CHECK(cudaGetLastError());
        return st->h_gumbel;
    }
#endif
    k_vtopk_gumbel_max<<<(unsigned) n_rows, VTK_THREADS, 0, stream>>>(
            (const float *) t->data, t->ne[0], (int64_t) (t->nb[1] / sizeof(float)),
            id_off, temp, min_p, seed, pos_base, st->d_gumbel);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyAsync(st->h_gumbel, st->d_gumbel, (size_t) n_rows * sizeof(ggml_cuda_gumbel_row),
                               cudaMemcpyDeviceToHost, stream));
    return st->h_gumbel;
}

bool ggml_backend_cuda_gumbel_sample_copy_sync(
        ggml_backend_t backend, int32_t row, int64_t ncols, int32_t id_off,
        float temp, float min_p, uint64_t seed, int64_t pos,
        ggml_cuda_gumbel_row * out) {
    static const bool enabled = (!getenv("LLAMA_CUDA_GPU_SAMPLER") || atoi(getenv("LLAMA_CUDA_GPU_SAMPLER")) != 0) &&
                                (!getenv("GGML_CUDA_GUMBEL_SAMPLE") || atoi(getenv("GGML_CUDA_GUMBEL_SAMPLE")) != 0);
    if (!enabled || !out || row < 0 || ncols <= 0) {
        return false;
    }
    ggml_backend_cuda_context * ctx = vtk_ctx(backend);
    if (!ctx) {
        return false;
    }
    vtk_dev_state * st = nullptr;
    {
        std::lock_guard<std::mutex> lk(g_vtk_mu);
        st = &g_vtk[ctx->device];
        if (!st->reserved || st->failed || !st->copy || row >= st->max_rows || ncols > st->ncols) {
            return false;
        }
        if (!st->h_gumbel) {
            vtk_device_guard dg(ctx->device);
            const size_t bytes = GGML_CUDA_VTOPK_MAX_ROWS * sizeof(ggml_cuda_gumbel_row);
#if defined(GGML_USE_HIP)
            const bool host_ok =
                hipHostMalloc((void **) &st->h_gumbel, bytes, hipHostMallocMapped | hipHostMallocPortable | hipHostMallocCoherent) == hipSuccess &&
                hipHostGetDevicePointer((void **) &st->h_gumbel_dev, st->h_gumbel, 0) == hipSuccess;
#else
            const bool host_ok = cudaMallocHost((void **) &st->h_gumbel, bytes) == cudaSuccess;
#endif
            if (!host_ok || cudaMalloc((void **) &st->d_gumbel, bytes) != cudaSuccess) {
                (void) cudaGetLastError();
                if (st->h_gumbel) { (void) cudaFreeHost(st->h_gumbel); st->h_gumbel = nullptr; }
                if (st->d_gumbel) { (void) cudaFree(st->d_gumbel);     st->d_gumbel = nullptr; }
                st->h_gumbel_dev = nullptr;
                return false;
            }
        }
    }
    vtk_device_guard dg(ctx->device);
    cudaStream_t stream = ctx->stream();
    const float * row_ptr = st->copy + (int64_t) row * ncols;
#if defined(GGML_USE_HIP)
    if (st->h_gumbel_dev) {
        k_vtopk_gumbel_max<<<1u, VTK_THREADS, 0, stream>>>(
                row_ptr, ncols, ncols, id_off, temp, min_p, seed, pos, st->h_gumbel_dev);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaStreamSynchronize(stream));
        *out = st->h_gumbel[0];
        return out->token_id >= 0;
    }
#endif
    k_vtopk_gumbel_max<<<1u, VTK_THREADS, 0, stream>>>(
            row_ptr, ncols, ncols, id_off, temp, min_p, seed, pos, st->d_gumbel);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyAsync(st->h_gumbel, st->d_gumbel, sizeof(ggml_cuda_gumbel_row), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    *out = st->h_gumbel[0];
    return out->token_id >= 0;
}
