#include "hy4-ops.cuh"
#include "convert.cuh"
#include "rope-fused.cuh"
#include "ggml-impl.h"

#include <cmath>
#include <cstring>

// ---------------------------------------------------------------------------------------------------------------------
// Fused Hy4-flash pooled lightning-indexer key pooling + RMSNorm
// ---------------------------------------------------------------------------------------------------------------------

static constexpr int HY4_KPOOL_MAX = 16;

template <ggml_type k_type>
static __device__ __forceinline__ float hy4_load_klid(const char * row_ptr, int col);

template <>
__device__ __forceinline__ float hy4_load_klid<GGML_TYPE_Q8_0>(const char * row_ptr, int col) {
    const block_q8_0 * blk = reinterpret_cast<const block_q8_0 *>(row_ptr);
    const int ib = col / QK8_0;
    const int iq = col & (QK8_0 - 1);
    return __half2float(blk[ib].d) * float(blk[ib].qs[iq]);
}

template <>
__device__ __forceinline__ float hy4_load_klid<GGML_TYPE_F16>(const char * row_ptr, int col) {
    return __half2float(reinterpret_cast<const half *>(row_ptr)[col]);
}

template <>
__device__ __forceinline__ float hy4_load_klid<GGML_TYPE_F32>(const char * row_ptr, int col) {
    return reinterpret_cast<const float *>(row_ptr)[col];
}

template <ggml_type k_type>
static __global__ void hy4_kpool_rms_norm_f32_kernel(
        const char * __restrict__ k_lid,
        const int32_t * __restrict__ pool_idxs,
        const float * __restrict__ ape,
        const float * __restrict__ comp_norm,
        float * __restrict__ dst,
        const int64_t k_nb1,
        const int64_t n_kv,
        const int D,
        const int kpool,
        const int64_t n_pool,
        const float eps) {
    ggml_cuda_pdl_lc();
    const int d = threadIdx.x;
    if (d >= D) {
        return;
    }

    __shared__ int32_t s_idx[HY4_KPOOL_MAX];
    __shared__ float s_ss[8];

    const int lane   = d & (WARP_SIZE - 1);
    const int warp   = d / WARP_SIZE;
    const int nwarps = (D + WARP_SIZE - 1) / WARP_SIZE;

    ggml_cuda_pdl_sync();

    for (int64_t p = blockIdx.x; p < n_pool; p += gridDim.x) {
        if (d < kpool) {
            s_idx[d] = pool_idxs[p * kpool + d];
        }
        __syncthreads();

        float v_val[HY4_KPOOL_MAX];
        float g_val[HY4_KPOOL_MAX];
        float g_max = -INFINITY;

#pragma unroll 4
        for (int j = 0; j < kpool; ++j) {
            const int32_t row = s_idx[j];
            if (row >= 0 && row < n_kv) {
                const char * row_ptr = k_lid + size_t(row) * size_t(k_nb1);
                v_val[j] = hy4_load_klid<k_type>(row_ptr, d);
                g_val[j] = hy4_load_klid<k_type>(row_ptr, D + d) + ape[j * D + d];
            } else {
                v_val[j] = 0.0f;
                g_val[j] = ape[j * D + d];
            }
            g_max = fmaxf(g_max, g_val[j]);
        }

        float denom = 0.0f;
        float acc   = 0.0f;
#pragma unroll 4
        for (int j = 0; j < kpool; ++j) {
            const float w = expf(g_val[j] - g_max);
            denom += w;
            acc   += w * v_val[j];
        }
        const float pooled = acc / denom;

        float ss = pooled * pooled;
        ss = warp_reduce_sum(ss);
        if (lane == 0) {
            s_ss[warp] = ss;
        }
        __syncthreads();

        float total_ss = 0.0f;
        for (int w = 0; w < nwarps; ++w) {
            total_ss += s_ss[w];
        }
        const float inv_rms = rsqrtf(total_ss / float(D) + eps);
        dst[p * D + d] = pooled * inv_rms * comp_norm[d];
        __syncthreads();
    }
}

void ggml_cuda_op_hy4_kpool_rms_norm(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * k_lid,
        const ggml_tensor * pool_idxs,
        const ggml_tensor * ape,
        const ggml_tensor * comp_norm,
        const ggml_tensor * rms_node,
        ggml_tensor * dst,
        int kpool) {
    const int D = (int) dst->ne[0];
    const int64_t n_pool = dst->ne[1];
    const int64_t n_kv   = k_lid->ne[1];
    const int64_t k_nb1  = (int64_t) k_lid->nb[1];

    float eps = 1e-6f;
    memcpy(&eps, rms_node->op_params, sizeof(float));

    const dim3 block_dims((unsigned) D, 1, 1);
    const dim3 grid_dims((unsigned) std::min<int64_t>(n_pool, 65535), 1, 1);
    const ggml_cuda_kernel_launch_params launch_params(grid_dims, block_dims, 0, ctx.stream());

    switch (k_lid->type) {
        case GGML_TYPE_Q8_0:
            ggml_cuda_kernel_launch(hy4_kpool_rms_norm_f32_kernel<GGML_TYPE_Q8_0>, launch_params,
                    (const char *) k_lid->data, (const int32_t *) pool_idxs->data,
                    (const float *) ape->data, (const float *) comp_norm->data, (float *) dst->data,
                    k_nb1, n_kv, D, kpool, n_pool, eps);
            break;
        case GGML_TYPE_F16:
            ggml_cuda_kernel_launch(hy4_kpool_rms_norm_f32_kernel<GGML_TYPE_F16>, launch_params,
                    (const char *) k_lid->data, (const int32_t *) pool_idxs->data,
                    (const float *) ape->data, (const float *) comp_norm->data, (float *) dst->data,
                    k_nb1, n_kv, D, kpool, n_pool, eps);
            break;
        case GGML_TYPE_F32:
            ggml_cuda_kernel_launch(hy4_kpool_rms_norm_f32_kernel<GGML_TYPE_F32>, launch_params,
                    (const char *) k_lid->data, (const int32_t *) pool_idxs->data,
                    (const float *) ape->data, (const float *) comp_norm->data, (float *) dst->data,
                    k_nb1, n_kv, D, kpool, n_pool, eps);
            break;
        default:
            GGML_ABORT("hy4_kpool_rms_norm: unsupported k_lid type");
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Fused Hy4-flash iHC mix activation: out_scale * sigmoid(x * scale[0] + base[ih]) + out_bias
// ---------------------------------------------------------------------------------------------------------------------

static __global__ void hy4_hc_act_f32_kernel(
        const float * __restrict__ x,
        const float * __restrict__ scale_t,
        const float * __restrict__ base_t,
        float * __restrict__ dst,
        const int hc,
        const int64_t nt,
        const int64_t sx1,
        const int64_t sd1,
        const float out_scale,
        const float out_bias) {
    ggml_cuda_pdl_lc();
    const int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t total = (int64_t) hc * nt;
    ggml_cuda_pdl_sync();
    if (idx >= total) {
        return;
    }
    const int64_t it = idx / hc;
    const int ih     = (int) (idx - it * hc);
    const float v = x[it * sx1 + ih] * scale_t[0] + base_t[ih];
    dst[it * sd1 + ih] = out_scale / (1.0f + expf(-v)) + out_bias;
}

void ggml_cuda_op_hy4_hc_act(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * x,
        const ggml_tensor * scale_t,
        const ggml_tensor * base_t,
        ggml_tensor * dst,
        float out_scale,
        float out_bias) {
    const int hc = (int) dst->ne[0];
    const int64_t nt = dst->ne[1];
    const int64_t sx1 = (int64_t) (x->nb[1] / sizeof(float));
    const int64_t sd1 = (int64_t) (dst->nb[1] / sizeof(float));
    const int64_t total = (int64_t) hc * nt;

    const int block_size = total <= 32 ? 32 : (total <= 128 ? 128 : 256);
    const dim3 block_dims((unsigned) block_size, 1, 1);
    const dim3 grid_dims((unsigned) ((total + block_size - 1) / block_size), 1, 1);
    const ggml_cuda_kernel_launch_params launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(hy4_hc_act_f32_kernel, launch_params,
            (const float *) x->data, (const float *) scale_t->data, (const float *) base_t->data,
            (float *) dst->data, hc, nt, sx1, sd1, out_scale, out_bias);
}

// ---------------------------------------------------------------------------------------------------------------------
// Fused interleaved-to-NeoX reorder + IMROPE / MROPE / NEOX RoPE
// Eliminates hy_v4_flash_rope_to_neox (2x cpy_f32_f32 + permute) across all MLA/indexer/DFly2.1 RoPE sites.
// ---------------------------------------------------------------------------------------------------------------------

template <int MODE_KIND, bool HAS_NOPE> // 0 = NEOX, 1 = MROPE, 2 = IMROPE
static __global__ void __launch_bounds__(256) hy4_interleaved_imrope_f32_kernel(
        const float * __restrict__ x,
        const int32_t * __restrict__ pos,
        float * __restrict__ dst,
        const int n_nope,
        const int D,
        const int H,
        const int T,
        const int64_t sx1,
        const int64_t sx2,
        const int64_t sd1,
        const int64_t sd2,
        const float freq_scale,
        const float ext_factor,
        const float attn_factor,
        const rope_corr_dims corr_dims,
        const float theta_scale,
        const mrope_sections sections) {
    ggml_cuda_pdl_lc();
    const int lane = threadIdx.x; // 0..31
    const int wave = threadIdx.y; // 0..7
    const int row  = blockIdx.x * 8 + wave;
    const int total_rows = H * T;
    if (row >= total_rows) {
        return;
    }

    const int i2 = row / H;
    const int i1 = row - i2 * H;

    const float * x_row = x + (int64_t) i1 * sx1 + (int64_t) i2 * sx2;
    float       * d_row = dst + (int64_t) i1 * sd1 + (int64_t) i2 * sd2;

    const int D_half = D >> 1;
    const int sect_dims = sections.v[0] + sections.v[1] + sections.v[2] + sections.v[3];
    const int sec_w = sections.v[0] + sections.v[1];

    ggml_cuda_pdl_sync();

    if constexpr (HAS_NOPE) {
        for (int c = lane; c < n_nope; c += 32) {
            d_row[c] = x_row[c];
        }
    }

    const float * x_rot = HAS_NOPE ? (x_row + n_nope) : x_row;
    float       * d_rot = HAS_NOPE ? (d_row + n_nope) : d_row;

    for (int p = lane; p < D_half; p += 32) {
        const float x0 = x_rot[2 * p + 0];
        const float x1 = x_rot[2 * p + 1];

        const float freq = powf(theta_scale, (float) p);
        float theta_base;
        if constexpr (MODE_KIND == 2) {
            const int sector = p % sect_dims;
            if (sector % 3 == 1 && sector < 3 * sections.v[1]) {
                theta_base = (float) pos[i2 + T * 1] * freq;
            } else if (sector % 3 == 2 && sector < 3 * sections.v[2]) {
                theta_base = (float) pos[i2 + T * 2] * freq;
            } else if (sector % 3 == 0 && sector < 3 * sections.v[0]) {
                theta_base = (float) pos[i2] * freq;
            } else {
                theta_base = (float) pos[i2 + T * 3] * freq;
            }
        } else if constexpr (MODE_KIND == 1) {
            const int sector = p % sect_dims;
            if (sector < sections.v[0]) {
                theta_base = (float) pos[i2] * freq;
            } else if (sector < sec_w) {
                theta_base = (float) pos[i2 + T * 1] * freq;
            } else if (sector < sec_w + sections.v[2]) {
                theta_base = (float) pos[i2 + T * 2] * freq;
            } else {
                theta_base = (float) pos[i2 + T * 3] * freq;
            }
        } else {
            theta_base = (float) pos[i2] * freq;
        }

        float cos_theta, sin_theta;
        rope_yarn<true>(theta_base, freq_scale, corr_dims, 2 * p, ext_factor, attn_factor, cos_theta, sin_theta);

        d_rot[p]          = x0 * cos_theta - x1 * sin_theta;
        d_rot[p + D_half] = x0 * sin_theta + x1 * cos_theta;
    }
}

static void hy4_launch_interleaved_imrope(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * x,
        const ggml_tensor * pos,
        const ggml_tensor * rope_node,
        ggml_tensor * dst,
        int n_nope) {
    const int D = (int) rope_node->ne[0];
    const int H = (int) dst->ne[1];
    const int T = (int) dst->ne[2];
    const int64_t sx1 = (int64_t) (x->nb[1] / sizeof(float));
    const int64_t sx2 = (int64_t) (x->nb[2] / sizeof(float));
    const int64_t sd1 = (int64_t) (dst->nb[1] / sizeof(float));
    const int64_t sd2 = (int64_t) (dst->nb[2] / sizeof(float));

    const int n_dims     = ((const int32_t *) rope_node->op_params)[1];
    const int mode       = ((const int32_t *) rope_node->op_params)[2];
    const int n_ctx_orig = ((const int32_t *) rope_node->op_params)[4];

    float freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow;
    mrope_sections sections;
    memcpy(&freq_base,   (const int32_t *) rope_node->op_params +  5, sizeof(float));
    memcpy(&freq_scale,  (const int32_t *) rope_node->op_params +  6, sizeof(float));
    memcpy(&ext_factor,  (const int32_t *) rope_node->op_params +  7, sizeof(float));
    memcpy(&attn_factor, (const int32_t *) rope_node->op_params +  8, sizeof(float));
    memcpy(&beta_fast,   (const int32_t *) rope_node->op_params +  9, sizeof(float));
    memcpy(&beta_slow,   (const int32_t *) rope_node->op_params + 10, sizeof(float));
    memcpy(&sections.v,  (const int32_t *) rope_node->op_params + 11, sizeof(int) * 4);

    rope_corr_dims corr_dims;
    ggml_rope_yarn_corr_dims(n_dims, n_ctx_orig, freq_base, beta_fast, beta_slow, corr_dims.v);
    const float theta_scale = powf(freq_base, -2.0f / (float) n_dims);

    const int total_rows = H * T;
    const dim3 block_dims(32, 8, 1);
    const dim3 grid_dims((unsigned) ((total_rows + 7) / 8), 1, 1);
    const ggml_cuda_kernel_launch_params lp(grid_dims, block_dims, 0, ctx.stream());

    if (n_nope > 0) {
        if (mode == GGML_ROPE_TYPE_IMROPE) {
            ggml_cuda_kernel_launch((hy4_interleaved_imrope_f32_kernel<2, true>), lp,
                    (const float *) x->data, (const int32_t *) pos->data, (float *) dst->data,
                    n_nope, D, H, T, sx1, sx2, sd1, sd2, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale, sections);
        } else if (mode & GGML_ROPE_TYPE_MROPE) {
            ggml_cuda_kernel_launch((hy4_interleaved_imrope_f32_kernel<1, true>), lp,
                    (const float *) x->data, (const int32_t *) pos->data, (float *) dst->data,
                    n_nope, D, H, T, sx1, sx2, sd1, sd2, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale, sections);
        } else {
            ggml_cuda_kernel_launch((hy4_interleaved_imrope_f32_kernel<0, true>), lp,
                    (const float *) x->data, (const int32_t *) pos->data, (float *) dst->data,
                    n_nope, D, H, T, sx1, sx2, sd1, sd2, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale, sections);
        }
    } else {
        if (mode == GGML_ROPE_TYPE_IMROPE) {
            ggml_cuda_kernel_launch((hy4_interleaved_imrope_f32_kernel<2, false>), lp,
                    (const float *) x->data, (const int32_t *) pos->data, (float *) dst->data,
                    0, D, H, T, sx1, sx2, sd1, sd2, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale, sections);
        } else if (mode & GGML_ROPE_TYPE_MROPE) {
            ggml_cuda_kernel_launch((hy4_interleaved_imrope_f32_kernel<1, false>), lp,
                    (const float *) x->data, (const int32_t *) pos->data, (float *) dst->data,
                    0, D, H, T, sx1, sx2, sd1, sd2, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale, sections);
        } else {
            ggml_cuda_kernel_launch((hy4_interleaved_imrope_f32_kernel<0, false>), lp,
                    (const float *) x->data, (const int32_t *) pos->data, (float *) dst->data,
                    0, D, H, T, sx1, sx2, sd1, sd2, freq_scale, ext_factor, attn_factor, corr_dims, theta_scale, sections);
        }
    }
}

void ggml_cuda_op_hy4_interleaved_imrope(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * x,
        const ggml_tensor * pos,
        ggml_tensor * rope_dst) {
    hy4_launch_interleaved_imrope(ctx, x, pos, rope_dst, rope_dst, 0);
}

void ggml_cuda_op_hy4_partial_imrope(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * x,
        const ggml_tensor * pos,
        const ggml_tensor * rope_node,
        ggml_tensor * concat_dst,
        int n_nope) {
    hy4_launch_interleaved_imrope(ctx, x, pos, rope_node, concat_dst, n_nope);
}

// ---------------------------------------------------------------------------------------------------------------------
// Fused standalone iHC post activation + DSV4_HC_POST (hc == 4)
// ---------------------------------------------------------------------------------------------------------------------

static __global__ void __launch_bounds__(256) hy4_ihc_post_fused_f32_kernel(
        const float * __restrict__ cur,
        const float * __restrict__ residual,
        const float * __restrict__ prev_mixes,
        const float * __restrict__ prev_scale,
        const float * __restrict__ prev_base,
        float * __restrict__ dst,
        const int n_embd,
        const int nt,
        const int64_t spm1,
        const float magnitude,
        const float post_eps) {
    ggml_cuda_pdl_lc();
    const int c = blockIdx.x * 256 + threadIdx.x;
    const int it = blockIdx.y;
    if (c >= n_embd || it >= nt) {
        return;
    }
    __shared__ float s_p[4];
    ggml_cuda_pdl_sync();
    if (threadIdx.x < 4) {
        const int h = threadIdx.x;
        const float v = prev_mixes[(int64_t) it * spm1 + h] * prev_scale[0] + prev_base[h];
        s_p[h] = magnitude / (1.0f + expf(-v)) + post_eps;
    }
    __syncthreads();

    const float xv = cur[(int64_t) it * n_embd + c];
    const int64_t base_off = (int64_t) it * 4 * n_embd + c;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        dst[base_off + (int64_t) h * n_embd] = residual[base_off + (int64_t) h * n_embd] + xv * s_p[h];
    }
}

void ggml_cuda_op_hy4_ihc_post_fused(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * cur,
        const ggml_tensor * residual,
        const ggml_tensor * prev_mixes,
        const ggml_tensor * prev_scale,
        const ggml_tensor * prev_base,
        ggml_tensor * dst,
        float magnitude,
        float post_eps) {
    const int n_embd = (int) cur->ne[0];
    const int nt     = (int) cur->ne[1];
    const int64_t spm1 = (int64_t) (prev_mixes->nb[1] / sizeof(float));

    const dim3 block_dims(256, 1, 1);
    const dim3 grid_dims((unsigned) ((n_embd + 255) / 256), (unsigned) nt, 1);
    const ggml_cuda_kernel_launch_params lp(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(hy4_ihc_post_fused_f32_kernel, lp,
            (const float *) cur->data, (const float *) residual->data,
            (const float *) prev_mixes->data, (const float *) prev_scale->data, (const float *) prev_base->data,
            (float *) dst->data, n_embd, nt, spm1, magnitude, post_eps);
}

// ---------------------------------------------------------------------------------------------------------------------
// Fused Hy4-flash iHC boundary: [optional post_act + hc_post] + flat_rms + hc_fn GEMV + pre_act + hc_pre + norm [+ q8_1]
// ---------------------------------------------------------------------------------------------------------------------

// Stage 1 (split-K across S CTAs per token, 256 threads/CTA = 1 thread per column c):
// Computes optional inpL_next = residual + cur * prev_post, and accumulates partial (sum_sq, dot[0..7]) into scratch.
template <bool HAS_POST>
static __global__ void __launch_bounds__(256) hy4_ihc_stage1_f32_kernel(
        const float * __restrict__ cur,
        const float * __restrict__ residual,
        const float * __restrict__ prev_mixes,
        const float * __restrict__ prev_scale,
        const float * __restrict__ prev_base,
        float * __restrict__ inpL_next,
        const float * __restrict__ hc_fn,
        float * __restrict__ scratch,
        const int n_embd,
        const int S,
        const int64_t spm1,
        const float magnitude,
        const float post_eps) {
    ggml_cuda_pdl_lc();
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int c    = blockIdx.x * 256 + tid;
    const int it   = blockIdx.y;

    __shared__ float s_p[4];
    __shared__ float s_red[9][8];

    ggml_cuda_pdl_sync();

    if constexpr (HAS_POST) {
        if (tid < 4) {
            const float v = prev_mixes[(int64_t) it * spm1 + tid] * prev_scale[0] + prev_base[tid];
            s_p[tid] = magnitude / (1.0f + expf(-v)) + post_eps;
        }
        __syncthreads();
    }

    float sq = 0.0f;
    float dot[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

    if (c < n_embd) {
        const int64_t base_off = (int64_t) it * 4 * n_embd + c;
        const int64_t fn_stride = (int64_t) 4 * n_embd;
        float nx[4];
        if constexpr (HAS_POST) {
            const float xv = cur[(int64_t) it * n_embd + c];
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                const float v = residual[base_off + (int64_t) h * n_embd] + xv * s_p[h];
                inpL_next[base_off + (int64_t) h * n_embd] = v;
                nx[h] = v;
                sq += v * v;
            }
        } else {
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                const float v = residual[base_off + (int64_t) h * n_embd];
                nx[h] = v;
                sq += v * v;
            }
        }

#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float * w_row = hc_fn + (int64_t) k * fn_stride + c;
            float acc = 0.0f;
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                acc = fmaf(w_row[(int64_t) h * n_embd], nx[h], acc);
            }
            dot[k] = acc;
        }
    }

    sq = warp_reduce_sum<32>(sq);
    if (lane == 0) {
        s_red[0][wave] = sq;
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float dk = warp_reduce_sum<32>(dot[k]);
        if (lane == 0) {
            s_red[k + 1][wave] = dk;
        }
    }
    __syncthreads();

    if (tid < 9) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            tot += s_red[tid][w];
        }
        scratch[((int64_t) it * S + blockIdx.x) * 16 + tid] = tot;
    }
}

// Stage 2 (1 CTA/token, 512 threads = 16 warps): reduces S partials -> writes mixes_dst -> pre_act -> hc_pre -> rms_norm * norm_w [+ q8_1]
template <bool HAS_Q8>
static __global__ void __launch_bounds__(512) hy4_ihc_stage2_f32_kernel(
        const float * __restrict__ scratch,
        const float * __restrict__ inpL,
        const float * __restrict__ hc_scale,
        const float * __restrict__ hc_base,
        const float * __restrict__ norm_w,
        float * __restrict__ mixes_dst,
        float * __restrict__ norm_out,
        block_q8_1 * __restrict__ dst_q8_1,
        const int n_embd,
        const int S,
        const int pad_blks,
        const float flat_eps,
        const float pre_eps,
        const float norm_eps) {
    ggml_cuda_pdl_lc();
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int it   = blockIdx.x;

    __shared__ float s_tot[9];
    __shared__ float s_pre[4];
    __shared__ float s_ysq[16];

    ggml_cuda_pdl_sync();

    if (tid < 9) {
        const float * sp = scratch + (int64_t) it * S * 16 + tid;
        float acc = 0.0f;
        for (int s = 0; s < S; ++s) {
            acc += sp[s * 16];
        }
        s_tot[tid] = acc;
    }
    __syncthreads();

    if (tid < 8) {
        const float inv_rms_flat = rsqrtf(s_tot[0] / (float) (4 * n_embd) + flat_eps);
        const float m = s_tot[tid + 1] * inv_rms_flat;
        mixes_dst[(int64_t) it * 8 + tid] = m;
        if (tid < 4) {
            s_pre[tid] = 1.0f / (1.0f + expf(-(m * hc_scale[0] + hc_base[tid]))) + pre_eps;
        }
    }
    __syncthreads();

    const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
    const float * x_tok = inpL + (int64_t) it * 4 * n_embd;
    const int n_blks = n_embd >> 5; // n_embd / 32

    float y_reg[8]; // supports n_embd up to 4096 (96/16 = 6 for 3072)
    float ysq = 0.0f;
    int idx = 0;
    for (int b = wave; b < n_blks; b += 16, ++idx) {
        const int col = b * 32 + lane;
        const float yv = p0 * x_tok[0 * n_embd + col]
                       + p1 * x_tok[1 * n_embd + col]
                       + p2 * x_tok[2 * n_embd + col]
                       + p3 * x_tok[3 * n_embd + col];
        y_reg[idx] = yv;
        ysq += yv * yv;
    }

    ysq = warp_reduce_sum<32>(ysq);
    if (lane == 0) {
        s_ysq[wave] = ysq;
    }
    __syncthreads();

    float tot_ysq = 0.0f;
#pragma unroll
    for (int w = 0; w < 16; ++w) {
        tot_ysq += s_ysq[w];
    }
    const float inv_rms_out = rsqrtf(tot_ysq / (float) n_embd + norm_eps);

    float * out_row = norm_out + (int64_t) it * n_embd;
    block_q8_1 * q8_row = HAS_Q8 ? (dst_q8_1 + (int64_t) it * pad_blks) : nullptr;
    idx = 0;
    for (int b = wave; b < n_blks; b += 16, ++idx) {
        const int col = b * 32 + lane;
        const float v = (y_reg[idx] * inv_rms_out) * norm_w[col];
        out_row[col] = v;
        if constexpr (HAS_Q8) {
            const float amax = warp_reduce_max<32>(fabsf(v));
            const float sum  = warp_reduce_sum<32>(v);
            const float d    = amax * (1.0f / 127.0f);
            const float id   = amax == 0.0f ? 0.0f : 127.0f / amax;
            q8_row[b].qs[lane] = (int8_t) roundf(v * id);
            if (lane == 0) {
                q8_row[b].ds = make_half2(d, sum);
            }
        }
    }
    if constexpr (HAS_Q8) {
        for (int b = n_blks + wave; b < pad_blks; b += 16) {
            q8_row[b].qs[lane] = 0;
            if (lane == 0) {
                q8_row[b].ds = make_half2(0.0f, 0.0f);
            }
        }
    }
}

// Single-pass 1-CTA-per-token kernel for prefill (nt >= 16, n_embd <= 3072, non-aliasing outputs):
// Zero inpL_next read-back (keeps nx[4][12] in registers across the 9-float LDS reduction!).
template <bool HAS_POST>
static __global__ void __launch_bounds__(256) hy4_ihc_1pass_f32_kernel(
        const float * __restrict__ cur,
        const float * __restrict__ residual,
        const float * __restrict__ prev_mixes,
        const float * __restrict__ prev_scale,
        const float * __restrict__ prev_base,
        float * __restrict__ inpL_next,
        const float * __restrict__ hc_fn,
        const float * __restrict__ hc_scale,
        const float * __restrict__ hc_base,
        const float * __restrict__ norm_w,
        float * __restrict__ mixes_dst,
        float * __restrict__ norm_out,
        const int n_embd,
        const int64_t spm1,
        const float magnitude,
        const float post_eps,
        const float flat_eps,
        const float pre_eps,
        const float norm_eps) {
    ggml_cuda_pdl_lc();
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int it   = blockIdx.x;

    __shared__ float s_p[4];
    __shared__ float s_red[9][8];
    __shared__ float s_tot[9];
    __shared__ float s_pre[4];
    __shared__ float s_ysq[8];

    ggml_cuda_pdl_sync();

    if constexpr (HAS_POST) {
        if (tid < 4) {
            const float v = prev_mixes[(int64_t) it * spm1 + tid] * prev_scale[0] + prev_base[tid];
            s_p[tid] = magnitude / (1.0f + expf(-v)) + post_eps;
        }
        __syncthreads();
    }

    const int n_blks = n_embd >> 5;
    const int64_t base_tok = (int64_t) it * 4 * n_embd;
    const int64_t fn_stride = (int64_t) 4 * n_embd;

    float nx[4][12]; // n_embd <= 3072 -> n_blks <= 96 -> 12 iterations per wave
    float sq = 0.0f;
    float dot[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };

    int idx = 0;
    for (int b = wave; b < n_blks; b += 8, ++idx) {
        const int col = b * 32 + lane;
        const float xv = HAS_POST ? cur[(int64_t) it * n_embd + col] : 0.0f;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            float v = residual[base_tok + (int64_t) h * n_embd + col];
            if constexpr (HAS_POST) {
                v += xv * s_p[h];
                inpL_next[base_tok + (int64_t) h * n_embd + col] = v;
            }
            nx[h][idx] = v;
            sq += v * v;
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float * w_row = hc_fn + (int64_t) k * fn_stride + col;
            float acc = dot[k];
#pragma unroll
            for (int h = 0; h < 4; ++h) {
                acc = fmaf(w_row[(int64_t) h * n_embd], nx[h][idx], acc);
            }
            dot[k] = acc;
        }
    }

    sq = warp_reduce_sum<32>(sq);
    if (lane == 0) {
        s_red[0][wave] = sq;
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float dk = warp_reduce_sum<32>(dot[k]);
        if (lane == 0) {
            s_red[k + 1][wave] = dk;
        }
    }
    __syncthreads();

    if (tid < 9) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            tot += s_red[tid][w];
        }
        s_tot[tid] = tot;
    }
    __syncthreads();

    if (tid < 8) {
        const float inv_rms_flat = rsqrtf(s_tot[0] / (float) (4 * n_embd) + flat_eps);
        const float m = s_tot[tid + 1] * inv_rms_flat;
        mixes_dst[(int64_t) it * 8 + tid] = m;
        if (tid < 4) {
            s_pre[tid] = 1.0f / (1.0f + expf(-(m * hc_scale[0] + hc_base[tid]))) + pre_eps;
        }
    }
    __syncthreads();

    const float p0 = s_pre[0], p1 = s_pre[1], p2 = s_pre[2], p3 = s_pre[3];
    float y_reg[12];
    float ysq = 0.0f;
    idx = 0;
    for (int b = wave; b < n_blks; b += 8, ++idx) {
        const float yv = p0 * nx[0][idx] + p1 * nx[1][idx] + p2 * nx[2][idx] + p3 * nx[3][idx];
        y_reg[idx] = yv;
        ysq += yv * yv;
    }

    ysq = warp_reduce_sum<32>(ysq);
    if (lane == 0) {
        s_ysq[wave] = ysq;
    }
    __syncthreads();

    float tot_ysq = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        tot_ysq += s_ysq[w];
    }
    const float inv_rms_out = rsqrtf(tot_ysq / (float) n_embd + norm_eps);

    float * out_row = norm_out + (int64_t) it * n_embd;
    idx = 0;
    for (int b = wave; b < n_blks; b += 8, ++idx) {
        const int col = b * 32 + lane;
        out_row[col] = (y_reg[idx] * inv_rms_out) * norm_w[col];
    }
}

// 4-token tiled prefill kernel (nt >= 64, n_embd <= 3072):
// Shares every hc_fn weight load across 4 tokens (4x less hc_fn L2 traffic) while keeping 512 threads/CTA
// and low VGPR pressure (no nx[4][12] array; inpL_next stays hot in L2/Infinity Cache across the short barrier).
template <bool HAS_POST>
static __global__ void __launch_bounds__(512) hy4_ihc_1pass_b4_f32_kernel(
        const float * __restrict__ cur,
        const float * __restrict__ residual,
        const float * __restrict__ prev_mixes,
        const float * __restrict__ prev_scale,
        const float * __restrict__ prev_base,
        float * __restrict__ inpL_next,
        const float * __restrict__ hc_fn,
        const float * __restrict__ hc_scale,
        const float * __restrict__ hc_base,
        const float * __restrict__ norm_w,
        float * __restrict__ mixes_dst,
        float * __restrict__ norm_out,
        const int n_embd,
        const int nt,
        const int64_t spm1,
        const float magnitude,
        const float post_eps,
        const float flat_eps,
        const float pre_eps,
        const float norm_eps) {
    ggml_cuda_pdl_lc();
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5; // 0..15
    const int it0  = blockIdx.x * 4;
    const int nb_t = (nt - it0) < 4 ? (nt - it0) : 4;

    __shared__ float s_p[4][4];
    __shared__ float s_red[36][16]; // 4 tokens * 9 reductions * 16 waves = 2304 B
    __shared__ float s_tot[4][9];
    __shared__ float s_pre[4][4];
    __shared__ float s_ysq[4][16];

    ggml_cuda_pdl_sync();

    if constexpr (HAS_POST) {
        if (tid < 16) {
            const int tb = tid >> 2;
            const int h  = tid & 3;
            if (tb < nb_t) {
                const float v = prev_mixes[(int64_t) (it0 + tb) * spm1 + h] * prev_scale[0] + prev_base[h];
                s_p[tb][h] = magnitude / (1.0f + expf(-v)) + post_eps;
            }
        }
        __syncthreads();
    }

    const int64_t fn_stride = (int64_t) 4 * n_embd;
    float sq[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    float dot[4][8];
#pragma unroll
    for (int tb = 0; tb < 4; ++tb) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            dot[tb][k] = 0.0f;
        }
    }

    for (int col = tid; col < n_embd; col += 512) {
        float vx[4][4];
#pragma unroll
        for (int tb = 0; tb < 4; ++tb) {
            if (tb < nb_t) {
                const int it = it0 + tb;
                const int64_t base_tok = (int64_t) it * 4 * n_embd;
                const float xv = HAS_POST ? cur[(int64_t) it * n_embd + col] : 0.0f;
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    float v = residual[base_tok + (int64_t) h * n_embd + col];
                    if constexpr (HAS_POST) {
                        v += xv * s_p[tb][h];
                        inpL_next[base_tok + (int64_t) h * n_embd + col] = v;
                    }
                    vx[tb][h] = v;
                    sq[tb] = fmaf(v, v, sq[tb]);
                }
            }
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float * w_row = hc_fn + (int64_t) k * fn_stride + col;
            const float w0 = w_row[0];
            const float w1 = w_row[(int64_t) n_embd];
            const float w2 = w_row[(int64_t) 2 * n_embd];
            const float w3 = w_row[(int64_t) 3 * n_embd];
#pragma unroll
            for (int tb = 0; tb < 4; ++tb) {
                if (tb < nb_t) {
                    float acc = dot[tb][k];
                    acc = fmaf(w0, vx[tb][0], acc);
                    acc = fmaf(w1, vx[tb][1], acc);
                    acc = fmaf(w2, vx[tb][2], acc);
                    acc = fmaf(w3, vx[tb][3], acc);
                    dot[tb][k] = acc;
                }
            }
        }
    }

#pragma unroll
    for (int tb = 0; tb < 4; ++tb) {
        if (tb < nb_t) {
            const float s = warp_reduce_sum<32>(sq[tb]);
            if (lane == 0) {
                s_red[tb * 9 + 0][wave] = s;
            }
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float d = warp_reduce_sum<32>(dot[tb][k]);
                if (lane == 0) {
                    s_red[tb * 9 + 1 + k][wave] = d;
                }
            }
        }
    }
    __syncthreads();

    if (tid < 36) {
        const int tb = tid / 9;
        const int r  = tid % 9;
        if (tb < nb_t) {
            float tot = 0.0f;
#pragma unroll
            for (int w = 0; w < 16; ++w) {
                tot += s_red[tid][w];
            }
            s_tot[tb][r] = tot;
        }
    }
    __syncthreads();

    if (tid < 32) {
        const int tb = tid >> 3;
        const int k  = tid & 7;
        if (tb < nb_t) {
            const float inv_rms_flat = rsqrtf(s_tot[tb][0] / (float) (4 * n_embd) + flat_eps);
            const float m = s_tot[tb][1 + k] * inv_rms_flat;
            mixes_dst[(int64_t) (it0 + tb) * 8 + k] = m;
            if (k < 4) {
                s_pre[tb][k] = 1.0f / (1.0f + expf(-(m * hc_scale[0] + hc_base[k]))) + pre_eps;
            }
        }
    }
    __syncthreads();

    const float * inp_src = HAS_POST ? (const float *) inpL_next : residual;
    float y_reg[4][6]; // n_embd <= 3072 -> <= 6 iters per thread at 512 threads
    float ysq[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    int idx = 0;
    for (int col = tid; col < n_embd; col += 512, ++idx) {
#pragma unroll
        for (int tb = 0; tb < 4; ++tb) {
            if (tb < nb_t) {
                const int64_t base_tok = (int64_t) (it0 + tb) * 4 * n_embd + col;
                float yv = s_pre[tb][0] * inp_src[base_tok];
                yv = fmaf(s_pre[tb][1], inp_src[base_tok + (int64_t) n_embd], yv);
                yv = fmaf(s_pre[tb][2], inp_src[base_tok + (int64_t) 2 * n_embd], yv);
                yv = fmaf(s_pre[tb][3], inp_src[base_tok + (int64_t) 3 * n_embd], yv);
                y_reg[tb][idx] = yv;
                ysq[tb] = fmaf(yv, yv, ysq[tb]);
            }
        }
    }

#pragma unroll
    for (int tb = 0; tb < 4; ++tb) {
        if (tb < nb_t) {
            const float s = warp_reduce_sum<32>(ysq[tb]);
            if (lane == 0) {
                s_ysq[tb][wave] = s;
            }
        }
    }
    __syncthreads();

    float inv_rms_out[4];
#pragma unroll
    for (int tb = 0; tb < 4; ++tb) {
        float tot = 0.0f;
        if (tb < nb_t) {
#pragma unroll
            for (int w = 0; w < 16; ++w) {
                tot += s_ysq[tb][w];
            }
        }
        inv_rms_out[tb] = rsqrtf(tot / (float) n_embd + norm_eps);
    }

    idx = 0;
    for (int col = tid; col < n_embd; col += 512, ++idx) {
        const float nw = norm_w[col];
#pragma unroll
        for (int tb = 0; tb < 4; ++tb) {
            if (tb < nb_t) {
                norm_out[(int64_t) (it0 + tb) * n_embd + col] = (y_reg[tb][idx] * inv_rms_out[tb]) * nw;
            }
        }
    }
}

void ggml_cuda_op_hy4_ihc_fused(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * cur,
        const ggml_tensor * residual,
        const ggml_tensor * prev_mixes,
        const ggml_tensor * prev_scale,
        const ggml_tensor * prev_base,
        ggml_tensor * inpL_next,
        const ggml_tensor * hc_fn,
        const ggml_tensor * hc_scale,
        const ggml_tensor * hc_base,
        const ggml_tensor * norm_w,
        ggml_tensor * mixes_dst,
        ggml_tensor * norm_out,
        void * dst_q8_1,
        float magnitude,
        float post_eps,
        float flat_eps,
        float pre_eps,
        float norm_eps,
        bool single_pass_alias_ok) {
    const bool has_post = (cur != nullptr);
    const int n_embd    = (int) norm_out->ne[0];
    const int nt        = (int) norm_out->ne[1];
    const int64_t spm1  = has_post ? (int64_t) (prev_mixes->nb[1] / sizeof(float)) : 0;
    const int padded    = (int) GGML_PAD(n_embd, MATRIX_ROW_PADDING);
    const int pad_blks  = padded / QK8_1;

    GGML_DEV_ENV_BOOL(ihc_b4, "GGML_CUDA_HY4_IHC_B4", false);
    if (ihc_b4 && nt >= 64 && single_pass_alias_ok && n_embd <= 3072 && dst_q8_1 == nullptr) {
        const dim3 block_dims(512, 1, 1);
        const dim3 grid_dims((unsigned) ((nt + 3) / 4), 1, 1);
        const ggml_cuda_kernel_launch_params lp(grid_dims, block_dims, 0, ctx.stream());
        if (has_post) {
            ggml_cuda_kernel_launch(hy4_ihc_1pass_b4_f32_kernel<true>, lp,
                    (const float *) cur->data, (const float *) residual->data,
                    (const float *) prev_mixes->data, (const float *) prev_scale->data, (const float *) prev_base->data,
                    (float *) inpL_next->data, (const float *) hc_fn->data,
                    (const float *) hc_scale->data, (const float *) hc_base->data, (const float *) norm_w->data,
                    (float *) mixes_dst->data, (float *) norm_out->data,
                    n_embd, nt, spm1, magnitude, post_eps, flat_eps, pre_eps, norm_eps);
        } else {
            ggml_cuda_kernel_launch(hy4_ihc_1pass_b4_f32_kernel<false>, lp,
                    (const float *) nullptr, (const float *) residual->data,
                    (const float *) nullptr, (const float *) nullptr, (const float *) nullptr,
                    (float *) nullptr, (const float *) hc_fn->data,
                    (const float *) hc_scale->data, (const float *) hc_base->data, (const float *) norm_w->data,
                    (float *) mixes_dst->data, (float *) norm_out->data,
                    n_embd, nt, 0, 0.0f, 0.0f, flat_eps, pre_eps, norm_eps);
        }
        return;
    }

    if (nt >= 16 && single_pass_alias_ok && n_embd <= 3072 && dst_q8_1 == nullptr) {
        const dim3 block_dims(256, 1, 1);
        const dim3 grid_dims((unsigned) nt, 1, 1);
        const ggml_cuda_kernel_launch_params lp(grid_dims, block_dims, 0, ctx.stream());
        if (has_post) {
            ggml_cuda_kernel_launch(hy4_ihc_1pass_f32_kernel<true>, lp,
                    (const float *) cur->data, (const float *) residual->data,
                    (const float *) prev_mixes->data, (const float *) prev_scale->data, (const float *) prev_base->data,
                    (float *) inpL_next->data, (const float *) hc_fn->data,
                    (const float *) hc_scale->data, (const float *) hc_base->data, (const float *) norm_w->data,
                    (float *) mixes_dst->data, (float *) norm_out->data,
                    n_embd, spm1, magnitude, post_eps, flat_eps, pre_eps, norm_eps);
        } else {
            ggml_cuda_kernel_launch(hy4_ihc_1pass_f32_kernel<false>, lp,
                    (const float *) nullptr, (const float *) residual->data,
                    (const float *) nullptr, (const float *) nullptr, (const float *) nullptr,
                    (float *) nullptr, (const float *) hc_fn->data,
                    (const float *) hc_scale->data, (const float *) hc_base->data, (const float *) norm_w->data,
                    (float *) mixes_dst->data, (float *) norm_out->data,
                    n_embd, 0, 0.0f, 0.0f, flat_eps, pre_eps, norm_eps);
        }
        return;
    }

    const int S = (n_embd + 255) / 256;
    ggml_cuda_pool_alloc<float> scratch(ctx.pool(), (size_t) nt * (size_t) S * 16);

    const dim3 block1(256, 1, 1);
    const dim3 grid1((unsigned) S, (unsigned) nt, 1);
    const ggml_cuda_kernel_launch_params lp1(grid1, block1, 0, ctx.stream());
    if (has_post) {
        ggml_cuda_kernel_launch(hy4_ihc_stage1_f32_kernel<true>, lp1,
                (const float *) cur->data, (const float *) residual->data,
                (const float *) prev_mixes->data, (const float *) prev_scale->data, (const float *) prev_base->data,
                (float *) inpL_next->data, (const float *) hc_fn->data, scratch.get(),
                n_embd, S, spm1, magnitude, post_eps);
    } else {
        ggml_cuda_kernel_launch(hy4_ihc_stage1_f32_kernel<false>, lp1,
                (const float *) nullptr, (const float *) residual->data,
                (const float *) nullptr, (const float *) nullptr, (const float *) nullptr,
                (float *) nullptr, (const float *) hc_fn->data, scratch.get(),
                n_embd, S, 0, 0.0f, 0.0f);
    }

    const float * inpL_src = has_post ? (const float *) inpL_next->data : (const float *) residual->data;
    const dim3 block2(512, 1, 1);
    const dim3 grid2((unsigned) nt, 1, 1);
    const ggml_cuda_kernel_launch_params lp2(grid2, block2, 0, ctx.stream());
    if (dst_q8_1 != nullptr) {
        ggml_cuda_kernel_launch(hy4_ihc_stage2_f32_kernel<true>, lp2,
                scratch.get(), inpL_src, (const float *) hc_scale->data, (const float *) hc_base->data,
                (const float *) norm_w->data, (float *) mixes_dst->data, (float *) norm_out->data,
                (block_q8_1 *) dst_q8_1, n_embd, S, pad_blks, flat_eps, pre_eps, norm_eps);
    } else {
        ggml_cuda_kernel_launch(hy4_ihc_stage2_f32_kernel<false>, lp2,
                scratch.get(), inpL_src, (const float *) hc_scale->data, (const float *) hc_base->data,
                (const float *) norm_w->data, (float *) mixes_dst->data, (float *) norm_out->data,
                (block_q8_1 *) nullptr, n_embd, S, pad_blks, flat_eps, pre_eps, norm_eps);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Fused Engram pre-projection: rms_norm(rows, eps) * lookup_norm * valid [+ inline q8_1]
// ---------------------------------------------------------------------------------------------------------------------

template <bool HAS_Q8>
static __global__ void hy4_engram_norm_mask_f32_kernel(
        const float * __restrict__ rows,
        const float * __restrict__ lookup_norm,
        const float * __restrict__ valid,
        float * __restrict__ dst,
        block_q8_1 * __restrict__ dst_q8_1,
        const int D,
        const int H,
        const int pad_blks,
        const float eps) {
    ggml_cuda_pdl_lc();
    const int d    = threadIdx.x;
    const int lane = d & 31;
    const int wave = d >> 5;
    const int h    = blockIdx.x;
    const int it   = blockIdx.y;
    if (d >= D) {
        return;
    }

    __shared__ float s_ss[8];
    const int nwarps = (D + 31) >> 5;
    const int64_t row_off = ((int64_t) it * H + h) * D;
    const float vm = valid[(int64_t) it * H + h];

    ggml_cuda_pdl_sync();

    float out_v = 0.0f;
    if (vm != 0.0f) {
        const float xv = rows[row_off + d];
        float ss = warp_reduce_sum<32>(xv * xv);
        if (lane == 0) {
            s_ss[wave] = ss;
        }
        __syncthreads();
        float tot_ss = 0.0f;
        for (int w = 0; w < nwarps; ++w) {
            tot_ss += s_ss[w];
        }
        const float inv_rms = rsqrtf(tot_ss / (float) D + eps);
        out_v = (xv * inv_rms) * lookup_norm[(int64_t) h * D + d] * vm;
    }

    dst[row_off + d] = out_v;

    if constexpr (HAS_Q8) {
        const int blks_per_h = D >> 5;
        const int b = h * blks_per_h + wave;
        block_q8_1 * q8_row = dst_q8_1 + (int64_t) it * pad_blks;
        const float amax = warp_reduce_max<32>(fabsf(out_v));
        const float sum  = warp_reduce_sum<32>(out_v);
        const float sc   = amax * (1.0f / 127.0f);
        const float id   = amax == 0.0f ? 0.0f : 127.0f / amax;
        q8_row[b].qs[lane] = (int8_t) roundf(out_v * id);
        if (lane == 0) {
            q8_row[b].ds = make_half2(sc, sum);
        }
    }
}

void ggml_cuda_op_hy4_engram_norm_mask(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * rows,
        const ggml_tensor * lookup_norm,
        const ggml_tensor * valid,
        ggml_tensor * dst,
        void * dst_q8_1,
        float eps) {
    const int D  = (int) rows->ne[0];
    const int H  = (int) rows->ne[1];
    const int nt = (int) rows->ne[2];
    const int pad_blks = (int) (GGML_PAD(D * H, MATRIX_ROW_PADDING) / QK8_1);

    const dim3 block_dims((unsigned) D, 1, 1);
    const dim3 grid_dims((unsigned) H, (unsigned) nt, 1);
    const ggml_cuda_kernel_launch_params lp(grid_dims, block_dims, 0, ctx.stream());

    if (dst_q8_1 != nullptr && (D * H) % MATRIX_ROW_PADDING == 0) {
        ggml_cuda_kernel_launch(hy4_engram_norm_mask_f32_kernel<true>, lp,
                (const float *) rows->data, (const float *) lookup_norm->data, (const float *) valid->data,
                (float *) dst->data, (block_q8_1 *) dst_q8_1, D, H, pad_blks, eps);
    } else {
        ggml_cuda_kernel_launch(hy4_engram_norm_mask_f32_kernel<false>, lp,
                (const float *) rows->data, (const float *) lookup_norm->data, (const float *) valid->data,
                (float *) dst->data, (block_q8_1 *) nullptr, D, H, pad_blks, eps);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Fused Engram post-projection (32 nodes -> 1 kernel, hc == 4)
// ---------------------------------------------------------------------------------------------------------------------

static __global__ void __launch_bounds__(256) hy4_engram_gate_add_f32_kernel(
        const float * __restrict__ kv_raw,
        const float * __restrict__ kv_b,
        const float * __restrict__ x,
        const float * __restrict__ egate,
        const float * __restrict__ pre_gamma,
        const float * __restrict__ hc_scale,
        const float * __restrict__ valid,
        float * __restrict__ dst,
        const int D,
        const int n_cols,
        const float eps) {
    ggml_cuda_pdl_lc();
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int it   = blockIdx.x;

    __shared__ int   s_any;
    __shared__ float s_red[13][8]; // 0: v_sq, 1..4: x_sq, 5..8: k_sq, 9..12: xk_eg
    __shared__ float s_tot[13];
    __shared__ float s_gate[4];
    __shared__ float s_inv_v;

    ggml_cuda_pdl_sync();

    if (tid == 0) {
        float s = 0.0f;
        const float * vr = valid + (int64_t) it * n_cols;
        for (int c = 0; c < n_cols; ++c) {
            s += vr[c];
        }
        s_any = (s > 0.0f) ? 1 : 0;
    }
    __syncthreads();

    const float * x_tok = x   + (int64_t) it * 4 * D;
    float       * d_tok = dst + (int64_t) it * 4 * D;

    if (!s_any) {
        if (d_tok != x_tok) {
            for (int c = tid; c < 4 * D; c += 256) {
                d_tok[c] = x_tok[c];
            }
        }
        return;
    }

    const float * kv_tok = kv_raw + (int64_t) it * 5 * D;
    float acc[13];
#pragma unroll
    for (int i = 0; i < 13; ++i) {
        acc[i] = 0.0f;
    }

    for (int col = tid; col < D; col += 256) {
        const float val = kv_tok[4 * D + col] + kv_b[4 * D + col];
        acc[0] += val * val;
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const float xv = x_tok[h * D + col];
            const float kv = kv_tok[h * D + col] + kv_b[h * D + col];
            acc[1 + h] += xv * xv;
            acc[5 + h] += kv * kv;
            acc[9 + h] += xv * kv * egate[h * D + col];
        }
    }

#pragma unroll
    for (int i = 0; i < 13; ++i) {
        const float v = warp_reduce_sum<32>(acc[i]);
        if (lane == 0) {
            s_red[i][wave] = v;
        }
    }
    __syncthreads();

    if (tid < 13) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            tot += s_red[tid][w];
        }
        s_tot[tid] = tot;
    }
    __syncthreads();

    if (tid < 4) {
        const float inv_x = rsqrtf(s_tot[1 + tid] / (float) D + eps);
        const float inv_k = rsqrtf(s_tot[5 + tid] / (float) D + eps);
        const float dot   = s_tot[9 + tid] * inv_x * inv_k * rsqrtf((float) D);
        const float mag   = sqrtf(fmaxf(fabsf(dot), 1e-6f));
        const float sgn   = (-dot > 0.0f) ? -1.0f : 1.0f;
        s_gate[tid]       = 1.0f / (1.0f + expf(-(mag * sgn)));
    } else if (tid == 4) {
        s_inv_v = rsqrtf(s_tot[0] / (float) D + eps);
    }
    __syncthreads();

    const float inv_v = s_inv_v;
    const float g0 = s_gate[0], g1 = s_gate[1], g2 = s_gate[2], g3 = s_gate[3];
    for (int col = tid; col < D; col += 256) {
        const float sig = (kv_tok[4 * D + col] + kv_b[4 * D + col]) * inv_v * pre_gamma[col];
        d_tok[0 * D + col] = x_tok[0 * D + col] + sig * (g0 + hc_scale[0 * D + col]);
        d_tok[1 * D + col] = x_tok[1 * D + col] + sig * (g1 + hc_scale[1 * D + col]);
        d_tok[2 * D + col] = x_tok[2 * D + col] + sig * (g2 + hc_scale[2 * D + col]);
        d_tok[3 * D + col] = x_tok[3 * D + col] + sig * (g3 + hc_scale[3 * D + col]);
    }
}

void ggml_cuda_op_hy4_engram_gate_add(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * kv_raw,
        const ggml_tensor * kv_b,
        const ggml_tensor * x,
        const ggml_tensor * egate,
        const ggml_tensor * pre_gamma,
        const ggml_tensor * hc_scale,
        const ggml_tensor * valid,
        ggml_tensor * dst,
        float eps) {
    const int D      = (int) x->ne[0];
    const int nt     = (int) x->ne[2];
    const int n_cols = (int) (ggml_nelements(valid) / nt);

    const dim3 block_dims(256, 1, 1);
    const dim3 grid_dims((unsigned) nt, 1, 1);
    const ggml_cuda_kernel_launch_params lp(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(hy4_engram_gate_add_f32_kernel, lp,
            (const float *) kv_raw->data, (const float *) kv_b->data, (const float *) x->data,
            (const float *) egate->data, (const float *) pre_gamma->data, (const float *) hc_scale->data,
            (const float *) valid->data, (float *) dst->data, D, n_cols, eps);
}

// ---------------------------------------------------------------------------------------------------------------------
// Fused unary (SIGMOID or SILU) * mul + inline Q8_1 quantization
// ---------------------------------------------------------------------------------------------------------------------

template <bool IS_SIGMOID>
static __global__ void __launch_bounds__(256) hy4_unary_mul_q8_1_f32_kernel(
        const float * __restrict__ gate_in,
        const float * __restrict__ x_in,
        float * __restrict__ dst,
        block_q8_1 * __restrict__ dst_q8_1,
        const int ncols,
        const int n_blks,
        const int pad_blks,
        const int total_blks) {
    ggml_cuda_pdl_lc();
    const int lane = threadIdx.x & 31;
    const int wave = threadIdx.x >> 5;
    const int gblk = blockIdx.x * 8 + wave;
    if (gblk >= total_blks) {
        return;
    }

    const int row = gblk / pad_blks;
    const int b   = gblk - row * pad_blks;
    block_q8_1 * q8_blk = dst_q8_1 + gblk;

    ggml_cuda_pdl_sync();

    if (b >= n_blks) {
        q8_blk->qs[lane] = 0;
        if (lane == 0) {
            q8_blk->ds = make_half2(0.0f, 0.0f);
        }
        return;
    }

    const int64_t off = (int64_t) row * ncols + b * 32 + lane;
    const float g = gate_in[off];
    const float a = IS_SIGMOID ? (1.0f / (1.0f + expf(-g))) : (g / (1.0f + expf(-g)));
    const float v = a * x_in[off];
    dst[off] = v;

    const float amax = warp_reduce_max<32>(fabsf(v));
    const float sum  = warp_reduce_sum<32>(v);
    const float d    = amax * (1.0f / 127.0f);
    const float id   = amax == 0.0f ? 0.0f : 127.0f / amax;
    q8_blk->qs[lane] = (int8_t) roundf(v * id);
    if (lane == 0) {
        q8_blk->ds = make_half2(d, sum);
    }
}

void ggml_cuda_op_hy4_unary_mul_q8_1(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * gate_in,
        const ggml_tensor * x_in,
        ggml_tensor * dst,
        void * dst_q8_1,
        bool is_sigmoid) {
    const int ncols    = (int) dst->ne[0];
    const int nrows    = (int) ggml_nrows(dst);
    GGML_ASSERT(ncols % QK8_1 == 0);
    const int n_blks   = ncols / QK8_1;
    const int pad_blks = (int) (GGML_PAD(ncols, MATRIX_ROW_PADDING) / QK8_1);
    const int total_blks = nrows * pad_blks;

    const dim3 block_dims(256, 1, 1);
    const dim3 grid_dims((unsigned) ((total_blks + 7) / 8), 1, 1);
    const ggml_cuda_kernel_launch_params lp(grid_dims, block_dims, 0, ctx.stream());

    if (is_sigmoid) {
        ggml_cuda_kernel_launch(hy4_unary_mul_q8_1_f32_kernel<true>, lp,
                (const float *) gate_in->data, (const float *) x_in->data,
                (float *) dst->data, (block_q8_1 *) dst_q8_1, ncols, n_blks, pad_blks, total_blks);
    } else {
        ggml_cuda_kernel_launch(hy4_unary_mul_q8_1_f32_kernel<false>, lp,
                (const float *) gate_in->data, (const float *) x_in->data,
                (float *) dst->data, (block_q8_1 *) dst_q8_1, ncols, n_blks, pad_blks, total_blks);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Fused sparse top-k mask scatter (build_top_k_mask: fill(-inf) + fill(0) + set_rows + add(kq_mask) -> fill + scatter)
// ---------------------------------------------------------------------------------------------------------------------

static __global__ void __launch_bounds__(256) hy4_fill_u32_vec4_kernel(
        uint32_t * __restrict__ dst,
        const uint32_t pattern,
        const int64_t n_u32) {
    const int64_t n_vec = n_u32 >> 2;
    const int64_t stride = (int64_t) gridDim.x * blockDim.x;
    const uint4 v = make_uint4(pattern, pattern, pattern, pattern);
    uint4 * __restrict__ dst4 = reinterpret_cast<uint4 *>(dst);
    for (int64_t idx = (int64_t) blockIdx.x * blockDim.x + threadIdx.x; idx < n_vec; idx += stride) {
        dst4[idx] = v;
    }
    const int64_t tail_start = n_vec << 2;
    const int64_t tid = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (tail_start + tid < n_u32) {
        dst[tail_start + tid] = pattern;
    }
}

template <typename T>
static __global__ void __launch_bounds__(256) hy4_topk_mask_scatter_kernel(
        const T * __restrict__ kq_mask,
        const int32_t * __restrict__ rows,
        T * __restrict__ dst,
        const int64_t n_kv,
        const int64_t n_sel,
        const int64_t kq_nb1,
        const int64_t kq_nb3,
        const int64_t r_nb1,
        const int64_t r_nb2,
        const int64_t d_nb1,
        const int64_t d_nb3,
        const int64_t n_tok) {
    const int64_t row_id = (int64_t) blockIdx.x;
    const int64_t is = row_id / n_tok;
    const int64_t it = row_id - is * n_tok;

    const T       * kq_row = reinterpret_cast<const T *>      (reinterpret_cast<const char *>(kq_mask) + it * kq_nb1 + is * kq_nb3);
    const int32_t * r_row  = reinterpret_cast<const int32_t *>(reinterpret_cast<const char *>(rows)    + it * r_nb1  + is * r_nb2);
    T             * d_row  = reinterpret_cast<T *>            (reinterpret_cast<char *>(dst)           + it * d_nb1  + is * d_nb3);

    for (int64_t k = threadIdx.x; k < n_sel; k += 256) {
        const int32_t col = r_row[k];
        if ((uint32_t) col < (uint32_t) n_kv) {
            d_row[col] = kq_row[col];
        }
    }
}

void ggml_cuda_op_hy4_topk_mask_scatter(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * kq_mask,
        const ggml_tensor * rows,
        ggml_tensor * dst) {
    const int64_t n_kv     = dst->ne[0];
    const int64_t n_tok    = dst->ne[1];
    const int64_t n_stream = dst->ne[3];
    const int64_t n_sel    = rows->ne[0];
    const size_t  nbytes   = ggml_nbytes(dst);

    const uint32_t pat = dst->type == GGML_TYPE_F16 ? 0xFC00FC00u : 0xFF800000u;
    const int64_t n_u32 = (int64_t) (nbytes / sizeof(uint32_t));
    if (n_u32 > 0) {
        const int64_t n_vec = std::max<int64_t>(1, (n_u32 + 3) / 4);
        const unsigned grid_fill = (unsigned) std::min<int64_t>((n_vec + 255) / 256, 65535);
        const ggml_cuda_kernel_launch_params lp_fill(dim3(grid_fill, 1, 1), dim3(256, 1, 1), 0, ctx.stream());
        ggml_cuda_kernel_launch(hy4_fill_u32_vec4_kernel, lp_fill,
                (uint32_t *) dst->data, pat, n_u32);
    }

    const int64_t total_rows = n_tok * n_stream;
    if (total_rows > 0 && n_sel > 0) {
        const ggml_cuda_kernel_launch_params lp_sc(dim3((unsigned) total_rows, 1, 1), dim3(256, 1, 1), 0, ctx.stream());
        if (dst->type == GGML_TYPE_F16) {
            ggml_cuda_kernel_launch(hy4_topk_mask_scatter_kernel<half>, lp_sc,
                    (const half *) kq_mask->data, (const int32_t *) rows->data, (half *) dst->data,
                    n_kv, n_sel,
                    (int64_t) kq_mask->nb[1], (int64_t) kq_mask->nb[3],
                    (int64_t) rows->nb[1], (int64_t) rows->nb[2],
                    (int64_t) dst->nb[1], (int64_t) dst->nb[3], n_tok);
        } else {
            ggml_cuda_kernel_launch(hy4_topk_mask_scatter_kernel<float>, lp_sc,
                    (const float *) kq_mask->data, (const int32_t *) rows->data, (float *) dst->data,
                    n_kv, n_sel,
                    (int64_t) kq_mask->nb[1], (int64_t) kq_mask->nb[3],
                    (int64_t) rows->nb[1], (int64_t) rows->nb[2],
                    (int64_t) dst->nb[1], (int64_t) dst->nb[3], n_tok);
        }
    }
}
