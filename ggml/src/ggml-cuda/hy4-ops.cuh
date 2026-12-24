#pragma once

#include "common.cuh"
#include "ggml.h"

// Model-specific fused CUDA/HIP kernels for Hy4-flash (hy_v4_flash) and DFly2.1.
// Strictly matched to Hy4-flash graph idioms with safe fallback to unfused ops.

// Fused pooled lightning-indexer key aggregation + RMSNorm:
//   get_rows(k_lid, pool_idxs) -> split (pv, pg) -> add(pg, ape) -> permute/cont -> softmax(kpool)
//   -> mul(probs, permute/cont(pv)) -> sum_rows -> rms_norm -> mul(comp_norm)
void ggml_cuda_op_hy4_kpool_rms_norm(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * k_lid,
        const ggml_tensor * pool_idxs,
        const ggml_tensor * ape,
        const ggml_tensor * comp_norm,
        const ggml_tensor * rms_node,
        ggml_tensor * dst,
        int kpool);

// Fused Hy4-flash iHC mix activation:
//   mul(x, scale_1d) -> add(., base_1d) -> sigmoid -> scale_bias(out_scale, out_bias)
void ggml_cuda_op_hy4_hc_act(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * x,
        const ggml_tensor * scale_t,
        const ggml_tensor * base_t,
        ggml_tensor * dst,
        float out_scale,
        float out_bias);

// Fused interleaved-to-NeoX reorder + IMROPE/MROPE/NEOX RoPE:
//   cont(strided_x) -> reshape(2, D/2, H, T) -> permute(1,0,2,3) -> cont -> reshape(D, H, T) -> rope
void ggml_cuda_op_hy4_interleaved_imrope(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * x,
        const ggml_tensor * pos,
        ggml_tensor * rope_dst);

// Fused partial-head NoPE passthrough + interleaved IMROPE (build_indexer_rope: 5 compute ops -> 1 kernel):
//   concat(cont(x[0..n_nope)), imrope(x[n_nope..n_nope+D)), dim=0)
void ggml_cuda_op_hy4_partial_imrope(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * x,
        const ggml_tensor * pos,
        const ggml_tensor * rope_node,
        ggml_tensor * concat_dst,
        int n_nope);

// Fused standalone iHC post activation + DSV4_HC_POST:
//   hy4_hc_act(prev_mixes[4..7]) -> DSV4_HC_POST(cur, residual, post)
void ggml_cuda_op_hy4_ihc_post_fused(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * cur,
        const ggml_tensor * residual,
        const ggml_tensor * prev_mixes,
        const ggml_tensor * prev_scale,
        const ggml_tensor * prev_base,
        ggml_tensor * dst,
        float magnitude,
        float post_eps);

// Fused iHC pre + norm (13 nodes) or full post + pre + norm (21 nodes):
//   [optional: post_act + DSV4_HC_POST -> inpL_next]
//   + rms_norm(flat) + mul_mat(hc_fn) -> mixes_next
//   + pre_act + DSV4_HC_PRE + rms_norm(3072) * norm_w -> norm_out [+ optional inline q8_1]
void ggml_cuda_op_hy4_ihc_fused(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * cur,          // nullptr when !has_post
        const ggml_tensor * residual,     // inpL input (or residual when has_post)
        const ggml_tensor * prev_mixes,   // nullptr when !has_post
        const ggml_tensor * prev_scale,   // nullptr when !has_post
        const ggml_tensor * prev_base,    // nullptr when !has_post
        ggml_tensor * inpL_next,          // nullptr when !has_post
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
        bool single_pass_alias_ok);

// Fused Engram pre-projection: rms_norm(rows, eps) * lookup_norm * valid -> [D*H, nt] (+ optional q8_1)
void ggml_cuda_op_hy4_engram_norm_mask(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * rows,
        const ggml_tensor * lookup_norm,
        const ggml_tensor * valid,
        ggml_tensor * dst,
        void * dst_q8_1,
        float eps);

// Fused Engram post-projection (32 nodes -> 1 kernel):
//   kv_raw + kv_b -> split(key, value) -> RMSNorms + dot + signed-sqrt-sigmoid gate + pre_gamma + hc_scale + any_valid -> x + delta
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
        float eps);

// Fused unary (SIGMOID or SILU) * mul + inline Q8_1 quantization for subsequent Q8_0 GEMV
void ggml_cuda_op_hy4_unary_mul_q8_1(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * gate_in,
        const ggml_tensor * x_in,
        ggml_tensor * dst,
        void * dst_q8_1,
        bool is_sigmoid);

// Fused sparse top-k mask construction (build_top_k_mask: fill(-inf) + fill(0) + set_rows + add(kq_mask)):
// fills dst with -inf via vectorized uint4 stores and scatters ONLY the n_sel selected kq_mask entries (4x less bandwidth).
void ggml_cuda_op_hy4_topk_mask_scatter(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * kq_mask,
        const ggml_tensor * rows,
        ggml_tensor * dst);
