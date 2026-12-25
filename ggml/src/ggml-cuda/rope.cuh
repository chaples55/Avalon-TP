#include "common.cuh"

#define CUDA_ROPE_BLOCK_SIZE 256

void ggml_cuda_op_rope(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rope_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

void ggml_cuda_op_rope_fused(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * set_rows);

// fwht: the MUL_MAT by a 256-wide Hadamard matrix that reads the rope (GGML_HINT_SRC0_IS_HADAMARD), computed here into it
void ggml_cuda_op_rms_norm_mul_rope_fused(ggml_backend_cuda_context & ctx, ggml_tensor * rms_norm, ggml_tensor * mul, ggml_tensor * rope,
        ggml_tensor * set_rows, ggml_tensor * fwht = nullptr);

// Fused Q/K RMSNorm (+ optional normal/NeoX RoPE) + FP16 K/V cache SET_ROWS in a single wave-per-head launch (head_dim=128).
bool ggml_cuda_attn_qkv_prep_usable(
        const ggml_tensor * k_rms, const ggml_tensor * k_mul, const ggml_tensor * k_rope, const ggml_tensor * k_sr,
        const ggml_tensor * v_view, const ggml_tensor * v_sr,
        const ggml_tensor * q_rms, const ggml_tensor * q_mul, const ggml_tensor * q_rope);

void ggml_cuda_op_attn_qkv_prep_fused(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * k_rms, const ggml_tensor * k_mul, const ggml_tensor * k_rope, ggml_tensor * k_sr,
        const ggml_tensor * v_view, ggml_tensor * v_sr,
        const ggml_tensor * q_rms, const ggml_tensor * q_mul, ggml_tensor * q_rope);
