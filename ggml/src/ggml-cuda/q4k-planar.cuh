#pragma once

#include "common.cuh"

#include <cstddef>
#include <cstdint>

struct ggml_cuda_q4k_planar_info {
    int64_t K = 0;
    int64_t N = 0;
};

bool ggml_cuda_q4k_planar_enabled();
int  ggml_cuda_q4k_planar_max_decode_t();
void ggml_cuda_q4k_planar_prepare(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph);
bool ggml_cuda_q4k_planar_lookup(int device, const void * ptr, ggml_cuda_q4k_planar_info * out);
void ggml_cuda_q4k_planar_release(int device, const void * base, size_t size);

bool ggml_cuda_q4k_planar_decode_applies(
        int cc, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst,
        const ggml_cuda_q4k_planar_info & info);
void ggml_cuda_q4k_planar_decode_f32(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        ggml_tensor * dst, const ggml_cuda_q4k_planar_info & info,
        float pre_scale = 1.0f, float softcap = 0.0f);

bool ggml_cuda_q4k_planar_glu_applies(
        int cc, const ggml_tensor * w_gate, const ggml_tensor * w_up, const ggml_tensor * src1,
        const ggml_tensor * glu);
void ggml_cuda_q4k_planar_glu_f32(
        ggml_backend_cuda_context & ctx, const ggml_tensor * w_gate, const ggml_tensor * w_up,
        const ggml_tensor * src1, ggml_tensor * glu);

void ggml_cuda_q4k_planar_multi_f32(
        ggml_backend_cuda_context & ctx, const ggml_tensor * const * w, ggml_tensor * const * d,
        int n, const ggml_tensor * src1);

bool ggml_cuda_q4k_planar_prefill_applies(
        int cc, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst,
        const ggml_cuda_q4k_planar_info & info);
void ggml_cuda_q4k_planar_prefill_f16(
        cudaStream_t stream, const ggml_tensor * src0, const ggml_tensor * src1,
        ggml_tensor * dst, const ggml_cuda_q4k_planar_info & info);

void ggml_cuda_q4k_planar_dequant_f16(
        cudaStream_t stream, const void * src, const ggml_cuda_q4k_planar_info & info, half * dst);

// Raw device-pointer helpers for native GPU drafters (DFlash2 native planar Q4_K blocks & shared target LM head).
bool ggml_cuda_q4k_planar_supported_dev(int device);
void ggml_cuda_q4k_planar_init_dev(int device);
bool ggml_cuda_q4k_planar_ensure_tensor(int device, const ggml_tensor * w);
void ggml_cuda_q4k_planar_repack_raw(
        cudaStream_t stream, const void * src_q4k, void * dst_planar, int64_t N, int64_t K);
void ggml_cuda_q4k_planar_gemm_raw(
        int device, cudaStream_t stream,
        const void * W_planar, const float * X_f32, float * Y_f32,
        int T, int N, int K, size_t nbx_bytes, size_t ldy_elems,
        float * partial_opt, size_t partial_elems);
void ggml_cuda_q4k_planar_glu_raw(
        int device, cudaStream_t stream,
        const void * W_gate_planar, const void * W_up_planar, const float * X_f32, float * Y_f32,
        int T, int N, int K, size_t nbx_bytes, size_t ldy_elems,
        float * partial_opt, size_t partial_elems);
void ggml_cuda_q4k_planar_multi_raw(
        int device, cudaStream_t stream,
        const void * const * W_planar, float * const * Y_f32, const size_t * ldy_elems,
        const int * N_rows, int n_mats,
        const float * X_f32, int T, int K, size_t nbx_bytes,
        float * partial_opt, size_t partial_elems);
