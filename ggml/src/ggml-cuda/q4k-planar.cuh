#pragma once

#include "common.cuh"

#include <cstddef>
#include <cstdint>

struct ggml_cuda_q4k_planar_info {
    int64_t      K       = 0;
    int64_t      N       = 0;
    bool         is_host = false;
    const void * dev_ptr = nullptr; // GPU-accessible pointer (tensor->data for VRAM, mapped dev ptr for host-stream)
};

bool ggml_cuda_q4k_planar_enabled();
bool ggml_cuda_q4k_host_stream_enabled();
int  ggml_cuda_q4k_planar_max_decode_t();
void ggml_cuda_q4k_planar_prepare(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph);
bool ggml_cuda_q4k_planar_lookup(int device, const void * ptr, ggml_cuda_q4k_planar_info * out);
void ggml_cuda_q4k_planar_release(int device, const void * base, size_t size);

// Graph-level lifecycle hooks for prefill F16 activation cache and async ping-pong host streaming.
bool ggml_cuda_q4k_planar_needs_host_stream_prefill(int device, const ggml_cgraph * cgraph);
void ggml_cuda_q4k_planar_begin_graph(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, bool use_cuda_graph);
void ggml_cuda_q4k_planar_written(int device, const ggml_tensor * node);
void ggml_cuda_q4k_planar_end_graph(ggml_backend_cuda_context & ctx);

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
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        ggml_tensor * dst, const ggml_cuda_q4k_planar_info & info,
        const half * x_f16_opt = nullptr);

// Fused prefill SwiGLU (F32 gate, up -> F16 in-place in glu buffer) + down-projection Q4_K planar GEMM.
void ggml_cuda_q4k_planar_glu_prefill_f16(
        ggml_backend_cuda_context & ctx, const ggml_tensor * gate, const ggml_tensor * up,
        ggml_tensor * glu, const ggml_tensor * w_down, ggml_tensor * dst,
        const ggml_cuda_q4k_planar_info & info);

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
