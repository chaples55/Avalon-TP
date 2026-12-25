#include "common.cuh"

void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_flash_attn_ext_supported(int device, const ggml_tensor * dst);

size_t ggml_cuda_flash_attn_ext_get_alloc_size(int device, const ggml_tensor * dst);

// bytes of scratch the flash attention of dst takes instead of pool memory (a dry run of its dispatch: the
// same kernel, occupancy and block split), 0 if none
size_t ggml_cuda_flash_attn_ext_scratch_size(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
// notes the private memory of the dense attention's kernels for a few queries, as `node`'s (ggml_cuda_prime_queues)
void ggml_cuda_flash_attn_ext_note_dense(ggml_backend_cuda_context & ctx, const ggml_tensor * node);

// every device has a flash attention kernel that reads a tile mask of ggml_qsa_select_tiles
bool ggml_cuda_fattn_tile_mask_supported();

// Dedicated Wave32 RDNA3/4 FP16 GQA-8/16 decode FlashAttention (DKQ=DV=128, T<=16) with optional fused sigmoid gate.
bool ggml_cuda_fattn_rdna_gqa16_applies(int cc, const ggml_tensor * fa);
void ggml_cuda_fattn_rdna_gqa16_launch(
        ggml_backend_cuda_context & ctx, const ggml_tensor * fa,
        const ggml_tensor * gate_opt, ggml_tensor * out);
