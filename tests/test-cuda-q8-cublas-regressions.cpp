// Regression unit tests for CUDA/HIP graph optimizations & fusions:
// - Issue #16: ggml_cuda_q8_1_produce() shape mismatch on reshaped 4D UNARY(SILU|SIGMOID)+MUL -> Q4_K MUL_MAT
//              (Qwen3.5 Gated Delta Net build_norm_gated: [128, 32, T, 1] -> reshape_2d([4096, T]) -> ssm_out)
// - Issue #17: ggml_cuda_cublas_src1_key() keying on src1->data (nullptr during graph_optimize) instead of root
//              ggml_tensor * + cumulative view_offs, causing stale F16 activation reuse across consecutive
//              same-shaped F16 matmuls (e.g. qwen3vl F16 mmproj) when ggml-alloc reuses dead tensor addresses.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

int g_failed = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond); \
        ++g_failed; \
    } \
} while (0)

static void fill_pattern(std::vector<float> & dst, uint32_t seed, float scale = 1.0f) {
    uint32_t s = seed;
    for (size_t i = 0; i < dst.size(); ++i) {
        s = s * 1664525u + 1013904223u;
        const float u = ((float) ((s >> 8) & 0x00FFFFFFu) / 8388608.0f) - 1.0f; // [-1, 1]
        dst[i] = u * scale;
    }
}

struct err_metrics {
    double nmse    = 0.0;
    double max_abs = 0.0;
    double ref_l2  = 0.0;
    bool   finite  = true;
};

static err_metrics compare_vecs(const std::vector<float> & ref, const std::vector<float> & got) {
    err_metrics m;
    if (ref.size() != got.size()) {
        m.finite = false;
        return m;
    }
    double sum_sq_err = 0.0;
    double sum_sq_ref = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(ref[i]) || !std::isfinite(got[i])) {
            m.finite = false;
            return m;
        }
        const double d = (double) got[i] - (double) ref[i];
        sum_sq_err += d * d;
        sum_sq_ref += (double) ref[i] * (double) ref[i];
        m.max_abs = std::max(m.max_abs, std::fabs(d));
    }
    m.ref_l2 = std::sqrt(sum_sq_ref);
    m.nmse   = sum_sq_ref > 1e-12 ? (sum_sq_err / sum_sq_ref) : sum_sq_err;
    return m;
}

static ggml_backend_t create_first_gpu_backend(std::string & out_name) {
    ggml_backend_load_all();
    const size_t n_dev = ggml_backend_dev_count();
    for (size_t i = 0; i < n_dev; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            out_name = ggml_backend_dev_name(dev);
            return ggml_backend_dev_init(dev, nullptr);
        }
    }
    return nullptr;
}

// =================================================================================================
// Issue #16: Reshaped 4D [128, 32, T, 1] SILU/SIGMOID + MUL -> reshape_2d([4096, T]) -> Q4_K MUL_MAT
//            plus valid unreshaped [512, T] SILU + MUL -> Q4_K MUL_MAT fast-path parity.
// =================================================================================================
static void run_q8_produce_case(
        ggml_backend_t gpu,
        ggml_backend_t cpu,
        int64_t        head_dim,
        int64_t        n_heads,
        int64_t        n_tokens,
        int64_t        n_out,
        ggml_type      w_type,
        bool           use_sigmoid,
        bool           reshape_4d,
        const char   * label) {
    const int64_t k_dim = head_dim * n_heads;

    // Prepare deterministic host weights (quantized) and inputs (F32)
    std::vector<float> h_w_f32((size_t) k_dim * (size_t) n_out);
    fill_pattern(h_w_f32, 0x1600u + (uint32_t) n_tokens + (use_sigmoid ? 77u : 0u), 0.25f);
    const size_t w_bytes = ggml_row_size(w_type, k_dim) * (size_t) n_out;
    std::vector<uint8_t> h_w_q(w_bytes);
    ggml_quantize_chunk(w_type, h_w_f32.data(), h_w_q.data(), 0, n_out, k_dim, nullptr);

    std::vector<float> h_x((size_t) k_dim * (size_t) n_tokens);
    std::vector<float> h_z((size_t) k_dim * (size_t) n_tokens);
    fill_pattern(h_x, 0x2600u + (uint32_t) n_tokens, 1.2f);
    fill_pattern(h_z, 0x3600u + (uint32_t) n_tokens, 1.5f);

    // Second independent matmul right after to catch q8_1_reuse buffer corruption / overflow
    std::vector<float> h_x2((size_t) k_dim * (size_t) n_tokens);
    fill_pattern(h_x2, 0x4600u + (uint32_t) n_tokens, 0.9f);

    auto eval_on = [&](ggml_backend_t primary, ggml_backend_t fallback,
                       std::vector<float> & out_y1, std::vector<float> & out_y2) {
        ggml_init_params w_params = { 4 * 1024 * 1024, nullptr, true };
        ggml_context * ctx_w = ggml_init(w_params);
        ggml_tensor * t_w  = ggml_new_tensor_2d(ctx_w, w_type, k_dim, n_out);
        ggml_tensor * t_x  = reshape_4d
            ? ggml_new_tensor_4d(ctx_w, GGML_TYPE_F32, head_dim, n_heads, n_tokens, 1)
            : ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, k_dim, n_tokens);
        ggml_tensor * t_z  = reshape_4d
            ? ggml_new_tensor_4d(ctx_w, GGML_TYPE_F32, head_dim, n_heads, n_tokens, 1)
            : ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, k_dim, n_tokens);
        ggml_tensor * t_x2 = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, k_dim, n_tokens);

        ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, primary);
        CHECK(buf_w != nullptr);
        ggml_backend_tensor_set(t_w,  h_w_q.data(), 0, h_w_q.size());
        ggml_backend_tensor_set(t_x,  h_x.data(),   0, h_x.size() * sizeof(float));
        ggml_backend_tensor_set(t_z,  h_z.data(),   0, h_z.size() * sizeof(float));
        ggml_backend_tensor_set(t_x2, h_x2.data(),  0, h_x2.size() * sizeof(float));

        ggml_backend_t backends[2] = { primary, fallback };
        const int n_backends = fallback ? 2 : 1;
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, n_backends, GGML_DEFAULT_GRAPH_SIZE, false, true);
        CHECK(sched != nullptr);

        ggml_init_params g_params = { 8 * 1024 * 1024, nullptr, true };
        ggml_context * ctx_g = ggml_init(g_params);
        ggml_cgraph * gf = ggml_new_graph(ctx_g);

        ggml_tensor * g_act = use_sigmoid ? ggml_sigmoid(ctx_g, t_z) : ggml_silu(ctx_g, t_z);
        ggml_tensor * m     = ggml_mul(ctx_g, t_x, g_act);
        ggml_tensor * in1   = reshape_4d ? ggml_reshape_2d(ctx_g, m, k_dim, n_tokens) : m;
        ggml_tensor * y1    = ggml_mul_mat(ctx_g, t_w, in1);
        ggml_tensor * y2    = ggml_mul_mat(ctx_g, t_w, t_x2);

        ggml_build_forward_expand(gf, y1);
        ggml_build_forward_expand(gf, y2);

        CHECK(ggml_backend_sched_alloc_graph(sched, gf));
        CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);

        out_y1.resize((size_t) ggml_nelements(y1));
        out_y2.resize((size_t) ggml_nelements(y2));
        ggml_backend_tensor_get(y1, out_y1.data(), 0, out_y1.size() * sizeof(float));
        ggml_backend_tensor_get(y2, out_y2.data(), 0, out_y2.size() * sizeof(float));

        ggml_free(ctx_g);
        ggml_backend_sched_free(sched);
        ggml_backend_buffer_free(buf_w);
        ggml_free(ctx_w);
    };

    std::vector<float> ref_y1, ref_y2, gpu_y1, gpu_y2;
    eval_on(cpu, nullptr, ref_y1, ref_y2);
    if (gpu) {
        eval_on(gpu, cpu, gpu_y1, gpu_y2);
        const err_metrics e1 = compare_vecs(ref_y1, gpu_y1);
        const err_metrics e2 = compare_vecs(ref_y2, gpu_y2);
        std::printf("  [Issue #16] %-42s ref_l2=%.3f nmse=%.2e max_abs=%.2e | canary nmse=%.2e\n",
                    label, e1.ref_l2, e1.nmse, e1.max_abs, e2.nmse);
        CHECK(e1.finite && e1.ref_l2 > 1e-2 && e1.nmse < 1e-3);
        CHECK(e2.finite && e2.ref_l2 > 1e-2 && e2.nmse < 1e-3);
    } else {
        CHECK(!ref_y1.empty() && std::isfinite(ref_y1[0]));
    }
}

static void test_issue16_q8_1_produce_reshaped_and_direct(ggml_backend_t gpu, ggml_backend_t cpu) {
    // Qwen3.5 GDN exact shape: [128, 32, T, 1] -> reshape_2d([4096, T]) -> Q4_K / Q4_0 MUL_MAT
    run_q8_produce_case(gpu, cpu, 128, 32, 1, 256, GGML_TYPE_Q4_K, false, true,  "Qwen3.5 GDN silu+mul 4D->2D T=1 Q4_K");
    run_q8_produce_case(gpu, cpu, 128, 32, 4, 256, GGML_TYPE_Q4_K, false, true,  "Qwen3.5 GDN silu+mul 4D->2D T=4 Q4_K");
    run_q8_produce_case(gpu, cpu, 128, 32, 8, 256, GGML_TYPE_Q4_K, false, true,  "Qwen3.5 GDN silu+mul 4D->2D T=8 Q4_K");
    run_q8_produce_case(gpu, cpu, 128, 32, 1, 256, GGML_TYPE_Q4_0, true,  true,  "Qwen3.5 GDN sigmoid+mul 4D->2D T=1 Q4_0");
    // Valid unreshaped fast path (ne10 == out->ne[0], multiple of MATRIX_ROW_PADDING=512)
    run_q8_produce_case(gpu, cpu, 512, 1,  1, 256, GGML_TYPE_Q4_K, false, false, "Direct silu+mul [512,1] -> Q4_K");
    run_q8_produce_case(gpu, cpu, 512, 1,  4, 256, GGML_TYPE_Q4_K, true,  false, "Direct sigmoid+mul [512,4] -> Q4_K");
}

// =================================================================================================
// Issue #17: Consecutive same-shaped F16 cuBLAS matmuls with distinct dead/reused F32 intermediates
//            (mimics mtmd_graph_qwen3vl: qkv(ln1) -> o_proj(kqv_out) -> ff_up(ln2)) + shared & views.
// =================================================================================================
static void test_issue17_cublas_f16_src1_key(ggml_backend_t gpu, ggml_backend_t cpu) {
    // M=256 exceeds MMF batch threshold so F16 weights x F32 activations dispatch through
    // GGML_CUDA_MM_CUBLAS + ggml_cuda_add_mmq_scratch() + GGML_CUDA_CUBLAS_SHARE=1 (like qwen3vl ViT).
    constexpr int64_t N = 512;
    constexpr int64_t M = 256;
    constexpr int     SCRATCH_SRC = GGML_MAX_SRC - 1;

    auto make_f16_buf = [](int64_t elems, uint32_t seed, float scale) {
        std::vector<float> tmp((size_t) elems);
        fill_pattern(tmp, seed, scale);
        std::vector<ggml_fp16_t> out((size_t) elems);
        ggml_fp32_to_fp16_row(tmp.data(), out.data(), elems);
        return out;
    };

    const auto h_w1   = make_f16_buf(N * N, 0x1701u, 0.12f);
    const auto h_w2   = make_f16_buf(N * N, 0x1702u, 0.12f);
    const auto h_w3   = make_f16_buf(N * N, 0x1703u, 0.12f);
    const auto h_wq   = make_f16_buf(N * N, 0x1704u, 0.12f);
    const auto h_wk   = make_f16_buf(N * N, 0x1705u, 0.12f);
    const auto h_wv   = make_f16_buf(N * N, 0x1706u, 0.12f);
    const auto h_wsub = make_f16_buf(N * N, 0x1707u, 0.12f);

    std::vector<float> h_inp((size_t) (N * M));
    std::vector<float> h_b0((size_t) (N * M));
    std::vector<float> h_b1((size_t) (N * M));
    std::vector<float> h_b2((size_t) (N * M));
    std::vector<float> h_cat((size_t) (N * M * 2));
    fill_pattern(h_inp, 0x2701u, 1.0f);
    fill_pattern(h_b0,  0x2702u, 0.5f);
    fill_pattern(h_b1,  0x2703u, 2.0f); // distinct offsets so act2 != act1
    fill_pattern(h_b2,  0x2704u, -2.5f); // distinct offsets so act3 != act2
    fill_pattern(h_cat, 0x2705u, 1.2f);

    struct out_bundle {
        std::vector<float> y1, y2, y3;       // sequential distinct same-shaped intermediates
        std::vector<float> yq, yk, yv;       // genuinely shared src1
        std::vector<float> yv0, yv1;         // views at offset 0 vs non-zero offset of same base
        bool aliased_at_runtime = false;
        bool seq_scratch_ok     = false;
        bool shared_scratch_ok  = false;
        bool view_scratch_ok    = false;
    };

    auto eval_on = [&](ggml_backend_t primary, ggml_backend_t fallback, out_bundle & out) {
        ggml_init_params w_params = { 4 * 1024 * 1024, nullptr, true };
        ggml_context * ctx_w = ggml_init(w_params);
        ggml_tensor * t_w1   = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F16, N, N);
        ggml_tensor * t_w2   = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F16, N, N);
        ggml_tensor * t_w3   = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F16, N, N);
        ggml_tensor * t_wq   = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F16, N, N);
        ggml_tensor * t_wk   = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F16, N, N);
        ggml_tensor * t_wv   = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F16, N, N);
        ggml_tensor * t_wsub = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F16, N, N);

        ggml_tensor * t_inp = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, N, M);
        ggml_tensor * t_b0  = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, N, M);
        ggml_tensor * t_b1  = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, N, M);
        ggml_tensor * t_b2  = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, N, M);
        ggml_tensor * t_cat = ggml_new_tensor_2d(ctx_w, GGML_TYPE_F32, N, M * 2);

        ggml_backend_buffer_t buf_w = ggml_backend_alloc_ctx_tensors(ctx_w, primary);
        CHECK(buf_w != nullptr);
        ggml_backend_tensor_set(t_w1,   h_w1.data(),   0, h_w1.size()   * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(t_w2,   h_w2.data(),   0, h_w2.size()   * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(t_w3,   h_w3.data(),   0, h_w3.size()   * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(t_wq,   h_wq.data(),   0, h_wq.size()   * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(t_wk,   h_wk.data(),   0, h_wk.size()   * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(t_wv,   h_wv.data(),   0, h_wv.size()   * sizeof(ggml_fp16_t));
        ggml_backend_tensor_set(t_wsub, h_wsub.data(), 0, h_wsub.size() * sizeof(ggml_fp16_t));

        ggml_backend_tensor_set(t_inp, h_inp.data(), 0, h_inp.size() * sizeof(float));
        ggml_backend_tensor_set(t_b0,  h_b0.data(),  0, h_b0.size()  * sizeof(float));
        ggml_backend_tensor_set(t_b1,  h_b1.data(),  0, h_b1.size()  * sizeof(float));
        ggml_backend_tensor_set(t_b2,  h_b2.data(),  0, h_b2.size()  * sizeof(float));
        ggml_backend_tensor_set(t_cat, h_cat.data(), 0, h_cat.size() * sizeof(float));

        ggml_backend_t backends[2] = { primary, fallback };
        const int n_backends = fallback ? 2 : 1;
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, n_backends, GGML_DEFAULT_GRAPH_SIZE, false, true);
        CHECK(sched != nullptr);

        ggml_init_params g_params = { 8 * 1024 * 1024, nullptr, true };
        ggml_context * ctx_g = ggml_init(g_params);
        ggml_cgraph * gf = ggml_new_graph(ctx_g);

        // Part A: Sequential same-shaped intermediates separated by non-inplace ggml_norm()
        // (exact qwen3vl ViT pattern: ln1 -> qkv -> norm -> o_proj -> norm -> ff_up).
        // Because act1 dies after y1, ggml-alloc reuses act1's VRAM slot for act2 / act3.
        ggml_tensor * act1 = ggml_norm(ctx_g, ggml_add(ctx_g, t_inp, t_b0), 1e-5f);
        ggml_tensor * y1   = ggml_mul_mat(ctx_g, t_w1, act1);
        ggml_tensor * act2 = ggml_norm(ctx_g, ggml_add(ctx_g, y1, t_b1), 1e-5f);
        ggml_tensor * y2   = ggml_mul_mat(ctx_g, t_w2, act2);
        ggml_tensor * act3 = ggml_norm(ctx_g, ggml_add(ctx_g, y2, t_b2), 1e-5f);
        ggml_tensor * y3   = ggml_mul_mat(ctx_g, t_w3, act3);

        // Part B: Genuinely shared src1 (q / k / v of the same activation x_shared)
        ggml_tensor * x_shared = ggml_norm(ctx_g, ggml_add(ctx_g, y3, t_b0), 1e-5f);
        ggml_tensor * yq = ggml_mul_mat(ctx_g, t_wq, x_shared);
        ggml_tensor * yk = ggml_mul_mat(ctx_g, t_wk, x_shared);
        ggml_tensor * yv = ggml_mul_mat(ctx_g, t_wv, x_shared);

        // Part C: Two views of the same root compute tensor at offset 0 vs non-zero offset (tests key[11] view_offs)
        ggml_tensor * cat_act = ggml_scale(ctx_g, t_cat, 1.0f);
        ggml_tensor * v_half0 = ggml_view_2d(ctx_g, cat_act, N, M, cat_act->nb[1], 0);
        ggml_tensor * v_half1 = ggml_view_2d(ctx_g, cat_act, N, M, cat_act->nb[1], (size_t) (N * M) * sizeof(float));
        // Chained view-of-view at non-zero offset to test full view_src chain walk
        ggml_tensor * v_half1_chain = ggml_view_2d(ctx_g, v_half1, N, M, v_half1->nb[1], 0);
        ggml_tensor * yv0 = ggml_mul_mat(ctx_g, t_wsub, v_half0);
        ggml_tensor * yv1 = ggml_mul_mat(ctx_g, t_wsub, v_half1_chain);

        ggml_build_forward_expand(gf, y3);
        ggml_build_forward_expand(gf, yq);
        ggml_build_forward_expand(gf, yk);
        ggml_build_forward_expand(gf, yv);
        ggml_build_forward_expand(gf, yv0);
        ggml_build_forward_expand(gf, yv1);

        CHECK(ggml_backend_sched_alloc_graph(sched, gf));
        out.aliased_at_runtime = (act1->data == act2->data) || (act2->data == act3->data) || (act1->data == act3->data);
        out.seq_scratch_ok =
            y1->src[SCRATCH_SRC] != nullptr &&
            y2->src[SCRATCH_SRC] != nullptr &&
            y3->src[SCRATCH_SRC] != nullptr &&
            y1->src[SCRATCH_SRC] != y2->src[SCRATCH_SRC] &&
            y2->src[SCRATCH_SRC] != y3->src[SCRATCH_SRC];
        out.shared_scratch_ok =
            yq->src[SCRATCH_SRC] != nullptr &&
            yq->src[SCRATCH_SRC] == yk->src[SCRATCH_SRC] &&
            yk->src[SCRATCH_SRC] == yv->src[SCRATCH_SRC];
        out.view_scratch_ok =
            yv0->src[SCRATCH_SRC] != nullptr &&
            yv1->src[SCRATCH_SRC] != nullptr &&
            yv0->src[SCRATCH_SRC] != yv1->src[SCRATCH_SRC];
        CHECK(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);

        auto fetch = [](ggml_tensor * t, std::vector<float> & v) {
            v.resize((size_t) ggml_nelements(t));
            ggml_backend_tensor_get(t, v.data(), 0, v.size() * sizeof(float));
        };
        fetch(y3,  out.y3);
        fetch(yq,  out.yq);
        fetch(yk,  out.yk);
        fetch(yv,  out.yv);
        fetch(yv0, out.yv0);
        fetch(yv1, out.yv1);

        ggml_free(ctx_g);
        ggml_backend_sched_free(sched);
        ggml_backend_buffer_free(buf_w);
        ggml_free(ctx_w);
    };

    out_bundle ref_out, gpu_out;
    eval_on(cpu, nullptr, ref_out);
    if (gpu) {
        eval_on(gpu, cpu, gpu_out);
        const auto e_seq = compare_vecs(ref_out.y3,  gpu_out.y3);
        const auto e_q   = compare_vecs(ref_out.yq,  gpu_out.yq);
        const auto e_k   = compare_vecs(ref_out.yk,  gpu_out.yk);
        const auto e_v   = compare_vecs(ref_out.yv,  gpu_out.yv);
        const auto e_v0  = compare_vecs(ref_out.yv0, gpu_out.yv0);
        const auto e_v1  = compare_vecs(ref_out.yv1, gpu_out.yv1);
        std::printf("  [Issue #17] F16 seq (aliased=%d seq_scr=%d sh_scr=%d vw_scr=%d) nmse=%.2e max_abs=%.2e | shared q/k/v nmse=%.2e/%.2e/%.2e | views nmse=%.2e/%.2e\n",
                    gpu_out.aliased_at_runtime ? 1 : 0,
                    gpu_out.seq_scratch_ok ? 1 : 0,
                    gpu_out.shared_scratch_ok ? 1 : 0,
                    gpu_out.view_scratch_ok ? 1 : 0,
                    e_seq.nmse, e_seq.max_abs,
                    e_q.nmse, e_k.nmse, e_v.nmse, e_v0.nmse, e_v1.nmse);
        CHECK(gpu_out.aliased_at_runtime); // confirms ggml-alloc actually reused VRAM addresses across act1/act2/act3
        CHECK(gpu_out.seq_scratch_ok);    // distinct activations MUST NOT share cuBLAS scratch_t
        CHECK(gpu_out.shared_scratch_ok); // identical activation q/k/v MUST still share cuBLAS scratch_t
        CHECK(gpu_out.view_scratch_ok);   // views at distinct offsets MUST NOT collide
        CHECK(e_seq.finite && e_seq.ref_l2 > 1e-2 && e_seq.nmse < 1e-3);
        CHECK(e_q.finite   && e_q.ref_l2   > 1e-2 && e_q.nmse   < 1e-3);
        CHECK(e_k.finite   && e_k.ref_l2   > 1e-2 && e_k.nmse   < 1e-3);
        CHECK(e_v.finite   && e_v.ref_l2   > 1e-2 && e_v.nmse   < 1e-3);
        CHECK(e_v0.finite  && e_v0.ref_l2  > 1e-2 && e_v0.nmse  < 1e-3);
        CHECK(e_v1.finite  && e_v1.ref_l2  > 1e-2 && e_v1.nmse  < 1e-3);
        // Sanity check that the two halves really produced distinct outputs (proving v_half1 didn't reuse v_half0)
        const auto e_diff = compare_vecs(gpu_out.yv0, gpu_out.yv1);
        CHECK(e_diff.nmse > 0.1);
    } else {
        CHECK(!ref_out.y3.empty() && std::isfinite(ref_out.y3[0]));
    }
}

} // namespace

int main() {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    if (!cpu) {
        std::fprintf(stderr, "Failed to init CPU backend\n");
        return 1;
    }

    std::string gpu_name;
    ggml_backend_t gpu = create_first_gpu_backend(gpu_name);
    if (gpu) {
        std::printf("test-cuda-q8-cublas-regressions: running GPU parity checks on %s\n", gpu_name.c_str());
    } else {
        std::printf("test-cuda-q8-cublas-regressions: no GPU backend detected, running CPU smoke check only\n");
    }

    test_issue16_q8_1_produce_reshaped_and_direct(gpu, cpu);
    test_issue17_cublas_f16_src1_key(gpu, cpu);

    if (gpu) {
        ggml_backend_free(gpu);
    }
    ggml_backend_free(cpu);

    if (g_failed != 0) {
        std::fprintf(stderr, "test-cuda-q8-cublas-regressions: %d check(s) FAILED\n", g_failed);
        return 1;
    }
    std::printf("test-cuda-q8-cublas-regressions: all checks PASSED\n");
    return 0;
}
