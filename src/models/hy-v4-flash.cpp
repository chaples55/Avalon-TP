#include "models.h"

#include "llama-kv-cache.h"
#include "llama-kv-cache-dsa.h"
#include "llama-kv-cache-dsa-iswa.h"
#include "../llama-tp.h"

#include <cmath>

// hy_v4 iHC, gated MLA and sinks, with sparse and sliding-window layers over one MLA geometry,
// sandwich norms, latent routed experts, k-pool indexer, and Engram conditional memory.

// a token that cannot be hashed: outside the map, or an embedding (image) position
static constexpr int64_t HY_V4_FLASH_ENGRAM_DEAD = -1;

// the reference Engram norms leave eps unset, so they use the fp32 machine epsilon, not rms_norm_eps
static constexpr float HY_V4_FLASH_ENGRAM_EPS = 1.1920929e-07f;

// the weights keep the reference's interleaved rope pairs, the M-RoPE kernels need NeoX halves
// q and k get the same reorder, so their dot product does not change
ggml_tensor * llm_graph_context::hy_v4_flash_rope_to_neox(ggml_context * ctx, ggml_tensor * x) {
    const int64_t n_rot = x->ne[0];
    x = ggml_reshape_4d(ctx, ggml_cont(ctx, x), 2, n_rot/2, x->ne[1], x->ne[2]);
    x = ggml_cont(ctx, ggml_permute(ctx, x, 1, 0, 2, 3));
    return ggml_reshape_3d(ctx, x, n_rot, x->ne[2], x->ne[3]);
}

// IMROPE rotates the last pairs with the 4th position, the reference uses t there
static ggml_tensor * hy_v4_flash_pos(ggml_context * ctx, ggml_tensor * pos, int64_t n_tokens) {
    return ggml_concat(ctx, ggml_view_1d(ctx, pos, 3*n_tokens, 0), ggml_view_1d(ctx, pos, n_tokens, 0), 0);
}

static size_t hy_v4_flash_elem_offset(const ggml_tensor * t, int64_t i) {
    return ggml_row_size(t->type, i);
}

static ggml_tensor * hy_v4_flash_view_1d(ggml_context * ctx, ggml_tensor * t, int64_t ne0, int64_t i0) {
    return ggml_view_1d(ctx, t, ne0, hy_v4_flash_elem_offset(t, i0));
}

static ggml_tensor * hy_v4_flash_view_2d(ggml_context * ctx, ggml_tensor * t, int64_t ne0, int64_t ne1, int64_t i0) {
    return ggml_view_2d(ctx, t, ne0, ne1, t->nb[1], hy_v4_flash_elem_offset(t, i0));
}

void llama_model_hy_v4_flash::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);
    ml.get_key(LLM_KV_LEADING_DENSE_BLOCK_COUNT,   hparams.n_layer_dense_lead, false);
    ml.get_key(LLM_KV_ATTENTION_Q_LORA_RANK,       hparams.n_lora_q);
    ml.get_key(LLM_KV_ATTENTION_KV_LORA_RANK,      hparams.n_lora_kv);
    ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH_MLA,    hparams.n_embd_head_k_mla_impl);
    ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH_MLA,  hparams.n_embd_head_v_mla_impl);
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all);
    ml.get_key(LLM_KV_EXPERT_SHARED_COUNT,         hparams.n_expert_shared);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_SCALE,        hparams.expert_weights_scale, false);
    ml.get_key(LLM_KV_EXPERT_WEIGHTS_NORM,         hparams.expert_weights_norm,  false);
    ml.get_key(LLM_KV_EXPERT_GATING_FUNC,          hparams.expert_gating_func,   false);
    ml.get_key(LLM_KV_EXPERT_LATENT_LENGTH,        hparams.n_expert_latent,      false);

    // routed experts only; the shared and dense FFNs are not clamped
    ml.get_key_or_arr(LLM_KV_SWIGLU_CLAMP_EXP, hparams.swiglu_clamp_exp, hparams.n_layer_all, false);

    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,     hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_HYPER_CONNECTION_EPSILON,   hparams.dsv4_hc_eps);
    ml.get_key(LLM_KV_HYPER_CONNECTION_MAGNITUDE, hparams.hc_magnitude);

    hparams.swa_type = LLAMA_SWA_TYPE_STANDARD;
    ml.get_key(LLM_KV_ATTENTION_SLIDING_WINDOW, hparams.n_swa);
    ml.get_key(LLM_KV_ROPE_FREQ_BASE_SWA,       hparams.rope_freq_base_train_swa);
    hparams.rope_freq_scale_train_swa = hparams.rope_freq_scale_train;
    ml.get_arr(LLM_KV_ATTENTION_SLIDING_WINDOW_PATTERN, hparams.is_swa_impl);

    // the sections are only used by the VL path (M-RoPE), a text-only file runs the normal rope
    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS, hparams.rope_sections, 4, false);
    if (hparams.use_mrope()) {
        const auto & s = hparams.rope_sections;
        if (s[0] < 0 || s[1] < 0 || s[2] < 0 || s[3] < 0 || 2 * ((int64_t) s[0] + s[1] + s[2] + s[3]) != (int64_t) hparams.n_rot()) {
            throw std::runtime_error("hy_v4_flash: rope sections must sum to n_rot / 2");
        }
    }

    // the sparse layers select their context with a pooled indexer
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K, hparams.indexer_top_k);
    {
        ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT,        hparams.indexer_n_head);
        ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH,        hparams.indexer_head_size);
        ml.get_key(LLM_KV_ATTENTION_INDEXER_KPOOL,             hparams.indexer_kpool);
        ml.get_key(LLM_KV_ATTENTION_INDEXER_KPOOL_SELECT_TAIL, hparams.indexer_kpool_select_tail, false);
        ml.get_key_or_arr(LLM_KV_ATTENTION_INDEXER_TYPES, hparams.is_indexer_full_impl, hparams.n_layer(), false);

        bool any = false;
        for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
            any = any || hparams.is_indexer_full(il);
        }

        if (!any) {
            throw std::runtime_error("hy_v4_flash: no layer owns an indexer");
        } else {
            if (hparams.indexer_kpool < 2 || hparams.indexer_top_k % hparams.indexer_kpool != 0) {
                throw std::runtime_error(format(
                            "hy_v4_flash: indexer top_k %u must be a multiple of the pool size %u",
                            hparams.indexer_top_k, hparams.indexer_kpool));
            }
            if (hparams.indexer_kpool_select_tail && hparams.indexer_top_k / hparams.indexer_kpool < 2) {
                throw std::runtime_error("hy_v4_flash: indexer top_k must reserve at least one history group and one tail group");
            }
            for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
                if (!hparams.is_indexer_full(il)) {
                    continue;
                }
                if (hparams.is_swa(il)) {
                    throw std::runtime_error(format(
                                "hy_v4_flash: layer %u is a sliding-window layer and cannot own an indexer", il));
                }
                if (hparams.n_rot(il) >= hparams.indexer_head_size) {
                    throw std::runtime_error(format(
                                "hy_v4_flash: layer %u indexer key length %u must be larger than the rope dimension %u",
                                il, hparams.indexer_head_size, hparams.n_rot(il)));
                }
            }
        }
    }

    GGML_ASSERT(hparams.is_mla());

    if (!hparams.is_swa_any()) {
        throw std::runtime_error("hy_v4_flash: no sliding-window layer, expected a hybrid stack");
    }

    uint32_t n_embd_head_k_mla_swa = 0;
    uint32_t n_embd_head_v_mla_swa = 0;
    ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH_MLA_SWA,   n_embd_head_k_mla_swa, false);
    ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH_MLA_SWA, n_embd_head_v_mla_swa, false);

    if ((n_embd_head_k_mla_swa && n_embd_head_k_mla_swa != hparams.n_embd_head_k_mla()) ||
        (n_embd_head_v_mla_swa && n_embd_head_v_mla_swa != hparams.n_embd_head_v_mla())) {
        throw std::runtime_error(format(
                    "hy_v4_flash: needs one MLA geometry for both layer types, but the "
                    "sliding-window layers declare key/value %u/%u against %u/%u",
                    n_embd_head_k_mla_swa, n_embd_head_v_mla_swa,
                    hparams.n_embd_head_k_mla(), hparams.n_embd_head_v_mla()));
    }

    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        if (hparams.n_head_kv(il) != 1) {
            throw std::runtime_error(format(
                        "hy_v4_flash: layer %u has n_head_kv %u, expected 1 for MLA",
                        il, hparams.n_head_kv(il)));
        }
    }

    // Engram is optional: n-gram hash tables, one module per Engram layer
    std::vector<uint32_t> e_layers;
    ml.get_arr(LLM_KV_PLE_LAYERS, e_layers, false);
    if (!e_layers.empty()) {
        std::vector<uint64_t> mult;
        std::vector<uint64_t> offsets;
        std::vector<uint64_t> primes;
        ml.get_key(LLM_KV_PLE_NGRAM_SIZE,             hparams.ple_ngram_size);
        ml.get_key(LLM_KV_PLE_HEADS_PER_NGRAM,        hparams.ple_heads_per_ngram);
        ml.get_key(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, hparams.ple_head_dim);
        ml.get_arr(LLM_KV_PLE_LAYER_MULTIPLIERS,      mult);
        ml.get_arr(LLM_KV_PLE_HEAD_OFFSETS,           offsets);
        ml.get_arr(LLM_KV_PLE_HEAD_VOCAB_SIZES,       primes);
        ml.get_key(LLM_KV_ENGRAM_PAD_TOKEN_ID,        hparams.engram_pad_id);
        ml.get_arr(LLM_KV_ENGRAM_TOKEN_MAP,           engram_token_map);

        const size_t n_e    = e_layers.size();
        const size_t n_gram = hparams.ple_ngram_size;
        const size_t n_cols = n_gram >= 2 ? (n_gram - 1)*hparams.ple_heads_per_ngram : 0;
        if (n_cols == 0 || hparams.ple_head_dim == 0 ||
                mult.size() != n_e*n_gram || primes.size() != n_e*n_cols || offsets.size() != n_e*n_cols ||
                primes.size() > LLAMA_MAX_PLE_HEADS ||
                hparams.engram_pad_id >= engram_token_map.size()) {
            throw std::runtime_error("hy_v4_flash engram metadata is inconsistent");
        }
        for (size_t e = 0; e < n_e; ++e) {
            if (e_layers[e] >= hparams.n_layer() || (e > 0 && e_layers[e] <= e_layers[e - 1])) {
                throw std::runtime_error(format("hy_v4_flash engram layer %u is out of range or out of order", e_layers[e]));
            }
            hparams.is_ple_impl.set(e_layers[e]);
        }
        for (size_t c = 0; c < n_e*n_cols; ++c) {
            if (primes[c] < 2 || offsets[c] > (uint64_t) INT32_MAX || primes[c] > (uint64_t) INT32_MAX - offsets[c]) {
                throw std::runtime_error(format("hy_v4_flash engram head %zu: bucket range out of range", c));
            }
            hparams.ple_head_offsets[c]     = (uint32_t) offsets[c];
            hparams.ple_head_vocab_sizes[c] = (uint32_t) primes[c];
        }
        engram_multipliers = std::move(mult);
        hparams.ple_n_heads   = (uint32_t) n_cols;
        hparams.ple_n_modules = (uint32_t) n_e;
    }

    type = LLM_TYPE_UNKNOWN;
}

void llama_model_hy_v4_flash::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    const int64_t n_embd_head_k_mla   = hparams.n_embd_head_k_mla();
    const int64_t n_embd_head_v_mla   = hparams.n_embd_head_v_mla();
    const int64_t n_embd_head_qk_rope = hparams.n_rot();
    const int64_t n_embd_head_qk_nope = n_embd_head_k_mla - n_embd_head_qk_rope;
    GGML_ASSERT(n_embd_head_qk_nope >= 1);

    const int64_t q_lora_rank     = hparams.n_lora_q;
    const int64_t kv_lora_rank    = hparams.n_lora_kv;
    const int64_t n_ff_exp        = hparams.n_ff_exp();
    const int64_t n_expert_shared = hparams.n_expert_shared;
    const int64_t hc              = hparams.dsv4_hc_mult;
    const int64_t n_embd_latent   = hparams.n_expert_latent ? hparams.n_expert_latent : n_embd;

    tok_embd    = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);
    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_OUTPUT,      "weight"), {n_embd, n_vocab}, 0);

    hc_head_fn    = create_tensor(tn(LLM_TENSOR_HC_HEAD_FN,    "weight"), {hc * n_embd, hc}, 0);
    hc_head_base  = create_tensor(tn(LLM_TENSOR_HC_HEAD_BASE,  "weight"), {hc}, 0);
    hc_head_scale = create_tensor(tn(LLM_TENSOR_HC_HEAD_SCALE, "weight"), {1}, 0);

    const int64_t ple_n_heads  = hparams.ple_n_heads;
    const int64_t ple_head_dim = hparams.ple_head_dim;
    if (ple_n_heads > 0) {
        int64_t n_rows = 0;
        for (size_t c = 0; c < (size_t) hparams.ple_n_modules*ple_n_heads; ++c) {
            n_rows = std::max(n_rows, (int64_t) hparams.ple_head_offsets[c] + hparams.ple_head_vocab_sizes[c]);
        }
        // Large Engram table (33.7+ GiB): keep lazy/host-backed; Valinor RAM-resident PLE logic promotes when host RAM allows
        per_layer_tok_embd = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight"), {ple_head_dim, n_rows}, TENSOR_READ_LAZY);
    }

    for (int i = 0; i < (int) hparams.n_layer_all; ++i) {
        auto & layer = layers[i];
        const bool is_nextn = i >= n_layer;

        const int flags = is_nextn ? TENSOR_SKIP | TENSOR_NOT_REQUIRED : 0;

        const int64_t n_head_l = hparams.n_head(i);

        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", i), {n_embd}, flags);
        layer.attn_sinks     = create_tensor(tn(LLM_TENSOR_ATTN_SINKS,     "weight", i), {n_head_l}, flags);

        layer.wq_a           = create_tensor(tn(LLM_TENSOR_ATTN_Q_A,       "weight", i), {n_embd, q_lora_rank}, flags);
        layer.attn_q_a_norm  = create_tensor(tn(LLM_TENSOR_ATTN_Q_A_NORM,  "weight", i), {q_lora_rank}, flags);
        layer.wq_b           = create_tensor(tn(LLM_TENSOR_ATTN_Q_B,       "weight", i), {q_lora_rank, n_head_l * n_embd_head_k_mla}, flags);
        layer.wkv_a_mqa      = create_tensor(tn(LLM_TENSOR_ATTN_KV_A_MQA,  "weight", i), {n_embd, kv_lora_rank + n_embd_head_qk_rope}, flags);
        layer.attn_kv_a_norm = create_tensor(tn(LLM_TENSOR_ATTN_KV_A_NORM, "weight", i), {kv_lora_rank}, flags);
        layer.wk_b           = create_tensor(tn(LLM_TENSOR_ATTN_K_B,       "weight", i), {n_embd_head_qk_nope, kv_lora_rank, n_head_l}, flags);
        layer.wv_b           = create_tensor(tn(LLM_TENSOR_ATTN_V_B,       "weight", i), {kv_lora_rank, n_embd_head_v_mla, n_head_l}, flags);
        layer.wo             = create_tensor(tn(LLM_TENSOR_ATTN_OUT,       "weight", i), {n_head_l * n_embd_head_v_mla, n_embd}, flags);
        layer.wqkv_gate      = create_tensor(tn(LLM_TENSOR_ATTN_GATE,      "weight", i), {n_embd, n_head_l * n_embd_head_v_mla}, flags);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", i), {n_embd}, flags);

        if (!is_nextn) {
            layer.hc_attn_fn    = create_tensor(tn(LLM_TENSOR_HC_ATTN_FN,    "weight", i), {hc * n_embd, 2 * hc}, flags);
            layer.hc_attn_base  = create_tensor(tn(LLM_TENSOR_HC_ATTN_BASE,  "weight", i), {2 * hc}, flags);
            layer.hc_attn_scale = create_tensor(tn(LLM_TENSOR_HC_ATTN_SCALE, "weight", i), {2}, flags);
            layer.hc_ffn_fn     = create_tensor(tn(LLM_TENSOR_HC_FFN_FN,     "weight", i), {hc * n_embd, 2 * hc}, flags);
            layer.hc_ffn_base   = create_tensor(tn(LLM_TENSOR_HC_FFN_BASE,   "weight", i), {2 * hc}, flags);
            layer.hc_ffn_scale  = create_tensor(tn(LLM_TENSOR_HC_FFN_SCALE,  "weight", i), {2}, flags);
        } else {
            layer.nextn.enorm            = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,            "weight", i), {n_embd}, flags);
            layer.nextn.hnorm            = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,            "weight", i), {n_embd}, flags);
            layer.nextn.eh_proj          = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,          "weight", i), {2 * n_embd, n_embd}, flags);
            layer.nextn.shared_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_SHARED_HEAD_NORM, "weight", i), {n_embd}, flags);
        }

        layer.ffn_norm      = create_tensor(tn(LLM_TENSOR_FFN_NORM,      "weight", i), {n_embd}, flags);
        layer.ffn_post_norm = create_tensor(tn(LLM_TENSOR_FFN_POST_NORM, "weight", i), {n_embd}, flags);

        if (is_nextn || hparams.is_indexer_full(i)) {
            const int64_t n_idx      = hparams.indexer_head_size;
            const int64_t n_idx_head = hparams.indexer_n_head;
            const int64_t kpool      = hparams.indexer_kpool;

            layer.indexer_attn_k      = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_K,         "weight", i), {n_embd, n_idx}, flags);
            layer.indexer_k_norm      = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM,         "weight", i), {n_idx}, flags);
            layer.indexer_kpool_value = create_tensor(tn(LLM_TENSOR_INDEXER_KPOOL_VALUE,    "weight", i), {n_idx, n_idx}, flags);
            layer.indexer_kpool_gate  = create_tensor(tn(LLM_TENSOR_INDEXER_KPOOL_GATE,     "weight", i), {n_idx, n_idx}, flags);
            layer.indexer_kpool_ape   = create_tensor(tn(LLM_TENSOR_INDEXER_KPOOL_APE,      "weight", i), {n_idx, kpool}, flags);
            layer.indexer_comp_norm   = create_tensor(tn(LLM_TENSOR_INDEXER_COMPRESSOR_NORM,"weight", i), {n_idx}, flags);
            layer.indexer_attn_q_b    = create_tensor(tn(LLM_TENSOR_INDEXER_ATTN_Q_B,       "weight", i), {q_lora_rank, n_idx*n_idx_head}, flags);
            layer.indexer_proj        = create_tensor(tn(LLM_TENSOR_INDEXER_PROJ,           "weight", i), {n_embd, n_idx_head}, flags);
        }

        if (!is_nextn && engram_index(i) >= 0) {
            layer.engram_kv          = create_tensor(tn(LLM_TENSOR_ENGRAM_KV,          "weight", i), {ple_n_heads * ple_head_dim, n_embd * (hc + 1)}, flags);
            layer.engram_kv_b        = create_tensor(tn(LLM_TENSOR_ENGRAM_KV_B,        "weight", i), {n_embd, hc + 1}, flags);
            layer.engram_gate        = create_tensor(tn(LLM_TENSOR_ENGRAM_GATE,        "weight", i), {n_embd, hc}, flags);
            layer.engram_lookup_norm = create_tensor(tn(LLM_TENSOR_ENGRAM_LOOKUP_NORM, "weight", i), {ple_head_dim, ple_n_heads}, flags);
            layer.engram_pre_gamma   = create_tensor(tn(LLM_TENSOR_ENGRAM_PRE_GAMMA,   "weight", i), {n_embd}, flags);
            layer.engram_hc_scale    = create_tensor(tn(LLM_TENSOR_ENGRAM_HC_SCALE,    "weight", i), {n_embd, hc}, flags);
        }

        if (!is_nextn && i < (int) hparams.n_layer_dense_lead) {
            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd,   n_ff}, flags);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {  n_ff, n_embd}, flags);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd,   n_ff}, flags);
        } else {
            if (n_expert == 0 || n_expert_used == 0) {
                throw std::runtime_error("hy_v4_flash: n_expert and n_expert_used must be > 0");
            }

            layer.ffn_gate_inp    = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,    "weight", i), {n_embd, n_expert}, flags);
            layer.ffn_exp_probs_b = create_tensor(tn(LLM_TENSOR_FFN_EXP_PROBS_B, "bias",   i), {n_expert}, TENSOR_NOT_REQUIRED | flags);

            if (hparams.n_expert_latent) {
                layer.ffn_routed_down = create_tensor(tn(LLM_TENSOR_FFN_ROUTED_DOWN, "weight", i), {n_embd, n_embd_latent}, flags);
                layer.ffn_routed_up   = create_tensor(tn(LLM_TENSOR_FFN_ROUTED_UP,   "weight", i), {n_embd_latent, n_embd}, flags);
            }

            layer.ffn_gate_exps = create_tensor(tn(LLM_TENSOR_FFN_GATE_EXPS, "weight", i), {n_embd_latent, n_ff_exp,      n_expert}, flags);
            layer.ffn_up_exps   = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,   "weight", i), {n_embd_latent, n_ff_exp,      n_expert}, flags);
            layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", i), {n_ff_exp,      n_embd_latent, n_expert}, flags);

            layer.ffn_gate_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP, "weight", i), {n_embd, n_ff_exp * n_expert_shared}, flags);
            layer.ffn_down_shexp = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP, "weight", i), {n_ff_exp * n_expert_shared, n_embd}, flags);
            layer.ffn_up_shexp   = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,   "weight", i), {n_embd, n_ff_exp * n_expert_shared}, flags);
        }
    }
}

int llama_model_hy_v4_flash::engram_index(int il) const {
    if (hparams.ple_n_heads == 0 || !hparams.is_ple(il)) {
        return -1;
    }
    int e = 0;
    for (int j = 0; j < il; ++j) {
        e += hparams.is_ple(j);
    }
    return e;
}

void llama_model_hy_v4_flash::engram_hash(int e, const llama_ubatch & ubatch,
        const std::vector<llama_token> & prev,
        std::vector<int32_t> & ids, std::vector<float> & valid) const {
    const int64_t n_gram = hparams.ple_ngram_size;
    const int64_t n_prev = n_gram - 1;
    const int64_t n_head = hparams.ple_heads_per_ngram;
    const int64_t n_cols = hparams.ple_n_heads;

    const uint64_t * mult   = engram_multipliers.data()           + (size_t) e*n_gram;
    const uint32_t * primes = hparams.ple_head_vocab_sizes.data()  + (size_t) e*n_cols;
    const uint32_t * offs   = hparams.ple_head_offsets.data()      + (size_t) e*n_cols;
    const int64_t    pad    = engram_token_map[hparams.engram_pad_id];

    const auto cid = [&](llama_token t) -> int64_t {
        return t < 0 || t >= (llama_token) engram_token_map.size() ? HY_V4_FLASH_ENGRAM_DEAD : engram_token_map[t];
    };

    ids.resize(ubatch.n_tokens*n_cols);
    valid.resize(ubatch.n_tokens*n_cols);

    std::vector<uint64_t> toks(n_gram);

    for (int64_t i = 0; i < ubatch.n_tokens; ++i) {
        const bool is_embd = !ubatch.token || (ubatch.is_mixed() && ubatch.type[i]);
        int64_t c = is_embd ? HY_V4_FLASH_ENGRAM_DEAD : cid(ubatch.token[i]);
        const bool dead = c == HY_V4_FLASH_ENGRAM_DEAD;
        toks[0] = dead ? pad : c;
        for (int64_t s = 1; s < n_gram; ++s) {
            c = ubatch.pos[i] - s < 0 ? HY_V4_FLASH_ENGRAM_DEAD : cid(prev[i*n_prev + (n_prev - s)]);
            toks[s] = c == HY_V4_FLASH_ENGRAM_DEAD ? pad : c;
        }

        uint64_t rolling = toks[0]*mult[0];
        for (int64_t o = 1; o < n_gram; ++o) {
            rolling ^= toks[o]*mult[o];
            for (int64_t h = 0; h < n_head; ++h) {
                const int64_t col = (o - 1)*n_head + h;
                ids  [i*n_cols + col] = (int32_t) (rolling % primes[col] + offs[col]);
                valid[i*n_cols + col] = dead ? 0.0f : 1.0f;
            }
        }
    }
}

class llm_graph_input_hy_v4_flash : public llm_graph_input_i {
public:
    llm_graph_input_hy_v4_flash(const llama_model_hy_v4_flash & model,
            const llama_kv_cache_context * mctx) : model(model), mctx(mctx) {}

    void set_input(const llama_ubatch * ubatch) override;
    bool can_reuse(const llm_graph_params & params) override;

    std::vector<ggml_tensor *> engram_ids;
    std::vector<ggml_tensor *> engram_valid;

    const llama_model_hy_v4_flash & model;
    const llama_kv_cache_context * mctx;
};

void llm_graph_input_hy_v4_flash::set_input(const llama_ubatch * ubatch) {
    if (engram_ids.empty()) {
        return;
    }

    std::vector<llama_token> prev;
    mctx->get_prev_tokens(*ubatch, model.hparams.ple_ngram_size - 1, prev);

    std::vector<std::vector<int32_t>> ids(engram_ids.size());
    std::vector<std::vector<float>>   valid(engram_ids.size());
    std::vector<int32_t> all;
    for (size_t e = 0; e < engram_ids.size(); ++e) {
        model.engram_hash((int) e, *ubatch, prev, ids[e], valid[e]);
        all.insert(all.end(), ids[e].begin(), ids[e].end());
    }
    if (model.can_prefetch.count(model.per_layer_tok_embd)) {
        llama_prefetch_rows(model.per_layer_tok_embd, all.data(), all.size());
    }
    for (size_t e = 0; e < engram_ids.size(); ++e) {
        if (engram_ids[e]->buffer) {
            ggml_backend_tensor_set(engram_ids[e], ids[e].data(), 0, ids[e].size()*sizeof(int32_t));
        }
        if (engram_valid[e]->buffer) {
            ggml_backend_tensor_set(engram_valid[e], valid[e].data(), 0, valid[e].size()*sizeof(float));
        }
    }
}

bool llm_graph_input_hy_v4_flash::can_reuse(const llm_graph_params & params) {
    mctx = static_cast<const llama_kv_cache_dsa_iswa_context *>(params.mctx)->get_dsa()->get_mla();

    bool res = true;
    for (auto * t : engram_ids) {
        res &= t->ne[0] == (int64_t) (model.hparams.ple_n_heads*params.ubatch.n_tokens);
    }
    return res;
}

std::unique_ptr<llm_graph_context> llama_model_hy_v4_flash::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        throw std::runtime_error("hy_v4_flash: the MTP block is not supported yet");
    }
    return std::make_unique<graph>(*this, params);
}

ggml_tensor * llama_model_hy_v4_flash::graph::build_engram(
        const llama_model & model,
        ggml_tensor * x,
        ggml_tensor * rows,
        ggml_tensor * valid,
        int il) const {
    const auto & layer = model.layers[il];
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = x->ne[2];
    const int64_t n_cols   = hparams.ple_n_heads;
    const int64_t head_dim = hparams.ple_head_dim;

    GGML_ASSERT(rows->ne[0] == head_dim && rows->ne[1] == n_cols && rows->ne[2] == nt);

    ggml_tensor * r = ggml_rms_norm(ctx0, rows, HY_V4_FLASH_ENGRAM_EPS);
    r = ggml_mul(ctx0, r, layer.engram_lookup_norm);
    r = ggml_mul(ctx0, r, ggml_reshape_3d(ctx0, valid, 1, n_cols, nt));
    r = ggml_reshape_2d(ctx0, r, head_dim*n_cols, nt);
    cb(r, "engram_rows_normed", il);

    ggml_tensor * kv = build_lora_mm(layer.engram_kv, r);
    kv = ggml_add(ctx0, ggml_reshape_3d(ctx0, kv, n_embd, hc + 1, nt), layer.engram_kv_b);
    cb(kv, "engram_kv", il);

    ggml_tensor * key   = ggml_cont(ctx0, ggml_view_3d(ctx0, kv, n_embd, hc, nt, kv->nb[1], kv->nb[2], 0));
    ggml_tensor * value = ggml_cont(ctx0, ggml_view_3d(ctx0, kv, n_embd, 1,  nt, kv->nb[1], kv->nb[2], hc*kv->nb[1]));

    ggml_tensor * egate = ggml_is_quantized(layer.engram_gate->type) ? ggml_cast(ctx0, layer.engram_gate, GGML_TYPE_F32) : layer.engram_gate;
    ggml_tensor * dot = ggml_mul(ctx0, ggml_mul(ctx0, ggml_rms_norm(ctx0, x, HY_V4_FLASH_ENGRAM_EPS), ggml_rms_norm(ctx0, key, HY_V4_FLASH_ENGRAM_EPS)), egate);
    dot = ggml_scale(ctx0, ggml_sum_rows(ctx0, dot), 1.0f/sqrtf((float) n_embd));
    cb(dot, "engram_dot", il);

    // sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot)); sign(0) = +1 as in copysign
    ggml_tensor * mag  = ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_abs(ctx0, dot), 1e-6f, INFINITY));
    ggml_tensor * sign = ggml_scale_bias(ctx0, ggml_step(ctx0, ggml_neg(ctx0, dot)), -2.0f, 1.0f);
    ggml_tensor * gate = ggml_sigmoid(ctx0, ggml_mul(ctx0, mag, sign));
    cb(gate, "engram_gate", il);

    ggml_tensor * signal = ggml_mul(ctx0, ggml_rms_norm(ctx0, value, HY_V4_FLASH_ENGRAM_EPS), layer.engram_pre_gamma);
    ggml_tensor * scale  = ggml_add(ctx0, ggml_repeat_4d(ctx0, gate, n_embd, hc, nt, 1), layer.engram_hc_scale);
    cb(scale, "engram_scale", il);

    ggml_tensor * delta = ggml_mul(ctx0, ggml_repeat_4d(ctx0, signal, n_embd, hc, nt, 1), scale);

    ggml_tensor * any = ggml_sum_rows(ctx0, ggml_reshape_2d(ctx0, valid, n_cols, nt));
    any = ggml_step(ctx0, any);
    delta = ggml_mul(ctx0, delta, ggml_reshape_3d(ctx0, any, 1, 1, nt));
    cb(delta, "engram_delta", il);

    return ggml_add(ctx0, x, delta);
}

ggml_tensor * llama_model_hy_v4_flash::graph::build_hc_reduce(
        ggml_tensor * x,
        ggml_tensor * weights,
        int il) const {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = x->ne[2];
    GGML_ASSERT(x->ne[0] == n_embd);
    GGML_ASSERT(x->ne[1] == hc);

    if (cparams.fused_dsv4_hc_pre && il >= 0) {
        ggml_tensor * result = ggml_dsv4_hc_pre(ctx0, x, weights);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_PRE, result, il});
        return result;
    }

    ggml_tensor * result = nullptr;
    for (int64_t ih = 0; ih < hc; ++ih) {
        ggml_tensor * xh = ggml_view_2d(ctx0, x, n_embd, nt, x->nb[2], ih * x->nb[1]);
        ggml_tensor * wh = ggml_view_2d(ctx0, weights, 1, nt, weights->nb[1], ih * weights->nb[0]);
        ggml_tensor * cur = ggml_mul(ctx0, xh, wh);
        result = result ? ggml_add(ctx0, result, cur) : cur;
    }
    return result;
}

llama_model_hy_v4_flash::graph::hc_pre
llama_model_hy_v4_flash::graph::build_hc_pre(
        ggml_tensor * x,
        ggml_tensor * hc_fn,
        ggml_tensor * hc_scale,
        ggml_tensor * hc_base,
        int il) const {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = x->ne[2];
    GGML_ASSERT(x->ne[0] == n_embd && x->ne[1] == hc);

    ggml_tensor * flat = ggml_reshape_2d(ctx0, x, hc * n_embd, nt);
    ggml_tensor * flat_norm = ggml_rms_norm(ctx0, flat, hparams.f_norm_rms_eps);
    ggml_tensor * mixes = ggml_mul_mat(ctx0, hc_fn, flat_norm);
    cb(mixes, "hc_mixes", il);

    ggml_tensor * scale_pre  = hy_v4_flash_view_1d(ctx0, hc_scale, 1, 0);
    ggml_tensor * scale_post = hy_v4_flash_view_1d(ctx0, hc_scale, 1, 1);
    ggml_tensor * base_pre   = hy_v4_flash_view_1d(ctx0, hc_base, hc, 0);
    ggml_tensor * base_post  = hy_v4_flash_view_1d(ctx0, hc_base, hc, hc);

    ggml_tensor * pre = hy_v4_flash_view_2d(ctx0, mixes, hc, nt, 0);
    pre = ggml_mul(ctx0, pre, scale_pre);
    pre = ggml_add(ctx0, pre, base_pre);
    pre = ggml_sigmoid(ctx0, pre);
    pre = ggml_scale_bias(ctx0, pre, 1.0f, hparams.dsv4_hc_eps);
    cb(pre, "hc_pre", il);

    ggml_tensor * post = hy_v4_flash_view_2d(ctx0, mixes, hc, nt, hc);
    post = ggml_mul(ctx0, post, scale_post);
    post = ggml_add(ctx0, post, base_post);
    post = ggml_sigmoid(ctx0, post);
    post = ggml_scale_bias(ctx0, post, hparams.hc_magnitude, hparams.dsv4_hc_eps);
    cb(post, "hc_post_gate", il);

    return { build_hc_reduce(x, pre, il), post };
}

ggml_tensor * llama_model_hy_v4_flash::graph::build_hc_post(
        ggml_tensor * x,
        ggml_tensor * residual,
        ggml_tensor * post,
        int il) const {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = x->ne[1];
    GGML_ASSERT(x->ne[0] == n_embd);
    GGML_ASSERT(residual->ne[1] == hc);

    if (cparams.fused_dsv4_hc_post && il >= 0) {
        ggml_tensor * result = ggml_dsv4_hc_post(ctx0, x, residual, post, nullptr);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_POST, result, il});
        return result;
    }

    ggml_tensor * out = nullptr;
    for (int64_t i = 0; i < hc; ++i) {
        ggml_tensor * res_i  = ggml_view_2d(ctx0, residual, n_embd, nt, residual->nb[2], i * residual->nb[1]);
        ggml_tensor * post_i = ggml_view_2d(ctx0, post, 1, nt, post->nb[1], i * post->nb[0]);
        ggml_tensor * cur = ggml_add(ctx0, res_i, ggml_mul(ctx0, x, post_i));
        cur = ggml_reshape_3d(ctx0, cur, n_embd, 1, nt);
        out = out ? ggml_concat(ctx0, out, cur, 1) : cur;
    }

    return out;
}

ggml_tensor * llama_model_hy_v4_flash::graph::build_hc_head(
        ggml_tensor * x,
        ggml_tensor * hc_fn,
        ggml_tensor * hc_scale,
        ggml_tensor * hc_base) const {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = x->ne[2];

    ggml_tensor * flat = ggml_reshape_2d(ctx0, x, hc * n_embd, nt);
    ggml_tensor * flat_norm = ggml_rms_norm(ctx0, flat, hparams.f_norm_rms_eps);
    ggml_tensor * mixes = ggml_mul_mat(ctx0, hc_fn, flat_norm);
    cb(mixes, "hc_head_mixes", -1);

    ggml_tensor * pre = ggml_mul(ctx0, mixes, hc_scale);
    pre = ggml_add(ctx0, pre, hc_base);
    pre = ggml_sigmoid(ctx0, pre);
    pre = ggml_scale_bias(ctx0, pre, 1.0f, hparams.dsv4_hc_eps);
    cb(pre, "hc_head_pre", -1);

    return build_hc_reduce(x, pre, -1);
}

ggml_tensor * llama_model_hy_v4_flash::graph::build_top_k_mask(
        ggml_tensor * kq_mask,
        ggml_tensor * top_k,
        int il) const {
    GGML_ASSERT(kq_mask && top_k);

    ggml_tensor * all = ggml_fill(ctx0, kq_mask, -INFINITY);
    all = ggml_view_4d(ctx0, all, 1, all->ne[0], all->ne[1], all->ne[3], all->nb[0], all->nb[1], all->nb[2], 0);

    ggml_tensor * rows = ggml_view_4d(ctx0, top_k, top_k->ne[0], top_k->ne[1], top_k->ne[3], 1,
            top_k->nb[1], top_k->nb[2], top_k->ne[3]*top_k->nb[3], 0);

    ggml_tensor * zeros = ggml_new_tensor_4d(ctx0, kq_mask->type, 1, rows->ne[0], rows->ne[1], rows->ne[2]);
    zeros = ggml_fill(ctx0, zeros, 0.0f);

    ggml_tensor * sel = ggml_set_rows(ctx0, all, zeros, rows);
    sel = ggml_view_4d(ctx0, sel, sel->ne[1], sel->ne[2], 1, sel->ne[3], sel->nb[2], sel->nb[3], sel->nb[3], 0);

    sel = ggml_add(ctx0, sel, kq_mask);
    cb(sel, "kq_mask_top_k", il);
    return sel;
}

static bool hy4_skip_short_indexer_on() {
    static const bool on = !getenv("LLAMA_HY4_SKIP_SHORT_INDEXER") || atoi(getenv("LLAMA_HY4_SKIP_SHORT_INDEXER")) != 0;
    return on;
}

class llama_model_hy_v4_flash::llm_graph_input_pool : public llm_graph_input_i {
public:
    llm_graph_input_pool(const llama_kv_cache_context * mctx, uint32_t kpool, uint32_t indexer_top_k, bool skip_indexer)
        : mctx(mctx), kpool(kpool), indexer_top_k(indexer_top_k), skip_indexer(skip_indexer) {}
    virtual ~llm_graph_input_pool() = default;

    void set_input(const llama_ubatch * ubatch) override {
        if (skip_indexer) {
            return;
        }
        mctx->set_input_kpool(pool_idxs, pool_pos, pool_mask, tail_idxs, ubatch, kpool);
    }

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_kv_cache_dsa_iswa_context *>(params.mctx)->get_dsa()->get_lid();

        const bool want_skip = hy4_skip_short_indexer_on() && mctx->get_n_kv() <= indexer_top_k;
        if (skip_indexer != want_skip) {
            return false;
        }
        if (skip_indexer) {
            return true;
        }

        bool res = true;
        res &= pool_idxs->ne[1] == n_pool(mctx, params.cparams.n_seq_max, kpool);
        res &= tail_idxs->ne[1] == params.ubatch.n_tokens;
        return res;
    }

    static int64_t n_pool(const llama_kv_cache_context * mctx, uint32_t n_seq_max, uint32_t kpool) {
        return mctx->get_n_kv()/kpool + n_seq_max;
    }

    ggml_tensor * out_ids   = nullptr;
    ggml_tensor * pool_idxs = nullptr;
    ggml_tensor * pool_pos  = nullptr;
    ggml_tensor * pool_mask = nullptr;
    ggml_tensor * tail_idxs = nullptr;

    const llama_kv_cache_context * mctx;
    const uint32_t kpool;
    const uint32_t indexer_top_k;
    const bool skip_indexer;
};

llama_model_hy_v4_flash::llm_graph_input_pool * llama_model_hy_v4_flash::graph::build_inp_pool(
        llm_graph_input_attn_k_dsa_iswa * inp_attn) {
    const auto * mctx_lid = inp_attn->get_dsa()->mctx->get_lid();

    const uint32_t kpool         = hparams.indexer_kpool;
    const uint32_t indexer_top_k = hparams.indexer_top_k;
    const bool     skip_indexer  = hy4_skip_short_indexer_on() && mctx_lid->get_n_kv() <= indexer_top_k;

    auto inp = std::make_unique<llm_graph_input_pool>(mctx_lid, kpool, indexer_top_k, skip_indexer);

    if (!skip_indexer) {
        const int64_t n_pool = llm_graph_input_pool::n_pool(mctx_lid, cparams.n_seq_max, kpool);

        inp->pool_idxs = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, n_pool);
        inp->pool_pos  = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_pool*hparams.n_pos_per_embd());
        inp->pool_mask = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_pool, n_tokens);
        inp->tail_idxs = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, n_tokens);

        ggml_set_input(inp->pool_idxs);
        ggml_set_input(inp->pool_pos);
        ggml_set_input(inp->pool_mask);
        ggml_set_input(inp->tail_idxs);
    }

    return (llm_graph_input_pool *) res->add_input(std::move(inp));
}

ggml_tensor * llama_model_hy_v4_flash::graph::build_indexer_rope(
        ggml_tensor * x, ggml_tensor * pos, int64_t n_idx, float freq_base, int il) const {
    const int64_t n_nope = n_idx - n_rot;
    GGML_ASSERT(n_nope > 0);

    ggml_tensor * front = ggml_view_3d(ctx0, x, n_nope, x->ne[1], x->ne[2],
            x->nb[1], x->nb[2], 0);
    ggml_tensor * back  = ggml_view_3d(ctx0, x, n_rot, x->ne[1], x->ne[2],
            x->nb[1], x->nb[2], ggml_row_size(x->type, n_nope));

    if (hparams.use_mrope()) {
        int sections[GGML_MROPE_SECTIONS];
        std::copy(hparams.rope_sections.begin(), hparams.rope_sections.end(), sections);

        back = ggml_rope_multi(ctx0, hy_v4_flash_rope_to_neox(ctx0, back), pos, nullptr, n_rot, sections, rope_type, n_ctx_orig,
                freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
    } else {
        back = ggml_rope_ext(ctx0, ggml_cont(ctx0, back), pos, nullptr, n_rot, rope_type, n_ctx_orig,
                freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
    }
    cb(back, "indexer_rope", il);

    return ggml_concat(ctx0, ggml_cont(ctx0, front), back, 0);
}

ggml_tensor * llama_model_hy_v4_flash::graph::build_pool_select(
        ggml_tensor * ik_raw, ggml_tensor * iq_raw, ggml_tensor * weights_raw,
        ggml_tensor * inp_pos, float freq_base,
        const llama_layer & layer,
        llm_graph_input_attn_k_dsa_iswa * inp_attn, llm_graph_input_pool * inp_pool,
        ggml_tensor * kq_mask, int il) {
    const auto * inp_dsa  = inp_attn->get_dsa();
    const auto * mctx_lid = inp_dsa->mctx->get_lid();

    const int64_t n_idx_head = hparams.indexer_n_head;
    const int64_t n_idx      = hparams.indexer_head_size;
    const int64_t kpool      = hparams.indexer_kpool;
    const int64_t n_kv       = mctx_lid->get_n_kv();

    // Always populate kv_lid so indexer keys are ready if context later grows past indexer_top_k.
    ggml_tensor * ik = build_norm(ik_raw, layer.indexer_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(ik, "indexer_k", il);

    ggml_tensor * iv = build_lora_mm(layer.indexer_kpool_value, ik);
    ggml_tensor * ig = build_lora_mm(layer.indexer_kpool_gate, ik);
    cb(ig, "indexer_gate", il);

    ggml_tensor * packed = ggml_reshape_3d(ctx0, ggml_concat(ctx0, iv, ig, 0), 2*n_idx, 1, n_tokens);
    ggml_build_forward_expand(gf, mctx_lid->cpy_k(ctx0, packed, inp_dsa->get_k_idxs_lid(), il));

    // When all KV cells fit within indexer_top_k, top-k selection is bit-identical to the full causal kq_mask.
    if (inp_pool->skip_indexer) {
        return kq_mask;
    }

    const int64_t n_pool = inp_pool->pool_idxs->ne[1];

    ggml_tensor * iq = ggml_reshape_3d(ctx0, iq_raw, n_idx, n_idx_head, n_tokens);
    iq = build_indexer_rope(iq, inp_pos, n_idx, freq_base, il);
    cb(iq, "indexer_q", il);

    ggml_tensor * k_lid = mctx_lid->get_k(ctx0, il);
    GGML_ASSERT(k_lid->ne[0] == 2*n_idx && k_lid->ne[1] == 1 && k_lid->ne[2] == n_kv && k_lid->ne[3] == 1);
    k_lid = ggml_view_2d(ctx0, k_lid, 2*n_idx, n_kv, k_lid->nb[2], 0);

    ggml_tensor * rows = ggml_get_rows(ctx0, k_lid, ggml_reshape_1d(ctx0, inp_pool->pool_idxs, kpool*n_pool));
    rows = ggml_reshape_3d(ctx0, rows, 2*n_idx, kpool, n_pool);

    ggml_tensor * pv = ggml_view_3d(ctx0, rows, n_idx, kpool, n_pool, rows->nb[1], rows->nb[2], 0);
    ggml_tensor * pg = ggml_view_3d(ctx0, rows, n_idx, kpool, n_pool, rows->nb[1], rows->nb[2],
            ggml_row_size(rows->type, n_idx));

    ggml_tensor * logits = ggml_add(ctx0, pg, layer.indexer_kpool_ape);
    logits = ggml_cont(ctx0, ggml_permute(ctx0, logits, 1, 0, 2, 3));
    ggml_tensor * probs = ggml_soft_max(ctx0, ggml_reshape_2d(ctx0, logits, kpool, n_idx*n_pool));
    probs = ggml_reshape_3d(ctx0, probs, kpool, n_idx, n_pool);

    pv = ggml_cont(ctx0, ggml_permute(ctx0, pv, 1, 0, 2, 3));
    ggml_tensor * pooled = ggml_sum_rows(ctx0, ggml_mul(ctx0, probs, pv));
    pooled = ggml_reshape_2d(ctx0, pooled, n_idx, n_pool);

    pooled = build_norm(pooled, layer.indexer_comp_norm, nullptr, LLM_NORM_RMS, il);
    pooled = build_indexer_rope(ggml_reshape_3d(ctx0, pooled, n_idx, 1, n_pool), inp_pool->pool_pos, n_idx, freq_base, il);
    cb(pooled, "indexer_pool_k", il);

    ggml_tensor * weights = ggml_scale(ctx0, weights_raw, 1.0f / sqrtf(float(n_idx * n_idx_head)));
    cb(weights, "indexer_weights", il);

    ggml_tensor * score = ggml_lightning_indexer(ctx0, iq, pooled, weights, inp_pool->pool_mask);
    cb(score, "indexer_score", il);

    const int64_t n_top_pool = std::min<int64_t>(n_pool, hparams.indexer_top_k / kpool - hparams.indexer_kpool_select_tail);
    ggml_tensor * top_k = ggml_top_k(ctx0, score, n_top_pool);

    ggml_tensor * tail = hparams.indexer_kpool_select_tail ? inp_pool->tail_idxs : nullptr;

    ggml_tensor * cells = ggml_get_rows(ctx0, inp_pool->pool_idxs,
            ggml_reshape_1d(ctx0, ggml_cont(ctx0, top_k), n_top_pool*n_tokens));
    cells = ggml_reshape_2d(ctx0, cells, kpool*n_top_pool, n_tokens);
    if (tail) {
        cells = ggml_concat(ctx0, cells, tail, 0);
    }

    // Export selected cell IDs for paired DFly2 draft when context exceeds the sparse indexer budget.
    if (n_outputs > 0 && n_kv > hparams.indexer_top_k &&
            std::find(cparams.dfly_layers.begin(), cparams.dfly_layers.end(), il) != cparams.dfly_layers.end()) {
        ggml_tensor * selected = (n_outputs == n_tokens) ? cells : ggml_get_rows(ctx0, cells, inp_pool->out_ids);
        res->t_dfly_sel[il] = selected;
        ggml_set_output(selected);
        ggml_build_forward_expand(gf, selected);
    }

    ggml_build_forward_expand(gf, cells);
    ggml_tensor * sel = build_top_k_mask(kq_mask, cells, il);
    cb(sel, "indexer_sel", il);

    return sel;
}

ggml_tensor * llama_model_hy_v4_flash::graph::build_attention(
        const llama_model & model,
        llm_graph_input_attn_k_dsa_iswa * inp_attn,
        llm_graph_input_pool * inp_pool,
        ggml_tensor * cur,
        ggml_tensor * inp_pos,
        int il) {
    const auto & layer = model.layers[il];

    const int64_t n_head_l            = hparams.n_head(il);
    const int64_t n_embd_head_k       = hparams.n_embd_head_k_mla();
    const int64_t n_embd_head_qk_rope = hparams.n_rot();
    const int64_t n_embd_head_qk_nope = n_embd_head_k - n_embd_head_qk_rope;
    const uint32_t kv_lora_rank       = hparams.n_lora_kv;

    const float kq_scale    = 1.0f / sqrtf(float(n_embd_head_k));
    const float freq_base_l = model.get_rope_freq_base(cparams, il);

    // Emit all `cur`-reading projections consecutively so Valinor's multi-mat fusion reads `cur` (and q8_1_out) once
    ggml_tensor * qr_raw      = build_lora_mm(layer.wq_a, cur);
    ggml_tensor * kv_cmpr_pe  = build_lora_mm(layer.wkv_a_mqa, cur);
    ggml_tensor * gate_raw    = build_lora_mm(layer.wqkv_gate, cur);
    ggml_tensor * ik_raw      = !hparams.is_swa(il) ? build_lora_mm(layer.indexer_attn_k, cur) : nullptr;
    ggml_tensor * weights_raw = (!hparams.is_swa(il) && !inp_pool->skip_indexer)
        ? build_lora_mm(layer.indexer_proj, cur) : nullptr;

    ggml_tensor * qr = build_norm(qr_raw, layer.attn_q_a_norm, nullptr, LLM_NORM_RMS, il);
    cb(qr, "q_resid", il);

    // Emit `wq_b` and `indexer_attn_q_b` consecutively from `qr` so both fuse into one multi-mat launch
    ggml_tensor * q      = build_lora_mm(layer.wq_b, qr);
    ggml_tensor * iq_raw = (!hparams.is_swa(il) && !inp_pool->skip_indexer)
        ? build_lora_mm(layer.indexer_attn_q_b, qr) : nullptr;

    ggml_tensor * q_nope = ggml_view_3d(ctx0, q, n_embd_head_qk_nope, n_head_l, n_tokens,
            ggml_row_size(q->type, n_embd_head_k), ggml_row_size(q->type, n_embd_head_k) * n_head_l, 0);
    ggml_tensor * q_pe = ggml_view_3d(ctx0, q, n_embd_head_qk_rope, n_head_l, n_tokens,
            ggml_row_size(q->type, n_embd_head_k), ggml_row_size(q->type, n_embd_head_k) * n_head_l,
            ggml_row_size(q->type, n_embd_head_qk_nope));

    ggml_tensor * kv_cmpr = ggml_view_2d(ctx0, kv_cmpr_pe, kv_lora_rank, n_tokens,
            ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_embd_head_qk_rope), 0);
    ggml_tensor * k_pe = ggml_view_3d(ctx0, kv_cmpr_pe, n_embd_head_qk_rope, 1, n_tokens,
            ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_embd_head_qk_rope),
            ggml_row_size(kv_cmpr_pe->type, kv_lora_rank + n_embd_head_qk_rope),
            ggml_row_size(kv_cmpr_pe->type, kv_lora_rank));

    if (hparams.use_mrope()) {
        int sections[GGML_MROPE_SECTIONS];
        std::copy(hparams.rope_sections.begin(), hparams.rope_sections.end(), sections);
        q_pe = ggml_rope_multi(ctx0, hy_v4_flash_rope_to_neox(ctx0, q_pe), inp_pos, nullptr,
                n_embd_head_qk_rope, sections, rope_type, n_ctx_orig,
                freq_base_l, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
        cb(q_pe, "q_pe", il);
        k_pe = ggml_rope_multi(ctx0, hy_v4_flash_rope_to_neox(ctx0, k_pe), inp_pos, nullptr,
                n_embd_head_qk_rope, sections, rope_type, n_ctx_orig,
                freq_base_l, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
        cb(k_pe, "k_pe", il);
    } else {
        q_pe = ggml_rope_ext(ctx0, ggml_cont(ctx0, q_pe), inp_pos, nullptr,
                n_embd_head_qk_rope, rope_type, n_ctx_orig,
                freq_base_l, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
        cb(q_pe, "q_pe", il);
        k_pe = ggml_rope_ext(ctx0, ggml_cont(ctx0, k_pe), inp_pos, nullptr,
                n_embd_head_qk_rope, rope_type, n_ctx_orig,
                freq_base_l, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow);
        cb(k_pe, "k_pe", il);
    }

    kv_cmpr = build_norm(kv_cmpr, layer.attn_kv_a_norm, nullptr, LLM_NORM_RMS, il);
    cb(kv_cmpr, "kv_cmpr", il);

    q_nope = ggml_permute(ctx0, q_nope, 0, 2, 1, 3);
    ggml_tensor * q_nope_absorbed = ggml_mul_mat(ctx0, layer.wk_b, q_nope);
    q_nope_absorbed = ggml_permute(ctx0, q_nope_absorbed, 0, 2, 1, 3);

    ggml_tensor * Qcur = ggml_concat(ctx0, q_nope_absorbed, q_pe, 0);

    kv_cmpr = ggml_reshape_3d(ctx0, kv_cmpr, kv_lora_rank, 1, n_tokens);
    ggml_tensor * Kcur = ggml_concat(ctx0, kv_cmpr, k_pe, 0);
    ggml_tensor * Vcur = kv_cmpr;

    ggml_tensor * attn;

    if (hparams.is_swa(il)) {
        attn = build_attn(inp_attn->get_swa(),
                nullptr, nullptr, nullptr,
                Qcur, Kcur, Vcur, nullptr, layer.attn_sinks, layer.wv_b, kq_scale, il);
    } else {
        auto * inp_dsa = inp_attn->get_dsa();
        const auto * mctx_mla = inp_dsa->mctx->get_mla();

        ggml_build_forward_expand(gf, Qcur);
        ggml_build_forward_expand(gf, Vcur);
        ggml_build_forward_expand(gf, Kcur);
        ggml_build_forward_expand(gf, mctx_mla->cpy_k(ctx0, Kcur, inp_dsa->get_k_idxs_mla(), il));

        ggml_tensor * sel = build_pool_select(ik_raw, iq_raw, weights_raw, inp_pos, freq_base_l, layer,
                inp_attn, inp_pool, inp_dsa->get_kq_mask_mla(), il);

        const int64_t n_sel = hparams.indexer_top_k;

        ggml_tensor * k = mctx_mla->get_k(ctx0, il);
        ggml_tensor * v = ggml_view_4d(ctx0, k, kv_lora_rank, k->ne[1], k->ne[2], k->ne[3], k->nb[1], k->nb[2], k->nb[3], 0);

        attn = build_attn_mha(Qcur, k, v, nullptr, sel, layer.attn_sinks, layer.wv_b, n_sel, kq_scale, il);
    }
    cb(attn, "attn_kqv", il);

    ggml_tensor * gate = ggml_sigmoid(ctx0, gate_raw);
    attn = ggml_mul(ctx0, attn, gate);
    cb(attn, "attn_gated", il);

    ggml_tensor * out = build_lora_mm(layer.wo, attn);
    if (out->ne[1] > 0) {
        out = llama_tp_wrap(ctx0, out, out->ne[1]);
    }
    out = build_norm(out, layer.attn_post_norm, nullptr, LLM_NORM_RMS, il);
    cb(out, "attn_out", il);

    return out;
}

ggml_tensor * llama_model_hy_v4_flash::graph::build_latent_moe(
        const llama_model & model,
        ggml_tensor * cur,
        int il) {
    const auto & layer = model.layers[il];

    // Emit latent down-projection BEFORE router logits so logits -> sigmoid -> bias -> topk -> up_exps
    // are strictly adjacent for k_moe_hosted_enter fusion.
    ggml_tensor * routed_in = layer.ffn_routed_down
        ? build_lora_mm(layer.ffn_routed_down, cur)
        : cur;

    ggml_tensor * logits = build_lora_mm(layer.ffn_gate_inp, cur);
    cb(logits, "ffn_moe_logits", il);

    if (layer.ffn_routed_down && n_tokens <= 64) {
        ggml_build_forward_expand(gf, routed_in);
    }

    // Build shared expert before build_moe_ffn and interleave it between routed down_exps and merge
    // during hosted decode/verify so the GPU executes shared FFN while the CPU resolves any MoE cache misses.
    ggml_tensor * shexp = build_ffn(cur,
            layer.ffn_up_shexp,   NULL, NULL,
            layer.ffn_gate_shexp, NULL, NULL,
            layer.ffn_down_shexp, NULL, NULL,
            NULL, LLM_FFN_SILU, LLM_FFN_PAR, il);
    cb(shexp, "ffn_shexp", il);

    static const bool interleave_on = !getenv("LLAMA_HY4_SHEXP_INTERLEAVE") ||
            atoi(getenv("LLAMA_HY4_SHEXP_INTERLEAVE")) != 0;
    const bool use_interleave = interleave_on && n_tokens <= 64 &&
            cparams.moe_cache_mode != LLAMA_MOE_CACHE_MODE_OFF;

    moe_interleave = use_interleave ? shexp : nullptr;
    ggml_tensor * moe_out = build_moe_ffn(routed_in,
            layer.ffn_gate_inp,
            layer.ffn_up_exps,
            layer.ffn_gate_exps,
            layer.ffn_down_exps,
            layer.ffn_exp_probs_b,
            n_expert, n_expert_used,
            LLM_FFN_SILU, hparams.expert_weights_norm,
            hparams.expert_weights_scale,
            (llama_expert_gating_func_type) hparams.expert_gating_func,
            il,
            logits);
    moe_interleave = nullptr;
    cb(moe_out, "ffn_moe_out", il);

    if (layer.ffn_routed_up) {
        moe_out = build_lora_mm(layer.ffn_routed_up, moe_out);
        cb(moe_out, "ffn_moe_up", il);
    }

    // Under LLAMA_TP=1: if expert-split is active, both moe_out (via linear ffn_routed_up) and shexp are partial sums
    // so ONE llama_tp_wrap sums both across ranks. If expert-split is off, only shexp is partial.
    if (llama_tp_get_rank() >= 0) {
        if (llama_tp_expert_split_on()) {
            ggml_tensor * sum = ggml_add(ctx0, moe_out, shexp);
            return llama_tp_wrap(ctx0, sum, sum->ne[1]);
        } else {
            shexp = llama_tp_wrap(ctx0, shexp, shexp->ne[1]);
            return ggml_add(ctx0, moe_out, shexp);
        }
    }

    return ggml_add(ctx0, moe_out, shexp);
}

llama_model_hy_v4_flash::graph::graph(const llama_model & model, const llm_graph_params & params) :
    llm_graph_context(params) {
    const int64_t hc = hparams.dsv4_hc_mult;

    ggml_tensor * cur;

    ggml_tensor * inp_pos = build_inp_pos();
    if (hparams.use_mrope()) {
        inp_pos = hy_v4_flash_pos(ctx0, inp_pos, n_tokens);
    }

    llm_graph_input_attn_k_dsa_iswa * inp_attn = build_attn_inp_k_dsa_iswa();

    llm_graph_input_pool * inp_pool = build_inp_pool(inp_attn);

    ggml_tensor * inp_out_ids = build_inp_out_ids();
    inp_pool->out_ids = inp_out_ids;

    auto inp_eng = std::make_unique<llm_graph_input_hy_v4_flash>(
            static_cast<const llama_model_hy_v4_flash &>(model), inp_attn->get_dsa()->mctx->get_mla());
    std::vector<ggml_tensor *> engram_rows;
    std::vector<ggml_tensor *> engram_valid;
    for (int il = 0; ubatch.token && hparams.ple_n_heads > 0 && il < n_layer; ++il) {
        if (!hparams.is_ple(il)) {
            continue;
        }
        const int64_t n_cols = hparams.ple_n_heads;

        ggml_tensor * ids = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_cols*n_tokens);
        ggml_set_input(ids);
        ggml_set_name(ids, ("engram_ids-" + std::to_string(il)).c_str());
        inp_eng->engram_ids.push_back(ids);

        ggml_tensor * valid = ggml_new_tensor_1d(ctx0, GGML_TYPE_F32, n_cols*n_tokens);
        ggml_set_input(valid);
        ggml_set_name(valid, ("engram_valid-" + std::to_string(il)).c_str());
        inp_eng->engram_valid.push_back(valid);
        engram_valid.push_back(valid);

        ggml_tensor * rows = ggml_get_rows(ctx0, model.per_layer_tok_embd, ids);
        rows = ggml_reshape_3d(ctx0, rows, hparams.ple_head_dim, n_cols, n_tokens);
        cb(rows, "engram_rows", il);
        ggml_build_forward_expand(gf, rows);
        engram_rows.push_back(rows);
    }
    res->add_input(std::move(inp_eng));

    ggml_tensor * inp = build_inp_embd(model.tok_embd);

    ggml_tensor * inpL = ggml_reshape_3d(ctx0, inp, n_embd, 1, n_tokens);
    inpL = ggml_repeat_4d(ctx0, inpL, n_embd, hc, n_tokens, 1);
    cb(inpL, "hc_init", -1);

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        const int e = static_cast<const llama_model_hy_v4_flash &>(model).engram_index(il);
        if (e >= 0 && !engram_rows.empty()) {
            inpL = build_engram(model, inpL, engram_rows[e], engram_valid[e], il);
            cb(inpL, "engram_out", il);
        }

        ggml_tensor * residual = inpL;
        hc_pre attn_hc = build_hc_pre(inpL, layer.hc_attn_fn, layer.hc_attn_scale, layer.hc_attn_base, il);
        cur = build_norm(attn_hc.cur, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);

        cur = build_attention(model, inp_attn, inp_pool, cur, inp_pos, il);

        inpL = build_hc_post(cur, residual, attn_hc.post, il);
        cb(inpL, "hc_attn_out", il);

        residual = inpL;
        hc_pre ffn_hc = build_hc_pre(inpL, layer.hc_ffn_fn, layer.hc_ffn_scale, layer.hc_ffn_base, il);
        cur = build_norm(ffn_hc.cur, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        if ((uint32_t) il < hparams.n_layer_dense_lead) {
            cur = build_ffn(cur,
                    layer.ffn_up,   NULL, NULL,
                    layer.ffn_gate, NULL, NULL,
                    layer.ffn_down, NULL, NULL,
                    NULL, LLM_FFN_SILU, LLM_FFN_PAR, il);
            if (cur->ne[1] > 0) {
                cur = llama_tp_wrap(ctx0, cur, cur->ne[1]);
            }
        } else {
            cur = build_latent_moe(model, cur, il);
        }

        cur = build_norm(cur, layer.ffn_post_norm, nullptr, LLM_NORM_RMS, il);
        cb(cur, "ffn_out", il);

        inpL = build_hc_post(cur, residual, ffn_hc.post, il);
        inpL = build_cvec(inpL, il);
        cb(inpL, "l_out", il);
    }

    if (crop_before_nextn(inp_out_ids)) {
        ggml_tensor * flat = ggml_reshape_2d(ctx0, inpL, n_embd * hc, n_tokens);
        flat = ggml_get_rows(ctx0, flat, inp_out_ids);
        inpL = ggml_reshape_3d(ctx0, flat, n_embd, hc, n_outputs);
    }

    // TP rank 1: rank 0 owns the head and logits unless vocab-split is active (rank 1 computes upper half)
    const bool tp_rank1_vsplit = llama_tp_get_rank() == 1 && n_outputs > 0 &&
        model.output != nullptr && model.output->ne[1] * 2 == (int64_t) model.vocab.n_tokens();
    if (llama_tp_get_rank() == 1 && !tp_rank1_vsplit) {
        ggml_build_forward_expand(gf, inpL);
        return;
    }

    cur = build_hc_head(inpL, model.hc_head_fn, model.hc_head_scale, model.hc_head_base);
    cb(cur, "hc_head", -1);

    cur = build_norm(cur, model.output_norm, nullptr, LLM_NORM_RMS, -1);

    cb(cur, "h_nextn", -1);
    res->t_h_nextn = cur;

    if (crop_after_nextn(inp_out_ids)) {
        cur = ggml_get_rows(ctx0, cur, inp_out_ids);
    }
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}
