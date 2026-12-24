#include "models.h"

#include "llama-context.h"
#include "llama-impl.h"

#include <cmath>
#include <cstring>
#include <numeric>
#include <vector>

// Hy4.1-flash DFly2.1 bundled drafter:
// - 5 dense gated-MLA transformer layers (no MoE, no iHC) reading target sparse KV latents [25, 29, 33, 37, 41]
// - fuse012 MTP fusion into slots 0, 1, 2
// - causal block attention over [target_sparse_KV | draft_block_KV] with static aligned bucket capacities
//   and F16 masks so GGML graph reuse + HIP Graph capture stay 100% active across decode steps
// - sample_from_anchor=true (query_width=7 -> 7 draft tokens, verify_width=8)
// - ONE batched target lm_head projection + 7-step low-rank logit correction (rank=128) + confidence head

void llama_model_dflash::load_hparams_dfly2_hy4(llama_model_loader & ml) {
    auto & hp = hparams;
    std::vector<int32_t> index_layers;
    uint32_t n_kv = 0;
    uint32_t n_index = 0;
    ml.get_arr_n(LLM_KV_DFLASH_TARGET_KV_LAYERS, n_kv);
    ml.get_arr_n(LLM_KV_DFLASH_TARGET_INDEX_LAYERS, n_index);
    if (n_kv == 0 || n_kv != n_index || n_kv != hp.n_layer_all) {
        throw std::runtime_error(format("dfly2: target_kv_layers (%u), target_index_layers (%u), and block_count (%u) must match",
                n_kv, n_index, hp.n_layer_all));
    }
    ml.get_arr(LLM_KV_DFLASH_TARGET_KV_LAYERS, target_layer_ids);
    ml.get_arr(LLM_KV_DFLASH_TARGET_INDEX_LAYERS, index_layers);
    if (target_layer_ids != index_layers) {
        throw std::runtime_error("dfly2: target_kv_layers and target_index_layers must match");
    }
    if (hp.dflash_block_size < 2 || hp.dflash_block_size > 17) {
        throw std::runtime_error(format("dfly2: unsupported block_size %u", hp.dflash_block_size));
    }

    hp.dfly_attn_causal = true;
    ml.get_key(LLM_KV_ATTENTION_CAUSAL, hp.dfly_attn_causal, false);
    hp.dfly_sample_from_anchor = true;
    ml.get_key(LLM_KV_DFLASH_SAMPLE_FROM_ANCHOR, hp.dfly_sample_from_anchor, false);
    hp.dfly_has_confidence_head = false;
    ml.get_key(LLM_KV_DFLASH_HAS_CONFIDENCE_HEAD, hp.dfly_has_confidence_head, false);

    std::string mtp_fusion = "fuse012";
    ml.get_key(LLM_KV_DFLASH_MTP_FUSION, mtp_fusion, false);
    if (mtp_fusion == "fuse012") {
        hp.dfly_mtp_fuse012 = true;
    } else if (mtp_fusion == "slot0") {
        hp.dfly_mtp_fuse012 = false;
    } else {
        throw std::runtime_error("dfly2: unsupported mtp_fusion: " + mtp_fusion);
    }

    ml.get_key(LLM_KV_DFLASH_LC_RANK,  hp.dfly_lc_rank,  false);
    ml.get_key(LLM_KV_DFLASH_LC_INTER, hp.dfly_lc_inter, false);
    ml.get_key(LLM_KV_DFLASH_LC_SLOTS, hp.dfly_lc_slots, false);

    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,   hp.indexer_top_k);
    ml.get_key(LLM_KV_ATTENTION_KEY_LENGTH_MLA,  hp.n_embd_head_k_mla_impl);
    ml.get_key(LLM_KV_ATTENTION_VALUE_LENGTH_MLA, hp.n_embd_head_v_mla_impl);
    ml.get_key(LLM_KV_ATTENTION_Q_LORA_RANK,     hp.n_lora_q);
    ml.get_key(LLM_KV_ATTENTION_KV_LORA_RANK,    hp.n_lora_kv);

    if (hp.n_lora_q == 0 || hp.n_lora_kv == 0 ||
            hp.n_embd_head_k_mla() <= hp.n_rot() || hp.n_embd_head_v_mla() == 0 ||
            hp.indexer_top_k == 0) {
        throw std::runtime_error("dfly2: invalid MLA/indexer dimensions");
    }

    std::string layers_str;
    for (size_t i = 0; i < target_layer_ids.size(); ++i) {
        if (i > 0) { layers_str += ", "; }
        layers_str += std::to_string(target_layer_ids[i]);
    }
    LLAMA_LOG_INFO("%s: DFly2.1 layers=%u target_kv=[%s] block_size=%u sample_from_anchor=%d causal=%d fusion=%s lc_rank=%u conf=%d\n",
            __func__, hp.n_layer_all, layers_str.c_str(), hp.dflash_block_size,
            (int) hp.dfly_sample_from_anchor, (int) hp.dfly_attn_causal, mtp_fusion.c_str(),
            hp.dfly_lc_rank, (int) hp.dfly_has_confidence_head);
}

void llama_model_dflash::load_tensors_dfly2_hy4() {
    LLAMA_LOAD_LOCALS;

    if (vocab.token_mask() == LLAMA_TOKEN_NULL) {
        throw std::runtime_error("dfly2: GGUF vocabulary must define mask_token_id");
    }

    const int64_t q_lora_rank       = hparams.n_lora_q;
    const int64_t kv_lora_rank      = hparams.n_lora_kv;
    const int64_t n_embd_head_k_mla = hparams.n_embd_head_k_mla();
    const int64_t n_embd_head_v_mla = hparams.n_embd_head_v_mla();
    const int64_t qk_nope_head_dim  = n_embd_head_k_mla - n_rot;

    output_norm      = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM,      "weight"), {n_embd}, 0);
    dfly_mtp_enorm   = create_tensor(tn(LLM_TENSOR_DFLY_MTP_ENORM,   "weight"), {n_embd}, 0);
    dfly_mtp_hnorm   = create_tensor(tn(LLM_TENSOR_DFLY_MTP_HNORM,   "weight"), {n_embd}, 0);
    dfly_mtp_eh_proj = create_tensor(tn(LLM_TENSOR_DFLY_MTP_EH_PROJ, "weight"), {2 * n_embd, n_embd}, 0);
    dfly_mtp_gate    = create_tensor(tn(LLM_TENSOR_DFLY_MTP_GATE,    "weight"), {n_embd}, 0);
    if (hparams.dfly_mtp_fuse012) {
        dfly_mtp_gate1 = create_tensor(tn(LLM_TENSOR_DFLY_MTP_GATE1, "weight"), {n_embd}, 0);
        dfly_mtp_gate2 = create_tensor(tn(LLM_TENSOR_DFLY_MTP_GATE2, "weight"), {n_embd}, 0);
    }

    if (hparams.dfly_lc_rank > 0) {
        const int64_t lc_rank  = hparams.dfly_lc_rank;
        const int64_t lc_inter = hparams.dfly_lc_inter ? (int64_t) hparams.dfly_lc_inter : n_embd;
        const int64_t lc_slots = hparams.dfly_lc_slots ? (int64_t) hparams.dfly_lc_slots : (int64_t) (hparams.dflash_block_size - 1);

        dfly_lc_hnorm      = create_tensor(tn(LLM_TENSOR_DFLY_LC_HNORM,      "weight"), {n_embd}, 0);
        dfly_lc_enorm      = create_tensor(tn(LLM_TENSOR_DFLY_LC_ENORM,      "weight"), {n_embd}, 0);
        dfly_lc_gate       = create_tensor(tn(LLM_TENSOR_DFLY_LC_GATE,       "weight"), {2 * n_embd, lc_inter}, 0);
        dfly_lc_up         = create_tensor(tn(LLM_TENSOR_DFLY_LC_UP,         "weight"), {2 * n_embd, lc_inter}, 0);
        dfly_lc_down       = create_tensor(tn(LLM_TENSOR_DFLY_LC_DOWN,       "weight"), {lc_inter, lc_rank}, 0);
        dfly_lc_out        = create_tensor(tn(LLM_TENSOR_DFLY_LC_OUT,        "weight"), {lc_rank, n_vocab}, 0);
        dfly_lc_slot_scale = create_tensor(tn(LLM_TENSOR_DFLY_LC_SLOT_SCALE, "weight"), {lc_slots}, TENSOR_NOT_REQUIRED);
    }

    if (hparams.dfly_has_confidence_head) {
        const int64_t conf_in_lc = n_embd + hparams.dfly_lc_rank;
        dfly_conf_w = create_tensor(tn(LLM_TENSOR_DFLY_CONF, "weight"), {conf_in_lc, 1}, TENSOR_NOT_REQUIRED);
        if (!dfly_conf_w && hparams.dfly_lc_rank > 0) {
            dfly_conf_w = create_tensor(tn(LLM_TENSOR_DFLY_CONF, "weight"), {n_embd, 1}, 0);
        }
        dfly_conf_b = create_tensor(tn(LLM_TENSOR_DFLY_CONF, "bias"), {1}, TENSOR_NOT_REQUIRED);
    }

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];
        const int64_t n_head_l = hparams.n_head(i);
        const int64_t n_ff_l   = hparams.n_ff(i);

        layer.attn_norm      = create_tensor(tn(LLM_TENSOR_ATTN_NORM,      "weight", i), {n_embd}, 0);
        layer.wq_a           = create_tensor(tn(LLM_TENSOR_ATTN_Q_A,       "weight", i), {n_embd, q_lora_rank}, 0);
        layer.attn_q_a_norm  = create_tensor(tn(LLM_TENSOR_ATTN_Q_A_NORM,  "weight", i), {q_lora_rank}, 0);
        layer.wq_b           = create_tensor(tn(LLM_TENSOR_ATTN_Q_B,       "weight", i), {q_lora_rank, n_head_l * n_embd_head_k_mla}, 0);
        layer.wkv_a_mqa      = create_tensor(tn(LLM_TENSOR_ATTN_KV_A_MQA,  "weight", i), {n_embd, kv_lora_rank + n_rot}, 0);
        layer.attn_kv_a_norm = create_tensor(tn(LLM_TENSOR_ATTN_KV_A_NORM, "weight", i), {kv_lora_rank}, 0);

        // Prefer pre-split quantized attn_k_b / attn_v_b; fall back to fused attn_kv_b split on load
        layer.wk_b = create_tensor(tn(LLM_TENSOR_ATTN_K_B, "weight", i), {qk_nope_head_dim, kv_lora_rank, n_head_l}, TENSOR_NOT_REQUIRED);
        layer.wv_b = create_tensor(tn(LLM_TENSOR_ATTN_V_B, "weight", i), {kv_lora_rank, n_embd_head_v_mla, n_head_l}, TENSOR_NOT_REQUIRED);
        if (!layer.wk_b || !layer.wv_b) {
            layer.wkv_b = create_tensor(tn(LLM_TENSOR_DFLY_KV_B, "weight", i), {kv_lora_rank, n_head_l * (qk_nope_head_dim + n_embd_head_v_mla)}, 0);
        }

        layer.attn_sinks = create_tensor(tn(LLM_TENSOR_ATTN_SINKS, "weight", i), {n_head_l}, 0);
        if (layer.attn_sinks->type != GGML_TYPE_F32) {
            throw std::runtime_error(format("dfly2: attention sink %s must be F32", layer.attn_sinks->name));
        }

        layer.wqkv_gate      = create_tensor(tn(LLM_TENSOR_ATTN_GATE,      "weight", i), {n_embd, n_head_l * n_embd_head_v_mla}, 0);
        layer.wo             = create_tensor(tn(LLM_TENSOR_ATTN_OUT,       "weight", i), {n_head_l * n_embd_head_v_mla, n_embd}, 0);
        layer.attn_post_norm = create_tensor(tn(LLM_TENSOR_ATTN_POST_NORM, "weight", i), {n_embd}, TENSOR_NOT_REQUIRED);

        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, 0);
        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd, n_ff_l}, 0);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd, n_ff_l}, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {n_ff_l, n_embd}, 0);
    }
}

bool llama_model_dflash::load_tensors(llama_model_loader & ml) {
    if (!llama_model_base::load_tensors(ml)) {
        return false;
    }
    if (hparams.dfly_is_dfly2) {
        for (auto & layer : layers) {
            if (layer.wkv_b && (!layer.wk_b || !layer.wv_b)) {
                split_mla_kv_b(layer.wkv_b, layer.wk_b, layer.wv_b);
            }
        }
    }
    return true;
}

namespace {

// Live-pointer input updater for DFly2.1 graphs:
// Reuses the same compiled GGML graph (and HIP Graph capture!) across steps as long as
// (ctx_cap, n_draft, need_probs, k_tgt_storage) stay invariant.
struct dfly_hy4_live_input : public llm_graph_input_i {
    const llm_dfly_step_state * step = nullptr;
    int64_t ctx_cap     = 0;
    int64_t n_query     = 0;
    int32_t n_draft     = 0;
    bool    need_probs  = false;
    bool    attn_causal = true;
    std::vector<ggml_tensor *> k_tgt_storage;

    ggml_tensor * inp_h_prev = nullptr;
    std::vector<ggml_tensor *> inp_ctx_cells;
    std::vector<ggml_tensor *> inp_kq_mask;

    // Reusable host staging buffers (avoid per-step heap allocations)
    std::vector<int32_t>     buf_cells;
    std::vector<ggml_fp16_t> buf_mask;

    bool can_reuse(const llm_graph_params & params) override {
        const auto * s = params.dfly_step;
        if (!s) {
            return false;
        }
        if (s->ctx_cap != ctx_cap ||
                s->n_draft != n_draft ||
                s->need_probs != need_probs ||
                s->k_tgt_storage != k_tgt_storage) {
            return false;
        }
        step = s;
        return true;
    }

    void set_input(const llama_ubatch * /*ubatch*/) override {
        if (!step) {
            return;
        }
        if (inp_h_prev && step->h_prev) {
            ggml_backend_tensor_set(inp_h_prev, step->h_prev, 0, ggml_nbytes(inp_h_prev));
        }

        const int64_t total_kv = ctx_cap + n_query;
        const ggml_fp16_t fp16_zero = ggml_fp32_to_fp16(0.0f);
        const ggml_fp16_t fp16_ninf = ggml_fp32_to_fp16(-INFINITY);

        buf_cells.resize((size_t) ctx_cap);
        buf_mask.resize((size_t) (total_kv * n_query));

        for (size_t il = 0; il < inp_ctx_cells.size(); ++il) {
            const auto & cells = step->ctx_cells[il];
            const int64_t n_valid = std::min<int64_t>((int64_t) cells.size(), ctx_cap);
            const int32_t pad_cell = n_valid > 0 ? cells[0] : 0;

            for (int64_t k = 0; k < n_valid; ++k) {
                buf_cells[(size_t) k] = cells[(size_t) k];
            }
            for (int64_t k = n_valid; k < ctx_cap; ++k) {
                buf_cells[(size_t) k] = pad_cell;
            }
            ggml_backend_tensor_set(inp_ctx_cells[il], buf_cells.data(), 0, buf_cells.size() * sizeof(int32_t));

            for (int64_t q = 0; q < n_query; ++q) {
                ggml_fp16_t * row = buf_mask.data() + (size_t) (q * total_kv);
                for (int64_t k = 0; k < n_valid; ++k) {
                    row[k] = fp16_zero;
                }
                for (int64_t k = n_valid; k < ctx_cap; ++k) {
                    row[k] = fp16_ninf;
                }
                for (int64_t d = 0; d < n_query; ++d) {
                    row[ctx_cap + d] = (!attn_causal || d <= q) ? fp16_zero : fp16_ninf;
                }
            }
            ggml_backend_tensor_set(inp_kq_mask[il], buf_mask.data(), 0, buf_mask.size() * sizeof(ggml_fp16_t));
        }
    }
};

} // namespace

llama_model_dflash::graph_dfly2_hy4::graph_dfly2_hy4(const llama_model_dflash & model, const llm_graph_params & params) :
    llm_graph_context(params) {

    GGML_ASSERT(cparams.ctx_other != nullptr && "DFly2 requires paired target context");
    const auto & tgt_ctx     = *cparams.ctx_other;
    const auto & tgt_model   = tgt_ctx.get_model();
    const auto & tgt_cparams = tgt_ctx.get_cparams();
    const auto & tgt_hp      = tgt_model.hparams;

    const auto * dfly_step = params.dfly_step;
    const bool   is_reserve = (dfly_step == nullptr);

    const int64_t kv_lora_rank        = hparams.n_lora_kv;
    const int64_t n_embd_head_k_mla   = hparams.n_embd_head_k_mla();
    const int64_t n_embd_head_v_mla   = hparams.n_embd_head_v_mla();
    const int64_t n_embd_head_qk_nope = n_embd_head_k_mla - n_rot;
    const int64_t k_dim               = kv_lora_rank + n_rot;
    const float   kq_scale            = 1.0f / sqrtf((float) n_embd_head_k_mla);

    const int64_t n_query = n_tokens;
    const int32_t slot_offset = hparams.dfly_sample_from_anchor ? 0 : 1;
    const int32_t max_draft_slots = std::max<int32_t>(0, (int32_t) n_query - slot_offset);
    const int32_t n_draft = is_reserve
        ? max_draft_slots
        : std::min<int32_t>(dfly_step->n_draft, max_draft_slots);
    const bool need_probs = is_reserve || dfly_step->need_probs;

    const int64_t ctx_cap = is_reserve
        ? (GGML_PAD(std::min<int64_t>(hparams.indexer_top_k, n_ctx) + n_query, 256) - n_query)
        : dfly_step->ctx_cap;
    const int64_t total_kv = ctx_cap + n_query;

    ggml_tensor * tok_embd = model.tok_embd ? model.tok_embd : tgt_model.tok_embd;
    ggml_tensor * lm_head  = model.output   ? model.output   : tgt_model.output;
    GGML_ASSERT(tok_embd != nullptr && "DFly2 requires target token embeddings");
    GGML_ASSERT(lm_head  != nullptr && "DFly2 requires target output projection");
    if (lm_head->ne[1] != (int64_t) model.vocab.n_tokens()) {
        LLAMA_LOG_ERROR("%s: DFly2 cannot share vocab-split target output.weight (%lld != %lld); set LLAMA_TP_VOCAB_SPLIT=0\n",
                __func__, (long long) lm_head->ne[1], (long long) model.vocab.n_tokens());
        GGML_ABORT("DFly2 requires full unsplit target output.weight (set LLAMA_TP_VOCAB_SPLIT=0)");
    }

    const bool tgt_mrope = tgt_hp.use_mrope();
    const int  dfly_rope_type = tgt_mrope ? (int) LLAMA_ROPE_TYPE_NEOX : (int) tgt_hp.rope_type;

    auto live_inp = std::make_unique<dfly_hy4_live_input>();
    live_inp->step        = dfly_step;
    live_inp->ctx_cap     = ctx_cap;
    live_inp->n_query     = n_query;
    live_inp->n_draft     = n_draft;
    live_inp->need_probs  = need_probs;
    live_inp->attn_causal = hparams.dfly_attn_causal;
    if (dfly_step) {
        live_inp->k_tgt_storage = dfly_step->k_tgt_storage;
    }

    ggml_tensor * inp_tokens = build_inp_tokens();
    ggml_tensor * inp_pos    = ggml_view_1d(ctx0, build_inp_pos(), n_query, 0);

    auto rotate = [&](ggml_tensor * x, ggml_tensor * pos, int il) {
        const int tgt_il = model.target_layer_ids[il];
        const float fb   = tgt_model.get_rope_freq_base(tgt_cparams, tgt_il);
        const float fs   = tgt_model.get_rope_freq_scale(tgt_cparams, tgt_il);
        x = tgt_mrope ? hy_v4_flash_rope_to_neox(ctx0, x) : ggml_cont(ctx0, x);
        return ggml_rope_ext(ctx0, x, pos, nullptr, n_rot, dfly_rope_type, n_ctx_orig,
                fb, fs, ext_factor, attn_factor, beta_fast, beta_slow);
    };

    ggml_tensor * raw_emb    = ggml_get_rows(ctx0, tok_embd, inp_tokens); // [n_embd, n_query]
    ggml_tensor * anchor_emb = ggml_view_1d(ctx0, raw_emb, n_embd, 0);
    ggml_tensor * inpL       = raw_emb;
    cb(inpL, "dfly_inp_embd", -1);

    // MTP Fusion (fuse012: inject fused anchor + target post-norm hidden into slots 0, 1, 2)
    {
        ggml_tensor * inp_h_prev = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_embd, 1);
        ggml_set_input(inp_h_prev);
        live_inp->inp_h_prev = inp_h_prev;

        ggml_tensor * en    = build_norm(anchor_emb, model.dfly_mtp_enorm, nullptr, LLM_NORM_RMS, -1);
        ggml_tensor * hn    = build_norm(inp_h_prev, model.dfly_mtp_hnorm, nullptr, LLM_NORM_RMS, -1);
        ggml_tensor * cat   = ggml_concat(ctx0, ggml_reshape_2d(ctx0, en, n_embd, 1), hn, 0); // [2*n_embd, 1]
        ggml_tensor * fused = build_lora_mm(model.dfly_mtp_eh_proj, cat); // [n_embd, 1]

        ggml_tensor * delta = nullptr;
        if (hparams.dfly_mtp_fuse012 && model.dfly_mtp_gate1 && model.dfly_mtp_gate2 && n_query >= 3) {
            ggml_tensor * d0 = ggml_mul(ctx0, fused, model.dfly_mtp_gate);
            ggml_tensor * d1 = ggml_mul(ctx0, fused, model.dfly_mtp_gate1);
            ggml_tensor * d2 = ggml_mul(ctx0, fused, model.dfly_mtp_gate2);
            delta = ggml_concat(ctx0, ggml_concat(ctx0, d0, d1, 1), d2, 1); // [n_embd, 3]
            if (n_query > 3) {
                delta = ggml_pad_ext(ctx0, delta, 0, 0, 0, n_query - 3, 0, 0, 0, 0);
            }
        } else {
            delta = ggml_mul(ctx0, fused, model.dfly_mtp_gate);
            if (n_query > 1) {
                delta = ggml_pad_ext(ctx0, delta, 0, 0, 0, n_query - 1, 0, 0, 0, 0);
            }
        }
        inpL = ggml_add(ctx0, inpL, delta);
        cb(inpL, "dfly_mtp_fused", -1);
    }

    // 5 dense gated-MLA draft layers reading target sparse KV latents
    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];
        const int64_t n_head_l = hparams.n_head(il);

        ggml_tensor * u = build_norm(inpL, layer.attn_norm, nullptr, LLM_NORM_RMS, il);
        cb(u, "attn_norm", il);

        // Consecutive projections from `u` so multi-mat fusion reads `u` once
        ggml_tensor * qr_raw     = build_lora_mm(layer.wq_a, u);
        ggml_tensor * kv_cmpr_pe = build_lora_mm(layer.wkv_a_mqa, u);
        ggml_tensor * gate_raw   = build_lora_mm(layer.wqkv_gate, u);

        ggml_tensor * qr = build_norm(qr_raw, layer.attn_q_a_norm, nullptr, LLM_NORM_RMS, il);
        ggml_tensor * q  = build_lora_mm(layer.wq_b, qr);

        const size_t q_head_stride = ggml_row_size(q->type, n_embd_head_k_mla);
        ggml_tensor * q_nope = ggml_view_3d(ctx0, q, n_embd_head_qk_nope, n_head_l, n_query,
                q_head_stride, q_head_stride * n_head_l, 0);
        ggml_tensor * q_pe   = ggml_view_3d(ctx0, q, n_rot, n_head_l, n_query,
                q_head_stride, q_head_stride * n_head_l,
                ggml_row_size(q->type, n_embd_head_qk_nope));

        const size_t kv_stride = ggml_row_size(kv_cmpr_pe->type, k_dim);
        ggml_tensor * draft_kv_cmpr = ggml_view_2d(ctx0, kv_cmpr_pe, kv_lora_rank, n_query, kv_stride, 0);
        ggml_tensor * draft_k_pe    = ggml_view_3d(ctx0, kv_cmpr_pe, n_rot, 1, n_query,
                kv_stride, kv_stride, ggml_row_size(kv_cmpr_pe->type, kv_lora_rank));

        draft_kv_cmpr = build_norm(draft_kv_cmpr, layer.attn_kv_a_norm, nullptr, LLM_NORM_RMS, il);

        q_pe       = rotate(q_pe, inp_pos, il);
        draft_k_pe = rotate(draft_k_pe, inp_pos, il);

        ggml_tensor * q_nope_abs = ggml_mul_mat(ctx0, layer.wk_b, ggml_permute(ctx0, q_nope, 0, 2, 1, 3));
        q_nope_abs = ggml_permute(ctx0, q_nope_abs, 0, 2, 1, 3);
        ggml_tensor * Qcur = ggml_concat(ctx0, q_nope_abs, q_pe, 0); // [576, n_head, n_query]

        ggml_tensor * draft_k = ggml_concat(ctx0, draft_kv_cmpr,
                ggml_reshape_2d(ctx0, draft_k_pe, n_rot, n_query), 0); // [576, n_query]

        // Gather target layer's cached MLA latents (padded to static bucket `ctx_cap`)
        ggml_tensor * idx_t = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, ctx_cap);
        ggml_set_input(idx_t);
        live_inp->inp_ctx_cells.push_back(idx_t);

        ggml_tensor * mask_t = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, total_kv, n_query);
        ggml_set_input(mask_t);
        live_inp->inp_kq_mask.push_back(mask_t);

        ggml_tensor * ctx_k = nullptr;
        if (dfly_step) {
            ggml_tensor * storage = dfly_step->k_tgt_storage[il];
            GGML_ASSERT(storage && storage->ne[0] == k_dim);
            ctx_k = ggml_get_rows(ctx0, ggml_reshape_2d(ctx0, storage, k_dim, ggml_nrows(storage)), idx_t);
        } else {
            ctx_k = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, k_dim, ctx_cap);
        }

        // Cast combined keys to F16 once so AMD WMMA <576, 512> FlashAttention runs directly without extra casts
        ggml_tensor * keys   = ggml_cast(ctx0, ggml_concat(ctx0, ctx_k, draft_k, 1), GGML_TYPE_F16);
        keys                 = ggml_reshape_3d(ctx0, keys, k_dim, 1, total_kv);
        ggml_tensor * values = ggml_view_3d(ctx0, keys, kv_lora_rank, 1, total_kv, keys->nb[1], keys->nb[2], 0);
        ggml_tensor * kq_mask = ggml_reshape_4d(ctx0, mask_t, total_kv, n_query, 1, 1);

        ggml_tensor * kqv = build_attn_mha(Qcur, keys, values, nullptr, kq_mask,
                layer.attn_sinks, layer.wv_b, 0, kq_scale, il);

        ggml_tensor * gate = ggml_sigmoid(ctx0, gate_raw);
        kqv = ggml_mul(ctx0, kqv, gate);

        ggml_tensor * attn_out = build_lora_mm(layer.wo, kqv);
        if (layer.attn_post_norm) {
            attn_out = build_norm(attn_out, layer.attn_post_norm, nullptr, LLM_NORM_RMS, il);
        }
        cb(attn_out, "attn_out", il);

        inpL = ggml_add(ctx0, inpL, attn_out);

        // Dense SwiGLU MLP (no post-FFN norm, unclamped)
        ggml_tensor * ffn_in  = build_norm(inpL, layer.ffn_norm, nullptr, LLM_NORM_RMS, il);
        ggml_tensor * ffn_out = build_ffn(ffn_in,
                layer.ffn_up,   nullptr, nullptr,
                layer.ffn_gate, nullptr, nullptr,
                layer.ffn_down, nullptr, nullptr,
                nullptr, LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(ffn_out, "ffn_out", il);

        inpL = ggml_add(ctx0, inpL, ffn_out);
        cb(inpL, "l_out", il);
    }

    ggml_tensor * out_h = build_norm(inpL, model.output_norm, nullptr, LLM_NORM_RMS, -1);
    cb(out_h, "dfly_backbone_norm", -1);

    if (n_draft <= 0) {
        res->t_embd = out_h;
        ggml_build_forward_expand(gf, out_h);
        res->add_input(std::move(live_inp));
        return;
    }

    // Slice output hidden rows for the drafted slots [slot_offset .. slot_offset + n_draft)
    ggml_tensor * step_h = (slot_offset == 0 && n_draft == n_query)
        ? out_h
        : ggml_cont(ctx0, ggml_view_2d(ctx0, out_h, n_embd, n_draft, out_h->nb[1], (size_t) slot_offset * out_h->nb[1]));

    // ONE batched target LM-head projection for all n_draft slots
    ggml_tensor * base_logits = build_lora_mm(lm_head, step_h); // [n_vocab, n_draft]
    cb(base_logits, "dfly_base_logits", -1);

    const int64_t n_vocab = (int64_t) model.vocab.n_tokens();
    const bool has_lc = (model.dfly_lc_gate != nullptr && model.dfly_lc_out != nullptr);

    ggml_tensor * h_norm_all = has_lc
        ? build_norm(step_h, model.dfly_lc_hnorm, nullptr, LLM_NORM_RMS, -1)
        : nullptr;
    ggml_tensor * e_anchor_norm = has_lc
        ? build_norm(anchor_emb, model.dfly_lc_enorm, nullptr, LLM_NORM_RMS, -1)
        : nullptr;

    ggml_tensor * prev_tok = nullptr;

    for (int32_t step = 0; step < n_draft; ++step) {
        ggml_tensor * base_j = ggml_view_2d(ctx0, base_logits, n_vocab, 1,
                base_logits->nb[1], (size_t) step * base_logits->nb[1]);

        ggml_tensor * logits_j = base_j;
        ggml_tensor * lc_low   = nullptr;

        if (has_lc) {
            ggml_tensor * e_norm = (step == 0)
                ? e_anchor_norm
                : build_norm(ggml_get_rows(ctx0, tok_embd, prev_tok), model.dfly_lc_enorm, nullptr, LLM_NORM_RMS, -1);

            ggml_tensor * hn_j = ggml_view_2d(ctx0, h_norm_all, n_embd, 1,
                    h_norm_all->nb[1], (size_t) step * h_norm_all->nb[1]);

            ggml_tensor * c_in = ggml_concat(ctx0, hn_j, ggml_reshape_2d(ctx0, e_norm, n_embd, 1), 0); // [2*n_embd, 1]
            ggml_tensor * cg   = ggml_silu(ctx0, build_lora_mm(model.dfly_lc_gate, c_in));
            ggml_tensor * cu   = build_lora_mm(model.dfly_lc_up, c_in);
            lc_low = build_lora_mm(model.dfly_lc_down, ggml_mul(ctx0, cg, cu)); // [lc_rank, 1]

            if (model.dfly_lc_slot_scale) {
                ggml_tensor * ss = ggml_view_1d(ctx0, model.dfly_lc_slot_scale, 1,
                        (size_t) step * model.dfly_lc_slot_scale->nb[0]);
                lc_low = ggml_mul(ctx0, lc_low, ss);
            }

            ggml_tensor * delta = build_lora_mm(model.dfly_lc_out, lc_low); // [n_vocab, 1]
            logits_j = ggml_add(ctx0, base_j, delta);
        }

        ggml_tensor * logits_1d = ggml_reshape_1d(ctx0, logits_j, n_vocab);
        prev_tok = ggml_argmax(ctx0, logits_1d); // [1] I32
        res->t_dfly_tokens = res->t_dfly_tokens ? ggml_concat(ctx0, res->t_dfly_tokens, prev_tok, 0) : prev_tok;

        if (need_probs) {
            ggml_tensor * prob = nullptr;
            if (model.dfly_conf_w) {
                ggml_tensor * h_j = ggml_view_2d(ctx0, step_h, n_embd, 1,
                        step_h->nb[1], (size_t) step * step_h->nb[1]);
                ggml_tensor * conf_in = (lc_low && model.dfly_conf_w->ne[0] == n_embd + lc_low->ne[0])
                    ? ggml_concat(ctx0, h_j, lc_low, 0)
                    : h_j;
                ggml_tensor * conf = ggml_mul_mat(ctx0, model.dfly_conf_w, conf_in);
                if (model.dfly_conf_b) {
                    conf = ggml_add(ctx0, conf, model.dfly_conf_b);
                }
                prob = ggml_sigmoid(ctx0, ggml_reshape_1d(ctx0, conf, 1));
            } else {
                ggml_tensor * probs_2d = ggml_reshape_2d(ctx0, ggml_soft_max(ctx0, logits_1d), 1, n_vocab);
                prob = ggml_reshape_1d(ctx0, ggml_get_rows(ctx0, probs_2d, prev_tok), 1);
            }
            res->t_dfly_probs = res->t_dfly_probs ? ggml_concat(ctx0, res->t_dfly_probs, prob, 0) : prob;
        }
    }

    cb(res->t_dfly_tokens, "dfly_draft_toks", -1);
    ggml_set_output(res->t_dfly_tokens);
    ggml_build_forward_expand(gf, res->t_dfly_tokens);

    if (res->t_dfly_probs) {
        cb(res->t_dfly_probs, "dfly_draft_probs", -1);
        ggml_set_output(res->t_dfly_probs);
        ggml_build_forward_expand(gf, res->t_dfly_probs);
    }

    res->add_input(std::move(live_inp));
}
