#!/usr/bin/env python3
"""Convert Tencent Hy4.1-flash bundled DFly2.1 safetensors shard to Valinor GGUF.

Splits each layer's fused `kv_b_proj` [14336, 512] into pre-transposed per-head
`blk.{i}.attn_k_b.weight` (32, 512, 192) and `blk.{i}.attn_v_b.weight` (32, 256, 512)
so llama-quantize quantizes them cleanly with zero F32 load-time expansion.
Copies tokenizer metadata verbatim from a target Hy4.1-flash GGUF to guarantee exact
vocabulary parity (including mask_token_id=120009).
"""

import argparse
import json
import os
import struct
import sys
from pathlib import Path

import numpy as np

# Use repo gguf-py
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "gguf-py"))
import gguf  # noqa: E402


def load_safetensors_raw(path: Path):
    """Read safetensors header and return (header_dict, data_offset, file_obj)."""
    f = open(path, "rb")
    hdr_len = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(hdr_len).decode("utf-8"))
    data_offset = 8 + hdr_len
    return hdr, data_offset, f


def read_tensor_bf16_as_u16(f, data_offset: int, info: dict) -> np.ndarray:
    dtype = info["dtype"]
    shape = tuple(info["shape"])
    off0, off1 = info["data_offsets"]
    f.seek(data_offset + off0)
    raw = f.read(off1 - off0)
    if dtype == "BF16":
        return np.frombuffer(raw, dtype=np.uint16).reshape(shape).copy()
    if dtype == "F32":
        arr = np.frombuffer(raw, dtype=np.float32).reshape(shape)
        u32 = arr.view(np.uint32)
        return (u32 >> 16).astype(np.uint16).copy()
    if dtype == "F16":
        arr = np.frombuffer(raw, dtype=np.float16).reshape(shape).astype(np.float32)
        u32 = arr.view(np.uint32)
        return (u32 >> 16).astype(np.uint16).copy()
    raise ValueError(f"Unsupported safetensors dtype {dtype}")


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def add_bf16_tensor(writer: gguf.GGUFWriter, name: str, u16: np.ndarray):
    # gguf-py writes GGMLQuantizationType.BF16 from uint16 view directly
    writer.add_tensor(
        name,
        u16,
        raw_shape=u16.shape,
        raw_dtype=gguf.GGMLQuantizationType.BF16,
    )


def add_f32_tensor(writer: gguf.GGUFWriter, name: str, arr: np.ndarray):
    arr32 = np.ascontiguousarray(arr, dtype=np.float32)
    writer.add_tensor(name, arr32, raw_dtype=gguf.GGMLQuantizationType.F32)


def copy_tokenizer_from_gguf(writer: gguf.GGUFWriter, target_gguf: Path, mask_token_id: int):
    reader = gguf.GGUFReader(str(target_gguf))
    copied = []
    has_mask = False
    for key, field in reader.fields.items():
        if not key.startswith("tokenizer."):
            continue
        if key == "tokenizer.ggml.mask_token_id":
            has_mask = True
        vtype = field.types[0]
        if vtype == gguf.GGUFValueType.ARRAY:
            elem_type = field.types[1]
            if elem_type == gguf.GGUFValueType.STRING:
                vals = [bytes(field.parts[idx]).decode("utf-8") for idx in field.data]
                writer.add_array(key, vals)
            else:
                vals = [field.parts[idx].tolist()[0] for idx in field.data]
                writer.add_array(key, vals)
        elif vtype == gguf.GGUFValueType.STRING:
            val = bytes(field.parts[field.data[0]]).decode("utf-8")
            writer.add_string(key, val)
        elif vtype == gguf.GGUFValueType.UINT32:
            writer.add_uint32(key, int(field.parts[field.data[0]][0]))
        elif vtype == gguf.GGUFValueType.INT32:
            writer.add_int32(key, int(field.parts[field.data[0]][0]))
        elif vtype == gguf.GGUFValueType.BOOL:
            writer.add_bool(key, bool(field.parts[field.data[0]][0]))
        elif vtype == gguf.GGUFValueType.FLOAT32:
            writer.add_float32(key, float(field.parts[field.data[0]][0]))
        else:
            print(f"[warn] skipping unsupported tokenizer key {key} ({vtype})")
            continue
        copied.append(key)
    if not has_mask:
        writer.add_uint32("tokenizer.ggml.mask_token_id", int(mask_token_id))
        copied.append("tokenizer.ggml.mask_token_id (injected)")
    print(f"Copied {len(copied)} tokenizer keys from {target_gguf.name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-dir", type=Path, required=True, help="Directory with config.json and model-00132-of-00132.safetensors")
    ap.add_argument("--target-gguf", type=Path, required=True, help="Target Hy4.1-flash GGUF (shard 1) to copy tokenizer metadata from")
    ap.add_argument("--out", type=Path, required=True, help="Output BF16 DFly2.1 GGUF path")
    ap.add_argument("--shard", type=str, default="model-00132-of-00132.safetensors")
    args = ap.parse_args()

    cfg = json.loads((args.hf_dir / "config.json").read_text(encoding="utf-8"))
    tcfg = cfg.get("text_config", cfg)

    def dkey(name, default=None):
        full = f"dfly_{name}"
        if full in cfg:
            return cfg[full]
        return tcfg.get(full, default)

    n_layer = int(dkey("num_hidden_layers"))
    block_size = int(dkey("block_size"))
    mask_token_id = int(dkey("mask_token_id"))
    target_kv_layers = [int(x) for x in dkey("target_kv_layers")]
    target_idx_layers = [int(x) for x in dkey("target_index_layer")]
    sample_from_anchor = bool(dkey("sample_from_anchor", True))
    attn_causal = bool(dkey("attn_causal", True))
    has_conf = bool(dkey("enable_confidence_head", True))
    mtp_fusion = str(dkey("mtp_fusion", "fuse012"))
    rms_eps = float(dkey("rms_norm_eps", tcfg.get("rms_norm_eps", 1e-5)))
    lc_rank = int(dkey("logit_correction_rank", 128))
    lc_inter = int(dkey("logit_correction_intermediate_size", tcfg["hidden_size"]))
    lc_slots = int(dkey("logit_correction_num_slots", block_size - 1))

    n_embd = int(tcfg["hidden_size"])
    n_head = int(tcfg["num_attention_heads"])
    q_lora = int(tcfg["q_lora_rank"])
    kv_lora = int(tcfg["kv_lora_rank"])
    qk_nope = int(tcfg["qk_nope_head_dim"])
    qk_rope = int(tcfg["qk_rope_head_dim"])
    v_dim = int(tcfg["v_head_dim"])
    n_ctx = int(tcfg.get("max_position_embeddings", 1048576))
    index_topk = int(tcfg.get("index_topk", 2048))
    rope_base = float(
        tcfg.get("rope_parameters", {})
        .get("deepseek_sparse_attention", {})
        .get("rope_theta", 10000000.0)
    )

    shard_path = args.hf_dir / args.shard
    hdr, data_offset, f = load_safetensors_raw(shard_path)

    # Infer dense FFN intermediate size from layer 0 gate_proj
    n_ff = int(hdr["model.dfly_layers.0.mlp.gate_proj.weight"]["shape"][0])

    print(
        f"Converting Hy4.1-flash DFly2.1: layers={n_layer}, n_embd={n_embd}, n_ff={n_ff}, "
        f"n_head={n_head}, block_size={block_size}, target_kv={target_kv_layers}, "
        f"fusion={mtp_fusion}, lc_rank={lc_rank}, conf={has_conf}"
    )

    arch = "dflash"
    writer = gguf.GGUFWriter(str(args.out), arch=arch)
    writer.add_name("Hy4.1-flash-DFly2.1")
    writer.add_file_type(gguf.LlamaFileType.MOSTLY_BF16)
    writer.add_quantization_version(gguf.GGML_QUANT_VERSION)

    writer.add_string(f"{arch}.kind", "dfly2")
    writer.add_uint32(f"{arch}.block_count", n_layer)
    writer.add_uint32(f"{arch}.context_length", n_ctx)
    writer.add_uint32(f"{arch}.embedding_length", n_embd)
    writer.add_uint32(f"{arch}.feed_forward_length", n_ff)
    writer.add_uint32(f"{arch}.attention.head_count", n_head)
    writer.add_uint32(f"{arch}.attention.head_count_kv", 1)
    writer.add_uint32(f"{arch}.attention.key_length", qk_nope + qk_rope)
    writer.add_uint32(f"{arch}.attention.value_length", v_dim)
    writer.add_uint32(f"{arch}.attention.key_length_mla", qk_nope + qk_rope)
    writer.add_uint32(f"{arch}.attention.value_length_mla", v_dim)
    writer.add_uint32(f"{arch}.attention.q_lora_rank", q_lora)
    writer.add_uint32(f"{arch}.attention.kv_lora_rank", kv_lora)
    writer.add_float32(f"{arch}.attention.layer_norm_rms_epsilon", rms_eps)
    writer.add_bool(f"{arch}.attention.causal", attn_causal)
    writer.add_uint32(f"{arch}.attention.indexer.top_k", index_topk)
    writer.add_uint32(f"{arch}.rope.dimension_count", qk_rope)
    writer.add_float32(f"{arch}.rope.freq_base", rope_base)
    writer.add_uint32(f"{arch}.block_size", block_size)
    writer.add_array(f"{arch}.target_kv_layers", [int(x) for x in target_kv_layers])
    writer.add_array(f"{arch}.target_index_layers", [int(x) for x in target_idx_layers])
    writer.add_bool(f"{arch}.sample_from_anchor", sample_from_anchor)
    writer.add_bool(f"{arch}.has_confidence_head", has_conf)
    writer.add_string(f"{arch}.mtp_fusion", mtp_fusion)
    writer.add_uint32(f"{arch}.logit_correction.rank", lc_rank)
    writer.add_uint32(f"{arch}.logit_correction.intermediate_size", lc_inter)
    writer.add_uint32(f"{arch}.logit_correction.num_slots", lc_slots)

    copy_tokenizer_from_gguf(writer, args.target_gguf, mask_token_id)

    def get_u16(src_name: str) -> np.ndarray:
        return read_tensor_bf16_as_u16(f, data_offset, hdr[src_name])

    def get_f32(src_name: str) -> np.ndarray:
        return bf16_u16_to_f32(get_u16(src_name))

    # Global tensors (norms/gates/conf in F32; 2D linears in BF16)
    add_f32_tensor(writer, "output_norm.weight", get_f32("model.dfly_layers.final_norm.weight"))

    add_f32_tensor(writer, "fusion.enorm.weight", get_f32("model.dfly_layers.mtp_fusion.enorm.weight"))
    add_f32_tensor(writer, "fusion.hnorm.weight", get_f32("model.dfly_layers.mtp_fusion.hnorm.weight"))
    add_bf16_tensor(writer, "fusion.eh_proj.weight", get_u16("model.dfly_layers.mtp_fusion.eh_proj.weight"))
    add_f32_tensor(writer, "fusion.gate.weight", get_f32("model.dfly_layers.mtp_fusion.gate"))
    if mtp_fusion == "fuse012":
        add_f32_tensor(writer, "fusion.gate1.weight", get_f32("model.dfly_layers.mtp_fusion.gate1"))
        add_f32_tensor(writer, "fusion.gate2.weight", get_f32("model.dfly_layers.mtp_fusion.gate2"))

    # Low-rank logit correction
    add_f32_tensor(writer, "lc.hidden_norm.weight", get_f32("model.dfly_layers.logit_correction.hidden_norm.weight"))
    add_f32_tensor(writer, "lc.embed_norm.weight", get_f32("model.dfly_layers.logit_correction.embed_norm.weight"))
    add_bf16_tensor(writer, "lc.ffn_gate.weight", get_u16("model.dfly_layers.logit_correction.gate_proj.weight"))
    add_bf16_tensor(writer, "lc.ffn_up.weight", get_u16("model.dfly_layers.logit_correction.up_proj.weight"))
    add_bf16_tensor(writer, "lc.ffn_down.weight", get_u16("model.dfly_layers.logit_correction.down_proj.weight"))
    add_bf16_tensor(writer, "lc.out_proj.weight", get_u16("model.dfly_layers.logit_correction.out_proj.weight"))
    if "model.dfly_layers.logit_correction.slot_scale" in hdr:
        add_f32_tensor(writer, "lc.slot_scale.weight", get_f32("model.dfly_layers.logit_correction.slot_scale"))

    # Confidence head (keep F32)
    if has_conf:
        add_f32_tensor(writer, "dfly_conf.weight", get_f32("model.dfly_layers.confidence_head.proj.weight"))
        add_f32_tensor(writer, "dfly_conf.bias", get_f32("model.dfly_layers.confidence_head.proj.bias"))

    # Per-layer weights
    for i in range(n_layer):
        p = f"model.dfly_layers.{i}"
        add_f32_tensor(writer, f"blk.{i}.attn_norm.weight", get_f32(f"{p}.input_layernorm.weight"))
        add_bf16_tensor(writer, f"blk.{i}.attn_q_a.weight", get_u16(f"{p}.self_attn.q_a_proj.weight"))
        add_f32_tensor(writer, f"blk.{i}.attn_q_a_norm.weight", get_f32(f"{p}.self_attn.q_a_layernorm.weight"))
        add_bf16_tensor(writer, f"blk.{i}.attn_q_b.weight", get_u16(f"{p}.self_attn.q_b_proj.weight"))
        add_bf16_tensor(writer, f"blk.{i}.attn_kv_a_mqa.weight", get_u16(f"{p}.self_attn.kv_a_proj_with_mqa.weight"))
        add_f32_tensor(writer, f"blk.{i}.attn_kv_a_norm.weight", get_f32(f"{p}.self_attn.kv_a_layernorm.weight"))

        # Split kv_b_proj [n_head * (qk_nope + v_dim), kv_lora] into:
        #   attn_k_b.weight: numpy (n_head, kv_lora, qk_nope) -> GGML {qk_nope, kv_lora, n_head}
        #   attn_v_b.weight: numpy (n_head, v_dim, kv_lora)   -> GGML {kv_lora, v_dim, n_head}
        kv_b = get_u16(f"{p}.self_attn.kv_b_proj.weight").reshape(n_head, qk_nope + v_dim, kv_lora)
        k_b = np.ascontiguousarray(kv_b[:, :qk_nope, :].transpose(0, 2, 1))
        v_b = np.ascontiguousarray(kv_b[:, qk_nope:, :])
        add_bf16_tensor(writer, f"blk.{i}.attn_k_b.weight", k_b)
        add_bf16_tensor(writer, f"blk.{i}.attn_v_b.weight", v_b)

        add_f32_tensor(writer, f"blk.{i}.attn_sinks.weight", get_f32(f"{p}.self_attn.learnable_sink_param"))
        add_bf16_tensor(writer, f"blk.{i}.attn_gate.weight", get_u16(f"{p}.self_attn.linear_gate.weight"))
        add_bf16_tensor(writer, f"blk.{i}.attn_output.weight", get_u16(f"{p}.self_attn.o_proj.weight"))
        if f"{p}.self_attn.post_proj_norm.weight" in hdr:
            add_f32_tensor(writer, f"blk.{i}.post_attention_norm.weight", get_f32(f"{p}.self_attn.post_proj_norm.weight"))

        add_f32_tensor(writer, f"blk.{i}.ffn_norm.weight", get_f32(f"{p}.post_attention_layernorm.weight"))
        add_bf16_tensor(writer, f"blk.{i}.ffn_gate.weight", get_u16(f"{p}.mlp.gate_proj.weight"))
        add_bf16_tensor(writer, f"blk.{i}.ffn_up.weight", get_u16(f"{p}.mlp.up_proj.weight"))
        add_bf16_tensor(writer, f"blk.{i}.ffn_down.weight", get_u16(f"{p}.mlp.down_proj.weight"))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file(progress=False)
    writer.close()
    f.close()
    sz_mb = os.path.getsize(args.out) / (1024 * 1024)
    print(f"Wrote {args.out} ({sz_mb:.1f} MiB)")


if __name__ == "__main__":
    main()
