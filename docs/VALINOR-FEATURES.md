# Valinor Features, Architecture & Manual Launch Guide

In most cases on Linux & Windows AMD GPUs, **Valinor Autopilot** configures everything automatically from a single `llama-server -m model.gguf [-md draft.gguf] [-mm mmproj.gguf]` command (see [VALINOR-AUTOPILOT.md](VALINOR-AUTOPILOT.md)).

This document covers the underlying Valinor features, environment variables, and manual launch recipes when you want to tune settings by hand or run with `--valinor-auto off`.

---

## 1. Full 2-GPU Tensor Parallel (`LLAMA_TP=1`)

Setting `LLAMA_TP=1` runs all model layers in lockstep across both GPUs for both prompt prefill and token generation:

- **Post-load weight slicing & VRAM compaction:** Attention heads (QSA, MLA, GQA, Q/K/V/O), GDN/GDP/Mamba-2 heads, shared experts, and the LM head (`output.weight`) are sliced across both cards after loading standard unmodified GGUF files. Weight buffers are compacted (`LLAMA_TP_COMPACT_VRAM=1`, default on), returning ~1.3 GiB/card straight to each GPU's MoE expert cache. Dense `muse-glimmer` pre-slices weights at load time for zero peak VRAM bloat.
- **Disjoint GPU MoE caches + zero RAM duplication:** Rank 1 shares Rank 0's host-backed routed experts and PLE table in place (`0` extra host RAM or disk I/O), while each GPU caches a disjoint subset of routed experts (balanced by `GGML_TP_EXPERT_PCT0`).
- **Fused cross-GPU exchange & Direct HIP P2P:** Custom `TP_ADD_PEER` allreduce kernels fuse directly into Hyper-Connection K1/K2, RMSNorm + Q8_1 (`GGML_TP_FUSE_RMS_NORM=1`), and NemoChonk `wres` (`GGML_TP_FUSE_WRES=1`) kernels. On Linux RDNA3/4 TP=2, Direct HIP BAR1 P2P (`GGML_TP_PREFILL_P2P=1`, plus `GGML_TP_DECODE_P2P=1` on non-125B models) cuts exchange latency further.
- **Exact vocab-split `vtopk` & on-device GPU sampler:** Each GPU computes half of `output.weight` and summarizes its top-128 logits + exact log-sum-exp on-device (`GGML_CUDA_VTOPK_FAST=1`, 2-stage split-row), paired with single-kernel on-device GPU Gumbel-Max sampling (`LLAMA_CUDA_GPU_SAMPLER=1`) to eliminate 200k+ float D2H copies (automatic CPU fallback whenever grammar/JSON-schema, penalties, logit biases, or `n_probs > 0` are active).

### Key Tensor-Parallel Options

- `LLAMA_TP=1` + `--device ROCm0` (or `CUDA0`): Enable 2-GPU TP (auto-enabled by Autopilot when 2 free compatible AMD GPUs are detected; set `LLAMA_TP=0` or `-sm layer` to opt out).
- `GGML_TP_FP16=1` *(default `1`)*: Exchange FP16 hidden partials across PCIe and enable fused `TP_ADD_PEER` decode kernels.
- `GGML_CUDA_MOE_SHEXP_STREAM=0` *(Autopilot default `0` across all GPUs/architectures)*: Legacy side-stream shared-expert overlap (`=5` + `GPU_MAX_HW_QUEUES=3`) is disabled by default because it regresses decode and risks HIP graph deadlocks on ROCm 10.2 + TP=2.
- `GGML_TP_EXPERT_PCT0`: Percentage of routed experts owned by GPU 0 (auto-computed by Autopilot — ~47–48 on symmetric pairs with a drafter, ~54 on mixed 7900 XTX + 7900 XT).
- `--moe-tail-skip R` (`0..9`, default `7` for `n_used ≤ 10`, auto `5` on 512-expert Qwen3.8, auto `0` on 16-active Hy4.1-flash): CLI flag for `GGML_CUDA_MOE_TAIL_SKIP`.
- `LLAMA_TP_VOCAB_SPLIT=0` / `LLAMA_TP_VOCAB_TOPK=0`: Disable vocab-split LM head (auto-disabled for `draft-dfly2` so DFly2.1 shares rank 0's `output.weight`) or on-device top-k summary.
- `LLAMA_TP_EXPERT_VRAM=1` *(default `0`)*: Opt into NemoChonk/Cascade-3 direct-VRAM expert upload instead of `moe-cache`.
- `LLAMA_TP_DRAFT=1` *(opt-in, default `0`)*: Also TP-split the MTP draft model across both GPUs.

---

## 2. Native GPU DFlash2, DFly2.1, DSpine & DSpine2 Speculative Decoding

Valinor includes native RDNA3/RDNA4 GPU engines for **DFlash2**, **DSpine**, **DSpine2**, and **DFly2.1** that load standard draft GGUF files directly — no sidecar packing required — while keeping stock `--spec-type draft-mtp` intact:

- **RDNA3/RDNA4 kernel suite:** Wave32 `Q8_0`, `Q4_0`, and planar `Q4_K` GEMMs (with transparent padded-512 row/col support for `N % 128 == 0` models like Cascade-3's `N = 2688`), FP16 KV ring, dynamic split-K attention, `BF16` selector codebooks, arbitrary draft vocabulary filtering (`--spec-draft-vocab`), in-graph GPU tap gather, shared target LM head (`-711 MiB` on 1× `Q4_K` Muse-Glimmer), and BFS-padded 15-node branching tree verification (`LLAMA_DFLASH_TREE=1`).
- **DFly2.1 (`draft-dfly2`):** Native latent-context drafter for **Tencent Hy4.1-flash** (`463 MiB` `Q4_0`, `scripts/convert_hy41_dfly21_to_gguf.py`), sharing rank 0's `output.weight` with learned confidence-head expected-tokens/ms adaptive draft length (`LLAMA_DFLY_ADAPT=1`, `LLAMA_DFLY_JOINT=1`, `LLAMA_DFLY_G`).
- **Full TP, multi-slot & RAM cache support:** Supports up to 32 concurrent slots (adaptive draft cap `LLAMA_SPEC_CONC_NMAX`), reads target LM head rows directly from GGUF shards when vocab split is active, and serializes active KV ring windows for `--cache-ram` park/restore.
- **Low VRAM footprint:** `463 MiB` (`DFly2.1-Q4_0` on Hy4.1-flash), `545 MiB` (`Q4_0` weights + `Q4_0` 131k head on Cascade-3), `565 MiB` (`Q8_0` + `en-fr.bin` on Qwen4), `794 MiB` (`Q4_0_Q8cb` + `Q4_0` 65k head on NemoChonk), `833 MiB` (`65k Q8_0` on Flash-Next), or `~1.55 GiB` (shared-head planar `Q4_K` on 1× Muse-Glimmer).

### Key Drafter Options

- `--spec-type draft-dflash` / `draft-dfly2` / `draft-dspine2` / `draft-mtp`: Select speculative decoder (auto-detected from `-md` by Autopilot).
- `--spec-draft-n-max N`: Draft-length ceiling (Autopilot sets `15` for single-slot WMMA Muse-Glimmer trees, `7` for Cascade-3 / Qwen4 causal / NemoChonk / Hy4.1-flash DFly2.1 / DSpine2, `6` for non-causal Qwen3.8 DFlash2, `4` for Qwen MTP, `2` for NemoChonk MTP).
- `--spec-draft-vocab <file>`: Cut the draft LM head to a frequency-ranked vocabulary list (e.g., `data/draft-vocab/en-fr.bin` or `nemochonk-en65k.bin`).
- `LLAMA_DFLASH_NT=1`: Non-temporal loads in RDNA3 `Q8_0` GEMMs.
- `LLAMA_DFLASH_WEIGHT_Q4=1` / `LLAMA_DFLASH_HEAD_Q4=1`: Quantize draft block/head weights to `Q4_0` to save VRAM.
- `LLAMA_DFLASH_CONF=0.20` / `LLAMA_DFLASH_FULL_WINDOW=4096`: NemoChonk DFlash2 confidence threshold and full-attention window.
- `LLAMA_DFLY_ADAPT=1` / `LLAMA_DFLY_G`: Adaptive expected-tokens/ms draft-length gating for Hy4.1-flash DFly2.1.
- `LLAMA_DFLASH_NATIVE=0`: Force the ggml DFlash2 fallback path.

---

## 3. Supported Models & Model-Specific Notes

### Tencent Hy4.1-flash (220B-A12B Latent MoE + Sparse MLA/SWA + Engram PLE + Vision)
- Full 1× and **2-GPU Tensor Parallel (`LLAMA_TP=1`)** support for [Xylolabs/Hy4.1-flash-GGUF](https://huggingface.co/Xylolabs/Hy4.1-flash-GGUF) (`general.architecture = "hy_v4_flash"`, plus `hy_v4` support) across all quantizations (`IQ2_XXS` through `Q8_0`/`BF16`; recommended `IQ2_M` `91.9 GB` = `46.0 GiB` MoE + `33.1 GiB` Engram PLE + `6.5 GiB` dense).
- **RDNA3/HIP fused kernel suite (`ggml/src/ggml-cuda/hy4-ops.{cuh,cu}`):** Fused Interleaved mRoPE (`hy4_interleaved_imrope`, `hy4_partial_imrope`), iHC multi-stream hyper-connections with direct `Q8_1` output, Engram PLE pre/post fusions, pooled Lightning Indexer (`hy4_kpool_rms_norm`), sparse top-k mask scatter, unary+`Q8_1`, AMD WMMA `<576, 512>` sparse MLA FlashAttention, and fused BAR1 P2P `TP_ADD_PEER + RMS_NORM + MUL + Q8_1`.
- **Unpacked clamped-SwiGLU ring prefill & AVX2 CPU miss path:** Reuses VRAM-resident `moe-cache` experts during prefill with 1-layer lookahead (`GGML_CUDA_MOE_RING_PREFILL=1024`, `GGML_CUDA_MOE_RING_LOOKAHEAD=1`, `GGML_CUDA_MOE_RING_PROMOTE=0`), fused AVX2 `gate+up+swiglu_clamp+q8_0` (`GGML_CPU_MOE_FUSED_GU=1`), and TP co-batched CPU miss execution (`GGML_CUDA_MOE_TP_MERGE_CPU=1`).
- **Bundled DFly2.1 Drafter & Vision:** Native **DFly2.1** (`Q4_0` `463 MiB`, adaptive `LLAMA_DFLY_ADAPT=1`) plus Vision `--mmproj` (`hy_v4` projector, auto-managed by `--mmproj-lazy-gpu`).

### Nemotron-Labs-Cascade-3-30B-A3B (Hybrid Mamba-2 + NoPE GQA + ReLU² MoE)
- Full 1× and **2-GPU Tensor Parallel (`LLAMA_TP=1`)** support for [Xylolabs/Nemotron-Labs-Cascade-3-30B-A3B-GGUF](https://huggingface.co/Xylolabs/Nemotron-Labs-Cascade-3-30B-A3B-GGUF) (`general.architecture = "nemotron_h_moe"`) across **all quant families** (`IQ3_XXS`, `Q2_0`, `Q3_M`, `IQ4_NL_M`, `Q4_K_M`, `Q5_0`/`Q5_1`, `Q6_K`, `Q8_0`, `BF16`).
- **4-node unclamped ReLU² MoE fast path & 128-expert fused router:** Extends Valinor's hosted `moe-cache`, fused `mmv_ungated_up_down`, and RDNA3/RDNA4 FP16 WMMA `moe-f16` streaming prefill to `nemotron_h_moe`'s 128-expert top-6 unclamped `relu(up)^2 -> down` FFN blocks.
- **RDNA3/RDNA4 Mamba-2 kernel suite:** HIP Mamba-2 SSD chunked matmul prefill with unbounded slab-streaming parallel prefix scan + Hybrid `K`-tail speculative rollback (`GGML_CUDA_SSM_SSD=1`), plus fused `conv+bias+SiLU` (`GGML_CUDA_SSM_CONV_BIAS_FUSE=1`), `dt+SSM_SCAN` (`GGML_CUDA_SSM_DT_FUSE=1`), and post-SSM SwiGLU + grouped RMSNorm + `Q8_1` (`GGML_CUDA_MAMBA2_POST_FUSE=1`).
- **Native GPU DFlash2 (`N = 2688` padded-512 GEMM):** Supports [leventct/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2](https://huggingface.co/leventct/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2) natively on GPU (`Q4_0` weights + `Q4_0` 131k head = `545 MiB` VRAM, multi-slot up to `S=8`).
- **Full Mamba-2 + NoPE GQA + MoE Tensor Parallel:** Slices all 23 Mamba-2 blocks, 6 NoPE GQA layers, shared experts, and vocab-split LM head with automatic `PRELOAD_ALL` 100% VRAM residency on 2× 20+ GiB GPUs and ultra-compact ~`362 MiB` KV+SSM at `262K` ctx (1×) / ~`181 MiB`/rank (TP=2).

### Muse-Glimmer-1.5-30B (Dense + Vision)
- Full 1× and **zero-bloat load-time 2-GPU Tensor Parallel (`LLAMA_TP=1`)** support for [unsloth/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) and [ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) across **all quant families**: `BF16` (`51.9 GB`), `Q8_0` (`27.6 GB`), `UD-Q6_K_XL` (`24.4 GB`), `UD-Q5_K_XL/L/M` (`17.9–20.3 GB`), `NVFP4` (`15.2 GB`), `Q4_K` / `UD-Q4_K_XL` (`14.6 GiB`), `GSQ-RCO IQ3_S` (`12.5 GiB`, full `262k` ctx on 1× 20 GiB), `UD-IQ4_XS`, `UD-Q3_K_XL`, `UD-IQ3_*`, `UD-Q2_K_XL`, and `UD-IQ2_*` (`10.0 GB`).
- **In-Place Planar `Q4_K`, Universal 28-Quant Planar64 WMMA & RDNA3/4 Attention Fusions:** Zero-extra-VRAM planar `Q4_K` (`GGML_CUDA_Q4K_PLANAR=1`) and 25-quant Planar64 FP16 WMMA (`GGML_CUDA_QUANT_WMMA=1`), Wave32 FP16 GQA-8/16 decode FlashAttention with fused sigmoid gating (`GGML_CUDA_FATTN_RDNA_GQA16=1`), 1-launch zero-LDS fused Q/K RMSNorm + RoPE + FP16 KV `SET_ROWS` (`GGML_CUDA_ATTN_QKV_PREP=1`), and fused post/pre-norm + LM-head softcap (`GGML_CUDA_MUSE_FUSE=1`).
- **Zero-bloat load-time TP=2:** Pre-slices weights before VRAM allocation and streams slices straight from GGUF in 16 MiB chunks so large quants (`UD-Q5_K_L/XL`, `UD-Q6_K_XL`, `Q8_0`) load cleanly onto 2× 20 GiB GPUs.
- **Native Planar `Q4_K` DFlash2 (`N=6656` + 15-Node Padded Tree + Shared Head):** Shares the target `Q4_K` LM head on 1× GPU (`-711 MiB` VRAM, unlocking automatic `-ctk f16 -ctv f16` KV cache on 20+ GiB GPUs), uses BFS-padded 15-node branching trees (`LLAMA_DFLASH_TREE=1`, `LLAMA_DFLASH_TREE_PAD=1`, `MINP=0.02`), and drives `Q4_K` to **`157.0 t/s`** (1×) / **`216.3 t/s`** (2× TP, peak `319.8 t/s`) and `GSQ-RCO IQ3_S` to **`129.5–166.3 t/s`**.
- **Muse Glimmer 1.5 Vision (`--mmproj`):** Supports `PROJECTOR_TYPE_MUSE_GLIMMER_1_5` (`mmproj-Muse-Glimmer-1.5-30B-{Q4_K_M,Q8_0,BF16}.gguf`) with BF16 accumulation, row-major `ij` position encoding, and split temporal Conv3d.
- **Full Valinor feature parity:** `inkling2` pre-tokenizer + `<|eot|>` EOT/EOG, built-in reasoning effort (`low`/`medium`/`high`/`xhigh`) & ATEM tool-calling chat parser, `--cache-ram` conversation caching, `--parallel N --kv-unified` multi-sequence concurrency, and zero-flag Autopilot.

### NemoChonk-Nano-95B-A7B-Preview
- End-to-end 1× and 2× GPU TP support for [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) (`IQ3_XXS` `36.5 GiB` and `MXFP4_MOE` `51.0 GiB`, 262k context).
- **Ungated `moe-cache` + Spill-Free AVX2 CPU Executor:** Supports 2-matrix (`up + down`) `relu2_clamped` experts with fused quantization, spill-free 32-row AVX2 sparse-W2 + direct-FP32 `up_exps`, zero-spill register-resident GDP decode (`GGML_CUDA_GDP_FUSED_DECODE=1`), fused 3-stream `wres` (`GGML_CUDA_WRES_FUSE_WRITE_READ=1`), KV-tail lending, and `GGML_CUDA_MOE_CACHE_PRELOAD`.
- **Hoisted RDNA3/4 FP16 WMMA Streaming Prefill:** Hoists router + `topk_moe` + `latent_down` ahead of GDP/MQA (`LLAMA_NEMOCHONK_PREFILL_HOIST=1`, `GGML_CUDA_NC_HOIST_X_FIRST=1`), runs per-depth 4-bucket AIMD CPU/GPU overlap budgeting, and overlaps async NVMe reads on `PARTIAL_ARENA` (`GGML_CUDA_NEMOCHONK_PREFILL_NVME_OVERLAP=1`; `GGML_CUDA_NEMOCHONK_PREFILL_F16=0` kill switch).
- **Native GPU DFlash2 & DSpine:** Supports [TensorFold/NemoChonk-Nano-95B-A7B-DFlash2](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2) (`794 MiB` VRAM), custom DSpine `b=8`, and stock MTP.
- **Vision & Multi-Sequence Concurrency:** Supports Pixtral `--mmproj` (`mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`) and unified multi-sequence concurrency (`--parallel N --kv-unified`).

### Qwen3.8-Flash-Next (125B MoE) & Agnes
- Supports [Stock `IQ3_KS`](https://huggingface.co/freriadoc/Qwen3.8-Flash-Next-Avalon-GGUF) (`89.0 GiB`), [Floor-Fix `IQ4_KS`](https://huggingface.co/chaples55/Qwen3.8-Flash-Next-Avalon-FloorFix-GGUF) (`97.4 GiB`), and [Agnes `IQ4_XS`](https://huggingface.co/chaples55/Agnes-3.0-Qwen-Avalon-IQ4_XS-GGUF) (`101.8 GiB`, recommended).
- Works with Native GPU DFlash2 (`Q8_0-FR65k`), stock MTP, and Vision `--mmproj`.

### Qwen4-35B-A3B
- Supports [freriadoc/Qwen4-35B-A3B-Avalon-GGUF](https://huggingface.co/freriadoc/Qwen4-35B-A3B-Avalon-GGUF) and standard stock GGUFs, with Native GPU DFlash2 (`dflash2-Qwen4-35B-A3B-Q8_0.gguf` + `data/draft-vocab/en-fr.bin`), Native GPU DSpine2, MTP, and Vision `--mmproj`.

---

## 4. RAM Conversation Caching & Host Expert Arena

### Host Expert Arena
Valinor holds cold MoE experts in a dedicated, GPU-registered host RAM arena rather than relying on the OS page cache:
- When all experts fit in available RAM minus `GGML_CUDA_MOE_ARENA_MARGIN_MB`, they are loaded once with `O_DIRECT` and pinned in place (`PIN_ALL` on Linux; `WIN_PAGE_CACHE` on Windows).
- On smaller-RAM machines (24–64 GB), a bounded partial LRU arena (`PARTIAL_ARENA` on Linux / `WIN_ARENA` Direct-I/O on Windows) streams cold experts from NVMe without crashing the GPU driver.
- Override with `GGML_CUDA_MOE_ARENA_MARGIN_MB=N` (free RAM margin), `GGML_CUDA_MOE_ARENA_MB=N` (fixed arena size), or `GGML_CUDA_MOE_ARENA_MB=0` (use OS page cache).

### Strata-Style RAM Conversation Caching
Allows `--parallel 1` servers to switch between long conversations without re-prefilling from scratch:
- `--cache-ram MiB`: Bounded RAM budget for parked KV + recurrent + MTP/DFlash2 draft states (auto-sized by Autopilot, automatically disabled under partial arenas).
- `--cache-ram-park-checkpoints N` *(default `2`)*, `--cache-ram-min-tokens 4096`, `--cache-ram-park-gain 2048`: Controls checkpoint trimming and minimum parking thresholds.
- `--cache-ram-headroom-mib 4096` / `--cache-ram-slots N`: Inspects `/proc/meminfo` and Linux cgroup limits before parking to prevent OOM.
- Exposes `valinor:prompt_cache_*` counters and byte gauges on `/metrics`.

### GPU-Mapped Pinned Host Sparse KV (`--kv-host-sparse`)
Unlocks **512K–1M** contexts on 16–24 GiB GPUs without starving the GPU MoE expert cache (`moe-cache`):
- **Single-split GPU-mapped pinned memory (`ROCm<n>_Mapped` / `CUDA<n>_Mapped`):** Allocates sparse attention layers' K/V cache (QSA on `qwen4exp`, MQA on `nemochonk`, DSA on `glm5-next`) in `hipHostMalloc(Mapped | Portable)` pinned host RAM where `dev_ptr == host_ptr`, while keeping indexer KV, GDN/GDP recurrent state, Hadamard rotation matrices, and draft KV in VRAM. All reads and coalesced `f32`-word writes remain on GPU with `splits = 1` (HIP graphs preserved) and full `--cache-ram` park/restore compatibility.
- **One-copy-per-layer VRAM prefill staging (`LLAMA_KV_HOST_STAGE_MAX_MB`, default `600` MiB/tensor):** During multi-tile FlashAttention prefill (`n_tokens >= 64`), stages the active sparse K/V window once per layer via a coalesced `f32` copy into temporary VRAM so Q-tiles read from VRAM instead of repeating PCIe reads.
- **Automatic control via Autopilot:** On high-VRAM `2× 20+ GiB` TP setups, stays off through `512K` context (auto-enabling only when sparse KV eats `≥ 3.5 GiB` & `≥ 22%` of post-dense VRAM per GPU, e.g. 1M Qwen4/3.8). On single-GPU or `≤ 16 GiB/card` discrete GPUs, auto-enables when host RAM affords it and context > `262K` (`< 32 GiB` GPU) or sparse KV eats `≥ 1.5 GiB` & `≥ 14%` of post-dense VRAM. Override anytime with `--kv-host-sparse`, `--no-kv-host-sparse`, or `LLAMA_KV_HOST_SPARSE=0|1`.

### Dynamic Prefill VRAM Reclamation (Phases 1, 2A, 2B & 3)
Complements `--kv-host-sparse` on 16–24 GiB GPUs by reclaiming static compute-buffer, drafter, and vision projector VRAM during long prefill and text-only decode (every path is independently optional in C++ and auto-tuned by Autopilot):
- **Phase 1 — Live `n_kv` bucket `ubatch_fit` (`--ubatch-fit-nkv`):** Computes prompt micro-batch size from the live occupied KV length bucket (`{16K, 32K, 64K, 128K, 256K, 480K, 512K, 1M}`) instead of worst-case `-c`. Including the `480 Ki` (`491,520`) bucket matches Qwen4's compact `qsa_tiles` bitmap cap, keeping full ubatches up to `491K` on a `1M` server and stepping down smoothly across `491K → 524K → 1M`.
- **Phase 2A — Skip non-tail prompt taps (`--spec-skip-prefill-taps`):** Skips target `layer_inp` tap extraction on single-slot prompt chunks outside the drafter's `2,048`-token tail window, reducing fixed compute scratch by `~49 MiB`.
- **Phase 2B — Zero-leak dynamic native DFlash2/DSpine prefill eviction (`--spec-prefill-evict N`):** Defers native drafter creation until after `moe-cache` reserves VRAM, tiles weights/heads inside transient `moe-cache` borrows, keeps the tiled `[blob | dhead]` shadow in pinned host RAM (`0 MiB` static weight VRAM), and borrows the evictable slab back right before the tail window in `11–58 ms`, reclaiming `~580–1,123 MiB` of `moe-cache` capacity.
- **Phase 3 — RAM-resident lazy-GPU `--mmproj` (`--mmproj-lazy-gpu`, `--mmproj-gpu-ttl SEC`):** Keeps multimodal projector weights in pinned host RAM (`0 MiB` idle VRAM), stages weights via bulk H2D copy into a transient `moe-cache` borrow on vision requests (`~18–140 ms`), and releases VRAM immediately afterward (or after `TTL` seconds).

---

## 5. `IQ4_KS` Quantization

Valinor includes full `IQ4_KS` support across GGML, CPU (scalar + AVX2), CUDA/HIP (`vec_dot`, `mmvq`, `mmq`, fused hosted-MoE `gu_down` decode, and RDNA3 `moe-f16` prefill), `gguf-py`, and `test-backend-ops`.

> **GGUF type ID note:** `GGML_TYPE_IQ4_KS` uses type ID **`48`** on Valinor (upstream assigned IDs `45`–`47` to `IQ4_K` / `IQ5_K` / `IQ6_K`). Packs written before Dec 7, 2026 with type ID `45` must be requantized or have their `IQ4_KS` tensor type rewritten from `45` to `48`.

---

## 6. Manual Launch Recipes (Without Autopilot)

Autopilot works on both Linux and Windows AMD GPUs. Use these recipes as reference if you pass `--valinor-auto off`, run on NVIDIA CUDA, or want to tune every knob explicitly.

### Qwen3.8-Flash-Next / Agnes (2× RX 7900 XT, DFlash2)

```bash
LLAMA_TP=1 GGML_TP_FP16=1 GGML_TP_EXPERT_PCT0=48 \
GGML_CUDA_MOE_SHEXP_STREAM=0 \
GGML_CUDA_MOE_CACHE_RESERVE_MB=1024 LLAMA_DFLASH_NT=1 \
./build/bin/llama-server --valinor-auto off \
  -m valinor-agnes-iq4xs-packed.gguf --device ROCm0 -ngl 99 -cmoe \
  -c 262144 -b 32768 -ub 32768 -fa on -ctk q8_0 -ctv q4_0 --jinja --parallel 1 \
  -md Qwen3.8-Flash-Next-DFlash2-Q8_0-FR65k.gguf \
  --spec-type draft-dflash --spec-draft-n-max 6 --spec-draft-p-min 0.0 \
  -ubd 256 -ctkd q8_0 -ctvd q8_0 --moe-tail-skip 5 --cache-ram 10240
```

### Muse-Glimmer-1.5-30B (2× RX 7900 XT, Planar `Q4_K` + 15-Node Tree DFlash2)

```bash
LLAMA_TP=1 GGML_TP_FP16=1 GGML_TP_DECODE_P2P=1 GGML_TP_PREFILL_P2P=1 \
GGML_TP_SDMA_MIN_TOK=64 GGML_CUDA_Q4K_PLANAR=1 GGML_CUDA_QUANT_WMMA=1 \
LLAMA_DFLASH_NT=1 LLAMA_DFLASH_CB_HOST=1 LLAMA_DFLASH_HEAD_Q4=1 LLAMA_DFLASH_WEIGHT_Q4=1 \
LLAMA_DFLASH_TREE=1 LLAMA_DFLASH_TREE_ALPHA=0.7 LLAMA_DFLASH_TREE_MINP=0.02 LLAMA_DFLASH_TREE_PAD=1 \
./build/bin/llama-server --valinor-auto off \
  -m Muse-Glimmer-1.5-30B-Q4_K.gguf --device ROCm0 -ngl 99 \
  -c 262144 -b 4096 -ub 4096 -fa on -ctk f16 -ctv f16 --jinja --parallel 1 \
  -md Muse-Glimmer-1.5-30B-DFlash2-Q4_K_M.gguf \
  --spec-type draft-dflash --spec-draft-n-max 15 --spec-draft-p-min 0.0 \
  -ubd 256 -ctkd q8_0 -ctvd q8_0 --cache-ram 16384
```

### NemoChonk-Nano-95B-A7B-Preview (2× RX 7900 XT, DFlash2)

```bash
HIP_VISIBLE_DEVICES=0,1 \
LLAMA_TP=1 \
LLAMA_TP_EXPERT_VRAM=0 \
GGML_TP_FP16=1 \
GGML_TP_EXPERT_PCT0=48 \
GGML_CUDA_RDNA_HEAD=1 \
GGML_CUDA_MOE_GPU_FAST=1 \
GGML_MOE_CACHE_EXPERT_SPLIT=0 \
GGML_CUDA_MOE_ARENA_MARGIN_MB=10240 \
GGML_CUDA_MOE_SHEXP_STREAM=0 \
GGML_CUDA_MOE_CACHE_RESERVE_MB=768 \
GGML_CUDA_MOE_CACHE_PRELOAD=/path/to/moe-cache-ranking.bin \
LLAMA_DFLASH_HEAD_Q4=1 \
LLAMA_DFLASH_CONF=0.20 \
LLAMA_DFLASH_FULL_WINDOW=4096 \
./build/bin/llama-server --valinor-auto off \
  -m /path/to/NemoChonk-Nano-IQ3_XXS.gguf \
  --device ROCm0 -ngl 99 -cmoe -c 262144 -b 16384 -ub 16384 -fa on \
  -ctk q8_0 -ctv q4_0 --jinja --parallel 1 \
  -md /path/to/NemoChonk-Nano-DFlash2-Q4_0_Q8cb.gguf \
  --spec-type draft-dflash \
  --spec-draft-vocab /path/to/nemochonk-en65k.bin \
  --spec-draft-n-max 7 --spec-draft-n-min 1 --spec-draft-p-min 0.0 \
  --cache-ram 16384 --ctx-checkpoints 8 --cache-ram-park-checkpoints 2
```

For **1× RX 7900 XT**, omit `LLAMA_TP*` / `GGML_TP*`, set `HIP_VISIBLE_DEVICES=0`, and use `-b 2048 -ub 2048` (or `16384` if ≥ 16 GiB RAM headroom). For `MXFP4_MOE` on 2× TP, set `GGML_TP_EXPERT_PCT0=47`.

### Building with CUDA (Linux)

Valinor is primarily tuned for AMD GPUs (ROCm/HIP), but also builds with CUDA (see [BUILD-IT-YOURSELF.md](BUILD-IT-YOURSELF.md)):

```bash
git clone https://github.com/chaples55/valinor-llm && cd valinor-llm
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc) --target llama-server
```
