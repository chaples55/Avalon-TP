# Valinor Autopilot: Hardware, RAM, and Default Configuration Guide

Valinor's `llama-server` includes a built-in auto-configuration pass (**Valinor Autopilot**) that inspects your AMD GPUs, free VRAM, available system/cgroup RAM, and target/draft GGUF headers before ROCm initializes, then applies safe, fast defaults automatically.

In most cases you only need:

```bash
./build/bin/llama-server -m /path/to/model.gguf
```

Or with a drafter (DFlash2, DFly2.1, DSpine, DSpine2, or MTP — auto-detected from the draft GGUF header):

```bash
./build/bin/llama-server -m /path/to/model.gguf -md /path/to/draft.gguf
```

---

## Preview What Autopilot Will Pick (`--valinor-auto-dry-run`)

Before loading a multi-gigabyte model (or when filing a bug report), run:

```bash
./build/bin/llama-server --valinor-auto-dry-run -m /path/to/model.gguf [-md /path/to/draft.gguf]
```

This prints your detected GPUs, free VRAM, available RAM, model expert size, and every resolved environment variable and CLI default in ~20 ms, then exits without touching the GPU.

---

## Supported Hardware Matrix

### Primary Targets (First-Class, Verified)

| GPU Configuration | VRAM | Default Mode | Expert Cache Split (`GGML_TP_EXPERT_PCT0`) | Default Context* |
|---|---|---|---|---|
| **1× RX 7900 XT** (`gfx1100`) | 20 GiB | Single GPU | N/A | 262,144 |
| **1× RX 7900 XTX** (`gfx1100`) | 24 GiB | Single GPU | N/A | 262,144 |
| **2× RX 7900 XT** (`gfx1100`) | 20 + 20 GiB | **TP=2** | Auto (~47–48% with draft, 50% without) | 262,144 |
| **2× RX 7900 XTX** (`gfx1100`) | 24 + 24 GiB | **TP=2** | Auto (~48% with draft, 50% without) | 262,144 |
| **Mixed 7900 XT + 7900 XTX** (`gfx1100`) | 20 + 24 GiB | **TP=2** | Auto-proportioned by free post-overhead VRAM slab (~54% XTX / 46% XT, or ~42% / 58% if XT is pinned to rank 0) | 262,144 |

*\*`hy_v4_flash` defaults to `131,072` on 20 GiB cards (`262,144` on 24+ GiB) to preserve extra `moe-cache` VRAM; dense `muse-glimmer` sizes context dynamically from post-weight headroom (`131,072` 1× / `262,144` 2× on `Q4_K` with FP16 KV).*

- **Mixed VRAM slot ordering:** When `HIP_VISIBLE_DEVICES` is unset, Autopilot automatically assigns the card with more free VRAM (e.g., 7900 XTX 24 GiB over 7900 XT 20 GiB, or PRO W7900 48 GiB over PRO W7800 32 GiB) to rank 0, where the drafter and output head overhead live. If you explicitly set `HIP_VISIBLE_DEVICES`, your card order is preserved and `GGML_TP_EXPERT_PCT0` is computed proportionally for that order.
- **iGPUs & busy GPUs:** Small integrated GPUs (`< 7 GiB` dedicated VRAM or WDDM `HybridIntegrated`, excluding qualifying Strix Halo unified APUs) and GPUs occupied by another workload (`< 14 GiB` free on 20+ GiB cards, `< 11 GiB` free on 16 GiB cards, `< 8 GiB` free on 12 GiB cards, `< 6 GiB` free on 8 GiB cards) are automatically skipped. If only one discrete GPU is free, Autopilot falls back cleanly to single-GPU mode.
- **LXC / containers:** Autopilot checks `/dev/dri/renderD*` permissions in addition to KFD topology, so a 1-GPU container never falsely tries TP=2 on unbound host GPUs.

### Full Supported AMD GPU Matrix (Linux & Windows)

| GPU Family & SKUs | VRAM Class | Safe Defaults & Guards Applied |
|---|---|---|
| **RDNA4 (`gfx1201` / `gfx1200`)** — RX 9070 XT / 9070 / 9070 GRE, Radeon AI PRO R9700 (32G), RX 9060 / XT (8/16G) | 8 / 12 / 16 / 32 GiB | Full `gfx12` WMMA + LDS barrier + NT GDN paths; `GGML_CUDA_MOE_SHEXP_STREAM=0`, `GPU_MAX_HW_QUEUES` untouched; `n_ctx` 262k (32G) / 131k (16G ≥14G free) / 65k (16G desktop) / 32k (12G) / 16k (8G); `qwen4exp` `-b/-ub` 32768 (32G) / 8192 (16G 1×, 16384 2×) / 4096 (12G) / 2048 (8G) |
| **RDNA3 Navi 31 (`gfx1100`)** — RX 7900 XTX (24G) / XT (20G) / GRE (16G), PRO W7900 (48G) / W7800 (32G) | 16–48 GiB | `GGML_CUDA_MOE_SHEXP_STREAM=0`, `GPU_MAX_HW_QUEUES` untouched on both Linux and Windows (on ROCm 10.2 with HIP Graph capture + TP=2, `SHEXP_STREAM=5` + `GPU_MAX_HW_QUEUES=3` regressed decode and risked HIP graph deadlocks); Linux TP=2 enables Direct HIP P2P (`GGML_TP_PREFILL_P2P=1`, plus `GGML_TP_DECODE_P2P=1` on non-125B models) |
| **RDNA3 Navi 32/33 (`gfx1101` / `gfx1102`)** — RX 7800 XT (16G), RX 7700 XT (12G), PRO W7700 (16G), RX 7600 / XT (8/16G), PRO W7600 / W7500 | 8 / 12 / 16 GiB | `GGML_CUDA_MOE_SHEXP_STREAM=0`, `GPU_MAX_HW_QUEUES` untouched; VRAM-tiered `n_ctx` and `n_batch` |
| **RDNA3.5 Strix Halo (`gfx1151`)** — Radeon 8060S / 8050S (unified LPDDR5X) | ≥ 16 GiB UMA | Detected as `unified`; single-GPU only, `reserve=1536`, host `margin ≥ 6144`, `cache_ram ≤ 8192`, `SHEXP_STREAM=0` |
| **RDNA2 (`gfx1030`–`gfx1032`)** — PRO W6800 / V620 (32G), RX 6950/6900/6800 XT (16G), RX 6750/6700 XT (12G), RX 6650/6600 XT / W6600 (8G) | 8 / 12 / 16 / 32 GiB | `GGML_CUDA_MOE_SHEXP_STREAM=0`, `GPU_MAX_HW_QUEUES` untouched, VRAM-tiered `n_ctx` and `n_batch` |
| **8 GiB Dense-Weight Guard** | 8 GiB | Checks `dense_per_rank + 2.5 GiB ≤ free VRAM` so 5+ GiB dense models (NemoChonk / Qwen3.8 single-GPU) safely decline instead of OOMing, while Qwen4-35B (`~2.5 GiB` dense) runs safely at `ctx=16384, batch=2048` |
| **Same-GPU TP (`LLAMA_TP=1 LLAMA_TP_SAME_GPU=1`)** | Opt-in 1× dGPU | Splits VRAM across 2 virtual ranks, halves VRAM tier (`ctx=16384, batch=2048` on 16 GiB), keeps `SHEXP_STREAM=0` |
| **Windows (AMD HIP)** | Any above | Pre-HIP `GlobalMemoryStatusEx` (physical + commit headroom) + `DXGI` + `D3DKMT` local-VRAM probe; auto-hides iGPUs via `HIP_VISIBLE_DEVICES`; uses `WIN_PAGE_CACHE` when experts fit or bounded Direct-I/O `WIN_ARENA` when streaming from SSD |
| **Non-AMD / CPU-only** | No-op | Autopilot stays inactive; standard `llama-server` behavior |

---

## Continuous RAM Sizing (Any Host RAM: 16 GB – 256+ GB)

Valinor keeps dense weights and the hot MoE expert cache in VRAM, and holds cold MoE experts (+ PLE tables) in host RAM. Rather than brittle 32/64/128 GB step cliffs, Autopilot uses smooth 512-MiB-aligned proportional formulas so non-power-of-two capacities (**24, 48, 80, 96, 192 GB**) are sized accurately without wasting RAM or risking OOM:

- **OS/runtime safety margin (`GGML_CUDA_MOE_ARENA_MARGIN_MB`, Linux & Windows):** Sized from **currently free/available RAM** (`avail_mib`, clamped on Windows by `ullAvailPageFile` commit headroom and on Linux by cgroup v2 limits) rather than total RAM: `clamp(floor_512(avail * 8.5%), min_m, 10240)` on Linux (`10%` on Windows, scaling `min_m` down to `avail / 3` on ultra-low `< 8 GiB` free hosts so the arena is never starved), with a generalized `-1024 MiB` rescue nudge if routed experts barely miss fitting 100% in RAM (`PIN_ALL`). When routed experts spill into SSD streaming (`PARTIAL_ARENA` on Linux / `WIN_ARENA` on Windows), the proportional margin rises to **`11%` Linux / `15%` Windows** (`6144` / `7168 MiB` floor at ≥ 48 GiB available RAM, `+2048 MiB` under dual-GPU TP=2), plus a smooth **active-pressure cushion** (`+floor_512((in_use - total/4) / 16)`, up to `+2048 MiB`, capped at `20%` Linux / `25%` Windows of currently free RAM) whenever `> 25%` of total RAM is already occupied by running apps. Higher values keep **more** system RAM free outside the arena.
- **Bounded Windows SSD Streaming (`WIN_ARENA`):** When experts exceed currently available RAM room on Windows (e.g., 101.8 GiB Agnes on 32–64 GB hosts), Autopilot emits `GGML_CUDA_MOE_ARENA_MB=auto` and `GGML_CUDA_MOE_ARENA_MARGIN_MB=<margin>`, `llama_model_loader` skips `PrefetchVirtualMemory` on `_exps`/`_chexps` tensors and releases copied dense weights from the Windows working set (`VirtualUnlock`), `moe-cache` allocates a strictly bounded `VirtualAlloc` + 8-thread `FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED` Direct-I/O host arena (respecting live `ullAvailPhys` AND WDDM's upcoming-VRAM commit charge on `ullAvailPageFile`, pinning up to WDDM's safe GART cap and staging any tail), and disk-backed lazy tensors (`per_layer_token_embd`) release faulted pages from the active working set back onto Windows's Standby list after prefill / every 256 decode tokens so `ullAvailPhys` never starves.
- **PLE / Engram table (`per_layer_token_embd`, `~35.8 GiB` on Qwen3.8 / `~33.1 GiB` on Hy4.1-flash):** Tracked separately from routed MoE experts (`~48.6 GiB` on Qwen3.8 `IQ3_KS`, `~62 GiB` on `Agnes IQ4_XS`, `~46.0 GiB` on Hy4.1-flash `IQ2_M`). Autopilot only keeps PLE in RAM when `experts + ple + 2 × margin ≤ avail` **and** any user-requested `--cache-ram` still fits alongside it; otherwise Autopilot automatically emits `LLAMA_PLE_RAM=0` so PLE stays mmap'd in the OS page cache (and Standby-released on Windows) while routed experts use `PIN_ALL` or the bounded host arena. Override explicitly with `LLAMA_PLE_RAM=1` or `LLAMA_PLE_RAM=0` (or the **PLE in RAM** toggle in `valinor-launcher`).
- **Prompt cache (`--cache-ram`):** `0` whenever `PARTIAL_ARENA` / `WIN_ARENA` is expected or post-resident headroom is `< 6 GiB`; otherwise `clamp(floor_512((headroom - 4096) * 45%), 1024, 32768)` on Linux (`40%` on Windows, capped at `8192` on Strix Halo unified memory). When a large PLE table is mmap'd on disk, auto `--cache-ram` scales more gently (`30%` Linux / `25%` Windows, capped at `12288 MiB`) to keep plenty of OS page cache warm for PLE reads.
- **Context checkpoints (`--ctx-checkpoints`):** Defaults to `8` (`--cache-ram-park-checkpoints 2`), stepping down automatically to `4` (park `0` or `1`) under tight RAM / `PARTIAL_ARENA` / `--cache-ram 0`, and to `2` when available RAM is `< 36 GiB` under `PARTIAL_ARENA`.
- **GPU-mapped pinned host sparse KV (`--kv-host-sparse`):** Automatically enabled on discrete AMD GPUs for sparse-attention architectures (`qwen4exp`, `nemochonk`) when host RAM has comfortable room (`experts + host_kv + margin + 2 GiB ≤ avail`, so it never pushes MoE experts into `PARTIAL_ARENA`/`WIN_ARENA`) **and**:
  1. **High-VRAM dual-GPU TP (`2× 20+ GiB`, `min_free ≥ 18 GiB/card`, i.e., `40+ GiB` combined):** stays **off (`--no-kv-host-sparse`)** by default through `512K` context (and `1M` NemoChonk on `2× 20 GiB` / `1M` Qwen4-35B on `2× 24 GiB`), keeping sparse KV in VRAM for `+15–18%` faster decode and freeing `3.3–4.2 GiB` host RAM; auto-enables only when sparse KV would consume `≥ 3.5 GiB` **and** `≥ 22%` of post-dense VRAM per card (e.g., `1M` Qwen4/Qwen3.8 on `2× 7900 XT` or `1M` Qwen3.8 on `2× 7900 XTX`).
  2. **Single-GPU or `≤ 16 GiB/card` setups:** auto-enables when context exceeds `262,144` (`512K–1M+`) on `< 32 GiB`-free cards, **or** when sparse KV would consume `≥ 1.5 GiB` and `≥ 14%` of post-dense free VRAM per card (e.g., `1× 16 GiB` RX 9070 XT running Qwen4-35B at `262K`).
  Default `262K` on 20–24 GiB GPUs, `131K` on 16 GiB GPUs, Strix Halo unified memory APUs, dense `muse-glimmer`, `nemotron_h_moe`, and `hy_v4_flash` stay **off** by default. When enabled (auto or user), Autopilot deducts the host sparse KV footprint (including MQA replication across TP=2 ranks) from `avail_ram` before sizing `arena_margin_mib`, `LLAMA_PLE_RAM`, and `--cache-ram`. Override explicitly with `--kv-host-sparse`, `--no-kv-host-sparse`, or `LLAMA_KV_HOST_SPARSE=0|1`.
- **Dynamic Prefill VRAM Reclamation (`--ubatch-fit-nkv`, `--spec-skip-prefill-taps`, `--spec-prefill-evict`, `--mmproj-lazy-gpu`):** Every path defaults to `off`/`0` in C++ and is independently controllable via CLI or env var; Autopilot applies hardware- and RAM-safe defaults on MoE models (`qwen4exp`, `nemochonk`, `nemotron_h_moe`, `hy_v4_flash`):
  - **`--ubatch-fit-nkv`:** Auto-enabled on all MoE models (zero RAM cost, instant no-op when full-ctx `n_ubatch` already fits, up to `3.4×` faster prefill on `512K–1M` contexts by bucketing on live `n_kv` including Qwen4's `480 Ki` `qsa_tiles` cap).
  - **`--mmproj-lazy-gpu`:** Auto-enabled on discrete-GPU MoE models (Linux & Windows) when `--mmproj` is supplied (without `--no-mmproj-offload`) and host RAM comfortably holds `experts + mmproj + margin + 2 GiB`. Keeps projector weights in host RAM (`0 MiB` idle VRAM) and stages into `moe-cache` on demand in `~18–140 ms`. Deducts `mmproj` from available host RAM before sizing `--kv-host-sparse` and `--cache-ram`.
  - **`--spec-prefill-evict 16384`:** Auto-enabled on single-slot (`--parallel 1`) native GPU DFlash2/DSpine discrete-GPU MoE hosts (Linux & Windows) when free VRAM `< 22 GiB` (8–20 GiB cards) or (`ctx ≥ 512K` and free VRAM `< 32 GiB`), **only** when `!PARTIAL_ARENA` and post-resident headroom `≥ draft_shadow + 2 GiB`. Reclaims `~580–1,123 MiB` of `moe-cache` VRAM during long prefill with `~11–58 ms` restore before decode.
  - **`--spec-skip-prefill-taps`:** Auto-enabled on single-slot native DFlash2/DSpine MoE hosts whenever `--spec-prefill-evict > 0` or `ctx ≥ 65536` (`-49 MiB` fixed compute buffer on non-tail chunks).
  - Strix Halo unified APUs, dense `muse-glimmer`, tight-RAM `PARTIAL_ARENA` hosts (Phases 2B/3), and `--parallel > 1` / `LLAMA_DFLASH_NATIVE=0` (Phases 2A/2B) leave the corresponding features off automatically.

| Host RAM (Typical Avail) | Auto Margin (Linux / Win) | Qwen4-35B (`~31 GiB` host) | NemoChonk IQ3 (`32.9 GiB` exp) | NemoChonk MXFP4 (`45.9 GiB` exp) | Qwen3.8 IQ3 (`48.6 GiB` exp + `35.8 GiB` PLE)* |
|---|---|---|---|---|---|
| **24 GB** (~22 GiB) | `2048` / `2048` | `PARTIAL`, `cram=0` | `PARTIAL`, `cram=0` | `PARTIAL`, `cram=0` | `PARTIAL`, `ple=disk`, `cram=0` |
| **32 GB** (~29 GiB) | `2048` / `3072` | `PARTIAL`, `cram=0` | `PARTIAL`, `cram=0` | `PARTIAL`, `cram=0` | `PARTIAL`, `ple=disk`, `cram=0` |
| **48 GB** (~44 GiB) | `3584` / `4096` | `PIN_ALL`, `cram=2048` | `PIN_ALL`, `cram=1536` | `PARTIAL`, `cram=0` | `PARTIAL`, `ple=disk`, `cram=0` |
| **64 GB** (~60 GiB) | `5120` / `5632` | `PIN_ALL`, `cram=8704` | `PIN_ALL`, `cram=8192` | `PIN_ALL`/`PARTIAL` (`cram=0`) | `PIN_ALL`, `ple=disk`, `cram=0` |
| **80 GB** (~74 GiB) | `6144` / `7168` | `PIN_ALL`, `cram=14848` | `PIN_ALL`, `cram=13824` | `PIN_ALL`, `cram=8192` | `PIN_ALL`, `ple=disk`, `cram=4608` |
| **96 GB** (~90 GiB) | `7680` / `9216` | `PIN_ALL`, `cram=21504` | `PIN_ALL`, `cram=20480` | `PIN_ALL`, `cram=14848` | `PIN_ALL`, `ple=disk`, `cram=8704` |
| **128 GB** (~120 GiB) | `10240` / `10240` | `PIN_ALL`, `cram=32768` | `PIN_ALL`, `cram=32768` | `PIN_ALL`, `cram=26624` | `PIN_ALL`, `ple=RAM`, `cram=9728` |
| **192–256 GB** | `10240` / `10240` | `PIN_ALL`, `cram=32768` | `PIN_ALL`, `cram=32768` | `PIN_ALL`, `cram=32768` | `PIN_ALL`, `ple=RAM`, `cram=32768` |

*\*Hy4.1-flash `IQ2_M` (`46.0 GiB` experts + `33.1 GiB` Engram PLE) sizes almost identically to Qwen3.8 `IQ3_KS` (`PIN_ALL` + `ple=disk` at 64–96 GB; `PIN_ALL` + `ple=RAM` at 128+ GB).*

> **64 GB RAM recommendation:** For NemoChonk-Nano on 64 GB DDR5, **IQ3_XXS (`32.9 GiB` experts)** is 100% RAM-resident (`PIN_ALL`) with zero SSD reads after load. **MXFP4 (`45.9 GiB` experts)** runs via the partial host arena (`--cache-ram 0` automatically set to prevent prompt-cache RAM pressure) and streams cold experts from your NVMe during prefill.

---

## Model & Drafter Defaults Applied Automatically

Autopilot activates for Valinor's five supported GGUF architectures (`qwen4exp`, `nemochonk`, `muse-glimmer`, `nemotron_h_moe`, and `hy_v4_flash`). All other GGUF architectures (`llama`, `qwen2`, `qwen3`, `deepseek2`, etc.) are left completely untouched.

| Setting | `hy_v4_flash` (Hy4.1-flash 220B) | `nemotron_h_moe` (Cascade-3-30B-A3B) | `muse-glimmer` (Muse-Glimmer-1.5-30B, Dense) | `nemochonk` (NemoChonk-Nano 95B) | `qwen4exp` (Qwen3.8 / Agnes / Qwen4-35B) |
|---|---|---|---|---|---|
| Offload & MoE | `-ngl 99 -cmoe` | `-ngl 99 -cmoe`, `LLAMA_TP_EXPERT_VRAM=0` (auto `PRELOAD_ALL` on 2× 20+ GiB TP) | `-ngl 99` (`DENSE_VRAM`), or `DENSE_HOST_STREAM` (`-ngl 99`, `GGML_CUDA_Q4K_HOST_STREAM=1`, DXGI-budget-sized `ROCm_Host` embed + minimal FFN layers) for planar `Q4_K` on tight discrete GPUs, or `DENSE_PARTIAL` (`-ngl auto`) for other overflowing quants; no MoE flags | `-ngl 99 -cmoe`, `LLAMA_TP_EXPERT_VRAM=0` | `-ngl 99 -cmoe` |
| Attention & KV | `-fa on -ctk q8_0 -ctv q8_0 --jinja --parallel 1` | `-fa on -ctk q8_0 -ctv q4_0 --jinja --parallel 1` (~362 MiB KV+SSM @ 262k 1× / ~181 MiB/rank TP=2) | `-fa on` + auto `-ctk f16 -ctv f16` when weights + FP16 KV + 512 MiB fit (e.g. 20+ GiB `Q4_K`), else `-ctk q8_0 -ctv q4_0`; `--jinja --parallel 1` | `-fa on -ctk q8_0 -ctv q4_0 --jinja --parallel 1` | `-fa on -ctk q8_0 -ctv q4_0 --jinja --parallel 1` |
| Default Context (`-c`) | `262144` (24+ GiB free) / `131072` (20 GiB) / `65536` (16 GiB) / `32768` (12 GiB) / `16384` (8 GiB) | `262144` (16+ GiB, ≥13 GiB free) / `131072` (12 GiB) / `65536` (8 GiB) | Dynamically sized from post-weight/draft headroom (`262144`..`16384`; prefers `131k` FP16 KV over `262k` q8/q4 on 1× 20 GiB `Q4_K`) | `262144` (20+ GiB) / `131072` (16 GiB) / `65536` (12 GiB) | `262144` (20+ GiB) / `131072` (16 GiB) / `65536` (12 GiB) |
| Batch (`-b / -ub`) | `8192 / 8192` (≥18 GiB free, `!PARTIAL`, ≥8 GiB RAM headroom) / `4096` (12–16 GiB or tight RAM) / `2048` (<11 GiB / same-GPU TP) | `8192 / 8192` (≥12 GiB free) / `4096` (tight 12 GiB) / `2048` (8 GiB / same-GPU TP) | `4096 / 4096` (≥3 GiB headroom) / `2048` (≥1.5 GiB) / `1024` (tight) | `16384 / 16384` (≥18 GiB free, ≥16 GiB RAM headroom, ≥30 GiB exp) / `2048 / 2048` | `32768` (20+ GiB, ≥48 GB RAM) / `16384` (16 GiB TP=2) / `8192` (16 GiB 1× or partial) / `4096` (12 GiB) / `2048` (8 GiB) |
| VRAM Reserve | `512 MiB` (Linux `ub ≤ 8192`), `768` (Windows), `1024` (`ub ≥ 16384`), `1536` (Strix Halo) | `768 MiB` (`1024` if `ub ≥ 16384`, `1280` Win <11 GiB, `1536` Strix Halo) | N/A (dense model) | `1024 MiB` (`ub ≥ 16384`) / `768` (`ub ≤ 8192`, `1280` Win <11 GiB, `1536` Strix Halo) | `1024 MiB` (`1280` Win <11 GiB, `1536` Strix Halo, `768` same-GPU TP) |
| OOM Spare | `256 MiB` (Linux `ub ≤ 8192` or <14 GiB free) / `512 MiB` otherwise | `512 MiB` (≥14 GiB free) / `256 MiB` (<14 GiB free or same-GPU TP) | N/A (dense model) | `512 MiB` (≥14 GiB free) / `256 MiB` (<14 GiB free) | `512 MiB` (≥14 GiB free) / `256 MiB` (<14 GiB free) |
| Tail Skip | `--moe-tail-skip 0` (exact 16/512 routing) | Default | N/A | Default (`7`) | `--moe-tail-skip 5` (512-expert Qwen3.8 only) |
| RDNA Kernels (`VALINOR_NEXTGEN_PERF=1`) | `SHEXP_STREAM=0`, `RDNA_HEAD=1`, `EMBED_MAPPED_HOST=1`, `ROUTER_F16_PAIR=1`, `MOE_RING_PREFILL=1024/512/256`, `RING_LOOKAHEAD=1`, `RING_PROMOTE=0`, `FUSE_MERGE_REDUCE=1`, `CPU_MOE_FUSED_GU=1`; Linux 2× TP adds `TP_MERGE_CPU=1`, `TP_FUSE_RMS_NORM=1`, `TP_DECODE_P2P=1`, `TP_PREFILL_P2P=1` | `SHEXP_STREAM=0`, `RDNA_HEAD=1`, `EMBED_MAPPED_HOST=1`, `ROUTER_F16_PAIR=1`, `MOE_ROUTER_F32=1`, `SSM_SSD=1`, `SSM_CONV_BIAS_FUSE=1`, `SSM_DT_FUSE=1`, `MAMBA2_POST_FUSE=1`, `NEMOCHONK_PREFILL_RING=1`, `RING_PROMOTE=1`, `FUSE_MERGE_REDUCE=1`; Linux 2× TP adds `TP_DECODE_P2P=1`, `TP_PREFILL_P2P=1` | `RDNA_HEAD=1`, `EMBED_MAPPED_HOST=1`, `Q4K_PLANAR=1` (Q4_K-majority RDNA3/4), `QUANT_WMMA=1` (RDNA3/4); Linux 2× TP adds `TP_DECODE_P2P=1`, `TP_PREFILL_P2P=1`, `TP_SDMA_MIN_TOK=64` | `SHEXP_STREAM=0`, `RDNA_HEAD=1`, `EMBED_MAPPED_HOST=1`, `ROUTER_F16_PAIR=1`, `MOE_SPARSE_W2=1`, `MOE_ROUTER_F32=1`, `NEMOCHONK_PREFILL_RING=1`, `RING_PROMOTE=1`, `FUSE_MERGE_REDUCE=1`, `PREFILL_CPU_SPLIT=1` (1×), `PREFILL_HOIST=1`, `WRES_FUSE_WRITE_READ=1`, `GDP_FUSED_DECODE=1`, `GDP_REPLAY=1` (w/ draft); Linux 2× TP adds `TP_DECODE_P2P=1`, `TP_PREFILL_P2P=1`, `TP_FUSE_RMS_NORM=1`, `TP_FUSE_WRES=1` | `SHEXP_STREAM=0`, `RDNA_HEAD=1`, `EMBED_MAPPED_HOST=1`, `ROUTER_F16_PAIR=1`, `QWEN4_HC_DP4A=1`, `QWEN4_HC_REPACK=3`, `MMQ_J_MAX=64`; Linux 2× TP adds `TP_PREFILL_P2P=1` (+ `TP_DECODE_P2P=1` on Qwen4-35B; off on 125B Qwen3.8) |
| **DFlash2 / DSpine** (`-md`) | N/A | `--spec-type draft-dflash --spec-draft-n-max 7 --spec-draft-p-min 0.0 -ubd 256 -ctkd q8_0 -ctvd q8_0`, `NT=1`, `HEAD_Q4=1`, `WEIGHT_Q4=1` (`545 MiB`), calibrated `LLAMA_DFLASH_G` | `--spec-type draft-dflash --spec-draft-n-max 15` (single-slot RDNA3/4 WMMA tree; `4` non-WMMA; `7` multi-slot) `--spec-draft-p-min 0.0 -ubd 256 -ctkd q8_0 -ctvd q8_0`, `NT=1`, `CB_HOST=1`, `HEAD_Q4=1`, `WEIGHT_Q4=1`, `TREE=1`, `ALPHA=0.7`, `MINP=0.02`, `PAD=1`, `LOOKUP_CHAIN=15`, `COPY_SKIP=6` | `--spec-type draft-dflash --spec-draft-n-max 7 --spec-draft-n-min 1 --spec-draft-p-min 0.0`, `HEAD_Q4=1`, `CONF=0.20`, `FULL_WINDOW=4096`, `LOOKUP_CHAIN=7`, `COPY_SKIP=6` + auto `nemochonk-en65k.bin` | `--spec-type draft-dflash --spec-draft-n-max 7` (causal Qwen4-35B) or `6` (non-causal Qwen3.8) `--spec-draft-p-min 0.0 -ubd 256 -ctkd q8_0 -ctvd q8_0`, `LLAMA_DFLASH_NT=1` |
| **DFly2.1** (`-md`) | `--spec-type draft-dfly2 --spec-draft-n-max 7 --spec-draft-p-min 0.0`, `LLAMA_DFLY_ADAPT=1`, `LLAMA_DFLY_JOINT=1`, `LLAMA_DFLY_G` (`18.0,2.6,2.5` 2× TP / `32.0,8.0,2.5` 1×), `LLAMA_TP_VOCAB_SPLIT=0` (2× TP) | N/A | N/A | N/A | N/A |
| **DSpine2** (`-md`) | N/A | N/A | N/A | Same | `--spec-type draft-dspine2 --spec-draft-n-max 7 --spec-draft-p-min 0.0` |
| **MTP** (`-md`) | N/A | N/A | `--spec-type draft-mtp --spec-draft-n-max 7 -ubd 256 -ctkd q8_0 -ctvd q8_0` | `--spec-type draft-mtp --spec-draft-n-max 2 --spec-draft-n-min 1 --spec-draft-p-min 0.0 -ubd 256`, `LLAMA_MTP_WINDOW=4096` + auto `nemochonk-en65k.bin` | `--spec-type draft-mtp --spec-draft-n-max 4 -ubd 256 -ctkd q8_0 -ctvd q8_0`, `LLAMA_MTP_WINDOW=4096` |
| Companion files | Auto-detects `moe-cache-ranking*.bin` in model/draft dir | Auto-detects `moe-cache-ranking*.bin` if present | Tracks `--mmproj` VRAM footprint automatically | Auto-detects `moe-cache-ranking*.bin` + `nemochonk-en65k.bin` | Auto-detects `moe-cache-ranking*.bin` (validated against `n_layers` & `n_experts`) |

---

## Override Precedence & Manual Controls

Precedence is strictly:

```
Explicit CLI flag  >  Explicit environment variable  >  Valinor Autopilot  >  C++ built-in default
```

| Goal | How to Override |
|---|---|
| Disable Autopilot completely | `--valinor-auto off` (or `--no-valinor-auto`, or `VALINOR_AUTO=0`) |
| Disable Valinor nextgen perf bundle only | `VALINOR_NEXTGEN_PERF=0` |
| Force single-GPU on a 2-GPU machine | `LLAMA_TP=0` or `HIP_VISIBLE_DEVICES=0` |
| Force layer split instead of TP=2 | `-sm layer` (automatically blocks auto-TP) |
| Pin exact GPU order (e.g., mixed XT+XTX) | `HIP_VISIBLE_DEVICES=0,1` |
| Override TP expert split ratio | `GGML_TP_EXPERT_PCT0=48` |
| Keep more system RAM free (avoid host RAM OOM on long prompts) | `GGML_CUDA_MOE_ARENA_MARGIN_MB=8192` (higher = more free RAM, smaller arena) |
| Keep more GPU VRAM free (or tighten for bleeding-edge decode cache) | `GGML_CUDA_MOE_CACHE_RESERVE_MB=1280` / `512` (higher = more free VRAM; lower = larger expert cache) |
| Tune reusable OOM spare pool (held back before `moe-cache` sizing) | `GGML_CUDA_OOM_SPARE_MB=1024` / `256` / `0` (additive with reserve; reusable on eager elided rescues) |
| Override context / batch / prompt cache | `-c 131072`, `-b 4096 -ub 4096`, `--cache-ram 0` |
| Disable host expert arena (use OS page cache) | `GGML_CUDA_MOE_ARENA_MB=0` (or `GGML_CUDA_MOE_ARENA_MB=0 GGML_CUDA_MOE_PIN=0`) |
| Control PLE n-gram / Engram table RAM residency | `LLAMA_PLE_RAM=0` (keep mmap'd on disk/page cache) or `LLAMA_PLE_RAM=1` (force resident in RAM) |
| Force sparse-attention KV host offload on or off | `--kv-host-sparse` / `--no-kv-host-sparse` (or `LLAMA_KV_HOST_SPARSE=1` / `0`) |
| Control live `n_kv` bucket `ubatch_fit` | `--ubatch-fit-nkv` / `--no-ubatch-fit-nkv` (or `LLAMA_UBATCH_FIT_BY_NKV=1` / `0`) |
| Control non-tail speculative tap skipping | `--spec-skip-prefill-taps` / `--no-spec-skip-prefill-taps` (or `LLAMA_DFLASH_SKIP_TAPS=1` / `0`) |
| Control native DFlash2/DSpine prefill VRAM eviction | `--spec-prefill-evict N` (`0` = off; or `LLAMA_DFLASH_PREFILL_EVICT_TOKENS=N`) |
| Control RAM-resident lazy-GPU `--mmproj` | `--mmproj-lazy-gpu` / `--no-mmproj-lazy-gpu`, `--mmproj-gpu-ttl SEC` (or `LLAMA_MMPROJ_LAZY_GPU=1` / `0`) |
| Opt back into NemoChonk/Cascade-3 direct VRAM experts | `LLAMA_TP_EXPERT_VRAM=1` |
| Disable FP16 TP allreduce | `GGML_TP_FP16=0` |

---

## Linux Host Tuning (Recommended for ROCm)

To keep Linux memory compaction from evicting KFD GPU queues during large expert registrations:

1. Allow unlimited memlock (`ulimit -l unlimited`, or `LimitMEMLOCK=infinity` in systemd).
2. Set `vm.compact_unevictable_allowed = 0` (`sudo sysctl -w vm.compact_unevictable_allowed=0`).
3. On multi-GPU hosts, keep PCIe runtime PM disabled on the GPUs (`echo on > /sys/bus/pci/drivers/amdgpu/0000:*/power/control`) to avoid amdgpu PSP resume wedges on idle cards.
