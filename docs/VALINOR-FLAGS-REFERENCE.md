# Valinor Flags & Environment Variables Reference

Complete reference of Valinor CLI flags and environment variables, their built-in C++ defaults, what **Valinor Autopilot** sets automatically on Linux & Windows AMD GPUs, and what each setting does.

> **Override precedence:**
> `Explicit CLI flag` > `Explicit environment variable` > `Valinor Autopilot` > `C++ built-in default`
>
> Run `./build/bin/llama-server --valinor-auto-dry-run -m <model.gguf> [-md <draft.gguf>] [-mm <mmproj.gguf>]` (Linux or Windows) to see the exact resolved values for your hardware without loading the model.

---

## CLI Flags

### Auto-Configuration (Autopilot) & Valinor Monitor

| Flag | C++ Default | Autopilot Default | Description |
|---|---|---|---|
| `--valinor-auto on\|off` | `on` | `on` (Linux & Windows AMD GPUs) | Enable or disable Valinor Autopilot. |
| `--no-valinor-auto` | off | — | Shorthand for `--valinor-auto off`. |
| `--valinor-auto-dry-run` | off | — | Print detected GPUs, RAM tier, and resolved settings (~20 ms), then exit without loading the model. |
| `--monitor-data-dir PATH` | OS state dir | untouched | Directory for built-in Valinor Monitor settings and long-term telemetry (`off` / `none` for in-memory only; env `VALINOR_MONITOR_DATA_DIR`). |
| `--monitor-hw` / `--no-monitor-hw` | on | untouched | Enable or disable built-in Valinor Monitor hardware telemetry (env `VALINOR_MONITOR_HW`). |

### MoE Expert Cache & Routing

| Flag | C++ Default | Autopilot Default | Description |
|---|---|---|---|
| `--moe-cache MODE` | `auto` | `auto` | Adaptively cache the hottest CPU-resident MoE experts in spare VRAM (`auto`, `on`, `soft`, `off`/`0`, or positive `<N>` MiB budget per device). |
| `--moe-cache-expert-parallel N` | `0` | `0` | Split cached MoE expert rows across devices (`0` = disabled; forced off under `LLAMA_TP=1`). |
| `--moe-cache-cpu-overlap auto\|N` | `auto` | `auto` | Number of cached expert rows assigned to CPU per op (`0` keeps all cache hits on GPU, `1..8` forces a CPU share). |
| `--moe-tail-skip R` | `7` (`n_used ≤ 10`), `0` (`n_used > 10`) | `5` (512-expert Qwen3.8), `0` (`hy_v4_flash`), default otherwise | Skip non-resident (missed) experts that every decode token routes only at top-k rank `R` or lower (`0` disables). |
| `-cmoe` / `--cpu-moe` | off | on for `hy_v4_flash`, `nemotron_h_moe`, `nemochonk`, `qwen4exp` | Keep MoE expert weights in host RAM (cached dynamically on GPU via `moe-cache`). |

### RAM Conversation Cache & Checkpoints

| Flag | C++ Default | Autopilot Default | Description |
|---|---|---|---|
| `-cram`, `--cache-ram N` | `8192` (`0` if model > RAM) | Continuous free-RAM formula: `45%` (Linux) / `40%` (Win) of headroom above 4 GiB up to `32768 MiB` (`30%`/`25%` up to `12288` with disk PLE; `≤ 8192` Strix Halo; `0` under `PARTIAL_ARENA`/`WIN_ARENA` or headroom `< 6 GiB`) | Maximum RAM (MiB) for Strata-style parked conversations (`0` = off, `-1` = unlimited). |
| `--cache-ram-min-tokens N` | `4096` | `4096` | Minimum prompt length (tokens) required to park a conversation in RAM (`0` = no minimum). |
| `--cache-ram-park-gain N` | `2048` | `2048` | Minimum unique tokens beyond the incoming prefix match required before parking an outgoing slot. |
| `--cache-ram-slots N` | `0` | `0` | Maximum number of parked conversations (`0` = unlimited, bounded by `--cache-ram`). |
| `--cache-ram-headroom-mib N` | `4096` | `4096` | Minimum live host/cgroup free RAM (MiB) required before parking a conversation (`0` = disabled). |
| `--cache-ram-park-checkpoints N` | `2` | `2` (`1` if `cache_ram ≤ 2048`, `0` if `cache_ram=0`) | Max context checkpoints kept per parked conversation (`-1` = keep all, `0` = drop all). |
| `-ctxcp`, `--ctx-checkpoints N` | `32` | `8` (`4` under `PARTIAL_ARENA`/`cache_ram ≤ 2048`, `2` if `< 36 GiB` avail under `PARTIAL_ARENA`) | Max context checkpoints created per active slot. |

### Unified KV Cache, Host-Mapped Sparse KV & Multi-Sequence Concurrency

| Flag | C++ Default | Autopilot Default | Description |
|---|---|---|---|
| `-kvu`, `--kv-unified` | off (`on` if slots=auto) | off (`--parallel 1`); auto-`on` when `--parallel > 1` | Share a single unified KV buffer across all parallel slots (keeps sparse `pos_mode` active on hybrid MoE models). |
| `--decode-deadline-ms N` | `0` (off) | `0` (`--parallel 1`); `200` when `--parallel > 1` | Target max decoder inter-step gap (ms) during concurrent prefill: interleaves pure decode bursts with shortest-remaining-first bounded prefill turns (`0` disables; env `LLAMA_ARG_DECODE_DEADLINE_MS` / `LLAMA_DECODE_DEADLINE_MS`). |
| `--kv-unified-per-slot N` | unset (`0`) | unset | Per-slot context cap when using `--kv-unified`; if `-c` is unset, sizes shared KV pool to `n_parallel × N`. |
| `--kv-host-sparse` / `--no-kv-host-sparse` | off | **Off** on `muse-glimmer`, `nemotron_h_moe`, `hy_v4_flash`, Strix Halo, and high-VRAM `2× 20+ GiB` TP through 512K (auto-on at ≥ 3.5 GiB & ≥ 22% post-dense VRAM/GPU); auto-on for 1× or ≤ 16 GiB/card discrete GPUs (`qwen4exp`/`nemochonk`) when RAM affords it and ctx > 262K (`< 32 GiB`) or sparse KV ≥ 1.5 GiB & ≥ 14% post-dense VRAM | Keep sparse attention layers' K/V cache in GPU-mapped pinned host RAM (`ROCm<n>_Mapped` / `CUDA<n>_Mapped`), freeing 1.6–8.3 GiB/GPU for `moe-cache` while keeping single-split GPU graph decode. |
| `--ubatch-fit-nkv` / `--no-ubatch-fit-nkv` | off | Auto-enabled on all MoE models (`qwen4exp`, `nemochonk`, `nemotron_h_moe`, `hy_v4_flash`) | Scale prompt `ubatch_fit` compute-buffer estimates by live occupied `n_kv` bucket (`16K..480K/512K/1M`) instead of full `-c`, unlocking up to 3.4× faster prefill on 512K–1M servers. |
| `--mmproj-lazy-gpu` / `--no-mmproj-lazy-gpu` | off | Auto-enabled on discrete-GPU MoE models when RAM fits `experts + mmproj + margin + 2 GiB` | Keep multimodal projector (`--mmproj`) weights in pinned host RAM (`0 MiB` idle VRAM), staging into a transient `moe-cache` VRAM borrow on demand during image/audio encoding (`~18–140 ms`) and releasing afterward. |
| `--mmproj-gpu-ttl SEC` | `0` | `0` (`10` on multi-slot dense `muse-glimmer` with `--mmproj-lazy-gpu`) | Seconds to retain lazy-loaded `--mmproj` weights in VRAM after encoding before releasing back to `moe-cache` (`0` = release immediately; polled each `pre_decode` tick). |

### Speculative Decoding (DFlash2 / DFly2.1 / DSpine / DSpine2 / MTP)

| Flag | C++ Default | Autopilot Default | Description |
|---|---|---|---|
| `-md`, `--spec-draft-model FNAME` | unused | — | Path to draft GGUF (DFlash2, DFly2.1, DSpine, DSpine2, or MTP). |
| `--spec-type LIST` | `none` | `draft-dflash`, `draft-dfly2`, `draft-dspine2`, or `draft-mtp` (auto-detected from `-md`) | Comma-separated speculative decoding type(s) (e.g. `draft-dflash`, `draft-dfly2`, `draft-dspine2`, `draft-mtp`, `ngram-simple,draft-mtp`). |
| `--spec-draft-vocab FNAME` | unused | Auto-discovers `nemochonk-en65k.bin` / `draft-vocab.bin` for NemoChonk | Path to little-endian `int32` token ID list used to cut the draft LM head (FR-Spec). |
| `--spec-draft-n-max N` | `16` | `15` (single-slot RDNA3/4 WMMA Muse-Glimmer tree; `4` non-WMMA; `7` multi-slot), `7` (Cascade-3 / Qwen4 causal / NemoChonk / Hy4.1-flash DFly2.1 / DSpine2 / Muse MTP), `6` (non-causal Qwen3.8 DFlash2), `4` (Qwen MTP), `2` (NemoChonk MTP) | Maximum number of draft tokens proposed per step. |
| `--spec-draft-n-min N` | `0` | `1` (NemoChonk), `0` otherwise | Minimum number of draft tokens proposed per step. |
| `--spec-draft-p-min P` | `0.75` | `0.0` (DFlash2 / DFly2.1 / DSpine2 / NemoChonk MTP) | Minimum draft probability threshold for greedy speculative decoding. |
| `-ubd`, `--ubatch-size-draft N` | `512` | `256` (Qwen / Cascade-3 / Muse-Glimmer DFlash2 & MTP) | Physical micro-batch size for the draft model. |
| `-ctkd` / `-ctvd TYPE` | `f16` | `q8_0` / `q8_0` (Qwen / Cascade-3 / Muse-Glimmer DFlash2 & MTP) | KV cache data type for draft model K / V. |
| `--spec-skip-prefill-taps` / `--no-spec-skip-prefill-taps` | off | Auto-enabled on single-slot native DFlash2/DSpine MoE models when `--spec-prefill-evict > 0` or `ctx ≥ 65536` | Skip target `layer_inp` tap emission and extraction on non-tail prompt chunks, saving ~49 MiB fixed compute buffer during long prefill. |
| `--spec-prefill-evict N` | `0` (off) | `16384` on single-slot native DFlash2/DSpine discrete-GPU MoE (`< 22 GiB` free VRAM, or `< 32 GiB` at `≥ 512K` ctx) when `!PARTIAL_ARENA` & `headroom ≥ shadow + 2 GiB` | Keep native GPU DFlash2/DSpine weights in a pinned host shadow and borrow VRAM from `moe-cache` only outside long prompts (`> N` remaining tokens), reclaiming `~580–1,123 MiB` of hot prefill/expert VRAM with `~11–58 ms` restore. |

---

## Environment Variables

### Autopilot, Memory Daemon & GPU Visibility

| Variable | C++ Default | Autopilot Default | Description |
|---|---|---|---|
| `VALINOR_AUTO` | `1` | `1` | Set to `0` to disable Valinor Autopilot completely (same as `--valinor-auto off`). |
| `VALINOR_CPU_VARIANT` | auto (CPUID + OS XCR0) | auto | On multi-variant release builds (`GGML_CPU_MULTI_VARIANT=ON`), override the runtime-selected x86-64 CPU backend variant (`sse42`, `haswell`, `alderlake`, `icelake`, `zen4`, `sapphirerapids`). Ignored with a warning if unsupported by CPU/OS unless `VALINOR_CPU_VARIANT_FORCE=1`. |
| `VALINOR_NEXTGEN_PERF` | `1` | `1` | Master toggle for Valinor's verified RDNA3/RDNA4 performance profile (set `0` to opt out; individual env vars always override). |
| `VALINOR_MEMD_SOCK` | unset | untouched (RAM credit detected on Linux) | Unix socket path for `valinor-memd` persistent RAM-backed GGUF model holder on Linux. |
| `HIP_VISIBLE_DEVICES` | unset | Reorders larger-VRAM GPU to rank 0 on mixed pairs and hides iGPUs/busy cards when unset | Comma-separated AMD GPU indices visible to ROCm/HIP. Setting explicitly preserves your GPU order (e.g., `0` forces single-GPU). |
| `ROCR_VISIBLE_DEVICES` | unset | untouched | Low-level ROCr device visibility filter (respected by Autopilot if set). |
| `GPU_MAX_HW_QUEUES` | `6` (`5` on Linux RDNA2 `gfx103x`, `3` when `GGML_CUDA_MOE_SHEXP_STREAM != 0`; ROCm default `4`) | untouched (`6` / `5` via `ggml-hip` constructor) | Caps ROCclr hardware queues **per stream priority pool** (`6` normal + `1` low-priority `fill_stream` + `1` internal ROCr = `8` max, staying at the `gfx1100` MES idle ceiling). |
| `DEBUG_HIP_IGNORE_STREAM_PRIORITY` | `0` (set by `ggml-hip` constructor; ROCm 10.2 runtime default is `1`) | untouched | Enables ROCclr stream-priority pool separation so the MoE cache's least-priority `fill_stream` owns a dedicated hardware queue instead of sharing a compute queue with `k_moe_split_wait` / `k_moe_hosted_enter` (prevents shared-queue deadlocks, Valinor #12). Explicit `1` auto-disables `moe_split` and `SHEXP_STREAM` unless forced. |

### 2-GPU Tensor Parallel (`LLAMA_TP` & `GGML_TP`)

| Variable | C++ Default | Autopilot Default | Description |
|---|---|---|---|
| `LLAMA_TP` | `0` | `1` (when 2 free compatible AMD GPUs detected), `0` otherwise | Enable 2-GPU Full Tensor Parallel (`1` = on, `0` = off). |
| `LLAMA_TP_SAME_GPU` | `0` | `0` (opt-in diagnostic) | Run 2 virtual TP ranks on a single physical GPU (requires `LLAMA_TP=1`). |
| `LLAMA_TP_MODEL` | unset (uses `-m`) | unset | Explicit model path for rank 1 (rarely needed; defaults to `-m`). |
| `LLAMA_TP_COMPACT_VRAM` | `1` | `1` | Compact sliced model weight buffers after load, returning ~1.3 GiB/GPU to the MoE expert cache. |
| `LLAMA_TP_VOCAB_SPLIT` | `1` (when `LLAMA_TP=1`) | `1` (`0` for `draft-dfly2` or ggml DFlash fallback without a cut vocab) | Slice the LM head (`output.weight`) across both GPUs. |
| `LLAMA_TP_VOCAB_TOPK` | `1` (when vocab split or single-GPU `vtopk` on) | `1` | Summarize top-128 logits + log-sum-exp on-device (`vtopk`) to avoid full-vocab D2H copies during sampling. |
| `LLAMA_CUDA_GPU_SAMPLER` | `1` | `1` | Execute pure temperature + `min_p` + Gumbel-Max sampling directly on GPU (`0` forces CPU `vtopk` / full-logits sampling; automatically falls back to CPU for grammar, penalties, biases, or `n_probs > 0`). |
| `LLAMA_TP_SHEXP_SPLIT` | `1` (when `LLAMA_TP=1`) | `1` | Slice shared experts across both GPUs. |
| `LLAMA_TP_EXPERT_SPLIT` | `1` (when `LLAMA_TP=1` & `moe-cache` on) | `1` | Give each GPU a disjoint subset of routed MoE experts (~2× combined cached experts). |
| `LLAMA_TP_EXPERT_VRAM` | `0` (`nemochonk`, `nemotron_h_moe`) | `0` | Keep routed experts in host RAM + `moe-cache` (`0`) vs direct VRAM upload (`1`). |
| `LLAMA_TP_EXPERT_VRAM_MARGIN_MB` | `0` | unset | Extra VRAM margin (MiB) reserved when `LLAMA_TP_EXPERT_VRAM=1`. |
| `LLAMA_TP_DRAFT` | `0` | `0` | Opt-in: also TP-split the MTP draft model across both GPUs (normally slower for 1-layer drafts). |
| `GGML_TP_EXPERT_PCT0` | `50` | Auto (~`47`–`48` symmetric w/ draft, ~`54` mixed XTX+XT) | Percentage of routed MoE experts owned by GPU 0 (`1`–`99`). |
| `GGML_TP_EXPERT_COUNT0` | unset | unset | Exact count of routed experts owned by GPU 0 (overrides `GGML_TP_EXPERT_PCT0`). |
| `GGML_TP_FP16` | `1` | `1` | Exchange FP16 hidden partials across PCIe and enable fused `TP_ADD_PEER` decode kernels. |
| `GGML_TP_PREFILL_FP16` | `1` | `1` | Use FP16 partials during prefill TP exchanges. |
| `GGML_TP_PREFILL_Q8` | `1` | `1` | Use Q8-quantized partials during prefill TP exchanges when eligible. |
| `GGML_TP_DECODE_Q8` | `0` | `0` | Opt-in Q8-quantized partials during decode TP exchanges. |
| `GGML_TP_PREFILL_P2P` | `1` | `1` (Linux RDNA3/4 TP=2) | Use direct HIP BAR1 P2P writes for prefill TP exchanges. |
| `GGML_TP_DECODE_P2P` | `0` | `1` (Linux RDNA3/4 TP=2 on non-125B models; `0` on Qwen3.8 125B) | Use direct HIP BAR1 P2P writes for decode TP exchanges. |
| `GGML_TP_FUSE_K1` | `1` | `1` | Fuse `TP_ADD_PEER` allreduce directly into the Hyper-Connection K1/K2 kernel. |
| `GGML_TP_FUSE_RMS_NORM` | `1` | `1` (Linux RDNA3/4 TP=2 `hy_v4_flash`, `nemochonk`) | Fuse `TP_ADD_PEER + RMS_NORM + MUL + Q8_1` across peer GPUs. |
| `GGML_TP_FUSE_WRES` | `1` | `1` (Linux RDNA3/4 TP=2 `nemochonk`) | Fuse `TP_ADD_PEER` into NemoChonk 3-stream residual write/read. |
| `GGML_TP_PREFILL_SDMA` | `1` | `1` | Use SDMA copy path for large prefill TP exchanges. |
| `GGML_TP_SDMA_MIN_TOK` | `1024` | `64` (Linux 2× TP dense `muse-glimmer`), `1024` (MoE) | Minimum token count in a batch to use the SDMA prefill exchange path. |
| `GGML_TP_PREFILL_PIPE` | `1` | `1` | Pipeline prefill TP exchanges across chunks. |
| `GGML_TP_PREFILL_FULLDUP` | `1` | `1` | Use full-duplex peer exchange during prefill. |
| `GGML_TP_SPIN_1BLK` | `1` | `1` | Use single-block spin kernel for low-latency decode TP barrier. |
| `GGML_TP_FORCE_SPIN` | `0` | `0` | Force spin-wait exchange path instead of host/SDMA fallback. |
| `GGML_TP_SPIN_CAP_MS` | `15000` | `15000` | Spin-wait timeout cap (ms) in TP exchange kernels before aborting. |
| `GGML_TP_TIMEOUT_MS` | `15000` | `15000` | Host-side TP exchange timeout (ms). |
| `GGML_TP_NMAX` | `1024` | `1024` | Max token rows per TP exchange slot buffer. |
| `GGML_TP_PAY_NONCOHERENT` | `1` | `1` | Allow non-coherent host-mapped payload buffers for faster PCIe writes. |

### MoE Expert Cache & Host RAM Arena

| Variable | C++ Default | Autopilot Default | Description |
|---|---|---|---|
| `GGML_CUDA_MOE_CACHE_MODE` | `auto` | `auto` | Env equivalent of `--moe-cache` (`auto`, `on`, `soft`, `off`). |
| `GGML_CUDA_MOE_CACHE_RESERVE_MB` | `400` (calculated) | `1024` (`qwen4exp` & `ub ≥ 16384` MoE), `768` (`nemochonk`/`nemotron_h_moe` `ub ≤ 8192` & same-GPU TP), `512` (Linux `hy_v4_flash` `ub ≤ 8192`), `1280` (Win `<11 GiB`), `1536` (Strix Halo) | Extra VRAM (MiB) kept free outside the GPU expert cache (override down to e.g. `512` to maximize decode cache at your own risk). |
| `GGML_CUDA_OOM_SPARE_MB` | `512` (`LLAMA_TP=1`), `0` (1-GPU) | `512` (≥14 GiB free MoE, 1× & 2× TP), `256` (`<14 GiB` free, same-GPU TP, or Linux `hy_v4_flash` `ub ≤ 8192`) | Reusable emergency VRAM spare (split `1/8, 1/8, 3/4`, held back before `moe-cache` sizing; intact blocks returned after eager elided rescues). |
| `GGML_CUDA_MOE_CACHE_PRELOAD` | unset | Auto-discovers `moe-cache-ranking*.bin` in model dir or draft dir | Path to expert heat-ranking `.bin` file used to prefill the GPU cache and host arena. |
| `GGML_CUDA_MOE_CACHE_RANKING_PRELOAD` | unset | unset | Alias for `GGML_CUDA_MOE_CACHE_PRELOAD`. |
| `GGML_CUDA_MOE_ARENA_MARGIN_MB` | `4096` | Free-RAM proportional (`8.5%` Linux / `10%` Win; `11%` / `15%` + active-pressure cushion under SSD streaming) | System RAM (MiB) left free outside the host expert arena on Linux & Windows (sized from currently free RAM). |
| `GGML_CUDA_MOE_ARENA_MB` | `auto` (Linux & Windows) | `auto` (emitted explicitly on Windows `WIN_ARENA`) | Fix the host expert arena to an exact size in MiB (`auto` uses `O_DIRECT` / Win `FILE_FLAG_NO_BUFFERING` arena when experts exceed free RAM; `0` disables the arena and uses OS page cache). |
| `GGML_CUDA_MOE_ARENA_PIN` | `1` | `1` | Windows arena: register committed arena pieces with `hipHostRegister` up to safe WDDM GART cap (`0` uses staged `VirtualAlloc` only). |
| `GGML_CUDA_MOE_ARENA_PIN_MAX_MB` | `~48% RAM - 2 GiB` | unset | Windows arena: cap on pinned (`hipHostRegister`) arena MiB; any committed arena slots above this cap stay in RAM and stage through the pinned bounce buffer. |
| `GGML_CUDA_MOE_ARENA_SEED` | `1` | `1` | Pre-fill host arena slots from SSD at startup (`0` skips startup seed and populates lazily on demand). |
| `LLAMA_PLE_RAM` | auto (`host + ple + 2×margin ≤ room`) | auto (emits `0` when PLE doesn't fit alongside experts + requested `--cache-ram`) | Load `per_layer_token_embd` n-gram / Engram table (Qwen3.8 / Hy4.1-flash) into RAM (`1` = force RAM, `0` = keep mmap'd in OS page cache / Windows Standby). |
| `LLAMA_WIN_KEEP_WS` | `0` | `0` | Windows diagnostic: set `1` to keep faulted disk-backed lazy tensor (PLE) pages in the active process working set instead of releasing them to Standby via `VirtualUnlock`. |
| `GGML_CUDA_MOE_MLOCK` | `1` | `1` | Lock host-arena experts in RAM (`mlock`) so Linux compaction cannot move them (`0` disables). |
| `GGML_CUDA_MOE_PIN` | `1` | `1` | Register host expert memory with the GPU driver for zero-copy DMA (`0` disables). |
| `GGML_CUDA_MOE_GPU_FAST` | `1` under `LLAMA_TP=1`, `0` on 1-GPU | `1` (TP=2 MoE) | Enable GPU-direct fast-path MoE execution when all active experts are cache hits. |
| `GGML_CUDA_MOE_SHEXP_STREAM` | `0` | `0` (all GPUs & architectures) | Legacy side-stream shared-expert overlap (`0` = off; `5` disabled by default due to ROCm 10.2 HIP graph capture regression/deadlock). |
| `GGML_CUDA_MOE_TAIL_SKIP` | `7` (`n_used ≤ 10`), `0` (`n_used > 10`) | `5` (512-expert Qwen3.8), `0` (`hy_v4_flash`) | Env equivalent of `--moe-tail-skip`. |
| `GGML_CUDA_MOE_RING_PREFILL` | `900` (NVIDIA/auto) | `1024` / `512` / `256` (`hy_v4_flash`) | MiB budget for unpacked prefill expert ring in borrowed `moe-cache` zones (`0` disables). |
| `GGML_CUDA_MOE_RING_LOOKAHEAD` | `0` | `1` (`hy_v4_flash`) | 1-layer-ahead unpacked prefill ring staging. |
| `GGML_CUDA_MOE_RING_PROMOTE` | `0` | `1` (`nemochonk`, `nemotron_h_moe`), `0` (`hy_v4_flash`) | Promote intact experts from the prefill ring back into the GPU decode cache. |
| `GGML_CUDA_MOE_FUSE_MERGE_REDUCE` | `0` | `1` (`hy_v4_flash`, `nemochonk`, `nemotron_h_moe`) | Fuse routed MoE merge + reduction step on GPU. |
| `GGML_CUDA_MOE_PREFILL_SCRATCH_BORROW` | `0` | `1` (all MoE models) | Borrow transient `moe-cache` slots for prefill scratch and arm background rewarm immediately on return. |
| `GGML_CUDA_MOE_PREFILL_CPU_SPLIT` | `0` | `1` (1× GPU `nemochonk`) | Split cold prefill experts across CPU + GPU ring concurrently on single-GPU setups (`0` on TP=2 to avoid CPU pool contention). |
| `GGML_CUDA_MOE_PREFILL_CPU_MAX_TASKS` | `32768` | `32768` | Max token-expert task budget for CPU prefill overlap. |
| `GGML_CUDA_MOE_TP_MERGE_CPU` | `1` | `1` (2× TP `hy_v4_flash`) | Co-batch GPU 0 + GPU 1 cold-expert CPU misses on the same layer into a single OpenMP dispatch (`GGML_CUDA_MOE_TP_PEER_WAIT_US`, default `18`). |
| `GGML_CPU_MOE_FUSED_GU` | `1` | `1` (`hy_v4_flash`) | Fuse AVX2 CPU `gate + up + swiglu_clamp + q8_0` per 32-row block (`0` disables). |
| `GGML_CUDA_MOE_SMOOTH_SWAP` | `0` | `1` (Windows RDNA3/4) | Smooth `moe-cache` eviction cadence to reduce WDDM PCIe bursts. |
| `GGML_CUDA_MOE_CACHE_KV_LEND` | `1` | `1` | Lend unused tail of the KV cache to the GPU expert cache until context grows into it (host-mapped sparse KV layers are skipped automatically). |
| `LLAMA_KV_HOST_SPARSE` / `LLAMA_ARG_KV_HOST_SPARSE` | `0` | Auto (`0` or `1`, see `--kv-host-sparse`) | Env equivalent of `--kv-host-sparse` (`1` = force on, `0` = force off). |
| `LLAMA_KV_HOST_STAGE_MAX_MB` | `600` | `600` | Per-tensor VRAM cap (MiB) for one-copy-per-layer prefill staging of host-mapped sparse K/V (`0` disables staging and reads directly over PCIe). |
| `LLAMA_UBATCH_FIT_BY_NKV` / `LLAMA_ARG_UBATCH_FIT_NKV` | `0` | `1` on all MoE models (`qwen4exp`, `nemochonk`, `nemotron_h_moe`, `hy_v4_flash`) | Env equivalent of `--ubatch-fit-nkv` (`1` = force on, `0` = force off). |
| `LLAMA_MMPROJ_LAZY_GPU` / `LLAMA_ARG_MMPROJ_LAZY_GPU` | `0` | Auto (`1` on discrete-GPU MoE when RAM affords it) | Env equivalent of `--mmproj-lazy-gpu` (`1` = force on, `0` = force off). |
| `LLAMA_MMPROJ_GPU_TTL` / `LLAMA_ARG_MMPROJ_GPU_TTL` | `0` | `0` (`10` on multi-slot `muse-glimmer` with lazy GPU) | Env equivalent of `--mmproj-gpu-ttl` (seconds to keep lazy `mmproj` weights in VRAM after encoding). |
| `GGML_MOE_CACHE_EXPERT_SPLIT` | `0` (forced `0` under `LLAMA_TP=1`) | `0` | Env equivalent of `--moe-cache-expert-parallel`. |
| `GGML_MOE_CACHE_LAYER_DEVICE` | `0` | `0` | Experimental (with `LLAMA_STAGES=0`): use a second GPU purely as extra expert cache. |

### Speculative Decoding (DFlash2, DFly2.1, DSpine, DSpine2, MTP)

| Variable | C++ Default | Autopilot Default | Description |
|---|---|---|---|
| `LLAMA_DFLASH_NATIVE` | `1` | `1` | Use Valinor's native RDNA3/RDNA4 GPU DFlash2 engine (supports up to 32 concurrent slots; `0` forces ggml fallback). |
| `LLAMA_DFLASH_TREE` | `0` | `1` (single-slot `muse-glimmer` DFlash2) | Enable 15-node branching tree speculative verification (`LLAMA_DFLASH_TREE_ALPHA`, default `0.7`; `LLAMA_DFLASH_TREE_MINP`, Autopilot `0.02` on Muse; `LLAMA_DFLASH_TREE_PAD`, default `1` for fixed `n_tokens=16` BFS graph reuse; `LLAMA_DFLASH_TREE_DFS`, default `0`). |
| `LLAMA_DFLASH_CB_HOST` | `0` | `1` (discrete-GPU `muse-glimmer` DFlash2) | Store DFlash2 selector codebooks in GPU-mapped host RAM to save ~200 MiB VRAM. |
| `LLAMA_DFLASH_LOOKUP_CHAIN` / `LLAMA_DFLASH_COPY_SKIP` | `0` / `0` | `15` / `6` (`muse-glimmer` WMMA), `7` / `6` (`nemochonk`, non-WMMA Muse) | Tuning knobs for speculative n-gram lookup chaining and copy-skip optimization. |
| `LLAMA_SPEC_CONC_NMAX` | auto (`3,3,0,0` dense; `7,5,3,2` MoE) | auto | Comma-separated 4-tuple of max draft tokens per active slot bucket (`S=2`, `S=3..4`, `S=5..6`, `S≥7`); `0` cleanly bypasses drafting with zero per-step overhead. |
| `LLAMA_DECODE_DEADLINE_MS` | `0` | `200` when `--parallel > 1`, `0` otherwise | Runtime override for `--decode-deadline-ms` (`0` disables preemptive chunking). |
| `LLAMA_DFLASH_NT` | `0` | `1` (Qwen / Cascade-3 / Muse-Glimmer DFlash2) | Use non-temporal loads (`HIP_NT`) in RDNA3 `Q8_0` DFlash2 GEMMs. |
| `LLAMA_DFLASH_HEAD_Q4` | `0` | `1` (NemoChonk / Cascade-3 / Muse-Glimmer DFlash2) | Quantize the DFlash2 draft LM head to `Q4_0` on load to save VRAM. |
| `LLAMA_DFLASH_WEIGHT_Q4` | `0` | `1` (Cascade-3 / Muse-Glimmer DFlash2), `0` otherwise | Quantize DFlash2 draft block weights to `Q4_0` on load to save VRAM. |
| `LLAMA_DFLASH_G` | model default | Auto-calibrated on Cascade-3 (`5.2..6.6` 2× TP / `7.0..11.2` 1×) & Muse-Glimmer | Comma-separated verification-cost curve (ms) for adaptive DFlash2 draft length selection. |
| `LLAMA_DFLASH_CONF` | `0` (disabled) | `0.20` (NemoChonk DFlash2) | Confidence cutoff for adaptive DFlash2 draft length. |
| `LLAMA_DFLASH_FULL_WINDOW` | `0` | `4096` (NemoChonk DFlash2) | Full-attention KV ring window size for NemoChonk DFlash2. |
| `LLAMA_DFLASH_CAL_FILE` | unset | unset | Optional calibration table file for sampled DFlash2 draft-length tuning. |
| `LLAMA_DFLASH_FP16_RING` | `1` | `1` | Store DFlash2 KV ring in FP16 (halves ring VRAM & bandwidth). |
| `LLAMA_DFLASH_SKIP_TAPS` / `LLAMA_ARG_SPEC_SKIP_PREFILL_TAPS` | `0` | Auto (`1` on single-slot native DFlash2/DSpine MoE when eviction is on or `ctx ≥ 65536`) | Env equivalent of `--spec-skip-prefill-taps`. |
| `LLAMA_DFLASH_PREFILL_EVICT_TOKENS` / `LLAMA_ARG_SPEC_PREFILL_EVICT` | `0` | Auto (`16384` on discrete-GPU MoE with `< 22 GiB` free VRAM or `≥ 512K` ctx when RAM affords it) | Env equivalent of `--spec-prefill-evict N` (`0` = off). |
| `LLAMA_DFLY_ADAPT` | `0` | `1` (`hy_v4_flash` + DFly2.1) | Enable expected-tokens/ms adaptive draft-length selection using DFly2.1's confidence head (`dfly_conf`). |
| `LLAMA_DFLY_JOINT` | `0` | `1` (`hy_v4_flash` + DFly2.1) | Enable joint confidence-head survival scoring for DFly2.1 adaptive drafting. |
| `LLAMA_DFLY_G` | model default | `18.0,2.6,2.5` (2× TP) / `32.0,8.0,2.5` (1× GPU) | Verification cost curve `g0,slope,t_draft` (ms) for DFly2.1 adaptive gating. |
| `LLAMA_DFLY_CONF` | `0` | unset | Fixed confidence cutoff override for DFly2.1 (when `LLAMA_DFLY_ADAPT=0`). |
| `LLAMA_DSPINE_NATIVE` | `1` | `1` | Use native RDNA3 GPU DSpine engine for NemoChonk DSpine drafters (`0` forces fallback). |
| `LLAMA_DSPINE_WINDOW` | `0` | unset | Override sliding window size for DSpine drafter. |
| `LLAMA_DSPINE2_HEAD_Q4` | `0` | `0` | Quantize DSpine2 draft LM head to `Q4_0` to save VRAM. |
| `LLAMA_MTP_ADAPT` | `1` | `1` | Enable token-by-token adaptive MTP draft length (`0` drafts fixed `--spec-draft-n-max` every step). |
| `LLAMA_MTP_WINDOW` | `0` (disabled) | `4096` (MTP) | Sliding window size for MTP draft KV cache. |

### RDNA3/RDNA4 Kernels, Model Paths & Pipeline Stages

| Variable | C++ Default | Autopilot Default | Description |
|---|---|---|---|
| `GGML_CUDA_RDNA_HEAD` | `1` | `1` | Enable RDNA3/4 Wave32 LM-head GEMV kernel optimization. |
| `GGML_CUDA_EMBED_MAPPED_HOST` | `0` | `1` (RDNA3/4) | Map host token embedding lookups into GPU address space on RDNA3/4. |
| `GGML_CUDA_ROUTER_F16_PAIR` | `0` | `1` (RDNA3/4 MoE models) | Use FP16-pair WMMA router projections on MoE models (kept off on dense `muse-glimmer`). |
| `GGML_CUDA_MOE_ROUTER_F32` | `0` | `1` (`nemochonk`, `nemotron_h_moe`) | Keep MoE router projection in FP32 for exact top-k parity. |
| `GGML_CPU_WIN_PIN` | `0` | `1` (Windows) | Pin Windows CPU worker threads to avoid core migration jitter. |
| `GGML_CUDA_Q4K_PLANAR` | `0` | `1` (RDNA3/4 `Q4_K`-majority `muse-glimmer`) | In-place 32-row tiled planar `Q4_K` FP16 WMMA decode/SwiGLU/multi-mat/prefill engine (`0` extra VRAM, eliminates `quantize_q8_1`, tiled through `M <= 128`, plus fused prefill `SwiGLU→F16`, persistent 32 MiB F16-X cache, and `N <= 512` small-N tile). |
| `GGML_CUDA_Q4K_HOST_STREAM` | `0` | `1` (tight discrete GPU `muse-glimmer` `Q4_K` under `DENSE_HOST_STREAM`) | Keep mapped-host `ROCm_Host` `Q4_K` weights on the GPU backend (`0` CPU graph splits, `0` VRAM weight copy) with CPU in-place planar repack, zero-copy HIP-Graph decode over PCIe, and async double-buffered ping-pong H2D prefill (`0` disables). |
| `GGML_CUDA_Q4K_PLANAR_LDS_SK` | `0` | `0` | Opt-in 512-thread LDS split-K planar `Q4_K` GEMV variant (`0` = 64-thread default, `1`/`2` = experimental LDS split-K). |
| `GGML_CUDA_MUSE_FUSE` | `1` | `1` | Fuse Muse-Glimmer post-norm + residual add + pre-norm (`k_rms_norm_add_rms_norm_mul_f32`) and planar `Q4_K` LM-head `scale` + `tanh` logit-softcap epilogue (`0` disables). |
| `GGML_CUDA_FATTN_RDNA_GQA16` | `1` | `1` | Dedicated Wave32 RDNA3/RDNA4 FP16 GQA-8/16 decode FlashAttention (`DKQ=DV=128`, `T ≤ 16`) with single-buffered LDS, active-window scan, and fused `sigmoid(gate) * out` reduction (`0` disables; `GGML_CUDA_FATTN_RDNA_GQA16_MAX_KV` caps `n_kv`, default `3584`). |
| `GGML_CUDA_FATTN_RDNA4_PREFILL` | `1` | `1` (`gfx12xx` RDNA4) | Dedicated Wave32 RDNA4 (`gfx12xx`) FlashAttention-2 prefill kernel (`DKQ=DV=128`, `M ≥ 64`, `GQA_PACK ∈ {16, 8, 4}`, `F16/F16` + inline `Q8_0/Q4_0` & `Q8_0/Q8_0` KV) with XOR-swizzled 32 KiB LDS and wrapped-SWA interior `-inf` ring gap-skip (`0` disables). |
| `GGML_CUDA_ATTN_QKV_PREP` | `1` | `1` | Fuse Q/K RMSNorm + optional normal/NeoX RoPE + FP16 K/V cache `SET_ROWS` (`head_dim=128`) into a single zero-LDS Wave32 kernel (`0` disables; live-toggleable via `/dev/reconfigure`). |
| `GGML_CUDA_VTOPK_FAST` | `1` | `1` | Two-stage split-row Wave32 `vtopk` top-128 summarizer (`k_vtopk_split_pass0` + `k_vtopk_merge`, `0` falls back to single-CTA per row). |
| `GGML_CUDA_WRES_FUSE_WRITE_READ` | `1` | `1` (`nemochonk`) | Fuse NemoChonk 3-stream residual write + next-layer read + RMSNorm (`GGML_CUDA_WRES_FUSE_MAX_T`, default `0` = unlimited). |
| `LLAMA_NEMOCHONK_PREFILL_HOIST` | `1` | `1` (`nemochonk`) | Hoist NemoChonk prefill router + `topk_moe` + `latent_down` ahead of GDP/MQA so async routing & activation D2H overlap the mixer (`0` disables; `GGML_CUDA_NC_HOIST_X_FIRST=1` queues latent D2H ahead of routing ids for uncontested SDMA overlap, live-toggleable via `/dev/reconfigure`). |
| `GGML_CUDA_NEMOCHONK_PREFILL_RING` | `0` | `1` (`nemochonk`, `nemotron_h_moe`) | Enable ungated MoE prefill expert ring streaming. |
| `GGML_CUDA_NEMOCHONK_PREFILL_NVME_OVERLAP` | `1` | `1` | Overlap async `O_DIRECT` NVMe reads with VRAM/RAM expert execution during Linux 1× `PARTIAL_ARENA` NemoChonk prefill (`0` disables; live-toggleable via `/dev/reconfigure`). |
| `GGML_MOE_SPARSE_W2` | `0` | `1` (`nemochonk`) | Enable spill-free 32-row AVX2 sparse-W2 CPU MoE path for NemoChonk. |
| `GGML_CUDA_GDP_FUSED_DECODE` | `0` | `1` (RDNA3/4 `nemochonk`) | Use zero-spill register-resident fused GDP decode kernel on RDNA3/4. |
| `LLAMA_NEMOCHONK_GDP_REPLAY` | `0` | `1` (`nemochonk` w/ draft) | Use compact GDP state replay for speculative verification rollback. |
| `GGML_CUDA_GDP_WMMA` | `0` | `0` | Opt-in RDNA3/RDNA4 chunked WMMA rank-3 Householder GDP prefill kernel (`1` enables; `GGML_CUDA_GDP_WMMA_DUAL=1` selects dual-FP16 tiles vs `0` single-FP16; default `0` uses the faster warp-only FP32 kernel). |
| `GGML_CUDA_MOE_FUSE_SHEXP_LAUNCH` | `0` | `0` | Opt-in single-stream fused routed + shared-expert decode kernel for ungated MoE (`0` = default grouped `moe_cache_mmv`; independent of `GGML_CUDA_NEMOCHONK_FUSE_ROUTER_LATENT`, default `0`). |
| `GGML_CUDA_QUANT_WMMA` | `0` | `1` (RDNA3/4 `muse-glimmer`) | Universal 28-quant FP16 WMMA engine (25-quant in-place 64-row Planar64 with 625-pair fused SwiGLU & heterogeneous multi-mat + Tier-2 unrepacked fallback; sub-knobs: `GGML_CUDA_QUANT_WMMA_PLANAR`, `GGML_CUDA_QUANT_WMMA_GLU`, `GGML_CUDA_QUANT_WMMA_PREFILL`, `GGML_CUDA_QUANT_WMMA_TWG`). |
| `GGML_CUDA_HY4_*_FUSE` | `1` | `1` (`hy_v4_flash`) | Hy4.1-flash fused HIP kernels (each live-toggleable, default `1`): `GGML_CUDA_HY4_KPOOL_FUSE`, `GGML_CUDA_HY4_IMROPE_FUSE`, `GGML_CUDA_HY4_IHC_FUSE`, `GGML_CUDA_HY4_ENGRAM_FUSE`, `GGML_CUDA_HY4_TOPK_MASK_FUSE`, `GGML_CUDA_HY4_HC_ACT_FUSE`, `GGML_CUDA_HY4_UNARY_Q8_FUSE`. |
| `LLAMA_FA_INLINE_KV` | `1` | `1` | Enable inline `Q8_0`/`Q4_0` and `Q8_0`/`Q8_0` KV dequantization inside the WMMA FlashAttention kernel (`0` forces legacy fallback). |
| `LLAMA_KV_PAD` | auto (`256` on dense `muse-glimmer` multi-slot) | auto | Coarse `n_kv` padding quantum to maximize HIP Graph reuse across concurrent decode streams. |
| `GGML_CUDA_MMVQ_MAX_BATCH` | `8` | `8` | Maximum batch-M token count routed to MMVQ before switching to MMQ/WMMA GEMM. |
| `GGML_CUDA_QWEN4_HC_DP4A` | `0` | `1` (RDNA3 `qwen4exp`) | Use DP4A quantized Hyper-Connection kernels on RDNA3. |
| `GGML_CUDA_QWEN4_HC_REPACK` | `0` | `3` (RDNA3 `qwen4exp`) | In-place weight repacking mode for Qwen3.8/Qwen4 Hyper-Connection kernels. |
| `GGML_CUDA_MMQ_J_MAX` | `128` | `64` (RDNA3 `qwen4exp`) | Maximum MMQ tile J-dimension on RDNA3 (`8`–`128`). |
| `GGML_CUDA_NEMOCHONK_PREFILL_F16` | `1` | `1` | Enable fused RDNA3/RDNA4 FP16 WMMA streaming prefill for ungated MoE (`nemochonk`, `nemotron_h_moe`; `0` = kill switch). |
| `GGML_CUDA_NEMOCHONK_PREFILL_CHUNK` | auto | auto | Override chunk size for ungated MoE streaming prefill. |
| `GGML_CUDA_SSM_SSD` | `1` | `1` (`nemotron_h_moe`) | Enable Mamba-2 SSD chunked matmul prefill on AMD HIP with unbounded slab-streaming parallel prefix scan and hybrid `K`-tail speculative rollback (`0` falls back to sequential `ssm_scan`; live-toggleable via `/dev/reconfigure`). |
| `GGML_CUDA_SSM_CONV_BIAS_FUSE` | `1` | `1` (`nemotron_h_moe`) | Fuse optional `ssm_conv1d` bias add + `SiLU` directly into `ssm_conv_cached_f32` / `ssm_conv_cached_long_f32` (`0` disables; live-toggleable via `/dev/reconfigure`). |
| `GGML_CUDA_SSM_DT_FUSE` | `1` | `1` (`nemotron_h_moe`) | Fuse strided `dt` `CONT` + `ssm_dt.bias` `ADD` directly into `SSM_SCAN` (+ optional state `CPY`) (`0` disables; live-toggleable via `/dev/reconfigure`). |
| `GGML_CUDA_MAMBA2_POST_FUSE` | `1` | `1` (`nemotron_h_moe`) | Fuse `mul(x, ssm_d) -> add -> cont(z) -> swiglu_split -> grouped RMSNorm * ssm_norm` + direct `Q8_1` output quantization (`0` disables; live-toggleable via `/dev/reconfigure`). |
| `LLAMA_STAGES` | auto (forced `0` under `LLAMA_TP=1`) | `0` (under TP=2) | Upstream 2-stage pipeline mode across two GPUs when `LLAMA_TP=0` (`0` = plain layer split). |
| `LLAMA_STAGES_FULL_UBATCH_FROM` | `0` (off) | `0` | Pipeline stages: run full ubatch per stage for prompts ≥ N tokens. |

---

## Diagnostic & Verification Environment Variables

Useful for debugging, profiling, or verifying numerical parity (all default to `0` / off):

| Variable | Default | Description |
|---|---|---|
| `LLAMA_TP_VOCAB_TOPK_VERIFY` | `0` | Cross-check `vtopk` on-device top-k results against full-vocab logits and log any mismatches. |
| `LLAMA_TP_VOCAB_TOPK_STATS` | `0` | Print `vtopk` hit/fallback statistics. |
| `LLAMA_TP_TRACE` | `0` | Print TP tensor-slicing and exchange trace logs. |
| `LLAMA_TP_NO_SLICE` | `0` | Debug bisect: disable weight slicing under `LLAMA_TP=1`. |
| `LLAMA_TP_NO_SUM` | `0` | Debug bisect: skip cross-GPU partial reduction under `LLAMA_TP=1`. |
| `GGML_TP_TIME` | `0` | Print TP exchange timing every `GGML_TP_TIME_N` (default `96`) calls. |
| `GGML_TP_FUSE_STATS` | `0` | Print fused `TP_ADD_PEER + K1` kernel statistics. |
| `GGML_CUDA_HY4_FUSE_DIAG` | `0` | Print Hy4.1-flash fused kernel dispatch counts. |
| `GGML_CUDA_MOE_CACHE_VERIFY` | `0` | Verify GPU expert cache contents against host source tensors. |
| `GGML_CUDA_MOE_HOSTED_STATS` | `0` | Print hosted-MoE GPU hit / CPU miss / DMA transfer statistics. |
| `GGML_CUDA_RESCUE_OOM_INJECT` | `0` | Force eager `ggml_cuda_elided_rescue` allocations through the OOM fallback path (transient `moe-cache` borrow / reusable spare) for testing. |
| `LLAMA_DFLASH_STATS` | `0` | Print DFlash2 acceptance and step statistics. |
| `LLAMA_DFLASH_ROUND_TIMING` | `0` | Print per-round DFlash2 latency breakdown. |
| `LLAMA_MTP_STATS` | `0` | Print MTP acceptance and adaptive draft-length statistics. |
| `LLAMA_SPEC_TIMING` | `0` | Print speculative decoding verification timing breakdown. |
| `LLAMA_SPEC_PROMPT_COPY` | `0` | Force legacy full text-token prompt copy for speculative drafting (`0` borrows `server_tokens::text_tokens_view()` zero-copy for text-only prompts). |
| `LLAMA_KV_CACHE_DEBUG` | `0` | Print verbose KV cache state/parking debug logs. |
