# Valinor Benchmarks & Evaluation Results

All Valinor measurements below were recorded on the same test host unless noted otherwise:
**1× and 2× AMD Radeon RX 7900 XT (20 GiB, `gfx1100`)**, AMD Ryzen Threadripper 2920X, 128 GiB DDR4-2933, ROCm 10.2.

For the cross-family overview graphic, see the top of the [README](../README.md). For cross-rig hardware report tables across GPUs/CPUs/RAM configs, see [HARDWARE-REPORTS.md](HARDWARE-REPORTS.md). Each model family section below includes its full BetterBench category breakdown card.

---

## Tencent Hy4.1-flash (BetterBench `--quick`)

<p align="center"><img src="../media/hy41-flash-betterbench-card.png" alt="Hy4.1-flash IQ2_M on 7900 XT — BetterBench DFly2.1 &amp; No-Draft Results" width="100%"></p>

### 1× vs 2× RX 7900 XT (20 / 40 GiB, Linux ROCm 10.2, Zero-Flag Valinor Autopilot)

Measured Dec 24, 2026 with BetterBench v26.12.2.2 (`--quick`, corpus v1.0, `T=0.7`, cold prefix cache, `131k` context, `-ctk q8_0 -ctv q8_0`, `-b 8192 -ub 8192`, auto-discovered `moe-cache-ranking.bin`, Valinor Autopilot ON, zero CLI tuning flags; [`Xylolabs/Hy4.1-flash-GGUF`](https://huggingface.co/Xylolabs/Hy4.1-flash-GGUF) `IQ2_M` `91.90 GB` = `46.0 GiB` MoE + `33.1 GiB` Engram PLE + `6.5 GiB` dense; bundled **DFly2.1** latent-context drafter converted & quantized to `Q4_0` `463 MiB` VRAM with adaptive expected-tokens/ms confidence gating `LLAMA_DFLY_ADAPT=1`):

| Config (131k ctx, RX 7900 XT) | Weighted Decode | tok/upd | p99 | TTFT p50 | JSON | File Edit | Math | Code | Summary | Prose | Reasoning | Chat | Hit | Prefill (`2k` / `8k` / `16k` / `32k` / `64k`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **2× TP · `IQ2_M` + `DFly2.1-Q4_0`** | **57.7 t/s** *(+61% vs 1×, +11% vs no-draft)* | **2.86** | 80.7 ms | 560 ms | **58.6** | **62.2** | **60.7** | **54.6** | **66.7** | 52.3 | **59.1** | 43.3 | **96.2%** | **1,430 / 1,990 / 1,939 / 1,967 / 1,937 t/s** |
| **2× TP · `IQ2_M` (No Drafter)** | **52.1 t/s** *(+63% vs 1×, +13% vs Hy4-flash)* | 1.00 | **39.9 ms** | **509 ms** | 51.1 | 51.6 | 52.4 | 51.4 | 53.2 | **53.0** | 53.3 | **48.5** | 95.3% | **1,473 / 1,969 / 1,952 / 1,991 / 1,941 t/s** |
| **1× GPU · `IQ2_M` + `DFly2.1-Q4_0`** | **35.9 t/s** *(+12% vs no-draft)* | **2.88** | 126.5 ms | 860 ms | **35.0** | **35.1** | **38.2** | **35.7** | **42.9** | 32.5 | **36.2** | **33.6** | 86.4% | **612 / 1,024 / 1,218 / 1,207 / 1,183 t/s** |
| **1× GPU · `IQ2_M` (No Drafter)** | **31.9 t/s** | 1.00 | 45.4 ms | 881 ms | 31.6 | 30.8 | 33.2 | 31.5 | 30.7 | **33.1** | 33.1 | 31.3 | 77.8% | **622 / 1,330 / 1,302 / 1,311 / 1,294 t/s** |

- **Direct (`reasoning_effort="no_think"`) & Multi-Turn Agentic Workloads (2× TP + `DFly2.1-Q4_0` + `--mmproj-lazy-gpu`):** BetterBench runs in `Hy4.1-flash`'s default `high` reasoning mode at `T=0.7`; on real-world coding, tool-calling, and structured JSON workloads, DFly2.1 acceptance rises sharply — reaching **`66.2 t/s`** (`1,156` tok high-reasoning 3-bug root-cause diagnosis w/ `16.1k` cached prefix), **`69.95 t/s`** warm C++ codegen, **`77.5 t/s`** greedy JSON (**2.01×** vs `38.6 t/s` no-draft with 100% exact greedy parity), and **`96.7 t/s`** direct Python codegen (`555` tok, executed live with exit `0`). All 4/4 agentic turns (`16,182`-tok prefill at **`1,798.8 t/s`**) and 2/2 Vision queries (`mmproj-Hy4.1-flash-Q8_0.gguf`, `4.55–6.62 s` e2e) passed with `0` corruptions.
- **RDNA3 + AVX2 Roofline Engineering:** Custom HIP fusions (`imrope`, `partial_imrope`, `ihc` with inline `q8_1`, `eng_pre`/`eng_post`, `topk_mask_scatter`, `unary_q8`, and fused BAR1 P2P `TP_ADD_PEER + RMS_NORM + MUL + Q8_1`) compressed all GPU non-GEMM overhead from `> 30%` down to `< 4.5%` in `rocprofv3` traces (`499,719` dispatches). On the host CPU miss path (`~4%` cold-expert misses), fused AVX2 `gate+up+swiglu_clamp+q8_0` (`FUSED_GU=1`, `3 → 1` OpenMP barriers, 100% character-exact greedy parity), hoisted `IQ2_S` (`IQ2S_CASE(5..8)`), TP co-batched CPU miss execution (`TP_MERGE_CPU=1`), 1-layer prefill ring lookahead (`LOOKAHEAD=1`, `PROMOTE=0`), and `thread_local` `kpool` reuse (`4.4×` faster at 49k) lifted 2× TP `IQ2_M` **+13.3% / +25.4%** in weighted decode and **+71.2%** in 64k prefill (`1,134 → 1,941 t/s`) over the earlier smaller `Hy4-flash-IQ2_XXS-E4` baseline.

---

## Nemotron-Labs-Cascade-3-30B-A3B (BetterBench `--quick`)

<p align="center"><img src="../media/cascade3-betterbench-card.png" alt="Cascade-3-30B-A3B on 7900 XT — BetterBench DFlash2 Results" width="100%"></p>

### 1× vs 2× RX 7900 XT (20 / 40 GiB, Linux ROCm 10.2, Zero-Flag Valinor Autopilot)

Measured Dec 22, 2026 with BetterBench v26.12.2.2 (`--quick`, corpus v1.0, `T=0.7`, cold prefix cache, `262k` context, `-ctk q8_0 -ctv q4_0`, `-b 8192 -ub 8192`, Valinor Autopilot ON, zero CLI tuning flags; Native GPU DFlash2 `leventct/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2` auto-quantized to `Q4_0` weights + `Q4_0` 131k head = `545 MiB` VRAM, `1.43 ms`/round, `n_max=7`):

| Config (262k ctx, RX 7900 XT) | Weighted Decode | tok/upd | p99 | TTFT p50 | JSON | File Edit | Math | Code | Summary | Prose | Reasoning | Chat | Hit | Prefill (`2k` / `8k` / `16k` / `32k`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **2× TP · `IQ4_NL_M` + DFlash2** *(ALL-RESIDENT)* (`18.9 GB`) | **284.3 t/s** *(+23% vs 1×, +47% vs no-draft)* | **3.21** | 17.4 ms | **67 ms** | **312.9** | **316.2** | **338.4** | **267.7** | **272.5** | **218.7** | **327.1** | **210.2** | 100.0% | **6,247 / 6,529 / 6,839 / 6,377 t/s** |
| **1× GPU · `IQ4_NL_M` + DFlash2** (`18.9 GB`) | **231.1 t/s** *(+59% vs no-draft, +11% vs Qwen4 1×)* | 3.11 | 20.2 ms | 77 ms | 252.8 | **265.1** | 257.1 | 252.7 | 224.9 | 177.3 | 208.7 | 154.4 | 100.0% | **5,214 / 5,334 / 5,447 / 4,995 t/s** |
| **2× TP · `Q8_0` + DFlash2** *(99.9% Resident)* (`33.5 GB`) | **218.1 t/s** *(**+103% / 2.03× vs 1×**)* | 2.90 | 20.6 ms | 75 ms | 222.3 | 231.4 | **262.4** | 219.4 | 213.0 | 183.5 | 235.1 | 177.1 | **99.9%** | **6,086 / 6,506 / 6,777 / 6,273 t/s** |
| **1× GPU · `Q8_0` + DFlash2** (`33.5 GB`) | **107.2 t/s** | 2.48 | 42.1 ms | 792 ms | **136.9** | 104.6 | 122.9 | 99.1 | 98.6 | 97.0 | 110.6 | 84.1 | 84.7% | **1,364 / 3,139 / 3,292 / 3,597 t/s** |
| **2× TP · `IQ4_NL_M` (No Drafter)** (`18.9 GB`) | **193.1 t/s** *(+33% vs 1×)* | 1.01 | 10.1 ms | 67 ms | 193.5 | 192.0 | **196.7** | 192.0 | 190.8 | 194.9 | 194.9 | 187.4 | 100.0% | **7,402 / 7,014 / 5,623 / 5,864 t/s*** |
| **1× GPU · `IQ4_NL_M` (No Drafter)** (`18.9 GB`) | **145.1 t/s** | 1.01 | **9.6 ms** | 75 ms | 145.6 | 145.6 | 145.2 | 146.1 | 144.2 | **146.2** | 142.7 | 143.6 | 100.0% | **5,868 / 5,679 / 4,948 / 4,715 t/s*** |

*\*No-drafter baselines above ran before the Autopilot `nemotron_h_moe` batch cap was tuned from `16384 → 8192`; with `-b/-ub 8192`, warm 16k prefill rises **+14.8%** (`7,213 → 8,278 t/s`) while cutting boot time by `4.9 s` and halving scratch VRAM. All DFlash2 rows above use the tuned `-b/-ub 8192` Autopilot defaults and Hybrid Mamba-2 SSD `K`-tail rollback.*

- **Superlinear 2× TP scaling on full `Q8_0` (`33.5 GB`):** On 1× 20 GiB 7900 XT, `Q8_0` (`27.0 GiB` experts + `4.1 GiB` dense) caches `84.7%` of experts (`107.2 t/s`, `792 ms` TTFT); across 2× 7900 XT TP=2 (`40 GiB`), `99.9%` of experts stay resident with **`0` evictions**, delivering **`218.1 t/s`** (**+103% / 2.03×** decode), **`75 ms` TTFT (10.6× lower)**, and **`6,086–6,777 t/s`** prefill (**+74%–346%**).
- **Live `/dev/reconfigure` Mamba-2 Kernel A-B-A (2× TP `IQ4_NL_M`, no drafter):** Toggling all 4 Mamba-2 kernel flags (`GGML_CUDA_SSM_SSD`, `GGML_CUDA_SSM_CONV_BIAS_FUSE`, `GGML_CUDA_SSM_DT_FUSE`, `GGML_CUDA_MAMBA2_POST_FUSE`) live on 2× RX 7900 XT lifted greedy decode **`178.00 → 194.49 t/s` (+9.3%)** and 19.8k prefill **`5,999.7 → 6,815.3 t/s` (+13.6%)** with **100% bit-exact greedy parity** across ON vs OFF vs ON2.

### RX 9070 XT (16 GiB, Windows ROCm 10.2, Zero-Flag Valinor Autopilot)

Measured Dec 22, 2026 with BetterBench v26.12.2.2 (`--quick`, corpus v1.0, `T=0.7`, cold prefix cache, `262k` context, `-ctk q8_0 -ctv q4_0`, `-b 8192 -ub 8192`, Valinor Autopilot ON, zero CLI tuning flags; DFlash2 rows auto-use `Q4_0` weights + `Q4_0` 131k head = `545 MiB` VRAM + `--spec-prefill-evict 16384` with `11.4–11.8 ms` PCIe 5.0 restore):

| Config (262k ctx, 1× RX 9070 XT) | Weighted Decode | tok/upd | p99 | TTFT p50 | JSON | File Edit | Math | Code | Summary | Prose | Reasoning | Chat | Hit | Prefill (`2k` / `8k` / `16k` / `32k`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`Q3_M` + DFlash2** (`17.0 GB`, `96.0%` resident) | **181.0 t/s** *(+56% vs no-draft, +24% vs Qwen4)* | **2.86** | 22.0 ms | 226 ms | **240.3** | **191.3** | **200.6** | **173.0** | **185.8** | **159.5** | **157.3** | **138.2** | 96.0% | **3,274 / 5,045 / 5,695 / 5,777 t/s** |
| **`IQ4_NL_M` + DFlash2** (`18.9 GB`, `Q8_0` dense) | **148.6 t/s** *(+19% vs no-draft)* | 2.60 | 30.3 ms | 320 ms | 164.6 | 164.6 | **176.8** | 150.0 | 142.8 | 144.8 | 132.0 | 119.6 | 93.0% | **2,823 / 5,249 / 5,447 / 5,688 t/s** |
| **`Q4_K_M` + DFlash2** (`22.8 GB`, `BF16` dense) | **114.6 t/s** | 2.57 | 39.7 ms | 511 ms | 127.5 | **140.3** | 119.3 | 109.5 | 120.6 | 103.6 | 104.8 | 96.8 | 85.1% | **2,035 / 4,334 / 4,405 / 4,813 t/s** |
| **`IQ4_NL_M` (No Drafter)** (`18.9 GB`) | **125.3 t/s** | 1.00 | 13.2 ms | 219 ms | **127.0** | 123.4 | 125.9 | 123.6 | 124.9 | 126.5 | **126.8** | 117.9 | 95.4% | **4,057 / 6,814 / 6,887 / 6,643 t/s** |
| **`Q3_M` (No Drafter)** (`17.0 GB`) | **116.2 t/s** | 1.00 | **12.0 ms** | **144 ms** | **117.7** | 116.9 | 116.6 | 117.5 | 113.0 | 116.7 | 114.2 | 116.1 | **97.9%** | **5,160 / 7,486 / 7,475 / 7,192 t/s** |

- **16 GiB sweet spot (`Q3_M + DFlash2`):** On a 16 GiB GPU, `Q3_M`'s smaller experts (`12.8 GiB` vs `15.3 GiB`) keep **`96.0%`** VRAM hit rate even with `545 MiB` DFlash2 loaded — halving speculative-verify miss overhead and pushing weighted decode to **`181.0 t/s`** (**`240.3 t/s` JSON**, **`200.6 t/s` Math**, **`+23.6%`** ahead of Qwen4-35B on the same RX 9070 XT) with **`5,777 t/s`** 32k prefill (**`+75%`** ahead of Qwen4-35B). Without a drafter, `IQ4_NL_M` leads decode (`125.3 t/s`, `Q8_0` dense bandwidth) while `Q3_M` leads prefill (**`7,486 / 7,192 t/s`** at 8k/32k).
- **Mamba-2 RDNA3/RDNA4 kernel A-B-A (`IQ4_NL_M`, live `/dev/reconfigure` on RX 9070 XT):** Turning on `GGML_CUDA_SSM_SSD`, `GGML_CUDA_SSM_CONV_BIAS_FUSE`, `GGML_CUDA_SSM_DT_FUSE`, and `GGML_CUDA_MAMBA2_POST_FUSE` lifted greedy decode **`109.4–116.1 → 124.2 t/s`** (+7–13.5%, 537 launch units/token) and long prefill **`4,203 → 6,052 t/s`** (PP4.8K) / **`4,176 → 5,302 t/s`** (PP19.4K, +27%) with 100% greedy token parity.
- **Multi-stream concurrency (`IQ4_NL_M`, 1× RX 9070 XT, `-np 8 --kv-unified --decode-deadline-ms 200`):**
  - **No-Draft:** `S=1: 123.6 t/s` → `S=2: 180.1 t/s` → `S=4: 265.2 t/s` → **`S=8: 367.0 t/s`** (`50.9`/slot, **2.97×** scaling, only `459 MiB` KV+SSM for all 8 slots).
  - **Multi-Slot DFlash2 (`ctx=0`, `T=0.7`):** `S=1: 97.6 t/s` → `S=2: 143.7 t/s` → `S=4: 176.4 t/s` → **`S=8: 244.7 t/s`** span / `243.1` ovlp (**2.49×**, `53.0 ms` Gap p99).

---

## NemoChonk-Nano-95B-A7B-Preview (BetterBench `--quick`)

<p align="center"><img src="../media/nemochonk-betterbench-card.png" alt="NemoChonk-Nano-95B on 7900 XT — BetterBench DFlash2 Results" width="100%"></p>

Measured Dec 24–25, 2026 (`v1.1.1` `IQ3_XXS`, `v1.1.2` `MXFP4_MOE`) with BetterBench v26.12.2.2 (`--quick`, corpus v1.0, `T=0.7`, cold prefix cache, `262k` context, `-ctk q8_0 -ctv q4_0`, zero-flag Valinor Autopilot with on-device GPU Gumbel-Max sampler + 2-stage split-row Top-128 `vtopk`, hoisted `LLAMA_NEMOCHONK_PREFILL_HOIST=1` + uncontested `hoist_x` SDMA ordering `GGML_CUDA_NC_HOIST_X_FIRST=1` + per-depth AIMD CPU/GPU overlap budgeting + `GGML_CUDA_WRES_FUSE_WRITE_READ=1`, Direct HIP P2P + fused TP/wres/RMSNorm, spill-free AVX2 sparse-W2 + direct-FP32 `up_exps`, zero-spill register-resident GDP decode, and Native GPU DFlash2 `Q4_0_Q8cb` + 65k Tekken draft vocab):

| Config (262k ctx, DFlash2) | Weighted Decode | vs Dec 21 | JSON | File Edit | Math | Code | Summary | Prose | Reasoning | Chat | Hit | Prefill (`2k` / `8k` / `16k` / `32k`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **2× GPU TP · `IQ3_XXS`** (`36.5 GiB`) | **209.7 t/s** *(+38% vs 1×)* | **+8.1%** *(194.0)* | **244.3** | **237.8** | **224.3** | **219.9** | **218.4** | **172.6** | **177.8** | **178.5** | 100.0% | **3,571 / 4,142 / 4,584 / 4,656 t/s** |
| **2× GPU TP · `MXFP4_MOE` *(Prod, v1.1.2)*** (`51.0 GiB`) | **194.2 t/s** *(+55% vs 1×)* | **+5.6%** *(183.9)* | **226.0** | **215.3** | **212.7** | **201.1** | **214.3** | **170.3** | **157.5** | **156.7** | 98.9% | **2,680 / 3,893 / 4,691 / 4,801 t/s** |
| **1× GPU · `IQ3_XXS`** (`36.5 GiB`) | **151.7 t/s** | **+13.3%** *(133.9)* | **180.7** | **162.3** | **159.8** | **156.8** | **169.2** | **124.6** | **128.7** | **126.9** | 94.7% | **2,195 / 3,021 / 3,394 / 3,448 t/s** |
| **1× GPU · `MXFP4_MOE` *(v1.1.2)*** (`51.0 GiB`) | **125.4 t/s** | **+12.7%** *(111.3)* | **146.7** | **125.8** | **136.4** | **128.3** | **136.4** | **108.2** | **112.3** | **109.8** | 87.1% | **1,759 / 3,500 / 4,082 / 4,146 t/s** |

- **Prefill (`LLAMA_NEMOCHONK_PREFILL_HOIST=1` + `HOIST_X_FIRST=1` + Per-Depth AIMD + `WRES_FUSE`):** Uniform BetterBench end-to-end (`prompt_tokens ÷ TTFT`) jumps **+52.4%** on 1× `MXFP4_MOE` (`2,721 → 4,146 t/s` @ 32k, `x_d2h_wait_us=0`, `hoist_hits=28/28`; pure server `prompt_per_second` up to **`4,348 t/s`**), **+19.7%** on 2× TP `MXFP4_MOE` (`4,012 → 4,801 t/s` @ 32k, `wait_routing_us = 14–18 µs`, `gpu_stalls=0`), **+25.6%** on 1× `IQ3_XXS` (`2,745 → 3,448 t/s`), and **+20.1%** on 2× TP `IQ3_XXS` (`3,878 → 4,656 t/s`).
- **Low-jitter decode & TTFT:** Zero-spill register-resident GDP decode (`private_segment_size = 0`), on-device GPU Gumbel-Max sampling, and 2-stage split-row Top-128 `vtopk` (`99.98%` hit, `2.7×` faster) hold update p99 to **`15.5 ms`** (`2× TP IQ3_XXS`, `122 ms` TTFT) and **`17.0 ms`** (`2× TP MXFP4_MOE`, `12.2 ms` p50, `219 ms` TTFT).
- **Stock MTP (`--spec-type draft-mtp`) & Custom DSpine `b=8`:** fully supported (`161.4 / 137.7 / 122.8 / 90.5 t/s` MTP; `153.9 t/s` `T=0.7` / `161.5 t/s` greedy DSpine `b=8`).

---

## Qwen3.8-Flash-Next 125B (BetterBench `--quick` & Head-to-Head TP)

<p align="center"><img src="../media/flash-next-betterbench-card.png" alt="Qwen3.8-Flash-Next 125B (IQ3_KS &amp; Agnes IQ4_XS) on 7900 XT — BetterBench DFlash2 Results" width="100%"></p>

### BetterBench `--quick` (`IQ3_KS` & `Agnes IQ4_XS`, 262k Context, DFlash2 `Q8_0-FR65k`)

Measured Dec 21, 2026 with Valinor Autopilot (`-c 262144 -b 32768 -ub 32768 -fa on -ctk q8_0 -ctv q4_0`, Direct HIP P2P prefill, `reserve=512 MiB`), BetterBench v26.12.2.2 `--quick`, `T=0.7`, cold prefix cache (`n_max=7` `IQ3_KS` / `n_max=5` `Agnes IQ4_XS`):

| Config (262k ctx, DFlash2) | Weighted Decode | JSON | File Edit | Math | Code | Summary | Prose | Reasoning | Chat | Hit | Prefill (`2k` / `8k` / `16k` / `32k`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **2× TP · `IQ3_KS`** (`89.0 GiB`) | **164.0 t/s** *(+65% vs 1×)* | 193.7 | 183.5 | 200.2 | 172.8 | **201.4** | 125.1 | 129.4 | 119.7 | 97.1% | **1,260 / 2,643 / 3,498 / 4,088 t/s** |
| **1× GPU · `IQ3_KS`** (`89.0 GiB`) | **99.1 t/s** *(+16.2% vs Dec 19)* | 110.1 | 103.8 | **121.9** | 101.4 | 100.3 | 88.7 | 92.5 | 83.2 | 85.9% | **1,213 / 2,472 / 3,065 / 3,264 t/s** |
| **2× TP · `Agnes IQ4_XS`** (`101.8 GiB`) | **152.1 t/s** *(+75% vs 1×, +6.5% vs Dec 19)* | 164.5 | 159.0 | 174.5 | 154.5 | **184.8** | 126.1 | 139.1 | 107.6 | 91.5% | **849 / 2,022 / 2,952 / 3,821 t/s** |
| **1× GPU · `Agnes IQ4_XS`** (`101.8 GiB`) | **87.0 t/s** *(+23.1% vs Dec 19)* | 89.2 | 93.0 | **100.5** | 89.9 | 83.8 | 78.7 | 85.6 | 79.6 | 79.5% | **976 / 2,154 / 2,522 / 3,267 t/s** |

### Head-to-Head 1-GPU vs 2-GPU TP (Long-Context Protocol)

Measured using `-c 262144 -b 32768 -ub 32768 -fa on -ctk q8_0 -ctv q4_0`, 65k-vocab draft head, `temp=0`, `top_k=1`, `n_predict=512`, `cache_prompt=false`, 1 warmup + mean of 3 short runs; median of 2 runs at 32k / 131k / 250k (`--moe-tail-skip 5` on 2-GPU rows vs `7` on 1-GPU):

| Configuration | Pack & Drafter | Short Decode | 32k Filled (pp / tg) | 131k Filled (pp / tg) | 250k Filled (pp / tg) | Multi-Turn (mean / med) | RAM Cache Restore |
|---|---|---:|---:|---:|---:|---:|---:|
| **Base Avalon (`88ef84c`, 1 GPU)** | [Stock `IQ3_KS`](https://huggingface.co/freriadoc/Qwen3.8-Flash-Next-Avalon-GGUF), MTP (tail-skip 7) | 108.9 t/s | 3,564 / 107.7 t/s | 3,475 / 105.8 t/s | 3,333 / 108.0 t/s | 117.1 / 124.6 t/s | — |
| **Valinor (1 GPU, default)** | [Stock `IQ3_KS`](https://huggingface.co/freriadoc/Qwen3.8-Flash-Next-Avalon-GGUF), MTP (tail-skip 7) | **110.6 t/s** *(+1.6%)* | 3,552 / **112.2 t/s** *(+4.2%)* | 3,463 / **107.1 t/s** *(+1.2%)* | 3,320 / 102.6 t/s | 117.1 / 118.1 t/s | — |
| **Valinor — 2-GPU TP (MTP)** | [Stock `IQ3_KS`](https://huggingface.co/freriadoc/Qwen3.8-Flash-Next-Avalon-GGUF), MTP (max 4 drafts) | **157.4 t/s** | **4,452 / 157.6 t/s** | **4,291 / 154.4 t/s** | **4,138 / 149.6 t/s** | 177.1 / 189.1 t/s | 164.2 t/s (`81.4%` acc) |
| **Valinor — 2-GPU TP (DFlash2)** | [Stock `IQ3_KS`](https://huggingface.co/freriadoc/Qwen3.8-Flash-Next-Avalon-GGUF), DFlash2 `Q8_0` (max 7 drafts) | 153.4 t/s | 4,395 / 152.8 t/s | 4,274 / 147.3 t/s | 4,136 / **150.7 t/s** | **184.9 / 207.2 t/s** *(+9.6% med)* | **185.2 t/s** *(+12.8%, `89.2%` acc)* |
| **Valinor — 2-GPU TP (Floor-Fix MTP)** | [Floor-Fix `IQ4_KS`](https://huggingface.co/chaples55/Qwen3.8-Flash-Next-Avalon-FloorFix-GGUF) (97.4 GiB), MTP (max 4 drafts) | 143.5 t/s | 4,217 / 136.3 t/s | 4,083 / **135.4 t/s** | 3,819 / 136.6 t/s | 169.8 / 182.9 t/s | — |
| **Valinor — 2-GPU TP (Floor-Fix DFlash2)** | [Floor-Fix `IQ4_KS`](https://huggingface.co/chaples55/Qwen3.8-Flash-Next-Avalon-FloorFix-GGUF), DFlash2 `Q8_0` (max 5 drafts, `NT=1`) | **147.0 t/s** *(+2.4%)* | **4,388 / 141.5 t/s** *(+3.8%)* | **4,245** / 134.4 t/s | **4,077 / 145.0 t/s** *(+6.1%)* | **175.2 / 194.2 t/s** *(+6.2% med)* | **178.6 t/s** (`84.3%` acc) |
| **Valinor — 2-GPU TP (Agnes MTP\*)** | [Agnes `IQ4_XS`](https://huggingface.co/chaples55/Agnes-3.0-Qwen-Avalon-IQ4_XS-GGUF) (101.8 GiB), adaptive MTP (max 5 drafts) | 142.6 t/s | 4,351 / 132.2 t/s | 4,217 / 132.9 t/s | 4,042 / 125.2 t/s | 156.6 / 151.3 t/s | 130.8 t/s (`71.1%` acc) |
| **Valinor — 2-GPU TP (Agnes DFlash2\*)** | [Agnes `IQ4_XS`](https://huggingface.co/chaples55/Agnes-3.0-Qwen-Avalon-IQ4_XS-GGUF), DFlash2 `Q8_0` (max 5 drafts, `NT=1`) | **143.8 t/s** | 4,317 / **142.7 t/s** *(+7.9%)* | 4,209 / **139.0 t/s** *(+4.6%)* | 3,995 / **135.9 t/s** *(+8.5%)* | **170.3 / 174.4 t/s** *(+15.3% med)* | **176.4 t/s** *(+34.9%, `85.9%` acc)* |

*\*Agnes rows were measured back-to-back with 1 GiB reserved VRAM per GPU (`GGML_CUDA_MOE_CACHE_RESERVE_MB=1024`). Across a long-context workload mix (36% 16–48k, 40% 48–128k, 24% 128k+), Native GPU DFlash2 lifts Agnes from **130.5 → 144.4 t/s (+10.7%)** while cutting drafter time by **56%** (`4.45 → 1.95 ms/step`). Under Agnes's recommended sampling settings (`temperature=1.0, top_p=0.95, top_k=20, repeat_penalty=1.05`), calibrating `LLAMA_DFLASH_CAL_FILE` with `--spec-draft-n-max 6` lifts multi-seed sampled decode to **132.9 t/s** (+4.1% over default DFlash2, +10.2% over MTP).*

### Custom Packs & 24-Task Eval Summary (18 Coding + 6 Math Tasks, Unbounded Reasoning)

| Pack | Size | 24-Task Eval | Total Completion Tokens | Hugging Face |
|---|---:|---:|---:|---|
| **Stock `IQ3_KS`** | 89.0 GiB | 22/24 (91.7%) | 832k (baseline) | [freriadoc/Qwen3.8-Flash-Next-Avalon-GGUF](https://huggingface.co/freriadoc/Qwen3.8-Flash-Next-Avalon-GGUF) |
| **Floor-Fix `IQ4_KS`** | 97.4 GiB | **23/24 (95.8%)** | 794k *(−4.7% vs IQ3)* | [chaples55/Qwen3.8-Flash-Next-Avalon-FloorFix-GGUF](https://huggingface.co/chaples55/Qwen3.8-Flash-Next-Avalon-FloorFix-GGUF) |
| **Agnes `IQ4_XS` *(Recommended)*** | 101.8 GiB | **23/24 (95.8%)** | **635k *(−23.7% vs IQ3 / −20% vs IQ4)*** | [chaples55/Agnes-3.0-Qwen-Avalon-IQ4_XS-GGUF](https://huggingface.co/chaples55/Agnes-3.0-Qwen-Avalon-IQ4_XS-GGUF) |

---

## Qwen4-35B-A3B (BetterBench `--quick` & Greedy Curves)

<p align="center"><img src="../media/qwen4-betterbench-card.png" alt="Qwen4-35B-A3B on 7900 XT — BetterBench DFlash2 Results" width="100%"></p>

Measured Dec 21, 2026 with Valinor Autopilot (Auto `PRELOAD_ALL` ALL-RESIDENT on 2× TP + Fused Direct HIP P2P HC K1 + Native GPU DFlash2 `dflash2-Qwen4-35B-A3B-Q8_0.gguf` + `--spec-draft-vocab data/draft-vocab/en-fr.bin`, `565 MiB` VRAM, `n_max=7`):

| Config (DFlash2 `en-fr` 65k, `n_max=7`) | Weighted Decode | JSON | File Edit | Math | Code | Summary | Prose | Reasoning | Chat | Hit | Prefill (`2k` / `8k` / `16k` / `32k`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **2× TP · `IQ4K` *(ALL-RESIDENT)*** (`262k` ctx, `-ub 32768`) | **284.5 t/s** *(+36% vs 1×, +19.4% vs Dec 19)* | **375.3** | **308.2** | **391.9** | **299.7** | **280.3** | **187.9** | **256.4** | **226.1** | 100.0% | **4,850 / 6,066 / 6,806 / 7,140 t/s** |
| **1× GPU · `IQ4K`** (`65k` ctx, `-ub 16384`) | **208.5 t/s** *(+1.3% vs Dec 19)* | 244.3 | 226.2 | **266.1** | 225.3 | 213.1 | 152.2 | 187.6 | 149.6 | 98.9% | **3,305 / 5,367 / 5,926 / 6,004 t/s** |

- **Update p99:** `14.9 ms` on 2× TP (`100.0%` hit, `0` expert fills) and `162 ms` TTFT p50.
- **Greedy `qwen4-curves` (`T=0`):** 2× TP `IQ4K` + DFlash2 (`en-fr.bin`) averages **`297.4 t/s` codegen** (`300.5 / 298.6 / 273.6`) and **`196.7–201.4 t/s` prose** — **+13.3% / +11.1%** over upstream Dec 19 (`262.4 / 177.1 t/s`, 1× HRX).
- **1× RX 7900 XT `en.bin` (`502 MiB`, `1.16 ms` draft):** `180.9 t/s` mean / `189.6 t/s` median multi-turn (`228.6 t/s` code, `204.1 t/s` at 27.6k, `151.5 t/s` at 250k).
- **Native Wave32 HIP DSpine2 (`b=8`):** Fully integrated (`8.09–8.69 ms/step` draft, 0 spills); DFlash2 remains the Qwen4 throughput winner (`~2×` faster draft/decode).

---

## Muse-Glimmer-1.5-30B (BetterBench `--quick`)

<p align="center"><img src="../media/muse-glimmer-betterbench-card.png" alt="Muse-Glimmer-1.5-30B (Q4_K &amp; GSQ-RCO IQ3_S) on 7900 XT — BetterBench DFlash2 Results" width="100%"></p>

Measured Dec 25, 2026 (`v1.1.2`) with zero-flag Valinor Autopilot (30B Dense Hybrid SWA/Full-Attn, automatic `-ctk f16 -ctv f16` on 20+ GiB GPUs, Wave32 RDNA3/4 FP16 GQA-8/16 decode FlashAttention with fused sigmoid gate `GGML_CUDA_FATTN_RDNA_GQA16=1`, 1-launch zero-LDS fused QKV-prep `GGML_CUDA_ATTN_QKV_PREP=1`, Direct HIP P2P + Fused TP Post-Add-Pre-Norm, single-GPU fused post-norm+add+pre-norm & planar `Q4_K` LM-head softcap `GGML_CUDA_MUSE_FUSE=1`, native planar `Q4_K` DFlash2 sharing the target `Q4_K` LM head on 1× GPU `−711 MiB` VRAM, BFS-padded 15-node tree `LLAMA_DFLASH_TREE_PAD=1` `MINP=0.02`, on-device GPU Gumbel-Max sampler + 2-stage split-row Top-128 `vtopk`, and Universal 25-Quant Planar64 FP16 WMMA `GGML_CUDA_QUANT_WMMA=1`). Prior Dec 22 `UD-Q4_K_XL` / `GSQ-RCO IQ3_S` and Dec 21 `NVFP4` rows are retained below for reference:

| Config (Q4 DFlash2, Pure Autopilot) | Weighted Decode | tok/upd | step p50 | JSON | File Edit | Math | Code | Summary | Prose | Reasoning | Chat | TTFT p50 | Prefill (`2k` / `8k` / `16k` / `32k`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **2× TP · `Q4_K`** *(v1.1.2, `14.6 GiB`, `262k` FP16 KV)* | **216.3 t/s** *(+38% vs 1×, +23.7% vs Dec 22)* | **6.00** | **26.4 ms** | **279.5** | **252.7** | **255.8** | **181.1** | **319.8** | **148.7** | **202.4** | **216.7** | **131 ms** | **1,928 / 1,893 / 1,956 / 1,927 t/s** |
| **1× GPU · `Q4_K`** *(v1.1.2, `14.6 GiB`, `131k` FP16 KV)* | **157.0 t/s** *(+22.9% vs v1.1.0)* | **5.83** | **37.7 ms** | **182.2** | **190.2** | **167.8** | **157.0** | **216.8** | **115.1** | **122.8** | **193.8** | **170 ms** | **1,309 / 1,205 / 1,205 / 1,176 t/s** |
| **2× TP · `UD-Q4_K_XL`** *(Dec 22, `14.6 GB`, `262k` ctx)* | 174.8 t/s *(+33% vs 1×)* | 5.17 | 28.5 ms | 182.6 | 198.6 | 178.0 | 170.9 | 270.0 | 125.1 | 152.7 | 176.0 | 304 ms | 1,587 / 1,701 / 1,741 / 1,757 t/s |
| **1× GPU · `UD-Q4_K_XL`** *(Dec 22, `14.6 GB`, `131k` ctx)* | 131.2 t/s | 5.38 | 39.8 ms | 145.0 | 160.6 | 144.9 | 134.5 | 179.6 | 85.7 | 111.1 | 136.2 | 379 ms | 1,095 / 1,139 / 1,154 / 1,129 t/s |
| **2× TP · [`GSQ-RCO IQ3_S`](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF)** (`12.5 GiB`, `262k` ctx, tree15) | **166.3 t/s** *(+28% vs 1×, +36.4% vs pre-Planar64)* | 4.97 | 27.9 ms | 191.8 | 197.7 | 166.4 | 162.2 | 216.9 | 123.4 | 144.8 | 179.6 | 279 ms | 1,637 / 1,698 / 1,722 / 1,730 t/s |
| **1× GPU · [`GSQ-RCO IQ3_S`](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF)** (`12.5 GiB`, **`262k` ctx**, tree15) | **129.5 t/s** *(+65.0% vs pre-Planar64)* | 4.95 | 37.9 ms | 134.6 | 155.8 | 145.9 | 122.1 | 181.8 | 103.1 | 117.2 | 134.5 | 360 ms | 1,117 / 1,138 / 1,123 / 1,115 t/s |
| **2× TP · `NVFP4`** *(Dec 21, `262k` ctx, linear `n_max=7`)* | 119.9 t/s *(+42% vs 1×)* | 3.30 | — | 132.7 | 132.9 | 135.3 | 113.7 | 154.9 | 99.8 | 110.7 | 137.0 | 399 ms | 1,116 / 1,169 / 1,180 / 1,188 t/s |
| **1× GPU · `NVFP4`** *(Dec 21, `262k` ctx, linear `n_max=7`)* | 84.2 t/s | 3.47 | — | 97.2 | 93.2 | 90.9 | 83.1 | 106.0 | 61.5 | 77.8 | 80.3 | 494 ms | 657 / 734 / 762 / 709 t/s |

- **`v1.1.1` → `v1.1.2` Wave32 GQA-16 FA, Fused QKV-Prep, Planar `Q4_K` DFlash2 + Shared Head + FP16 KV + GPU Sampler (`Q4_K`):** Adding Wave32 RDNA3/4 FP16 GQA-8/16 decode FlashAttention with fused sigmoid gating (`19.9 µs` vs `33.7–56.1 µs`), 1-launch zero-LDS fused QKV-prep across all 52 layers (`−117` launches/step, `2.23×` faster), and 2-stage split-row `vtopk` (`188 → 83.8 µs`) on top of native planar `Q4_K` DFlash2 + shared target LM head (`−711 MiB` VRAM, automatic `-ctk f16 -ctv f16`), BFS-padded 15-node trees, and on-device GPU Gumbel-Max sampling (`sample 1.38 → 0.01 ms`) lifted `Q4_K` weighted decode to **`157.0 t/s`** on 1× GPU (`37.7 ms`/step, `40.6 ms` p99, `170 ms` TTFT) and **`216.3 t/s`** on 2× TP (**`319.8 t/s`** Summary peak, **`279.5 t/s`** JSON, **`255.8 t/s`** Math, `26.4 ms`/step, `34.1 ms` p99, **`131 ms`** TTFT, and **`1,893–1,956 t/s`** prefill).
- **Universal 28-Quant / 25-Quant Planar64 FP16 WMMA (`GSQ-RCO IQ3_S`):** `Muse-Glimmer-1.5-30B-GSQ-RCO-IQ3_S.gguf` (`12.51 GiB`) mixes **13 distinct GGUF quant types** across its 417 weight tensors (`IQ3_S`, `IQ3_XXS`, `Q3_K`, `IQ4_XS`, `Q2_K`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `Q8_0`, `Q4_K`, `NVFP4`, `IQ1_S`, `IQ1_M`). Without dedicated quant WMMA kernels it ran at `78.5 t/s` (1×) / `121.9 t/s` (2×). With Planar64 v8.1 (in-place 64-row 128B-aligned repacking across 25 quant types, pre-swizzled sign-apply, pipelined 625-pair fused SwiGLU, heterogeneous multi-mat Q/K/V/gate fusion, and cached-header `BM=128, BN=256` prefill), `IQ3_S` jumps **+65.0%** on 1× (`78.5 → 129.5 t/s`) and **+36.4%** on 2× (`121.9 → 166.3 t/s`) — running **faster per verify step** (`37.9 vs 39.8 ms` on 1×, `27.9 vs 28.5 ms` on 2×) and **lower TTFT** (`360 vs 379 ms`, `279 vs 304 ms`) than `UD-Q4_K_XL` while fitting **full `262k` context** on a single 20 GiB card (vs `131k` on `UD-Q4_K_XL`). Its slight weighted-decode delta vs `UD-Q4_K_XL` (`-1.3%` 1× / `-4.9%` 2×) comes solely from slightly lower `Q4_K_M` draft acceptance on the 3-bit target (`4.95–4.97` vs `5.17–5.38 tok/upd`).

---

## Multi-Stream Concurrency Scaling (2× RX 7900 XT TP=2)

Measured Dec 22, 2026 on 2× RX 7900 XT (20+20 GiB, `LLAMA_TP=1`, 120 GiB RAM, ROCm 10.2) with [scripts/bench-concurrency.py](../scripts/bench-concurrency.py) using Valinor Autopilot (`--parallel N` auto-enables `--kv-unified` and `--decode-deadline-ms 200`), multi-slot native GPU DFlash2 (up to 32 slots, adaptive draft cap), inline `Q8_0`/`Q4_0` WMMA FlashAttention, multi-seq `kpool_fixed`/`qsa_decode`/`gdn_replay`, non-destructive prompt cache, and live prefix forking:

### Cross-Family Aggregate Decode Scaling (`T=0.7`, Native GPU DFlash2)

| Model & Quant | Parallel / Mode | Context | `S=1` (span) | `S=2` (span / ovlp) | `S=4` (span / ovlp) | `S=8` (span / ovlp) | Peak Scale | Peak Gap p99 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **Cascade-3-30B-A3B `IQ4_NL_M`** *(All-Resident)* | `-np 8` · DFlash2 | `ctx=0` | `228.8 t/s` | `294.7 / 303.2 t/s` | `380.4 / 396.4 t/s` | **`684.7 / 682.9 t/s`** | **2.99×** | **`20.2 ms`** |
| **Cascade-3-30B-A3B `IQ4_NL_M`** *(All-Resident)* | `-np 8` · DFlash2 | `ctx=4096` | `212.8 t/s` | `240.4 / 249.9 t/s` | `193.0 / 343.1 t/s` | **`137.0 / 551.7 t/s`** | **2.59×** | `336.5 ms` |
| **Cascade-3-30B-A3B `IQ4_NL_M`** *(All-Resident)* | `-np 8` · No-Draft | `ctx=0` | `190.2 t/s` | `308.6 / 307.7 t/s` | `486.8 / 485.4 t/s` | **`698.1 / 696.5 t/s`** | **3.66×** | **`21.1 ms`** |
| **Cascade-3-30B-A3B `IQ4_NL_M`** *(All-Resident)* | `-np 8` · No-Draft | `ctx=4096` | `186.7 t/s` | `274.3 / 279.5 t/s` | `361.2 / 435.2 t/s` | **`164.7 / 585.0 t/s`** | **3.13×** | `232.8 ms` |
| **Muse-Glimmer-1.5-30B `UD-Q4_K_XL`** *(Tree15 + Planar `Q4_K`)* | `-np 8` · DFlash2 | `ctx=0` | `248.9 t/s` *(tree15)* | `176.3 / 233.1 t/s` | `216.7 / 314.1 t/s` | **`340.4 / 365.3 t/s`** | **1.47×** *(99.3% no-draft)* | **`37.0 ms`** |
| **Muse-Glimmer-1.5-30B `UD-Q4_K_XL`** *(Planar `Q4_K`)* | `-np 8` · No-Draft | `ctx=0` | `56.7 t/s` | `110.9 / 110.3 t/s` | `207.1 / 205.7 t/s` | **`366.4 / 367.9 t/s`** | **6.49×** | **`36.8 ms`** |
| **Qwen4-35B-A3B `IQ4K`** *(All-Resident)* | `-np 4` · DFlash2 | `ctx=0` | `144.3 t/s` | `185.0 / 198.1 t/s` | **`270.7 / 303.4 t/s`** | — | **2.10×** | `144.5 ms` |
| **Qwen4-35B-A3B `IQ4K`** *(All-Resident)* | `-np 4` · DFlash2 | `ctx=4096` | `161.0 t/s` | `210.1 / 233.5 t/s` | **`275.6 / 324.8 t/s`** | — | **2.02×** | `86.6 ms` |
| **NemoChonk-Nano-95B `MXFP4_MOE`** | `-np 4` · DFlash2 | `ctx=0` | `86.1 t/s` | `174.5 / 179.7 t/s` | **`245.1 / 262.2 t/s`** | — | **3.05×** | `78.6 ms` |
| **NemoChonk-Nano-95B `MXFP4_MOE`** | `-np 4` · DFlash2 | `ctx=4096` | `99.7 t/s` | `144.2 / 152.4 t/s` | **`162.5 / 184.2 t/s`** | — | **1.85×** | `126.7 ms` |
| **Agnes 125B `IQ4_XS`** (`101.8 GiB`) | `-np 4` · DFlash2 | `ctx=0` | `85.6 t/s` | `135.4 / 157.3 t/s` | **`191.4 / 189.8 t/s`** | — | **2.22×** | `40.5 ms` |
| **Agnes 125B `IQ4_XS`** (`101.8 GiB`) | `-np 4` · DFlash2 | `ctx=4096` | `116.5 t/s` | `151.9 / 156.5 t/s` | **`180.8 / 193.8 t/s`** | — | **1.66×** | `132.7 ms` |

### Muse-Glimmer `UD-Q4_K_XL` Mixed Prefill+Decode & Shared Prefix (`-np 8` + DFlash2)

| Workload / Metric | Baseline (`0d99485af`) | **After Concurrency Opts** | Improvement |
|---|---:|---:|---:|
| **`ctx=0` `S=1 / 2 / 4 / 8` (ovlp)** | `24.8 / 33.3 / 36.3 / 120.3 t/s` | **`113.5 / 158.5 / 195.7 / 313.3 t/s`** | **4.6× / 4.8× / 5.4× / 2.6×** (`3.5×` span) |
| **Mixed (`2 dec + 17.4k pp + 256 short`): Decoder Gap p99** | `2,656.9 ms` | **`245.1 ms`** | **10.8× lower (−90.8%)** |
| **Mixed: Decoder Median (`t/s`)** | `5.82 t/s` | **`28.72 t/s`** *(up to `41.08`)* | **4.93×** *(up to 7.06×)* |
| **Mixed: Short Request TTFT** | `12,134.1 ms` | **`665.9 ms`** *(down to `483.7`)* | **18.2× faster (−94.5%)** |
| **Shared Prefix (`S=4`, 6,544 tok): Cache Hits** | `1 / 4` | **`4 / 4`** (`6,542–6,544 tok`) | **100% hit rate** |
| **Shared Prefix (`S=4`): Slot TTFT Range** | `14,970–15,854 ms` | **`884–1,070 ms`** | **14.8–17.9× faster** |
| **Shared Prefix (`S=4`): Slot Decode Range** | `4.9–12.8 t/s` | **`39.5–49.9 t/s`** | **3.9–8.1× faster** |

### Single-Stream Zero-Regression Verification (Dec 22 BetterBench `--quick`, 2× TP, Pure Autopilot)

| Model Family & Quant | Dec 21 Baseline | **Dec 22 Post-Concurrency** | Delta | Update p99 | Prefill (`2k / 8k / 16k / 32k`) |
|---|---:|---:|---:|---:|---|
| **Muse-Glimmer `UD-Q4_K_XL`** + Q4 DFlash2 | `121.6 t/s` | **`125.0 t/s`** | **+2.8%** | `45.7 ms` | **`1,359 / 1,417 / 1,436 / 1,442 t/s`** |
| **Qwen4-35B `IQ4K`** + DFlash2 (`en-fr`) | `284.5 t/s` | **`286.7 t/s`** | **+0.8%** | `14.5 ms` | **`4,965 / 6,024 / 6,628 / 6,933 t/s`** |
| **NemoChonk `MXFP4_MOE`** + DFlash2 (`en65k`) | `183.9 t/s` | **`185.3 t/s`** | **+0.8%** | `16.5 ms` | **`2,644 / 3,574 / 4,311 / 4,461 t/s`** *(+9.9% @ 32k)* |
| **Agnes 125B `IQ4_XS`** + DFlash2 (`FR65k`) | `152.1 t/s` | **`153.1 t/s`** | **+0.7%** | `40.8 ms` | **`861 / 2,044 / 2,986 / 3,842 t/s`** |

---

## Sampled API Throughput & Correctness

- **Sampled OpenAI API (`top_p=0.95`, `min_p`, penalties):** Exact GPU vocab-split top-k (`vtopk`) eliminates 248k-float D2H logit copies across speculative verification steps, cutting sampler accept time by **86%** (`7.12 → 1.02 ms/step`) and lifting real-world sampled throughput by **+20% to +30%** (`top_p=0.95`: `90.7 → 108.6 t/s`; `top_p` + penalties: `67.4 → 87.3 t/s`, `+29.5%`; `top_k` + penalties: `+28.1%`) with `0` verified mismatches (`LLAMA_TP_VOCAB_TOPK_VERIFY=1`).
- **Correctness:** `31/31 (1.0000)` argmax agreement vs single-GPU base Valinor (`mean_kl = 0.0196`, decode `0.0024`), 250k context verified clean, and both GPUs settle to **0% / 0%** idle utilization.
