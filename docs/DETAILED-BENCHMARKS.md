# Valinor Benchmarks

Latest benchmark results recorded on each reference test platform with **Valinor Autopilot** (zero manual tuning flags, BetterBench v26.12.2.2 `--quick`, `T=0.7`, cold prefix cache):

- **Linux (`gfx1100`):** 1× and 2× AMD Radeon RX 7900 XT (20 GiB / 40 GiB TP=2), Threadripper 2920X, 128 GiB DDR4-2933, ROCm 10.2.
- **Windows 11 (`gfx1201`):** 1× AMD Radeon RX 9070 XT (16 GiB), Ryzen 9 8945HX, 64 GiB DDR5-4800, ROCm 10.2.

<p align="center"><img src="../media/valinor-9070xt-overview-card.png" alt="Valinor on 9070 XT — BetterBench Weighted Decode &amp; 32k Prefill Overview" width="100%"></p>

For the Linux 7900 XT cross-family overview card, see [README.md](../README.md). For community and cross-rig results, see [HARDWARE-REPORTS.md](HARDWARE-REPORTS.md).

---

## Tencent Hy4.1-flash (220B MoE)

<p align="center"><img src="../media/hy41-flash-betterbench-card.png" alt="Hy4.1-flash IQ2_M on 7900 XT — BetterBench DFly2.1 &amp; No-Draft Results" width="100%"></p>

**Platform:** 1× / 2× RX 7900 XT (Linux ROCm 10.2) · [`Xylolabs IQ2_M`](https://huggingface.co/Xylolabs/Hy4.1-flash-GGUF) (`91.9 GB`, `131k` ctx, `q8_0/q8_0` KV, optional `DFly2.1-Q4_0` `463 MiB`)

| Config | Weighted Decode | tok/upd | p99 | TTFT p50 | JSON | File Edit | Math | Code | Summary | Prose | Reasoning | Chat | Hit | Prefill (`2k` / `8k` / `16k` / `32k` / `64k`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **2× TP · `IQ2_M` + `DFly2.1-Q4_0`** | **57.7 t/s** *(+61% vs 1×)* | **2.86** | 80.7 ms | 560 ms | **58.6** | **62.2** | **60.7** | **54.6** | **66.7** | 52.3 | **59.1** | 43.3 | **96.2%** | **1,430 / 1,990 / 1,939 / 1,967 / 1,937 t/s** |
| **2× TP · `IQ2_M` (No Drafter)** | **52.1 t/s** *(+63% vs 1×)* | 1.00 | **39.9 ms** | **509 ms** | 51.1 | 51.6 | 52.4 | 51.4 | 53.2 | **53.0** | 53.3 | **48.5** | 95.3% | **1,473 / 1,969 / 1,952 / 1,991 / 1,941 t/s** |
| **1× GPU · `IQ2_M` + `DFly2.1-Q4_0`** | **35.9 t/s** | **2.88** | 126.5 ms | 860 ms | **35.0** | **35.1** | **38.2** | **35.7** | **42.9** | 32.5 | **36.2** | **33.6** | 86.4% | **612 / 1,024 / 1,218 / 1,207 / 1,183 t/s** |
| **1× GPU · `IQ2_M` (No Drafter)** | **31.9 t/s** | 1.00 | 45.4 ms | 881 ms | 31.6 | 30.8 | 33.2 | 31.5 | 30.7 | **33.1** | 33.1 | 31.3 | 77.8% | **622 / 1,330 / 1,302 / 1,311 / 1,294 t/s** |

*On direct (`no_think`) and multi-turn coding/JSON workloads (2× TP + `DFly2.1-Q4_0`), decode reaches **66.2–77.5 t/s** (JSON/agentic) and up to **96.7 t/s** (Python codegen).*

---

## Nemotron-Labs-Cascade-3-30B-A3B

<p align="center"><img src="../media/cascade3-betterbench-card.png" alt="Cascade-3-30B-A3B on 7900 XT — BetterBench DFlash2 Results" width="100%"></p>

### 1× vs 2× RX 7900 XT (Linux ROCm 10.2)

`262k` ctx, `q8_0/q4_0` KV, optional Native GPU DFlash2 (`Q4_0` `545 MiB`):

| Config | Weighted Decode | tok/upd | p99 | TTFT p50 | JSON | File Edit | Math | Code | Summary | Prose | Reasoning | Chat | Hit | Prefill (`2k` / `8k` / `16k` / `32k`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **2× TP · `IQ4_NL_M` + DFlash2** (`18.9 GB`) | **284.3 t/s** *(+23% vs 1×)* | **3.21** | 17.4 ms | **67 ms** | **312.9** | **316.2** | **338.4** | **267.7** | **272.5** | **218.7** | **327.1** | **210.2** | 100.0% | **6,247 / 6,529 / 6,839 / 6,377 t/s** |
| **1× GPU · `IQ4_NL_M` + DFlash2** (`18.9 GB`) | **231.1 t/s** | 3.11 | 20.2 ms | 77 ms | 252.8 | **265.1** | 257.1 | 252.7 | 224.9 | 177.3 | 208.7 | 154.4 | 100.0% | **5,214 / 5,334 / 5,447 / 4,995 t/s** |
| **2× TP · `Q8_0` + DFlash2** (`33.5 GB`) | **218.1 t/s** *(+103% vs 1×)* | 2.90 | 20.6 ms | 75 ms | 222.3 | 231.4 | **262.4** | 219.4 | 213.0 | 183.5 | 235.1 | 177.1 | **99.9%** | **6,086 / 6,506 / 6,777 / 6,273 t/s** |
| **1× GPU · `Q8_0` + DFlash2** (`33.5 GB`) | **107.2 t/s** | 2.48 | 42.1 ms | 792 ms | **136.9** | 104.6 | 122.9 | 99.1 | 98.6 | 97.0 | 110.6 | 84.1 | 84.7% | **1,364 / 3,139 / 3,292 / 3,597 t/s** |
| **2× TP · `IQ4_NL_M` (No Drafter)** (`18.9 GB`) | **193.1 t/s** *(+33% vs 1×)* | 1.01 | 10.1 ms | 67 ms | 193.5 | 192.0 | **196.7** | 192.0 | 190.8 | 194.9 | 194.9 | 187.4 | 100.0% | **7,402 / 7,014 / 5,623 / 5,864 t/s** |
| **1× GPU · `IQ4_NL_M` (No Drafter)** (`18.9 GB`) | **145.1 t/s** | 1.01 | **9.6 ms** | 75 ms | 145.6 | 145.6 | 145.2 | 146.1 | 144.2 | **146.2** | 142.7 | 143.6 | 100.0% | **5,868 / 5,679 / 4,948 / 4,715 t/s** |

### 1× RX 9070 XT (Windows 11 ROCm 10.2)

`262k` ctx, `q8_0/q4_0` KV, optional Native GPU DFlash2 (`Q4_0` `545 MiB`):

| Config | Weighted Decode | tok/upd | p99 | TTFT p50 | JSON | File Edit | Math | Code | Summary | Prose | Reasoning | Chat | Hit | Prefill (`2k` / `8k` / `16k` / `32k`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`Q3_M` + DFlash2** (`17.0 GB`, `v1.1.2`) | **184.6 t/s** | **3.01** | 23.4 ms | 198 ms | **224.3** | **204.9** | **210.3** | **175.0** | **192.8** | **156.2** | **176.4** | **151.2** | 95.4% | **3,597 / 6,233 / 6,332 / 6,532 t/s** |
| **`IQ4_NL_M` + DFlash2** (`18.9 GB`, `v1.1.2`) | **166.6 t/s** | 2.82 | 26.3 ms | 270 ms | 177.3 | 184.5 | **210.7** | 164.7 | 174.1 | 155.2 | 157.3 | 130.0 | 92.4% | **2,941 / 5,186 / 5,799 / 6,078 t/s** |
| **`Q4_K_M` + DFlash2** (`22.8 GB`) | **114.6 t/s** | 2.57 | 39.7 ms | 511 ms | 127.5 | **140.3** | 119.3 | 109.5 | 120.6 | 103.6 | 104.8 | 96.8 | 85.1% | **2,035 / 4,334 / 4,405 / 4,813 t/s** |
| **`IQ4_NL_M` (No Drafter)** (`18.9 GB`) | **125.3 t/s** | 1.00 | 13.2 ms | 219 ms | **127.0** | 123.4 | 125.9 | 123.6 | 124.9 | 126.5 | **126.8** | 117.9 | 95.4% | **4,057 / 6,814 / 6,887 / 6,643 t/s** |
| **`Q3_M` (No Drafter)** (`17.0 GB`) | **116.2 t/s** | 1.00 | **12.0 ms** | **144 ms** | **117.7** | 116.9 | 116.6 | 117.5 | 113.0 | 116.7 | 114.2 | 116.1 | **97.9%** | **5,160 / 7,486 / 7,475 / 7,192 t/s** |

---

## Muse-Glimmer-1.5-30B (Dense + Vision)

<p align="center"><img src="../media/muse-glimmer-betterbench-card.png" alt="Muse-Glimmer-1.5-30B (Q4_K &amp; GSQ-RCO IQ3_S) on 7900 XT — BetterBench DFlash2 Results" width="100%"></p>

**Platform:** 1× / 2× RX 7900 XT (Linux ROCm 10.2) · Native Planar `Q4_K` DFlash2 (15-node tree), auto FP16 KV on `Q4_K`:

| Config | Weighted Decode | tok/upd | step p50 | TTFT p50 | JSON | File Edit | Math | Code | Summary | Prose | Reasoning | Chat | Prefill (`2k` / `8k` / `16k` / `32k`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **2× TP · `Q4_K`** (`14.6 GiB`, `262k` FP16 KV) | **216.3 t/s** *(+38% vs 1×)* | **6.00** | **26.4 ms** | **131 ms** | **279.5** | **252.7** | **255.8** | **181.1** | **319.8** | **148.7** | **202.4** | **216.7** | **1,928 / 1,893 / 1,956 / 1,927 t/s** |
| **1× GPU · `Q4_K`** (`14.6 GiB`, `131k` FP16 KV) | **157.0 t/s** | **5.83** | **37.7 ms** | **170 ms** | **182.2** | **190.2** | **167.8** | **157.0** | **216.8** | **115.1** | **122.8** | **193.8** | **1,309 / 1,205 / 1,205 / 1,176 t/s** |
| **2× TP · [`GSQ-RCO IQ3_S`](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF)** (`12.5 GiB`, `262k`) | **166.3 t/s** *(+28% vs 1×)* | 4.97 | 27.9 ms | 279 ms | 191.8 | 197.7 | 166.4 | 162.2 | 216.9 | 123.4 | 144.8 | 179.6 | **1,637 / 1,698 / 1,722 / 1,730 t/s** |
| **1× GPU · [`GSQ-RCO IQ3_S`](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF)** (`12.5 GiB`, `262k`) | **129.5 t/s** | 4.95 | 37.9 ms | 360 ms | 134.6 | 155.8 | 145.9 | 122.1 | 181.8 | 103.1 | 117.2 | 134.5 | **1,117 / 1,138 / 1,123 / 1,115 t/s** |
| **1× RX 9070 XT (Win11) · `Q4_K`** (`14.6 GiB`, `65k`, `DENSE_HOST_STREAM`) | **66.6 t/s** | 6.12 | 90.1 ms | 317 ms | 73.7 | 79.5 | 71.7 | 61.1 | **87.9** | 54.6 | 61.2 | 68.7 | **1,789 / 1,699 / 1,744 / 1,730 t/s** |

*On Windows 11 **1× RX 9070 XT** (16 GiB), `Q4_K` (`14.6 GiB`) + `1.58 GiB` shared-head DFlash2 + `65k` `q8_0/q4_0` KV runs under Autopilot `DENSE_HOST_STREAM` (`host_embed` + `13/52` planar `Q4_K` FFN layers in GPU-mapped pinned host RAM with async double-buffered ping-pong H2D prefill, RDNA4 Wave32 prefill FA2, and DXGI WDDM-budget sizing: `1,278 MiB` free VRAM, `0 MiB` WDDM Shared), delivering **66.6 t/s** weighted BetterBench decode (**+5.0%** vs prior `DENSE_PARTIAL`; **87.9 t/s** peak Summary) and **1,789 / 1,699 / 1,744 / 1,730 t/s** prefill (**4.7–7.3× faster** than prior `379 / 238 / 238 / 237 t/s`; 32k TTFT cut from `99.7 s → 13.7 s`).*

---

## NemoChonk-Nano-95B

<p align="center"><img src="../media/nemochonk-betterbench-card.png" alt="NemoChonk-Nano-95B on 7900 XT — BetterBench DFlash2 Results" width="100%"></p>

**Platform:** 1× / 2× RX 7900 XT (Linux ROCm 10.2) · `262k` ctx, `q8_0/q4_0` KV, Native GPU DFlash2 (`Q4_0_Q8cb` + 65k Tekken draft vocab):

| Config | Weighted Decode | p99 | TTFT p50 | JSON | File Edit | Math | Code | Summary | Prose | Reasoning | Chat | Hit | Prefill (`2k` / `8k` / `16k` / `32k`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **2× TP · `IQ3_XXS`** (`36.5 GiB`) | **209.7 t/s** *(+38% vs 1×)* | **15.5 ms** | **122 ms** | **244.3** | **237.8** | **224.3** | **219.9** | **218.4** | **172.6** | **177.8** | **178.5** | 100.0% | **3,571 / 4,142 / 4,584 / 4,656 t/s** |
| **2× TP · `MXFP4_MOE`** (`51.0 GiB`) | **194.2 t/s** *(+55% vs 1×)* | 17.0 ms | 219 ms | **226.0** | **215.3** | **212.7** | **201.1** | **214.3** | **170.3** | **157.5** | **156.7** | 98.9% | **2,680 / 3,893 / 4,691 / 4,801 t/s** |
| **1× GPU · `IQ3_XXS`** (`36.5 GiB`) | **151.7 t/s** | — | 264 ms | **180.7** | **162.3** | **159.8** | **156.8** | **169.2** | **124.6** | **128.7** | **126.9** | 94.7% | **2,195 / 3,021 / 3,394 / 3,448 t/s** |
| **1× GPU · `MXFP4_MOE`** (`51.0 GiB`) | **125.4 t/s** | — | 397 ms | **146.7** | **125.8** | **136.4** | **128.3** | **136.4** | **108.2** | **112.3** | **109.8** | 87.1% | **1,759 / 3,500 / 4,082 / 4,146 t/s** |
| **1× RX 9070 XT (Win11) · `IQ3_XXS`** (`36.5 GiB`, `131k`) | **127.3 t/s** | 38.2 ms | 392 ms | 136.6 | 141.8 | 129.0 | 128.6 | **165.5** | 112.5 | 103.3 | 103.8 | 84.9% | **1,429 / 1,628 / 1,634 / 1,664 t/s** |

*On Windows 11 **1× RX 9070 XT** (16 GiB, `v1.1.2` `WIN_PAGE_CACHE`), `IQ3_XXS` + DFlash2 (`2.56 tok/upd`) delivers **127.3 t/s** weighted decode (**165.5 t/s** peak Summary) and **1,429–1,664 t/s** prefill; `UD-IQ2_XXS` (no drafter) runs **82.9–92.1 t/s** warm decode (`1,117 t/s` prefill).*

---

## Qwen4-35B-A3B

<p align="center"><img src="../media/qwen4-betterbench-card.png" alt="Qwen4-35B-A3B on 7900 XT — BetterBench DFlash2 Results" width="100%"></p>

Native GPU DFlash2 (`en-fr.bin` 65k vocab, `n_max=7`):

| Platform & Config | Weighted Decode | JSON | File Edit | Math | Code | Summary | Prose | Reasoning | Chat | Hit | Prefill (`2k` / `8k` / `16k` / `32k`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **2× RX 7900 XT TP (Linux) · `IQ4K`** (`262k` ctx) | **284.5 t/s** *(+36% vs 1×)* | **375.3** | **308.2** | **391.9** | **299.7** | **280.3** | **187.9** | **256.4** | **226.1** | 100.0% | **4,850 / 6,066 / 6,806 / 7,140 t/s** |
| **1× RX 7900 XT (Linux) · `IQ4K`** (`65k` ctx) | **208.5 t/s** | 244.3 | 226.2 | **266.1** | 225.3 | 213.1 | 152.2 | 187.6 | 149.6 | 98.9% | **3,305 / 5,367 / 5,926 / 6,004 t/s** |
| **1× RX 9070 XT (Win11) · `UD-Q4_K_XL`** (`131k` ctx, `v1.1.2`) | **199.4 t/s** | 221.8 | 217.3 | **256.3** | 223.0 | 202.5 | 149.5 | 174.0 | 154.1 | 93.3% | **1,071 / 2,997 / 2,941 / 3,415 t/s** |

*On Linux 2× TP `IQ4K`, update p99 is `14.9 ms` and TTFT p50 is `162 ms`. On Windows RX 9070 XT (`v1.1.2`), update p99 is `22.6 ms`, TTFT p50 is `167 ms`, and long 137k prefill with `--spec-prefill-evict` reaches up to **5,694 t/s**.*

---

## Qwen3.8-Flash-Next 125B & Agnes

<p align="center"><img src="../media/flash-next-betterbench-card.png" alt="Qwen3.8-Flash-Next 125B (IQ3_KS &amp; Agnes IQ4_XS) on 7900 XT — BetterBench DFlash2 Results" width="100%"></p>

### BetterBench `--quick` (1× vs 2× RX 7900 XT, Linux ROCm 10.2)

`262k` ctx, `q8_0/q4_0` KV, Native GPU DFlash2 (`Q8_0-FR65k`):

| Config | Weighted Decode | JSON | File Edit | Math | Code | Summary | Prose | Reasoning | Chat | Hit | Prefill (`2k` / `8k` / `16k` / `32k`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **2× TP · `IQ3_KS`** (`89.0 GiB`) | **164.0 t/s** *(+65% vs 1×)* | 193.7 | 183.5 | 200.2 | 172.8 | **201.4** | 125.1 | 129.4 | 119.7 | 97.1% | **1,260 / 2,643 / 3,498 / 4,088 t/s** |
| **1× GPU · `IQ3_KS`** (`89.0 GiB`) | **99.1 t/s** | 110.1 | 103.8 | **121.9** | 101.4 | 100.3 | 88.7 | 92.5 | 83.2 | 85.9% | **1,213 / 2,472 / 3,065 / 3,264 t/s** |
| **2× TP · `Agnes IQ4_XS`** (`101.8 GiB`) | **152.1 t/s** *(+75% vs 1×)* | 164.5 | 159.0 | 174.5 | 154.5 | **184.8** | 126.1 | 139.1 | 107.6 | 91.5% | **849 / 2,022 / 2,952 / 3,821 t/s** |
| **1× GPU · `Agnes IQ4_XS`** (`101.8 GiB`) | **87.0 t/s** | 89.2 | 93.0 | **100.5** | 89.9 | 83.8 | 78.7 | 85.6 | 79.6 | 79.5% | **976 / 2,154 / 2,522 / 3,267 t/s** |

### Long-Context (32k–250k) & 24-Task Pack Eval (2× RX 7900 XT TP, DFlash2 `Q8_0-FR65k`)

Greedy `temp=0`, `n_predict=512`, `-c 262144`:

| Pack | Size | 24-Task Eval (18 Code + 6 Math) | 32k Filled (pp / tg) | 131k Filled (pp / tg) | 250k Filled (pp / tg) | Multi-Turn (mean / med) | RAM Cache Restore |
|---|---:|---:|---:|---:|---:|---:|---:|
| **[Stock `IQ3_KS`](https://huggingface.co/freriadoc/Qwen3.8-Flash-Next-Avalon-GGUF)** | 89.0 GiB | 22/24 (91.7%) | 4,395 / 152.8 t/s | 4,274 / 147.3 t/s | 4,136 / **150.7 t/s** | **184.9 / 207.2 t/s** | **185.2 t/s** |
| **[Floor-Fix `IQ4_KS`](https://huggingface.co/chaples55/Qwen3.8-Flash-Next-Avalon-FloorFix-GGUF)** | 97.4 GiB | **23/24 (95.8%)** | **4,388 / 141.5 t/s** | **4,245** / 134.4 t/s | **4,077 / 145.0 t/s** | 175.2 / 194.2 t/s | 178.6 t/s |
| **[Agnes `IQ4_XS` *(Rec.)*](https://huggingface.co/chaples55/Agnes-3.0-Qwen-Avalon-IQ4_XS-GGUF)** | 101.8 GiB | **23/24 (95.8%)** *(−23.7% tok)* | 4,317 / 142.7 t/s | 4,209 / 139.0 t/s | 3,995 / 135.9 t/s | 170.3 / 174.4 t/s | 176.4 t/s |

---

## Multi-Stream Concurrency Scaling

Measured with [scripts/bench-concurrency.py](../scripts/bench-concurrency.py) using Valinor Autopilot (`--parallel N` auto-enables `--kv-unified` and `--decode-deadline-ms 200`, `T=0.7`):

### 2× RX 7900 XT TP=2 (Linux ROCm 10.2)

| Model & Quant | Mode | Context | `S=1` (span) | `S=2` (span / ovlp) | `S=4` (span / ovlp) | `S=8` (span / ovlp) | Peak Scale | Peak Gap p99 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **Cascade-3-30B-A3B `IQ4_NL_M`** | `-np 8` · DFlash2 | `ctx=0` | `228.8 t/s` | `294.7 / 303.2 t/s` | `380.4 / 396.4 t/s` | **`684.7 / 682.9 t/s`** | **2.99×** | **`20.2 ms`** |
| **Cascade-3-30B-A3B `IQ4_NL_M`** | `-np 8` · DFlash2 | `ctx=4096` | `212.8 t/s` | `240.4 / 249.9 t/s` | `193.0 / 343.1 t/s` | **`137.0 / 551.7 t/s`** | **2.59×** | `336.5 ms` |
| **Cascade-3-30B-A3B `IQ4_NL_M`** | `-np 8` · No-Draft | `ctx=0` | `190.2 t/s` | `308.6 / 307.7 t/s` | `486.8 / 485.4 t/s` | **`698.1 / 696.5 t/s`** | **3.66×** | **`21.1 ms`** |
| **Cascade-3-30B-A3B `IQ4_NL_M`** | `-np 8` · No-Draft | `ctx=4096` | `186.7 t/s` | `274.3 / 279.5 t/s` | `361.2 / 435.2 t/s` | **`164.7 / 585.0 t/s`** | **3.13×** | `232.8 ms` |
| **Muse-Glimmer-1.5-30B `UD-Q4_K_XL`** | `-np 8` · DFlash2 | `ctx=0` | `248.9 t/s` | `176.3 / 233.1 t/s` | `216.7 / 314.1 t/s` | **`340.4 / 365.3 t/s`** | **1.47×** | **`37.0 ms`** |
| **Muse-Glimmer-1.5-30B `UD-Q4_K_XL`** | `-np 8` · No-Draft | `ctx=0` | `56.7 t/s` | `110.9 / 110.3 t/s` | `207.1 / 205.7 t/s` | **`366.4 / 367.9 t/s`** | **6.49×** | **`36.8 ms`** |
| **Qwen4-35B-A3B `IQ4K`** | `-np 4` · DFlash2 | `ctx=0` | `144.3 t/s` | `185.0 / 198.1 t/s` | **`270.7 / 303.4 t/s`** | — | **2.10×** | `144.5 ms` |
| **Qwen4-35B-A3B `IQ4K`** | `-np 4` · DFlash2 | `ctx=4096` | `161.0 t/s` | `210.1 / 233.5 t/s` | **`275.6 / 324.8 t/s`** | — | **2.02×** | `86.6 ms` |
| **NemoChonk-Nano-95B `MXFP4_MOE`** | `-np 4` · DFlash2 | `ctx=0` | `86.1 t/s` | `174.5 / 179.7 t/s` | **`245.1 / 262.2 t/s`** | — | **3.05×** | `78.6 ms` |
| **NemoChonk-Nano-95B `MXFP4_MOE`** | `-np 4` · DFlash2 | `ctx=4096` | `99.7 t/s` | `144.2 / 152.4 t/s` | **`162.5 / 184.2 t/s`** | — | **1.85×** | `126.7 ms` |
| **Agnes 125B `IQ4_XS`** | `-np 4` · DFlash2 | `ctx=0` | `85.6 t/s` | `135.4 / 157.3 t/s` | **`191.4 / 189.8 t/s`** | — | **2.22×** | `40.5 ms` |
| **Agnes 125B `IQ4_XS`** | `-np 4` · DFlash2 | `ctx=4096` | `116.5 t/s` | `151.9 / 156.5 t/s` | **`180.8 / 193.8 t/s`** | — | **1.66×** | `132.7 ms` |

### 1× RX 9070 XT (Windows 11 ROCm 10.2)

| Model & Quant | Mode | Context | `S=1` | `S=2` | `S=4` | `S=8` | Peak Scale | Peak Gap p99 |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **Cascade-3-30B-A3B `IQ4_NL_M`** | `-np 8` · No-Draft | `ctx=0` | `123.6 t/s` | `180.1 t/s` | `265.2 t/s` | **`367.0 t/s`** | **2.97×** | — |
| **Cascade-3-30B-A3B `IQ4_NL_M`** | `-np 8` · DFlash2 | `ctx=0` | `97.6 t/s` | `143.7 t/s` | `176.4 t/s` | **`244.7 / 243.1 t/s`** | **2.49×** | `53.0 ms` |
