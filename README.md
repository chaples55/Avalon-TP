# Valinor

**Valinor** (`chaples55/valinor-llm`) lets you run large local AI models fast on **AMD Radeon GPUs** (Windows and Linux) — with a point-and-click desktop app and automatic setup, no manual tuning required.

Built on [llama.cpp](https://github.com/ggml-org/llama.cpp) and [freriadoc/Avalon](https://github.com/freriadoc/Avalon), Valinor adds automatic **1-GPU and 2-GPU Tensor Parallel** support, smart GPU+RAM caching for giant Mixture-of-Experts (MoE) models, fast GPU speculative decoding, and vision support while keeping the standard OpenAI-compatible `llama-server` API.

<p align="center"><img src="media/valinor-overview-card.png" alt="Valinor on 7900 XT — BetterBench Weighted Decode, 32k Prefill &amp; Max Concurrent Decode Overview (1× vs 2× GPU TP)" width="100%"></p>

*Full per-model benchmark tables live in [docs/DETAILED-BENCHMARKS.md](docs/DETAILED-BENCHMARKS.md). Results from other GPUs and rigs live in [docs/HARDWARE-REPORTS.md](docs/HARDWARE-REPORTS.md).*

---

## Quick Start (Recommended)

The easiest way to use Valinor is the **Valinor Launcher** from [**GitHub Releases**](https://github.com/chaples55/valinor-llm/releases/latest). It works out of the box with **AMD RX 6000 (RDNA2), RX 7000 (RDNA3), RX 9000 (RDNA4), and Strix Halo** GPUs.

### Windows

1. Download and run **`Valinor-Setup-win-x64.exe`** from the [**Latest Release**](https://github.com/chaples55/valinor-llm/releases/latest) (no admin required — or use **`valinor-win-x64-hip.zip`** for a portable folder).
2. Open **Valinor Launcher**. If prompted, click once to install the **AMD ROCm 10.2** runtime automatically.
3. Point it at your folder of `.gguf` models, pick a model, and click **Start Server**.

### Linux

1. Download and run **`Valinor-Installer-linux-x64.run`** from the [**Latest Release**](https://github.com/chaples55/valinor-llm/releases/latest) (no root required):
   ```bash
   chmod +x Valinor-Installer-linux-x64.run
   ./Valinor-Installer-linux-x64.run
   ```
   Or install the rolling `main-latest` build in one line:
   ```bash
   curl -fsSL https://github.com/chaples55/valinor-llm/releases/download/main-latest/install.sh | bash
   ```
   *(Add `--systemd` to also run the Launcher web UI headless on port `18479`, or extract **`valinor-linux-x64-hip.tar.gz`** for a portable install.)*
2. Open **Valinor Launcher** from your app menu (or run `valinor-launcher`), let it install **ROCm 10.2** if needed, choose your `.gguf` folder, and click **Start Server**.

### Connecting Your Apps

Once the server is running:
- **Built-in Chat & Monitor:** Open the link shown in Valinor Launcher (default `http://127.0.0.1:18480`).
- **Any OpenAI-compatible app** (Open WebUI, Cursor, Continue, Cline, OpenCode, etc.): Set the Base URL to `http://127.0.0.1:18480/v1` (or `:9931/v1` if running `llama-server` directly from the CLI).

> **Headless servers or building from source:** Every release already includes the standalone `llama-server` CLI (`valinor-server` on Linux, `llama-server.exe` on Windows) and `valinor-launcher --headless`. To compile from source or build with NVIDIA CUDA, see [docs/BUILD-IT-YOURSELF.md](docs/BUILD-IT-YOURSELF.md).

---

## Supported Models

Valinor automatically detects and tunes six model families (other GGUF models also run via standard `llama.cpp`):

| Model | Best For | Recommended Quant | Typical Hardware | Drafter & Vision |
|---|---|---|---|---|
| **[Nemotron-Labs-Cascade-3-30B-A3B](https://huggingface.co/Xylolabs/Nemotron-Labs-Cascade-3-30B-A3B-GGUF)** | Fastest everyday coding, math & chat | `IQ4_NL_M` (18.9 GB) or `Q3_M` (17.0 GB for 16 GB GPUs) | 16+ GB GPU, 32+ GB RAM | [DFlash2](https://huggingface.co/leventct/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2) (text-only) |
| **[Muse-Glimmer-1.5-30B](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF)** | Dense 30B quality + Vision | `Q4_K` / `UD-Q4_K_XL` (14.6 GB) or [GSQ-RCO `IQ3_S`](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) (12.5 GiB) | 16–20+ GB GPU | [DFlash2](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) + Vision (`--mmproj`) |
| **[Qwen4-35B-A3B](https://huggingface.co/freriadoc/Qwen4-35B-A3B-Avalon-GGUF)** | Fast all-rounder + Vision, up to 1M context | `Avalon IQ4K` (~39 GiB) or `UD-Q4_K_XL` (~34 GiB) | 16+ GB GPU, 48–64+ GB RAM | DFlash2 (`en-fr.bin`), DSpine2, or MTP + Vision |
| **[NemoChonk-Nano-95B](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)** | Strong 95B coding/reasoning + Vision | `IQ3_XXS` (36.5 GiB) or `MXFP4_MOE` (51.0 GiB) | 16–20+ GB GPU, 64+ GB RAM | [DFlash2](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2), DSpine, or MTP + Vision |
| **[Qwen3.8-Flash-Next 125B](https://huggingface.co/chaples55/Agnes-3.0-Qwen-Avalon-IQ4_XS-GGUF)** | Heavyweight 125B reasoning & coding + Vision | [Agnes `IQ4_XS`](https://huggingface.co/chaples55/Agnes-3.0-Qwen-Avalon-IQ4_XS-GGUF) (101.8 GiB, rec.) or [Stock `IQ3_KS`](https://huggingface.co/freriadoc/Qwen3.8-Flash-Next-Avalon-GGUF) (89.0 GiB) | 1–2× 20+ GB GPU, 96–128+ GB RAM | DFlash2 (`Q8_0-FR65k`) or MTP + Vision |
| **[Tencent Hy4.1-flash 220B](https://huggingface.co/Xylolabs/Hy4.1-flash-GGUF)** | Frontier-scale 220B MoE + Vision | [`Xylolabs IQ2_M`](https://huggingface.co/Xylolabs/Hy4.1-flash-GGUF) (91.9 GB) | 1–2× 20+ GB GPU, 128 GB RAM | Bundled **DFly2.1** (`Q4_0`) + Vision |

*Just drop a model's `.gguf` (plus optional drafter or `--mmproj` vision file) into your model folder — Valinor Launcher and Autopilot discover and pair them automatically.*

---

## Why Valinor?

- **Zero-Config Autopilot:** Automatically detects your AMD GPU(s), free VRAM, system RAM (`16–256+ GB`), models, drafters, and vision projectors to pick fast, crash-safe settings out of the box.
- **Friendly Desktop App & Live Monitor:** Includes one-click ROCm 10.2 setup, plain-English tooltips, live GPU/RAM/disk-wear telemetry, saved profiles, hot-reloadable settings, named API keys, and built-in auto-updates with rollback.
- **Automatic 2-GPU Tensor Parallel:** Have two compatible AMD GPUs (even mixed VRAM like RX 7900 XT + XTX)? Valinor automatically splits every layer across both cards for major speedups with no extra host RAM.
- **Run Huge Models on Consumer Hardware:** Keeps hot MoE experts on your GPU and cold experts in system RAM (or streams safely from NVMe when RAM is tight), while supporting long 256K–1M contexts on 16–24 GB cards.
- **Fast Speculative Decoding:** Native GPU drafters (**DFlash2**, **DFly2.1**, **DSpine**, **DSpine2**, and **MTP**) multiply token generation speed with the same output quality.
- **Multi-User & Multi-Chat Ready:** Handles multiple concurrent requests smoothly, parks inactive conversations in RAM so switching chats stays instant, and loads vision projectors on demand without wasting VRAM while chatting in text.

---

## Documentation

| Guide | What's Inside |
|---|---|
| [tools/valinor-launcher/README.md](tools/valinor-launcher/README.md) | Desktop Launcher GUI, headless web UI, API keys, and CLI updater |
| [docs/DETAILED-BENCHMARKS.md](docs/DETAILED-BENCHMARKS.md) | Latest BetterBench, concurrency, and long-context numbers by platform |
| [docs/HARDWARE-REPORTS.md](docs/HARDWARE-REPORTS.md) | Community and maintainer results across different GPUs, CPUs, and RAM sizes |
| [docs/vision.md](docs/vision.md) | Using image input (`--mmproj`) with vision-capable models |
| [docs/VALINOR-AUTOPILOT.md](docs/VALINOR-AUTOPILOT.md) | Hardware/RAM fit matrix, dry-run preview, Linux tuning, and override flags |
| [docs/BUILD-IT-YOURSELF.md](docs/BUILD-IT-YOURSELF.md) | Compiling from source (Linux ROCm/CUDA, Windows HIP) & headless CLI setup |
| [docs/VALINOR-FEATURES.md](docs/VALINOR-FEATURES.md) | Deep-dive architecture notes, manual launch recipes, and `IQ4_KS` details |
| [docs/VALINOR-FLAGS-REFERENCE.md](docs/VALINOR-FLAGS-REFERENCE.md) | Complete CLI flags and environment variables reference |
| [docs/VALINOR-CHANGES.md](docs/VALINOR-CHANGES.md) | Dated changelog of features, default changes, and fixes |

---

## Contributors

- [@calebrio02](https://github.com/calebrio02) — NemoChonk `PARTIAL_ARENA` prefill streaming, NVMe/H2D compute overlap, fused `Q8_0` DSA top-k/tile attention, adaptive `ring_ahead`, `LLAMA_MTP_WINDOW` draft KV fixes, multi-shape arena lending, and `qwen4exp` vision + MTP fixes.
- [@Sasurtio](https://github.com/Sasurtio) — Non-graph pinned H2D async copy batching (`set_tensor_async` single-wait per run) and first RDNA4 2× RX 9060 XT TP=2 hardware report.

## Credits

- [freriadoc/Avalon](https://github.com/freriadoc/Avalon) — upstream Avalon engine, dynamic VRAM/RAM expert cache, hosted MoE, and Qwen3.8/Qwen4 work.
- [llama.cpp](https://github.com/ggml-org/llama.cpp) & ggml authors — the foundation.
- [buun-llama-cpp](https://github.com/spiritbuun/buun-llama-cpp), [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp), [Strata](https://github.com/Niko1221/Strata), [Carnelian](https://github.com/android-imdad/Carnelian), [Radiance](https://codeberg.org/StillDeadcode/radiance/pulls/1394), and [drluoto / Vitronia](https://github.com/drluoto) — expert caching, quant types, draft vocabularies, and RDNA3 kernel inspiration.
- [Tencent](https://huggingface.co/Xylolabs/Hy4.1-flash-GGUF), [Qwen](https://huggingface.co/Qwen), [Mistral AI](https://huggingface.co/mistralai), [NVIDIA / Xylolabs](https://huggingface.co/Xylolabs/Nemotron-Labs-Cascade-3-30B-A3B-GGUF), [leventct](https://huggingface.co/leventct/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2), and [TensorFold](https://huggingface.co/TensorFold/NemoChonk-Nano-95B-A7B-DFlash2) — models and drafter checkpoints.

## License

MIT, as `llama.cpp`. Model weights remain subject to their respective licenses (e.g., Qwen Community License, Mistral license).
