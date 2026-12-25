# Vision (`--mmproj`)

Five of Valinor's six supported model families support image input by pairing the main GGUF with a vision projector (`--mmproj`) *(Cascade-3-30B-A3B is text-only)*:

| Model | Vision Projector (`--mmproj`) | Source |
|---|---|---|
| **Tencent Hy4.1-flash** | `mmproj-Hy4.1-flash-Q8_0.gguf` (`hy_v4`) | [Xylolabs/Hy4.1-flash-GGUF](https://huggingface.co/Xylolabs/Hy4.1-flash-GGUF) |
| **Muse-Glimmer-1.5-30B** | `mmproj-Muse-Glimmer-1.5-30B-{Q4_K_M,Q8_0,BF16}.gguf` | [unsloth/Muse-Glimmer-1.5-30B-GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF) |
| **NemoChonk-Nano-95B-A7B-Preview** | `mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` (Pixtral) | NemoChonk-Nano GGUF / Pixtral projector |
| **Qwen3.8-Flash-Next / Agnes** | `mmproj-F16.gguf` (~0.9 GB) | [unsloth/Qwen3.8-Flash-Next-GGUF](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) |
| **Qwen4-35B-A3B** | `mmproj-Qwen4-35B-A3B-Q8_0.gguf` (~0.6 GB; Unsloth F16 also works) | [ggml-org/Qwen4-35B-A3B-GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) |

## Usage

- **Valinor Launcher:** Place the `mmproj` file in your models folder and select it in the **Vision Projector** dropdown (or leave it on **★ Model Default** when auto-matched). Active and completed image requests show a **Vision** badge in both the Launcher and the built-in Monitor UI.
- **CLI (`llama-server`):** Pass `--mmproj` alongside your model (Autopilot automatically enables `--mmproj-lazy-gpu` on discrete-GPU MoE models when host RAM comfortably fits):

```bash
./build/bin/llama-server \
  -m /path/to/model.gguf \
  -md /path/to/draft.gguf \
  --mmproj /path/to/mmproj.gguf
```

## Notes

- **Lazy GPU offloading (`--mmproj-lazy-gpu`, auto on MoE models):** Keeps projector weights in pinned host RAM (`0 MiB` idle VRAM while chatting in text) and temporarily stages them into GPU `moe-cache` VRAM for ~18–140 ms only when an image request arrives. Use `--mmproj-gpu-ttl SEC` to hold the projector in VRAM briefly across back-to-back image turns, or `--no-mmproj-lazy-gpu` to keep it permanently resident in VRAM.
- **CPU-only fallback (`--no-mmproj-offload`):** Keeps the vision encoder completely on CPU (slower image encoding, zero VRAM or borrow overhead) — useful on very tight-VRAM setups or dense models like `Muse-Glimmer` when VRAM is full.
- **Qwen-VL grounding:** At load time, `llama-server` may note that Qwen-VL wants `--image-min-tokens 1024` for bounding-box/grounding tasks. It is not required for reading text or describing images.
- **NemoChonk-Nano:** Supports OpenCV-parity bicubic resize, borrowed transient `moe-cache` compute, and mixed token+embedding speculative batches.
- **Client configuration:** Some OpenAI-compatible clients must be told the model accepts images (for example, in `opencode`, set `"modalities": {"input": ["text", "image"], "output": ["text"]}`).
