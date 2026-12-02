# EXisQuant (By examegd)

Local LLM inference engine for Q4-quantized models on CPU (AVX2) and NVIDIA GPU (CUDA), written in Rust. Includes ExCache, a paged KV cache that keeps cold pages in host RAM and pulls them back on demand so context can exceed VRAM.

Models use the `.exiq` format, converted from Hugging Face safetensors via `tools/quantize.py`.

## Status

Early release (0.1.0). Tested on one machine only: Windows 11, NVIDIA GeForce RTX 5060 Laptop GPU (8 GB VRAM), 20 CPU threads, CUDA 13.3. Linux, other GPUs, Llama, and Mistral are untested.

## Benchmarks

Test setup: RTX 5060 Laptop (8 GB), 20 CPU threads, Windows 11, CUDA 13.3, `exiq` 0.1.0, Qwen2.5-3B and Qwen2.5-7B (`Q4_EXIS`).

Prefill throughput (Qwen2.5-7B, 4096 tokens):

| Chunk size | tok/s |
|---|---|
| 16 | 182 |
| 64 | 370 |
| 128 | 730 |
| 512 | 1021 |

At chunk size 512: 1257 tok/s at depth 0, 919 tok/s at depth ~3.5k.

Decode throughput:

| Model | Context | tok/s |
|---|---|---|
| Qwen2.5-7B | ~4k | 50-52 |
| Qwen2.5-7B | 6k (ExCache) | 47.6 |
| Qwen2.5-7B | 62k (ExCache) | 43.5 |
| Qwen2.5-3B | short | ~98 |

Single-call 45,303-token ingest with ExCache:

| Model | Mode | Time | tok/s |
|---|---|---|---|
| Qwen2.5-7B | fast ingest (32-page window) | 48.8 s | 929 |
| Qwen2.5-7B | exact ingest | 103.9 s | 436 |
| Qwen2.5-3B | fast ingest (32-page window) | 27.0 s | 1680 |
| Qwen2.5-3B | exact ingest | 78.8 s | 574 |

In an interactive `exiq-chat` session (7B, ExCache, 61,752 tokens total: 74 pages / 588 MiB in VRAM, 486 pages / 3402 MiB in RAM), prefix caching recomputed only 26 new tokens with 254 ms time to first token.

## Verification

- CUDA vs CPU logits on a ~160-token prompt (7B): cosine similarity 0.99896, matching argmax.
- ExCache needle-in-haystack (`excache_demo`): a fact in a 45k-token history is recovered with retrieval and lost without it. Multi-hop reasoning and paraphrased queries have not been benchmarked.

## Build and Run

Requirements: Rust stable (2021 edition). For CUDA: CUDA Toolkit (`nvcc`) and MSVC (`cl.exe`) on Windows. Default target is `sm_75+`; override with `EXIQ_CUDA_ARCH` (for example `"86"` or `"75,80,86,89,120"`).

```bash
git clone https://github.com/examegd/EXisQuant
cd exiq
cargo build --release -p exiq                   # CPU only
cargo build --release -p exiq --features cuda   # CPU + CUDA
cargo test -p exiq-format
cargo test -p exiq
```

Convert a Hugging Face model:

```bash
pip install torch safetensors numpy huggingface_hub
python tools/quantize.py Qwen/Qwen2.5-7B-Instruct qwen2.5-7b.exiq
```
(you can also try my test model, KiraAI-3B; to do so, insert:)
```bash
examegd/KiraAi-3B
```
Run the CLI chat with ExCache:

```bash
cargo run --release -p exiq-chat --features cuda -- qwen2.5-7b.exiq --ex
```

## Usage

```toml
[dependencies]
exiq = { version = "0.1", features = ["cuda"] }
```

```rust
use exiq::{GenParams, LoadOptions, Model, SessionConfig};
use std::ops::ControlFlow;

fn main() -> exiq::Result<()> {
    let model = Model::load("qwen2.5-7b.exiq", &LoadOptions::default())?;
    let mut session = model.new_session(SessionConfig::new(4096))?;

    let prompt = "<|im_start|>user\nWhat is the capital of France?<|im_end|>\n<|im_start|>assistant\n";
    let stats = session.generate_text(
        prompt,
        &GenParams::default().temperature(0.3).max_tokens(256),
        None,
        |text| {
            print!("{text}");
            ControlFlow::Continue(())
        },
    )?;
    println!("\n{stats}");
    Ok(())
}
```

See [docs/GUIDE.md](docs/GUIDE.md) for the `.exiq` format specification, ExCache internals, full Rust API, and environment variables.

## Limitations

- Supported architectures: Llama-style transformers (RMSNorm, RoPE, GQA, SwiGLU, optional QKV bias). Tested on Qwen2/Qwen2.5. No QK-norm (Qwen3), RoPE scaling (YaRN, Llama 3.1), sliding window, or MoE.
- Context beyond 32k on Qwen2.5 runs without YaRN scaling, so answer quality at extreme lengths is unverified.
- Full model weights must fit in VRAM (no layer offloading). `Device::Auto` falls back to CPU if VRAM is insufficient.
- CUDA sessions are serialized by a global lock (shared scratch buffers, single GPU device 0). `head_dim` must be 64 or 128.
- Prefill batches of 64 tokens or fewer fall back to a slower GEMM kernel.
- ExCache is approximate once history exceeds VRAM: unretrieved pages are invisible to attention, fast ingest uses a bounded attention window, and exceeding `host_kv_bytes` permanently drops the least important pages.
- `.exiq` is not compatible with GGUF. Rust API only (no C ABI or HTTP server).

## License

PolyForm Noncommercial 1.0.0. See `LICENSE` for details.
