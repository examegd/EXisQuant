# exiq Guide and Reference

Technical reference for `exiq`: workspace layout, `.exiq` v4 binary format, ExCache paged KV cache, Rust API, CLI flags, and environment variables.

## 1. Workspace Layout

```text
exiq-engine/
  crates/
    exiq-format/   .exiq container parser (std only)
    exiq-cuda/     CUDA kernels, FFI, ExCache device/host page store
    exiq/          Model, Session, sampler, CPU/CUDA backends, ExCache logic
    exiq-chat/     Interactive CLI chat
  tools/
    quantize.py    Hugging Face safetensors -> .exiq converter
```

## 2. .exiq Format (v4) and Quantization

The parser accepts v3 and v4 (v4 adds `rms_eps` and EOS token IDs in metadata). All integers are little-endian.

Layout:

```text
+0   u32  magic            0x51495845 ("EXIQ")
+4   u32  version          4
+8   u64  tensor_count
+16  u64  meta_size
+24  u64  tokenizer_size   (present if version >= 3)
+32  meta[meta_size]
     tokenizer.json[tokenizer_size]
     tensor table (tensor_count entries)
     zero-padding to 128-byte boundary
     tensor data (absolute file offsets)
```

Base metadata (32 bytes): `dim`, `hidden_dim`, `n_layers`, `n_heads`, `n_kv_heads`, `head_dim`, `vocab_size` (`u32`), `rope_theta` (`f32`).
Optional extension: `rms_eps` (`f32`, default `1e-5`), `n_eos` (`u32`), `eos_ids` (`u32[n_eos]`, default `[2, 151645, 151643]`).

Data types:
- `0` (F32): `numel * 4` bytes
- `1` (F16): `numel * 2` bytes
- `5` (Q4_EXIS): `numel / 32 * 18` bytes

`Q4_EXIS` stores `[rows, cols]` row-major matrices (`cols % 32 == 0`) in blocks of 32 elements:
`[scales: f16 x nb][nibbles: u8 x (nb * 16)]`, where `val = (nibble - 8) * scale`. Byte `i` holds element `2i` in the low nibble and `2i+1` in the high nibble.

`tools/quantize.py` quantizes 2D weight matrices to `Q4_EXIS` (except `norm`, `bias`, and `embed`, which stay F16), embeds `tokenizer.json` and EOS IDs, and aligns each tensor to 128 bytes. If `lm_head.weight` is tied to `embed_tokens`, a Q4 copy is written for `lm_head.weight`. Note: `quantize.py` buffers all tensors in RAM before writing (~15 GB RAM for 7B).

## 3. ExCache

ExCache splits the CUDA KV cache into fixed 128-token pages across VRAM and host RAM.

### How it works

1. **Write-behind:** Once a page is full, it is immutable and copied to pageable host RAM. Evicting it from VRAM simply frees the slot.
2. **Compressed page table:** Paged-attention kernels only use position indices to look up page tables (RoPE is already applied to stored keys). Resident pages are passed contiguously with compressed positions, while RoPE for new tokens uses real positions. When everything fits in VRAM, output is identical to standard KV caching.
3. **Eviction priority (0..1):** `sink_pages` and `recent_pages` are pinned in VRAM. Other pages are scored by `0.5 * position + 0.3 * recency + 0.2 * last_similarity`.
4. **Retrieval:** Each full page stores an IDF-weighted mean of its input token embeddings. On each `generate` call, the same vector is computed for the new tokens, and the top-scoring pages (by centered cosine similarity) plus their neighbors are loaded into VRAM.
5. **Host RAM forgetting:** When `host_kv_bytes` is reached, the least important pages in RAM are permanently dropped using the same importance score. Pinned prefixes (`session.pin_prefix(n)`), `sink_pages`, `recent_pages`, and VRAM-resident pages are never forgotten. If nothing can be dropped, generation stops with `FinishReason::ContextFull`.
6. **Fast ingest:** Bulk `append` or large prompts (`> query_tail_tokens + 512`) process the body with a sliding attention window (`ingest_window_pages` + sink), then run retrieval using the `query_tail_tokens` tail and process the tail with the full VRAM budget. Set `ingest_window_pages(0)` for exact ingest.

### ExCacheConfig

| Field | Default | Description |
|---|---|---|
| `vram_kv_bytes` | auto | VRAM budget for KV pages (free VRAM minus 384 MiB reserve and `reserve_ratio`) |
| `host_kv_bytes` | 8 GiB | Host RAM limit for offloaded page copies |
| `sink_pages` | 1 | Initial pages kept in VRAM |
| `recent_pages` | 4 | Trailing pages kept in VRAM (>= 1) |
| `retrieve_pages` | 12 | Top pages retrieved per query (0 = sliding window only) |
| `neighbor_pages` | 1 | Adjacent pages loaded alongside each retrieved page |
| `min_similarity` | 0.05 | Minimum cosine similarity threshold |
| `relative_similarity` | 0.5 | Minimum fraction of the top match score |
| `ingest_window_pages` | 32 | Attention window during bulk ingest (0 = exact) |
| `query_tail_tokens` | 512 | Trailing prompt tokens used as retrieval query on large prompts |
| `reserve_ratio` | 0.10 | Fraction of free VRAM left unallocated |
| `decay_turns` | 8 | Recency decay window in turns |

Minimum VRAM budget is `sink_pages + recent_pages + 2` pages (~4.5 MiB/page for 3B, ~7 MiB/page for 7B).

## 4. Rust API

### Model

`Model` is immutable, `Send + Sync`, and returned as `Arc<Model>`.

- `Model::load(path, &LoadOptions)` - loads weights (`LoadOptions::default().device(Device).threads(n)`).
- `model.info()` -> `ModelInfo`, `model.meta()`, `model.device()`, `model.threads()`
- `encode(text)`, `encode_with(text, add_special)`, `decode(ids)`, `count_tokens(text)`, `vocab_size()`, `tokenizer()`
- `kv_bytes_per_token()`, `kv_page_bytes()`, `session_overhead_bytes()`
- `suggest_max_context(budget_bytes)`, `recommended_max_context()` (CUDA only)
- `new_session(SessionConfig)` -> `Result<Session>`

### Session

`Session` is `Send` (not `Sync`) and holds one conversation's KV cache. Always pass the full conversation token history to `generate`; the common prefix with the previous call is reused automatically (at least 1 token is always recomputed).

- `SessionConfig::new(max_context)`, `.with_excache(ExCacheConfig)`
- `generate(&[u32], &GenParams, Option<&CancelToken>, FnMut(&str) -> ControlFlow<()>)`
- `generate_text(&str, ...)` - convenience wrapper taking text
- `generate_events(&[u32], ..., FnMut(Event) -> ControlFlow<()>)` - emits `Prefill { done, total }`, `Token { id }`, `Text(&str)`
- `append(&[u32])` - prefill tokens without generating
- `logits_for(&[u32])` - run prompt from scratch and return final logits
- `reset()`, `truncate(n)`, `set_max_context(n)` (preserves cache on CUDA, resets on CPU)
- `pin_prefix(tokens)` - protect initial tokens from ExCache forgetting
- `info()` -> `SessionInfo`, `excache_info()` -> `Option<ExCacheInfo>`

### GenParams and Stats

`GenParams` defaults: `max_tokens: 256`, `min_tokens: 0`, `temperature: 0.7` (`<= 0.01` = greedy), `top_p: 0.9`, `top_k: 64`, `min_p: 0.0`, `repeat_penalty: 1.1`, `repeat_last_n: 256`, `presence_penalty: 0.0`, `frequency_penalty: 0.0`, `seed: None`, `stop_strings: ["<|im_end|>", "<|endoftext|>", "</s>"]`. Also provides `GenParams::greedy()`.

`Stats` reports `prompt_tokens`, `reused_tokens`, `generated_tokens`, `prefill`, `decode`, `total`, `time_to_first_token`, `cached_after`, `stop_token`, `finish` (`Stop`, `Length`, `Cancelled`, `ContextFull`), `decode_tokens_per_sec()`, and `prefill_tokens_per_sec()`.

`CancelToken` is cheaply cloneable and thread-safe (`cancel()`, `reset()`, `is_cancelled()`).

## 5. CLI and Environment Variables

### exiq-chat

Flags: `--device cpu|cuda|auto`, `--threads N`, `--ctx N`, `--max-tokens N`, `--temp X`, `--top-p X`, `--top-k N`, `--rep X`, `--seed N`, `--system "text"`, `--raw`, `--ex`, `--ex-mib N`, `--ex-window N`, `--ex-retrieve N`, `--ex-host-gib N`.

Interactive commands: `/help`, `/exit`, `/reset`, `/info`, `/stats`, `/ex`, `/load <file>`, `/docs`, `/unload`, `/retry`, `/save <file>`, `/system <text>`, `/pin N`, `/temp X`, `/top_p X`, `/top_k N`, `/min_p X`, `/rep X`, `/max N`, `/seed N|off`.

### Environment Variables

| Variable | Stage | Description |
|---|---|---|
| `CUDA_PATH`, `CUDA_HOME`, `CUDA_ROOT` | build | CUDA Toolkit root |
| `EXIQ_CUDA_ARCH` | build | Comma-separated compute capabilities (default `75`) |
| `NVCC_CCBIN` | build | Host C++ compiler path |
| `EXIQ_GEMM` | runtime | `old`, `v2`, or default `v3` (for prefill chunks > 64) |
| `EXIQ_ATTN` | runtime | `old` selects the scalar prefill attention kernel |
| `EXIQ_PROFILE` | runtime | `1` prints total prefill GEMM and attention time on exit (synchronizes every call) |

## 6. Threading and Memory

- **Concurrency:** `Model` is `Send + Sync` and shares weights and the `rayon` thread pool across sessions. CUDA `generate`, `append`, and `logits_for` calls acquire a global mutex because `kernel.cu` uses shared scratch buffers. CPU sessions run independently.
- **VRAM usage (CUDA):** model file size + ~170 MiB per session for 7B (`Model::session_overhead_bytes()`) + `n_layers * n_kv_heads * head_dim * 4` bytes per KV token (56 KiB/tok for 7B, 36 KiB/tok for 3B) + 384 MiB driver reserve.
- **CPU backend:** Q8 block-32 activation quantization, AVX2+FMA+F16C Q4xQ8 dot product (with scalar fallback), INT8 KV cache.