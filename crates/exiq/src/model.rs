use std::path::{Path, PathBuf};
use std::sync::Arc;

use exiq_format::{Header, ModelMeta, QuantType, BLOCK_SIZE};
use half::f16;
use memmap2::Mmap;
use tokenizers::Tokenizer;

use crate::error::{Error, Result};
use crate::info::ModelInfo;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Device {

    Auto,
    Cuda,
    Cpu,
}

impl Device {

    pub fn parse(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "cuda" | "gpu" => Self::Cuda,
            "cpu" => Self::Cpu,
            _ => Self::Auto,
        }
    }
}

#[derive(Debug, Clone)]
pub struct LoadOptions {
    pub device: Device,

    pub threads: usize,
}

impl Default for LoadOptions {
    fn default() -> Self {
        Self { device: Device::Auto, threads: 0 }
    }
}

impl LoadOptions {
    pub fn device(mut self, device: Device) -> Self {
        self.device = device;
        self
    }
    pub fn threads(mut self, threads: usize) -> Self {
        self.threads = threads;
        self
    }
}

const KV_PAGE_TOKENS: usize = 128;

#[cfg(feature = "cuda")]
fn free_vram() -> Option<u64> {
    Some(exiq_cuda::gpu_mem_free_bytes() as u64)
}
#[cfg(not(feature = "cuda"))]
fn free_vram() -> Option<u64> {
    None
}
#[cfg(feature = "cuda")]
fn vram_reserve() -> u64 {
    exiq_cuda::KV_VRAM_RESERVE as u64
}
#[cfg(not(feature = "cuda"))]
fn vram_reserve() -> u64 {
    0
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct QRef {
    pub offset: usize,
    pub rows: usize,
    pub cols: usize,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct FRef {
    pub offset: usize,
    pub len: usize,
}

pub(crate) struct Layer {
    pub in_norm: FRef,
    pub q: QRef,
    pub k: QRef,
    pub v: QRef,
    pub o: QRef,
    pub bq: Option<FRef>,
    pub bk: Option<FRef>,
    pub bv: Option<FRef>,
    pub post_norm: FRef,
    pub gate: QRef,
    pub up: QRef,
    pub down: QRef,
}

pub struct Model {
    mmap: Mmap,
    pub(crate) meta: ModelMeta,
    tokenizer: Tokenizer,
    pub(crate) layers: Vec<Layer>,
    pub(crate) embed: FRef,
    pub(crate) final_norm: FRef,
    pub(crate) lm_head: QRef,
    pub(crate) pool: rayon::ThreadPool,
    device: Device,
    path: PathBuf,
    format_version: u32,
    threads: usize,
    n_params: u64,
    #[cfg(feature = "cuda")]
    pub(crate) gpu_weights: Option<exiq_cuda::CudaBuffer>,
}

fn qref(h: &Header, name: &str) -> Result<QRef> {
    let t = h.tensor(name).ok_or_else(|| Error::MissingTensor(name.to_string()))?;
    if t.quant != QuantType::Q4Exis || t.shape.len() != 2 || t.shape[1] % BLOCK_SIZE != 0 {
        return Err(Error::Unsupported(format!(
            "tensor '{name}' must be a 2-D Q4_EXIS matrix with cols % {BLOCK_SIZE} == 0 (got {:?}, {:?})",
            t.quant, t.shape
        )));
    }
    if t.offset % 2 != 0 {
        return Err(Error::Unsupported(format!("tensor '{name}' is not 2-byte aligned")));
    }
    Ok(QRef { offset: t.offset, rows: t.shape[0], cols: t.shape[1] })
}

fn fref(h: &Header, name: &str) -> Result<FRef> {
    let t = h.tensor(name).ok_or_else(|| Error::MissingTensor(name.to_string()))?;
    if t.quant != QuantType::F16 {
        return Err(Error::Unsupported(format!("tensor '{name}' must be F16 (got {:?})", t.quant)));
    }
    if t.offset % 2 != 0 {
        return Err(Error::Unsupported(format!("tensor '{name}' is not 2-byte aligned")));
    }
    Ok(FRef { offset: t.offset, len: t.numel() })
}

fn fref_opt(h: &Header, name: &str) -> Result<Option<FRef>> {
    if h.tensor(name).is_some() {
        fref(h, name).map(Some)
    } else {
        Ok(None)
    }
}

impl Model {
    pub fn load(path: impl AsRef<Path>, opts: &LoadOptions) -> Result<Arc<Self>> {
        let path = path.as_ref();
        let file = std::fs::File::open(path)?;

        let mmap = unsafe { Mmap::map(&file)? };
        let header = exiq_format::parse(&mmap)?;
        let meta = header.meta.clone();

        let tokenizer = match &header.tokenizer {
            Some(r) => Tokenizer::from_bytes(&mmap[r.clone()]).map_err(|e| Error::Tokenizer(e.to_string()))?,
            None => {
                let side = path.with_file_name("tokenizer.json");
                Tokenizer::from_file(&side)
                    .map_err(|e| Error::Tokenizer(format!("no embedded tokenizer and {}: {e}", side.display())))?
            }
        };

        let embed = fref(&header, "model.embed_tokens.weight")?;
        if embed.len != meta.vocab_size * meta.dim {
            return Err(Error::Unsupported(format!(
                "embed_tokens has {} elements, expected vocab*dim = {}",
                embed.len,
                meta.vocab_size * meta.dim
            )));
        }
        let final_norm = fref(&header, "model.norm.weight")?;
        let lm_head = qref(&header, "lm_head.weight")?;

        let mut layers = Vec::with_capacity(meta.n_layers);
        for l in 0..meta.n_layers {
            let n = |s: &str| format!("model.layers.{l}.{s}");
            layers.push(Layer {
                in_norm: fref(&header, &n("input_layernorm.weight"))?,
                q: qref(&header, &n("self_attn.q_proj.weight"))?,
                k: qref(&header, &n("self_attn.k_proj.weight"))?,
                v: qref(&header, &n("self_attn.v_proj.weight"))?,
                o: qref(&header, &n("self_attn.o_proj.weight"))?,
                bq: fref_opt(&header, &n("self_attn.q_proj.bias"))?,
                bk: fref_opt(&header, &n("self_attn.k_proj.bias"))?,
                bv: fref_opt(&header, &n("self_attn.v_proj.bias"))?,
                post_norm: fref(&header, &n("post_attention_layernorm.weight"))?,
                gate: qref(&header, &n("mlp.gate_proj.weight"))?,
                up: qref(&header, &n("mlp.up_proj.weight"))?,
                down: qref(&header, &n("mlp.down_proj.weight"))?,
            });
        }

        let threads = if opts.threads == 0 {
            std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4)
        } else {
            opts.threads
        };
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads.max(1))
            .build()
            .map_err(|e| Error::ThreadPool(e.to_string()))?;

        #[cfg(feature = "cuda")]
        let (gpu_weights, device) = match opts.device {
            Device::Cpu => (None, Device::Cpu),
            want if !matches!(meta.head_dim, 64 | 128) => {

                if want == Device::Cuda {
                    return Err(Error::Unsupported(format!("CUDA backend supports head_dim 64/128, model has {}", meta.head_dim)));
                }
                log::warn!("head_dim {} is not supported by the CUDA kernels, using CPU", meta.head_dim);
                (None, Device::Cpu)
            }
            want => {
                if exiq_cuda::is_cuda_available() {

                    match exiq_cuda::CudaBuffer::from_slice(&mmap[..]) {
                        Some(buf) => (Some(buf), Device::Cuda),
                        None if want == Device::Cuda => {
                            return Err(Error::OutOfMemory(format!("cannot upload {} MiB of weights", mmap.len() >> 20)))
                        }
                        None => {
                            log::warn!("not enough VRAM for the weights, falling back to CPU");
                            (None, Device::Cpu)
                        }
                    }
                } else if want == Device::Cuda {
                    return Err(Error::CudaUnavailable);
                } else {
                    (None, Device::Cpu)
                }
            }
        };
        #[cfg(not(feature = "cuda"))]
        let device = if opts.device == Device::Cuda { return Err(Error::CudaUnavailable) } else { Device::Cpu };

        log::info!(
            "exiq: loaded {} ({} layers, dim {}, vocab {}) on {:?}",
            path.display(),
            meta.n_layers,
            meta.dim,
            meta.vocab_size,
            device
        );

        Ok(Arc::new(Self {
            mmap,
            meta,
            tokenizer,
            layers,
            embed,
            final_norm,
            lm_head,
            pool,
            device,
            path: path.to_path_buf(),
            format_version: header.version,
            threads,
            n_params: header.tensors.iter().map(|t| t.numel() as u64).sum(),
            #[cfg(feature = "cuda")]
            gpu_weights,
        }))
    }

    pub fn meta(&self) -> &ModelMeta {
        &self.meta
    }

    pub fn device(&self) -> Device {
        self.device
    }

    pub fn tokenizer(&self) -> &Tokenizer {
        &self.tokenizer
    }

    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        self.encode_with(text, true)
    }

    pub fn encode_with(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>> {
        let enc = self.tokenizer.encode(text, add_special_tokens).map_err(|e| Error::Tokenizer(e.to_string()))?;
        Ok(enc.get_ids().to_vec())
    }

    pub fn count_tokens(&self, text: &str) -> Result<usize> {
        Ok(self.encode(text)?.len())
    }

    pub fn vocab_size(&self) -> usize {
        self.tokenizer.get_vocab_size(true)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn threads(&self) -> usize {
        self.threads
    }

    pub fn kv_bytes_per_token(&self) -> usize {
        let m = &self.meta;
        match self.device {
            Device::Cuda => m.n_layers * m.n_kv_heads * m.head_dim * 4,
            _ => m.n_layers * m.n_kv_heads * (2 * m.head_dim + 8),
        }
    }

    pub fn kv_page_bytes(&self) -> usize {
        self.kv_bytes_per_token() * KV_PAGE_TOKENS
    }

    pub fn suggest_max_context(&self, kv_budget_bytes: u64) -> usize {
        let per = self.kv_bytes_per_token().max(1) as u64;
        let tokens = (kv_budget_bytes / per) as usize;
        tokens / KV_PAGE_TOKENS * KV_PAGE_TOKENS
    }

    pub fn session_overhead_bytes(&self) -> u64 {
        let m = &self.meta;
        let (dim, hid, q, kv) = (m.dim as u64, m.hidden_dim as u64, m.q_dim() as u64, m.kv_dim() as u64);
        match self.device {
            Device::Cuda => {
                let rows = 512u64;
                let max_cols = dim.max(hid).max(q);
                rows * (dim * 4 + max_cols * 2 + q * 4 + kv * 8 + q * 4 + hid * 12 + dim * 4) + (1 << 20)
            }
            _ => (dim * 5 + q * 3 + kv * 2 + hid * 4) * 4,
        }
    }

    pub fn recommended_max_context(&self) -> Option<usize> {
        if self.device != Device::Cuda {
            return None;
        }
        let free = free_vram()?;
        let avail = free.saturating_sub(vram_reserve() + self.session_overhead_bytes());
        let avail = avail - avail / 10;
        Some(self.suggest_max_context(avail))
    }

    pub fn info(&self) -> ModelInfo {
        let m = &self.meta;
        ModelInfo {
            path: self.path.clone(),
            file_bytes: self.mmap.len() as u64,
            format_version: self.format_version,
            dim: m.dim,
            hidden_dim: m.hidden_dim,
            n_layers: m.n_layers,
            n_heads: m.n_heads,
            n_kv_heads: m.n_kv_heads,
            head_dim: m.head_dim,
            vocab_size: m.vocab_size,
            rope_theta: m.rope_theta,
            rms_eps: m.rms_eps,
            eos_token_ids: self.stop_tokens(),
            has_qkv_bias: self.layers.first().map_or(false, |l| l.bq.is_some()),
            n_params: self.n_params,
            device: self.device,
            threads: self.threads,
            gpu_weights_bytes: if self.device == Device::Cuda { self.mmap.len() as u64 } else { 0 },
            kv_bytes_per_token: self.kv_bytes_per_token(),
        }
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        self.tokenizer.decode(ids, false).map_err(|e| Error::Tokenizer(e.to_string()))
    }

    pub fn stop_tokens(&self) -> Vec<u32> {
        if self.meta.eos_token_ids.is_empty() {
            vec![2, 151645, 151643]
        } else {
            self.meta.eos_token_ids.clone()
        }
    }

    pub(crate) fn n_logits(&self) -> usize {
        self.lm_head.rows
    }

    pub(crate) fn weights(&self) -> &[u8] {
        &self.mmap
    }

    pub(crate) fn fp16(&self, r: FRef) -> &[f16] {
        debug_assert!(r.offset % 2 == 0 && r.offset + r.len * 2 <= self.mmap.len());

        unsafe { std::slice::from_raw_parts(self.mmap.as_ptr().add(r.offset) as *const f16, r.len) }
    }

    pub(crate) fn embed(&self) -> &[f16] {
        self.fp16(self.embed)
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn gpu_ptr(&self) -> *const std::ffi::c_void {
        self.gpu_weights.as_ref().expect("gpu weights").ptr as *const std::ffi::c_void
    }
}
