use std::fmt;
use std::path::PathBuf;

use crate::model::Device;

fn mib(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

fn gib(bytes: u64) -> f64 {
    bytes as f64 / (1024.0 * 1024.0 * 1024.0)
}

#[derive(Debug, Clone)]
pub struct ModelInfo {
    pub path: PathBuf,
    pub file_bytes: u64,
    pub format_version: u32,
    pub dim: usize,
    pub hidden_dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub rope_theta: f32,
    pub rms_eps: f32,
    pub eos_token_ids: Vec<u32>,
    pub has_qkv_bias: bool,

    pub n_params: u64,
    pub device: Device,
    pub threads: usize,

    pub gpu_weights_bytes: u64,

    pub kv_bytes_per_token: usize,
}

impl fmt::Display for ModelInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "model:        {}", self.path.display())?;
        writeln!(f, "file:         {:.2} GiB, EXIQ v{} format", gib(self.file_bytes), self.format_version)?;
        writeln!(
            f,
            "architecture: {} layers, dim {}, hidden {}, heads {}/{} (Q/KV), head_dim {}, vocab {}",
            self.n_layers, self.dim, self.hidden_dim, self.n_heads, self.n_kv_heads, self.head_dim, self.vocab_size
        )?;
        writeln!(
            f,
            "parameters:   ~{:.2}B, rope_theta {}, rms_eps {:e}, QKV bias: {}",
            self.n_params as f64 / 1e9,
            self.rope_theta,
            self.rms_eps,
            if self.has_qkv_bias { "yes" } else { "no" }
        )?;
        writeln!(f, "EOS tokens:   {:?}", self.eos_token_ids)?;
        write!(f, "device:       {:?}, CPU threads {}", self.device, self.threads)?;
        if self.gpu_weights_bytes > 0 {
            write!(f, ", weights in VRAM {:.0} MiB", mib(self.gpu_weights_bytes))?;
        }
        write!(f, "\nKV cache:     {} KiB per token", self.kv_bytes_per_token / 1024)
    }
}

#[derive(Debug, Clone)]
pub struct SessionInfo {
    pub device: Device,
    pub max_context: usize,

    pub cached_tokens: usize,

    pub free_tokens: usize,

    pub kv_bytes_used: u64,

    pub kv_bytes_reserved: u64,
}

impl fmt::Display for SessionInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "session ({:?}): context {}/{} tokens (free {}), KV used {:.1} MiB, reserved {:.1} MiB",
            self.device,
            self.cached_tokens,
            self.max_context,
            self.free_tokens,
            mib(self.kv_bytes_used),
            mib(self.kv_bytes_reserved)
        )
    }
}

#[derive(Debug, Clone)]
pub struct HardwareInfo {
    pub cuda_available: bool,
    pub gpu_name: Option<String>,
    pub vram_total_bytes: Option<u64>,
    pub vram_free_bytes: Option<u64>,
    pub cpu_threads: usize,
    pub avx2: bool,
    pub fma: bool,
    pub f16c: bool,
}

impl fmt::Display for HardwareInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "CPU: {} threads, AVX2 {}, FMA {}, F16C {}", self.cpu_threads, self.avx2, self.fma, self.f16c)?;
        match (&self.gpu_name, self.vram_total_bytes, self.vram_free_bytes) {
            (Some(name), Some(total), Some(free)) => {
                write!(f, "\nGPU: {name}, VRAM {:.0} MiB total, {:.0} MiB free", mib(total), mib(free))
            }
            _ => write!(f, "\nGPU: CUDA unavailable"),
        }
    }
}