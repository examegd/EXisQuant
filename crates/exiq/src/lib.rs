mod cpu;
mod error;
mod excache;
#[cfg(feature = "cuda")]
mod gpu;
mod info;
mod model;
mod sampler;
mod session;

pub use error::{Error, Result};
pub use excache::{ExCacheConfig, ExCacheInfo};
pub use exiq_format::ModelMeta;
pub use info::{HardwareInfo, ModelInfo, SessionInfo};
pub use model::{Device, LoadOptions, Model};
pub use session::{CancelToken, Event, FinishReason, GenParams, Session, SessionConfig, Stats};

pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub mod hardware {
    use crate::info::HardwareInfo;

    pub fn cuda_available() -> bool {
        #[cfg(feature = "cuda")]
        {
            exiq_cuda::is_cuda_available()
        }
        #[cfg(not(feature = "cuda"))]
        {
            false
        }
    }

    pub fn gpu_name() -> Option<String> {
        #[cfg(feature = "cuda")]
        {
            exiq_cuda::is_cuda_available().then(exiq_cuda::get_gpu_device_name)
        }
        #[cfg(not(feature = "cuda"))]
        {
            None
        }
    }

    pub fn vram_total_bytes() -> Option<u64> {
        #[cfg(feature = "cuda")]
        {
            exiq_cuda::is_cuda_available().then(|| exiq_cuda::gpu_mem_total_bytes() as u64)
        }
        #[cfg(not(feature = "cuda"))]
        {
            None
        }
    }

    pub fn vram_free_bytes() -> Option<u64> {
        #[cfg(feature = "cuda")]
        {
            exiq_cuda::is_cuda_available().then(|| exiq_cuda::gpu_mem_free_bytes() as u64)
        }
        #[cfg(not(feature = "cuda"))]
        {
            None
        }
    }

    pub fn info() -> HardwareInfo {
        #[cfg(target_arch = "x86_64")]
        let (avx2, fma, f16c) = (
            is_x86_feature_detected!("avx2"),
            is_x86_feature_detected!("fma"),
            is_x86_feature_detected!("f16c"),
        );
        #[cfg(not(target_arch = "x86_64"))]
        let (avx2, fma, f16c) = (false, false, false);

        HardwareInfo {
            cuda_available: cuda_available(),
            gpu_name: gpu_name(),
            vram_total_bytes: vram_total_bytes(),
            vram_free_bytes: vram_free_bytes(),
            cpu_threads: std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1),
            avx2,
            fma,
            f16c,
        }
    }

    pub fn warmup() {
        #[cfg(feature = "cuda")]
        exiq_cuda::warmup_cuda();
    }

    pub fn self_test_tensor_cores() -> std::result::Result<std::time::Duration, String> {
        #[cfg(feature = "cuda")]
        {
            exiq_cuda::self_test_wmma()
        }
        #[cfg(not(feature = "cuda"))]
        {
            Err("built without the `cuda` feature".to_string())
        }
    }
}
