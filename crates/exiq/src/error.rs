use thiserror::Error;

#[derive(Debug, Error)]
pub enum Error {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("invalid model file: {0}")]
    Format(#[from] exiq_format::FormatError),
    #[error("tokenizer error: {0}")]
    Tokenizer(String),
    #[error("tensor '{0}' not found in model")]
    MissingTensor(String),
    #[error("unsupported model: {0}")]
    Unsupported(String),
    #[error("CUDA is not available (feature `cuda` disabled, no GPU, or driver missing)")]
    CudaUnavailable,
    #[error("GPU out of memory: {0}")]
    OutOfMemory(String),
    #[error("KV cache capacity exhausted: {0}")]
    KvCapacity(String),
    #[error("thread pool error: {0}")]
    ThreadPool(String),
    #[error("invalid parameter: {0}")]
    InvalidParam(String),
    #[error("prompt is empty")]
    EmptyPrompt,
    #[error("prompt ({prompt} tokens) does not fit into the context window ({max} tokens)")]
    ContextOverflow { prompt: usize, max: usize },
}

pub type Result<T> = std::result::Result<T, Error>;
