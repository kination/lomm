use thiserror::Error;

#[derive(Debug, Error)]
pub enum LommError {
    #[error("model not found: {0}")]
    ModelNotFound(String),
    #[error("insufficient memory: need {needed_mb}MB, have {available_mb}MB")]
    InsufficientMemory { needed_mb: u64, available_mb: u64 },
    #[error("backend error: {0}")]
    BackendError(#[from] lomm_kernel::KernelError),
    #[error("checksum mismatch for {path}")]
    ChecksumMismatch { path: String },
    #[error("routing error: no model matched and no default set")]
    RoutingError,
    #[error("registry error: {0}")]
    Registry(String),
    #[error("download error: {0}")]
    Download(String),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

pub type Result<T> = std::result::Result<T, LommError>;
