use thiserror::Error;

#[derive(Debug, Error)]
pub enum KernelError {
    #[error("model not loaded")]
    NotLoaded,
    #[error("backend error: {0}")]
    BackendError(String),
    #[error("tokenizer error: {0}")]
    TokenizerError(String),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}
