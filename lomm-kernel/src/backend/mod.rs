use std::path::Path;
use futures::stream::Stream;
use crate::error::KernelError;
use crate::types::{GenerateInput, LoadParams, MemoryStats, Token};

pub mod candle;
pub mod mock;

pub trait Backend: Send + Sync {
    fn load(
        &mut self,
        model_path: &Path,
        tokenizer_path: &Path,
        params: LoadParams,
    ) -> Result<(), KernelError>;

    fn generate(
        &self,
        input: GenerateInput,
    ) -> Result<Box<dyn Stream<Item = Token> + Send + Unpin>, KernelError>;

    fn unload(&mut self);
    fn memory_usage(&self) -> MemoryStats;
    fn is_loaded(&self) -> bool;
}
