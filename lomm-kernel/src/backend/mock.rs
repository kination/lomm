use std::path::Path;
use futures::stream::{self, Stream};
use crate::backend::Backend;
use crate::error::KernelError;
use crate::types::{GenerateInput, LoadParams, MemoryStats, Token};

pub struct MockBackend {
    loaded: bool,
    tokens: Vec<Token>,
}

impl MockBackend {
    pub fn new(tokens: Vec<Token>) -> Self {
        Self { loaded: false, tokens }
    }
}

impl Backend for MockBackend {
    fn load(&mut self, _model: &Path, _tokenizer: &Path, _params: LoadParams) -> Result<(), KernelError> {
        self.loaded = true;
        Ok(())
    }

    fn generate(&self, _input: GenerateInput) -> Result<Box<dyn Stream<Item = Token> + Send + Unpin>, KernelError> {
        if !self.loaded {
            return Err(KernelError::NotLoaded);
        }
        let tokens = self.tokens.clone();
        Ok(Box::new(stream::iter(tokens)))
    }

    fn unload(&mut self) { self.loaded = false; }

    fn memory_usage(&self) -> MemoryStats {
        MemoryStats { model_bytes: 0, kv_cache_bytes: 0 }
    }

    fn is_loaded(&self) -> bool { self.loaded }
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::StreamExt;

    #[tokio::test]
    async fn mock_backend_generate_before_load_returns_error() {
        let backend = MockBackend::new(vec![]);
        let result = backend.generate(GenerateInput::default());
        assert!(matches!(result, Err(KernelError::NotLoaded)));
    }

    #[tokio::test]
    async fn mock_backend_streams_tokens_after_load() {
        let tokens = vec![
            Token { id: 1, text: "Hello".into() },
            Token { id: 2, text: " world".into() },
        ];
        let mut backend = MockBackend::new(tokens.clone());
        backend.load(Path::new("x"), Path::new("y"), LoadParams::default()).unwrap();

        let mut stream = backend.generate(GenerateInput::default()).unwrap();
        let mut collected = vec![];
        while let Some(t) = stream.next().await {
            collected.push(t);
        }
        assert_eq!(collected, tokens);
    }
}
