use std::path::Path;
use std::sync::{Arc, Mutex};
use futures::stream::Stream;
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;

use candle_core::{Device, DType, Tensor};
use candle_core::quantized::gguf_file;
use candle_transformers::models::quantized_llama::ModelWeights;
use candle_transformers::generation::LogitsProcessor;
use tokenizers::Tokenizer;

use crate::backend::Backend;
use crate::error::KernelError;
use crate::types::{GenerateInput, LoadParams, MemoryStats, Token};

pub struct CandleBackend {
    device: Device,
    model: Option<Arc<Mutex<ModelWeights>>>,
    tokenizer: Option<Arc<Tokenizer>>,
    eos_token_id: u32,
    model_bytes: u64,
}

impl CandleBackend {
    pub fn new() -> Self {
        let device = Device::new_metal(0).unwrap_or(Device::Cpu);
        Self { device, model: None, tokenizer: None, eos_token_id: 2, model_bytes: 0 }
    }
}

impl Backend for CandleBackend {
    fn load(&mut self, model_path: &Path, tokenizer_path: &Path, _params: LoadParams) -> Result<(), KernelError> {
        let tokenizer = Tokenizer::from_file(tokenizer_path)
            .map_err(|e| KernelError::TokenizerError(e.to_string()))?;

        self.model_bytes = std::fs::metadata(model_path)?.len();

        let mut file = std::fs::File::open(model_path)?;
        let content = gguf_file::Content::read(&mut file)
            .map_err(|e| KernelError::BackendError(e.to_string()))?;

        self.eos_token_id = content.metadata.get("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.to_u32().ok())
            .unwrap_or(2);

        let weights = ModelWeights::from_gguf(content, &mut file, &self.device)
            .map_err(|e| KernelError::BackendError(e.to_string()))?;

        self.model = Some(Arc::new(Mutex::new(weights)));
        self.tokenizer = Some(Arc::new(tokenizer));
        Ok(())
    }

    fn generate(&self, input: GenerateInput) -> Result<Box<dyn Stream<Item = Token> + Send + Unpin>, KernelError> {
        let model = self.model.clone().ok_or(KernelError::NotLoaded)?;
        let tokenizer = self.tokenizer.clone().ok_or(KernelError::NotLoaded)?;
        let device = self.device.clone();
        let eos = self.eos_token_id;

        let (tx, rx) = mpsc::channel::<Token>(128);

        std::thread::spawn(move || {
            let encoding = match tokenizer.encode(input.prompt.as_str(), true) {
                Ok(e) => e,
                Err(_) => return,
            };
            let mut tokens: Vec<u32> = encoding.get_ids().to_vec();

            let mut logits_processor = LogitsProcessor::new(
                input.seed,
                Some(input.temperature),
                Some(input.top_p),
            );

            let mut model_guard = model.lock().unwrap();

            for index in 0..input.max_tokens {
                let context_size = if index > 0 { 1 } else { tokens.len() };
                let start_pos = tokens.len().saturating_sub(context_size);
                let ctxt = &tokens[start_pos..];

                let input_tensor = match Tensor::new(ctxt, &device).and_then(|t| t.unsqueeze(0)) {
                    Ok(t) => t,
                    Err(_) => break,
                };

                let logits = match model_guard.forward(&input_tensor, start_pos) {
                    Ok(l) => l,
                    Err(_) => break,
                };

                let logits = match logits
                    .squeeze(0)
                    .and_then(|l| l.squeeze(0))
                    .and_then(|l| l.to_dtype(DType::F32))
                {
                    Ok(l) => l,
                    Err(_) => break,
                };

                let next_token = match logits_processor.sample(&logits) {
                    Ok(t) => t,
                    Err(_) => break,
                };

                tokens.push(next_token);

                if let Some(text) = tokenizer.id_to_token(next_token) {
                    let text = text.replace('▁', " ").replace("<0x0A>", "\n");
                    if tx.blocking_send(Token { id: next_token, text }).is_err() {
                        break;
                    }
                }

                if next_token == eos { break; }
            }
        });

        Ok(Box::new(ReceiverStream::new(rx)))
    }

    fn unload(&mut self) {
        self.model = None;
        self.tokenizer = None;
        self.model_bytes = 0;
    }

    fn memory_usage(&self) -> MemoryStats {
        MemoryStats { model_bytes: self.model_bytes, kv_cache_bytes: 0 }
    }

    fn is_loaded(&self) -> bool { self.model.is_some() }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use futures::StreamExt;
    use crate::types::GenerateInput;

    fn fixture_paths() -> Option<(PathBuf, PathBuf)> {
        let model = PathBuf::from("../tests/fixtures/tinyllama.gguf");
        let tok = PathBuf::from("../tests/fixtures/tokenizer.json");
        if model.exists() && tok.exists() { Some((model, tok)) } else { None }
    }

    #[tokio::test]
    async fn candle_backend_generates_tokens() {
        let Some((model_path, tok_path)) = fixture_paths() else {
            eprintln!("skipping: fixture model not found");
            return;
        };
        let mut backend = CandleBackend::new();
        backend.load(&model_path, &tok_path, LoadParams::default()).unwrap();
        assert!(backend.is_loaded());

        let input = GenerateInput {
            prompt: "Hello".into(),
            max_tokens: 5,
            ..Default::default()
        };
        let mut stream = backend.generate(input).unwrap();
        let first = stream.next().await;
        assert!(first.is_some(), "expected at least one token");
    }
}
