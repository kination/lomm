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
        // candle's quantized_llama model does not yet have a Metal RMSNorm kernel.
        // CPU is the correct device for this backend.
        // Metal inference is Phase A3 (NativeBackend with custom Metal shaders).
        Self {
            device: Device::Cpu,
            model: None,
            tokenizer: None,
            eos_token_id: 2,
            model_bytes: 0,
        }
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
                Err(e) => { eprintln!("[candle] encode failed: {e}"); return; }
            };
            let mut tokens: Vec<u32> = encoding.get_ids().to_vec();
            let prompt_len = tokens.len();

            let mut logits_processor = LogitsProcessor::new(
                input.seed,
                Some(input.temperature),
                Some(input.top_p),
            );

            let mut model_guard = model.lock().unwrap();

            // Delta-decode: track the text we've emitted so far.
            // Decode the full generated slice each step; emit only new characters.
            // This handles SentencePiece subword tokens that are empty when decoded alone.
            let mut emitted_text = String::new();

            for index in 0..input.max_tokens {
                let context_size = if index > 0 { 1 } else { tokens.len() };
                let start_pos = tokens.len().saturating_sub(context_size);
                let ctxt = &tokens[start_pos..];

                let input_tensor = match Tensor::new(ctxt, &device).and_then(|t| t.unsqueeze(0)) {
                    Ok(t) => t,
                    Err(e) => { eprintln!("[candle] tensor build failed at step {index}: {e}"); break; }
                };

                let logits = match model_guard.forward(&input_tensor, start_pos) {
                    Ok(l) => l,
                    Err(e) => { eprintln!("[candle] forward failed at step {index}: {e}"); break; }
                };

                // forward() returns [1, vocab_size] — single squeeze gives [vocab_size]
                let logits = match logits
                    .squeeze(0)
                    .and_then(|l| l.to_dtype(DType::F32))
                {
                    Ok(l) => l,
                    Err(e) => { eprintln!("[candle] logits squeeze/cast failed at step {index}: {e}"); break; }
                };

                let next_token = match logits_processor.sample(&logits) {
                    Ok(t) => t,
                    Err(e) => { eprintln!("[candle] sample failed at step {index}: {e}"); break; }
                };

                tokens.push(next_token);

                if next_token == eos { break; }

                // Decode only the generated portion (exclude prompt tokens)
                if let Ok(full_text) = tokenizer.decode(&tokens[prompt_len..], true) {
                    if full_text.len() > emitted_text.len() {
                        let new_text = full_text[emitted_text.len()..].to_string();
                        emitted_text = full_text;
                        if tx.blocking_send(Token { id: next_token, text: new_text }).is_err() {
                            break;
                        }
                    }
                }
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

    fn skip_if_no_fixtures() -> Option<(PathBuf, PathBuf)> {
        let paths = fixture_paths();
        if paths.is_none() {
            eprintln!("SKIP: place tinyllama.gguf + tokenizer.json in tests/fixtures/ (see README)");
        }
        paths
    }

    // ── load ────────────────────────────────────────────────────────────────

    #[test]
    fn backend_loads_model_and_reports_loaded() {
        let Some((model_path, tok_path)) = skip_if_no_fixtures() else { return };
        let mut backend = CandleBackend::new();
        assert!(!backend.is_loaded());
        backend.load(&model_path, &tok_path, LoadParams::default()).unwrap();
        assert!(backend.is_loaded());
    }

    #[test]
    fn backend_reports_nonzero_memory_after_load() {
        let Some((model_path, tok_path)) = skip_if_no_fixtures() else { return };
        let mut backend = CandleBackend::new();
        backend.load(&model_path, &tok_path, LoadParams::default()).unwrap();
        assert!(backend.memory_usage().model_bytes > 0, "expected model_bytes > 0");
    }

    #[test]
    fn backend_unload_clears_state() {
        let Some((model_path, tok_path)) = skip_if_no_fixtures() else { return };
        let mut backend = CandleBackend::new();
        backend.load(&model_path, &tok_path, LoadParams::default()).unwrap();
        assert!(backend.is_loaded());
        backend.unload();
        assert!(!backend.is_loaded());
        assert_eq!(backend.memory_usage().model_bytes, 0);
    }

    #[test]
    fn generate_before_load_returns_error() {
        let backend = CandleBackend::new();
        let result = backend.generate(GenerateInput::default());
        assert!(matches!(result, Err(KernelError::NotLoaded)));
    }

    // ── generate ────────────────────────────────────────────────────────────

    #[tokio::test]
    async fn backend_generates_at_least_one_token() {
        let Some((model_path, tok_path)) = skip_if_no_fixtures() else { return };
        let mut backend = CandleBackend::new();
        backend.load(&model_path, &tok_path, LoadParams::default()).unwrap();

        let input = GenerateInput { prompt: "Hello".into(), max_tokens: 5, ..Default::default() };
        let mut stream = backend.generate(input).unwrap();
        let first = stream.next().await;
        assert!(first.is_some(), "expected at least one token");
        let token = first.unwrap();
        assert!(!token.text.is_empty(), "token text should not be empty");
    }

    #[tokio::test]
    async fn backend_streams_requested_token_count() {
        let Some((model_path, tok_path)) = skip_if_no_fixtures() else { return };
        let mut backend = CandleBackend::new();
        backend.load(&model_path, &tok_path, LoadParams::default()).unwrap();

        let input = GenerateInput { prompt: "The capital of France is".into(), max_tokens: 10, ..Default::default() };
        let mut stream = backend.generate(input).unwrap();

        let mut tokens = vec![];
        while let Some(t) = stream.next().await {
            tokens.push(t);
        }
        // Model may stop early on EOS, but should produce at least a few tokens.
        assert!(tokens.len() >= 1, "expected tokens, got {}", tokens.len());
        let full = tokens.iter().map(|t| t.text.as_str()).collect::<String>();
        eprintln!("Generated: {:?}", full);
        assert!(!full.trim().is_empty());
    }

    #[tokio::test]
    async fn backend_produces_text_for_completion_prompt() {
        let Some((model_path, tok_path)) = skip_if_no_fixtures() else { return };
        let mut backend = CandleBackend::new();
        backend.load(&model_path, &tok_path, LoadParams::default()).unwrap();

        // Use a completion-style prompt that reliably produces tokens.
        // TinyLlama is a completion model; open-ended Q&A prompts
        // without chat format may hit EOS immediately.
        let input = GenerateInput {
            prompt: "Rust is a programming language that".into(),
            max_tokens: 20,
            temperature: 0.1,
            ..Default::default()
        };
        let mut stream = backend.generate(input).unwrap();

        let mut output = String::new();
        while let Some(t) = stream.next().await {
            output.push_str(&t.text);
        }
        eprintln!("Completion output: {:?}", output);
        assert!(!output.trim().is_empty(), "expected non-empty completion");
    }
}
