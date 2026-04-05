// CandleBackend — implemented in Task 3
// Stub present so the module declaration in backend/mod.rs compiles.

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use futures::StreamExt;
    use crate::types::{GenerateInput, LoadParams};

    fn fixture_paths() -> Option<(PathBuf, PathBuf)> {
        let model = PathBuf::from("../tests/fixtures/tinyllama.gguf");
        let tok = PathBuf::from("../tests/fixtures/tokenizer.json");
        if model.exists() && tok.exists() { Some((model, tok)) } else { None }
    }

    #[tokio::test]
    async fn candle_backend_generates_tokens() {
        let Some((_model_path, _tok_path)) = fixture_paths() else {
            eprintln!("skipping: fixture model not found");
            return;
        };
        // Full test added once CandleBackend is implemented in Task 3.
    }
}
