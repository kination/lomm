#[derive(Debug, Clone, PartialEq)]
pub struct Token {
    pub id: u32,
    pub text: String,
}

#[derive(Debug, Clone)]
pub enum QuantizationHint {
    Auto,
    Q4_0,
    Q4KM,
    Q8_0,
    F16,
}

#[derive(Debug, Clone)]
pub struct LoadParams {
    pub quant_hint: QuantizationHint,
    pub context_length: usize,
    pub deterministic: bool,
    pub seed: u64,
}

impl Default for LoadParams {
    fn default() -> Self {
        Self {
            quant_hint: QuantizationHint::Auto,
            context_length: 2048,
            deterministic: false,
            seed: 42,
        }
    }
}

#[derive(Debug, Clone)]
pub struct GenerateInput {
    pub prompt: String,
    pub max_tokens: usize,
    pub temperature: f64,
    pub top_p: f64,
    pub seed: u64,
    pub deterministic: bool,
}

impl Default for GenerateInput {
    fn default() -> Self {
        Self {
            prompt: String::new(),
            max_tokens: 512,
            temperature: 0.8,
            top_p: 0.95,
            seed: 42,
            deterministic: false,
        }
    }
}

#[derive(Debug, Clone)]
pub struct MemoryStats {
    pub model_bytes: u64,
    pub kv_cache_bytes: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn load_params_default_context_length() {
        assert_eq!(LoadParams::default().context_length, 2048);
    }

    #[test]
    fn generate_input_default_max_tokens() {
        assert_eq!(GenerateInput::default().max_tokens, 512);
    }

    #[test]
    fn token_equality() {
        let a = Token { id: 1, text: "hello".into() };
        let b = Token { id: 1, text: "hello".into() };
        assert_eq!(a, b);
    }
}
