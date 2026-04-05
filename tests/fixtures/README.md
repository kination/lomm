# Test Fixtures

Integration tests require a small quantized GGUF model.

Download TinyLlama 1.1B Q4_K_M (~670 MB):

```bash
curl -L https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf \
  -o tests/fixtures/tinyllama.gguf

curl -L https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tokenizer.json \
  -o tests/fixtures/tokenizer.json
```

Unit tests and CI run without these files. Integration tests skip automatically if they are absent.
