# lomm

**LLM on my Mac.** A local inference runtime for macOS, written in Rust. Apple Silicon only.

Two components:
- **lomm-kernel** — inference engine. Wraps [candle](https://github.com/huggingface/candle) for Metal GPU acceleration today; a native Metal/ANE kernel replaces it later.
- **lomm-runtime** — CLI and HTTP server. Model management, routing, scheduling, OpenAI-compatible API.

---

## Status

| Phase | What ships | State |
|-------|-----------|-------|
| B1 | `lomm run` — stream tokens from a local GGUF file | ✅ done |
| B2 | Interactive REPL + session management | planned |
| B3 | `lomm pull hf:...` — HuggingFace model registry | planned |
| B4 | `lomm pull ollama:...` — Ollama Hub source | planned |
| B5 | `lomm serve` — OpenAI-compatible HTTP API | planned |
| B6 | Routing, scheduling, `lomm bench` | planned |
| A1–A4 | Native Metal + ANE kernel, deterministic inference | planned |

---

## Requirements

- macOS 13+ (Apple Silicon)
- Rust 1.75+
- Xcode Command Line Tools (for Metal)

---

## Build

```bash
git clone https://github.com/kination/lomm
cd lomm
cargo build --release
```

The binary lands at `target/release/lomm`.

---

## Usage

### B1: Run a model from a local file

```bash
lomm run <model.gguf> <tokenizer.json> "<prompt>"
```

**Example:**

```bash
# Download a small model first
curl -L https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf \
  -o tinyllama.gguf

curl -L https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tokenizer.json \
  -o tokenizer.json

lomm run ./tinyllama.gguf ./tokenizer.json "Why is Rust fast?"
```

Tokens stream to stdout as they are generated. Metal GPU activates automatically on Apple Silicon — no configuration needed.

---

## Planned commands (B2–B6)

```bash
# Pull a model by name (auto-selects quantization based on available RAM)
lomm pull hf:bartowski/gemma-3-4b-it-GGUF
lomm pull ollama:llama3:latest

# List and remove installed models
lomm list
lomm remove gemma:latest

# Interactive REPL
lomm run gemma:latest

# OpenAI-compatible HTTP server
lomm serve --port 11434

# Route queries to different models by type
lomm route route.yml

# Side-by-side model comparison
lomm bench gemma:latest llama3:latest --prompt "Explain recursion"
```

---

## Architecture

```
lomm (single binary)
├── lomm-kernel
│   ├── Backend trait
│   ├── CandleBackend    ← active now (Metal via candle)
│   └── NativeBackend    ← planned (custom Metal + ANE shaders)
└── lomm-runtime
    ├── CLI (clap)
    ├── Model registry (SQLite)
    ├── Downloader (HuggingFace + Ollama Hub)
    ├── Session manager (LRU)
    ├── Scheduler (priority queue)
    ├── Router (YAML config)
    ├── HTTP server (axum, OpenAI-compatible)
    └── Bench
```

`lomm-runtime` only calls through the `Backend` trait — it never imports candle directly. Swapping candle for the native kernel requires no changes outside `lomm-kernel`.

---

## Tech stack

Rust 2021 · candle-core 0.8 (Metal) · clap 4 · axum 0.7 · tokio · rusqlite · reqwest · thiserror

---

## Design docs

- [`docs/superpowers/specs/2026-04-05-lomm-design.md`](docs/superpowers/specs/2026-04-05-lomm-design.md) — full design spec
- [`docs/architecture-ko.md`](docs/architecture-ko.md) — 아키텍처 문서 (Korean)
- [`docs/superpowers/plans/2026-04-05-lomm-phases.md`](docs/superpowers/plans/2026-04-05-lomm-phases.md) — development phases
