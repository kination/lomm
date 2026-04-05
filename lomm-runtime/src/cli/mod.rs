use clap::{Parser, Subcommand};
use futures::StreamExt;
use lomm_kernel::{backend::candle::CandleBackend, Backend, GenerateInput, LoadParams};
use std::path::PathBuf;

use crate::error::Result;

#[derive(Parser)]
#[command(name = "lomm", about = "LLM on my Mac")]
pub struct Cli {
    #[command(subcommand)]
    pub command: Commands,
}

#[derive(Subcommand)]
pub enum Commands {
    /// Run a model with a prompt (single-shot). REPL mode added in B2.
    Run {
        /// Path to the GGUF model file
        model_path: PathBuf,
        /// Path to tokenizer.json
        tokenizer_path: PathBuf,
        /// Prompt to run
        prompt: String,
    },
}

pub async fn run() -> anyhow::Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Run { model_path, tokenizer_path, prompt } => {
            run_single_shot(model_path, tokenizer_path, prompt).await?;
        }
    }
    Ok(())
}

async fn run_single_shot(model_path: PathBuf, tokenizer_path: PathBuf, prompt: String) -> Result<()> {
    let mut backend = CandleBackend::new();
    backend.load(&model_path, &tokenizer_path, LoadParams::default())?;

    let input = GenerateInput { prompt, ..Default::default() };
    let mut stream = backend.generate(input)?;

    while let Some(token) = stream.next().await {
        print!("{}", token.text);
        use std::io::Write;
        std::io::stdout().flush().ok();
    }
    println!();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn run_args_parse_paths_and_prompt() {
        let args = Cli::try_parse_from([
            "lomm", "run",
            "/tmp/model.gguf",
            "/tmp/tokenizer.json",
            "Why is Rust fast?",
        ]).unwrap();
        match args.command {
            Commands::Run { model_path, tokenizer_path, prompt } => {
                assert_eq!(model_path, PathBuf::from("/tmp/model.gguf"));
                assert_eq!(tokenizer_path, PathBuf::from("/tmp/tokenizer.json"));
                assert_eq!(prompt, "Why is Rust fast?");
            }
        }
    }

    #[test]
    fn run_requires_all_three_args() {
        // Missing prompt → parse error
        let result = Cli::try_parse_from(["lomm", "run", "/tmp/model.gguf", "/tmp/tokenizer.json"]);
        assert!(result.is_err());
    }
}
