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
    /// Run a model. With a prompt: single-shot. Without: interactive REPL.
    Run {
        /// Path to the GGUF model file
        model_path: PathBuf,
        /// Path to tokenizer.json
        tokenizer_path: PathBuf,
        /// Prompt (omit to open interactive REPL)
        prompt: Option<String>,
    },
}

pub async fn run() -> anyhow::Result<()> {
    let cli = Cli::parse();
    match cli.command {
        Commands::Run { model_path, tokenizer_path, prompt } => match prompt {
            Some(p) => run_single_shot(model_path, tokenizer_path, p).await?,
            None    => run_repl(model_path, tokenizer_path).await?,
        },
    }
    Ok(())
}

async fn run_single_shot(model_path: PathBuf, tokenizer_path: PathBuf, prompt: String) -> Result<()> {
    let mut backend = CandleBackend::new();
    backend.load(&model_path, &tokenizer_path, LoadParams::default())?;

    let input = GenerateInput { prompt, ..Default::default() };
    stream_to_stdout(backend.generate(input)?).await;
    Ok(())
}

async fn run_repl(model_path: PathBuf, tokenizer_path: PathBuf) -> Result<()> {
    use tokio::io::AsyncBufReadExt;

    let mut backend = CandleBackend::new();
    eprintln!("Loading model...");
    backend.load(&model_path, &tokenizer_path, LoadParams::default())?;
    eprintln!("Model loaded. Type a message and press Enter. Empty line or Ctrl+C to quit.");

    let mut lines = tokio::io::BufReader::new(tokio::io::stdin()).lines();

    loop {
        eprint!("> ");
        {
            use std::io::Write;
            std::io::stderr().flush().ok();
        }

        match lines.next_line().await {
            Ok(Some(line)) => {
                let prompt = line.trim().to_string();
                if prompt.is_empty() { break; }
                let input = GenerateInput { prompt, ..Default::default() };
                stream_to_stdout(backend.generate(input)?).await;
            }
            _ => break, // EOF or error
        }
    }
    Ok(())
}

async fn stream_to_stdout(mut stream: Box<dyn futures::Stream<Item = lomm_kernel::Token> + Send + Unpin>) {
    while let Some(token) = stream.next().await {
        print!("{}", token.text);
        use std::io::Write;
        std::io::stdout().flush().ok();
    }
    println!();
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
                assert_eq!(prompt, Some("Why is Rust fast?".into()));
            }
        }
    }

    #[test]
    fn run_args_no_prompt_enters_repl_mode() {
        let args = Cli::try_parse_from([
            "lomm", "run",
            "/tmp/model.gguf",
            "/tmp/tokenizer.json",
        ]).unwrap();
        match args.command {
            Commands::Run { prompt, .. } => assert!(prompt.is_none()),
        }
    }

    #[test]
    fn run_requires_at_least_two_paths() {
        // Missing tokenizer_path → parse error.
        let result = Cli::try_parse_from(["lomm", "run", "/tmp/model.gguf"]);
        assert!(result.is_err());
    }
}
