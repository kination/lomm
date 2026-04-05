mod error;
mod cli;
mod registry;
mod downloader;
mod session;
mod scheduler;
mod router;
mod server;
mod bench;

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    cli::run().await
}
