mod bench;
mod runtime;
mod scheduler;
mod server;
mod telemetry;
mod transport;

use clap::{Parser, Subcommand};

#[derive(Parser)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}
#[derive(Subcommand)]
enum Command {
    /// Run a numerical/runtime benchmark against one exported artifact.
    Bench(bench::Args),
    /// Serve a verified, prewarmed bundle over HTTP.
    Serve(Box<server::Args>),
}
fn main() -> anyhow::Result<()> {
    match Cli::parse().command {
        Command::Bench(args) => bench::run(args),
        Command::Serve(args) => server::run(*args),
    }
}
