//! Command-line entry point for Semantix.

use clap::{Parser, Subcommand};
use semantix_package::ModelPackage;
use std::path::PathBuf;

/// Inspects and validates local Semantix model packages.
#[derive(Debug, Parser)]
#[command(version, about)]
struct Cli {
    #[command(subcommand)]
    command: Command,
}
#[derive(Debug, Subcommand)]
enum Command {
    /// Validate a package and print its portable model descriptor.
    Inspect {
        /// Directory containing `model.toml`.
        package: PathBuf,
    },
    /// Validate a package without emitting a descriptor.
    Validate {
        /// Directory containing `model.toml`.
        package: PathBuf,
    },
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    match Cli::parse().command {
        Command::Inspect { package } => {
            let package = ModelPackage::load(package)?;
            println!(
                "{}",
                serde_json::to_string_pretty(&package.registration().descriptor)?
            );
        }
        Command::Validate { package } => {
            let package = ModelPackage::load(package)?;
            println!(
                "valid: {} {}",
                package.registration().descriptor.id,
                package.registration().descriptor.version
            );
        }
    }
    Ok(())
}
