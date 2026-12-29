/*!
 * Offline Self-Supervised Trainer for the Subgame Continuation-Leaf Value Network.
 *
 * Generates exact Turn/River equilibrium leaf payoffs using the deterministic
 * subgame solvers, trains a compact pure-Rust 2-layer MLP (`20 -> 48 -> 24 -> 1`,
 * `LeakyReLU(0.05)`), and emits verified weights only when held-out RMSE beats the
 * heuristic baseline.
 */

use clap::Parser;
use lil_poker_mccfr::cfr::subgame::{
    LeafTrainConfig, format_weights_rust_module, generate_leaf_training_dataset, train_leaf_net,
};
use std::path::PathBuf;
use std::time::Instant;

#[derive(Debug, Parser)]
#[command(name = "train_leaf_net", about = "Train LeafValueNet continuation MLP")]
struct Cli {
    /** Number of random exact Turn/River spots to solve for ground-truth payoffs. */
    #[arg(long, default_value_t = 1500)]
    spots: usize,

    /** Number of Adam training epochs. */
    #[arg(long, default_value_t = 75)]
    epochs: usize,

    /** Worker threads for dataset generation. */
    #[arg(long, default_value_t = 8)]
    threads: usize,

    /** Deterministic RNG seed. */
    #[arg(long, default_value_t = 42)]
    seed: u64,

    /** Destination path for the emitted Rust const weights module. */
    #[arg(long, default_value = "src/cfr/subgame/leaf_net_weights.rs")]
    emit_rust: PathBuf,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    println!("=== lil-poker-mccfr: LeafValueNet Trainer ===");
    println!("Spots:   {}", cli.spots);
    println!("Epochs:  {}", cli.epochs);
    println!("Threads: {}", cli.threads);
    println!("Seed:    {}", cli.seed);

    let t0 = Instant::now();
    let samples = generate_leaf_training_dataset(cli.spots, cli.seed, cli.threads);
    let gen_s = t0.elapsed().as_secs_f64();
    println!(
        "Generated {} ground-truth cell samples from {} spots in {:.2}s",
        samples.len(),
        cli.spots,
        gen_s
    );
    if samples.is_empty() {
        return Err("No training samples generated".into());
    }

    let t1 = Instant::now();
    let train_cfg = LeafTrainConfig {
        epochs: cli.epochs,
        seed: cli.seed,
        ..Default::default()
    };
    let (net, metrics) = train_leaf_net(&samples, &train_cfg);
    let train_s = t1.elapsed().as_secs_f64();

    println!(
        "Trained MLP in {:.2}s (train={} samples, val={} samples)",
        train_s, metrics.train_samples, metrics.val_samples
    );
    println!(
        "Held-out Val Weighted RMSE: showdown={:.5}  heuristic={:.5}  mlp={:.5}",
        metrics.val_rmse_showdown, metrics.val_rmse_heuristic, metrics.val_rmse_mlp
    );
    let vs_heur = if metrics.val_rmse_heuristic > 1e-12 {
        (1.0 - metrics.val_rmse_mlp / metrics.val_rmse_heuristic) * 100.0
    } else {
        0.0
    };
    println!(
        "MLP vs heuristic RMSE improvement: {vs_heur:+.2}% (enabled={})",
        net.enabled
    );
    let dead_h1 = net
        .w1
        .iter()
        .filter(|row| row.iter().all(|w| w.abs() < 1e-4))
        .count();
    let dead_h2 = net
        .w2
        .iter()
        .filter(|row| row.iter().all(|w| w.abs() < 1e-4))
        .count();
    println!(
        "Dead neurons (max|w| < 1e-4): h1={dead_h1}/{}, h2={dead_h2}/{}",
        net.w1.len(),
        net.w2.len()
    );

    let meta = format!(
        "Trained LeafValueNet weights (spots={}, samples={}, val_rmse_heur={:.5}, val_rmse_mlp={:.5}, gain={vs_heur:+.2}%).",
        cli.spots,
        samples.len(),
        metrics.val_rmse_heuristic,
        metrics.val_rmse_mlp,
    );
    let rust_src = format_weights_rust_module(&net, &meta);
    std::fs::write(&cli.emit_rust, rust_src)?;
    println!("Wrote weights module to {}", cli.emit_rust.display());
    Ok(())
}
