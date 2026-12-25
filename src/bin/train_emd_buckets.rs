/*! Standalone CLI generator and inspector for K-Means + EMD card abstraction (`LPEM0001`). */

use clap::Parser;
use lil_poker_mccfr::{
    PokerResult,
    cfr::{DEFAULT_EMD_PATH, EmdAbstraction, EmdTrainConfig, train_emd_abstraction},
    game::config::{ROUND_FLOP, ROUND_RIVER, ROUND_TURN},
    live::parse_card_str,
};

#[derive(Parser, Debug)]
#[command(
    name = "train_emd_buckets",
    author,
    version,
    about = "Generate Blueprint K-Means + EMD card abstraction (LPEM0001)"
)]
struct Args {
    /** Output path for the binary `LPEM0001` abstraction table */
    #[arg(long, default_value = DEFAULT_EMD_PATH)]
    save_path: String,

    /** Monte-Carlo (turn, river) rollouts per canonical flop */
    #[arg(long, default_value_t = 24)]
    flop_rollouts: usize,

    /** Random opponent hands evaluated per flop rollout */
    #[arg(long, default_value_t = 12)]
    flop_opps: usize,

    /** Stratified Turn hand-board samples (exact 46-river enumeration) */
    #[arg(long, default_value_t = 220_000)]
    turn_samples: usize,

    /** Random opponent hands per river card during Turn CDF generation */
    #[arg(long, default_value_t = 32)]
    turn_opps: usize,

    /** Stratified River hand-board samples (exact 990-combo 8-tier OCHS) */
    #[arg(long, default_value_t = 220_000)]
    river_samples: usize,

    /** Lloyd K-Means++ iterations per street */
    #[arg(long, default_value_t = 25)]
    kmeans_iters: usize,

    /** Training epochs for Turn CDF and River OCHS distillation MLPs */
    #[arg(long, default_value_t = 50)]
    mlp_epochs: usize,

    /** Worker threads (defaults to available parallelism, capped at 16) */
    #[arg(long)]
    threads: Option<usize>,

    /** Deterministic RNG seed */
    #[arg(long, default_value_t = 42)]
    seed: u64,
}

fn print_sample_assignments(emd: &EmdAbstraction) {
    let samples = [
        ("AsAh|2c7d9s", ROUND_FLOP),
        ("7c2d|AsKhQd", ROUND_FLOP),
        ("AsKs|QsTs2c", ROUND_FLOP),
        ("AsAh|2c7d9sJh", ROUND_TURN),
        ("7c2d|AsKhQd3s", ROUND_TURN),
        ("AsKs|QsTs2c4d", ROUND_TURN),
        ("AsAh|2c7d9sJh3c", ROUND_RIVER),
        ("7c2d|AsKhQd3s9c", ROUND_RIVER),
        ("AsKs|QsTs2c4d7s", ROUND_RIVER),
    ];
    println!("\nSample EMD Cluster Assignments (0..=199):");
    for (spec, round) in samples {
        let Some((h_str, b_str)) = spec.split_once('|') else {
            continue;
        };
        let (Some(h0), Some(h1)) = (
            h_str.get(0..2).and_then(parse_card_str),
            h_str.get(2..4).and_then(parse_card_str),
        ) else {
            continue;
        };
        let mut board = Vec::with_capacity(5);
        for i in (0..b_str.len()).step_by(2) {
            if let Some(c) = b_str.get(i..i + 2).and_then(parse_card_str) {
                board.push(c);
            }
        }
        let b = emd.bucket(round, [h0, h1], &board);
        println!("  • {spec:<18} -> E{b:03}");
    }
}

fn main() -> PokerResult<()> {
    let args = Args::parse();
    let threads = args.threads.unwrap_or_else(|| {
        std::thread::available_parallelism()
            .map_or(4, std::num::NonZero::get)
            .min(16)
    });
    let cfg = EmdTrainConfig {
        max_flops: 0,
        flop_rollouts: args.flop_rollouts,
        flop_opps: args.flop_opps,
        turn_samples: args.turn_samples,
        turn_opps: args.turn_opps,
        river_samples: args.river_samples,
        kmeans_iters: args.kmeans_iters,
        mlp_epochs: args.mlp_epochs,
        threads,
        seed: args.seed,
    };

    println!("=== lil-poker-mccfr: K-Means + EMD Abstraction Trainer ===");
    println!("Save path:     {}", args.save_path);
    println!("Threads:       {threads}");
    println!(
        "Flop:          exact 1,286,792 canonical orbits ({} rollouts × {} opps)",
        cfg.flop_rollouts, cfg.flop_opps
    );
    println!(
        "Turn:          {} samples (exact 46 rivers × {} opps)",
        cfg.turn_samples, cfg.turn_opps
    );
    println!(
        "River:         {} samples (exact 990-combo 8-tier OCHS)",
        cfg.river_samples
    );
    println!(
        "K-Means/MLP:   {} Lloyd iters | {} Adam epochs | seed={}",
        cfg.kmeans_iters, cfg.mlp_epochs, cfg.seed
    );

    let (emd, report) = train_emd_abstraction(&cfg);
    emd.save_to_file(&args.save_path)?;

    println!("\n=== K-Means + EMD Summary ===");
    println!(
        "Flop   : distortion={:.4}  min/max={}/{}  empty={}  time={:.2}s",
        report.flop.avg_distortion,
        report.flop.min_cluster_count,
        report.flop.max_cluster_count,
        report.flop.empty_clusters,
        report.flop.elapsed_secs
    );
    println!(
        "Turn   : distortion={:.4}  min/max={}/{}  empty={}  val_emd={:.4}  mean_rmse={:.4}  time={:.2}s",
        report.turn.avg_distortion,
        report.turn.min_cluster_count,
        report.turn.max_cluster_count,
        report.turn.empty_clusters,
        report.turn_mlp.dist_error,
        report.turn_mlp.mean_rmse,
        report.turn.elapsed_secs
    );
    println!(
        "River  : distortion={:.4}  min/max={}/{}  empty={}  val_ochs_rmse={:.4}  mean_rmse={:.4}  time={:.2}s",
        report.river.avg_distortion,
        report.river.min_cluster_count,
        report.river.max_cluster_count,
        report.river.empty_clusters,
        report.river_mlp.dist_error,
        report.river_mlp.mean_rmse,
        report.river.elapsed_secs
    );
    println!(
        "Saved to {} ({:.2} MiB payload) in {:.2}s",
        args.save_path,
        emd.ram_bytes() as f64 / (1024.0 * 1024.0),
        report.total_secs
    );
    print_sample_assignments(&emd);
    Ok(())
}
