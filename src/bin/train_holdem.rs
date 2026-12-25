use std::sync::Arc;

use clap::Parser;
use lil_poker_mccfr::{
    cfr::{DEFAULT_EMD_PATH, EmdAbstraction, HoldemMCCFRSolver},
    game::config::BIG_BLIND,
    logging::{LogFormat, init_logging},
};

#[derive(Parser, Debug)]
#[command(about = "Train Parallel Card-Abstracted MCCFR for 52-Card Texas Hold'em")]
struct Args {
    /** Number of training iterations (episodes) */
    #[arg(short, long, default_value_t = 10_000_000)]
    iterations: u64,

    /** Number of parallel threads */
    #[arg(short, long, default_value_t = 16)]
    threads: usize,

    /** Log progress every N iterations (`0` = auto: 5% of `--iterations`, clamped to `50_000..=500_000_000`) */
    #[arg(short, long, default_value_t = 0)]
    log_every: u64,

    /** Output file path for strategy */
    #[arg(short, long, default_value = "models/holdem_abstract_strategy.bin")]
    save_path: String,

    /** Save checkpoint every N iterations */
    #[arg(long, default_value_t = 0)]
    checkpoint_every: u64,

    /** Also keep per-checkpoint snapshot files */
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    keep_checkpoints: bool,

    /** Retain previous-round betting context (distinguish 3-bet from limp pots) */
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    rich_history: bool,

    /** Regret-based pruning (speeds up training 2-3x by skipping sub-optimal branches) */
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    pruning: bool,

    /** Discounted CFR (DCFR, Brown & Sandholm 2019, used in Pluribus) */
    #[arg(long, default_value_t = true, action = clap::ArgAction::Set)]
    dcfr: bool,

    /** Prune river nodes upon saving (optimizes model size for bots <= 400MB RAM) */
    #[arg(long, default_value_t = false)]
    prune_river: bool,

    /** Maximum actions retained on Turn upon saving (0 = unlimited) */
    #[arg(long, default_value_t = 0)]
    max_turn_actions: usize,

    /** Optional path to existing strategy file to warm-start / resume training */
    #[arg(long)]
    resume: Option<String>,

    /** Save lossless raw solver state (.ckpt) alongside the strategy file for resuming */
    #[arg(long, default_value_t = false)]
    save_raw_ckpt: bool,

    /** Effective starting stack depth in Big Blinds (e.g. 15, 30, 100) when --multi-stack is false */
    #[arg(long, default_value_t = 100)]
    stack_bb: u32,

    /** Train unified single-file multi-stack blueprint (15 BB + 30 BB + 100 BB in one model) */
    #[arg(long, default_value_t = false)]
    multi_stack: bool,

    /** Include compact 4-state board texture (d/w/p/m) in postflop infoset keys */
    #[arg(long, default_value_t = false)]
    board_texture: bool,

    /** Train only short stacks while keeping 100 BB nodes frozen */
    #[arg(long, default_value_t = false)]
    short_stacks_only: bool,

    /** Enable extended abstraction (112 O(1) blocker/potential buckets, Flop+Turn texture, 15/25/45/100 BB) */
    #[arg(long, default_value_t = false)]
    extended: bool,

    /** Enable K-Means + EMD abstraction (200 clusters/street, 15/25/45/100 BB, LPCM0004) */
    #[arg(long, default_value_t = false)]
    emd: bool,

    /** Path to the `LPEM0001` abstraction table used when `--emd` is set */
    #[arg(long, default_value = DEFAULT_EMD_PATH)]
    emd_path: String,

    /** Save directly in compact quantized `LPCM0002` `.cbin` format (auto-enabled for `.cbin` output paths) */
    #[arg(long, default_value_t = false)]
    compact: bool,

    /** Lower bound floor for DCFR negative-regret discount factor (`0.0..=1.0`, default: `0.0`) */
    #[arg(long, default_value_t = 0.0)]
    dcfr_neg_floor: f64,

    /** Initial fraction (`0.0..=0.5`) of iterations to skip strategy-sum accumulation (default: `0.0`) */
    #[arg(long, default_value_t = 0.0)]
    strategy_delay_frac: f64,

    /** Accumulate `strategy_sum` once every K deal-pairs (`0` = auto: `16` for >=100M iters, `8` for >=10M iters, else `1`; `1..=64` explicit) */
    #[arg(long, default_value_t = 0)]
    strat_interval: u64,

    /** Flat table slot capacity override (`0` = auto: 8M for extended/100M+, else 2M) */
    #[arg(long, default_value_t = 0)]
    capacity: usize,
}

fn get_checkpoint_path(save_path: &str, done: u64) -> String {
    let path = std::path::Path::new(save_path);
    let parent = path.parent().unwrap_or_else(|| std::path::Path::new(""));
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("strategy");
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("bin");

    let suffix = if done >= 1_000_000 {
        format!("{}m", done / 1_000_000)
    } else {
        format!("{}k", done / 1_000)
    };

    let filename = format!("{stem}_{suffix}.{ext}");
    if parent.as_os_str().is_empty() {
        filename
    } else {
        parent.join(filename).to_string_lossy().to_string()
    }
}

fn save_atomic(
    solver: &HoldemMCCFRSolver,
    target_path: &str,
    prune_river: bool,
    max_turn_actions: usize,
    compact: bool,
) -> Result<usize, Box<dyn std::error::Error>> {
    let use_compact = compact
        || std::path::Path::new(target_path)
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("cbin"));
    let ext = if use_compact {
        "tmp.cbin"
    } else if std::path::Path::new(target_path)
        .extension()
        .is_some_and(|e| e.eq_ignore_ascii_case("json"))
    {
        "tmp.json"
    } else {
        "tmp.bin"
    };
    let tmp_path = format!("{}.{}.{}", target_path, std::process::id(), ext);
    let count = if use_compact {
        solver.save_compact_strategy_to_file(&tmp_path, prune_river, max_turn_actions)?
    } else if prune_river || max_turn_actions > 0 {
        solver.save_strategy_to_file_filtered(&tmp_path, prune_river, max_turn_actions)?
    } else {
        solver.save_strategy_to_file(&tmp_path)?
    };
    std::fs::rename(&tmp_path, target_path)?;
    Ok(count)
}

struct ResolvedTrainConfig {
    capacity: usize,
    shards: usize,
    effective_strat_interval: u64,
    effective_log_every: u64,
    stack_chips: i32,
    effective_multi_stack: bool,
    effective_board_texture: bool,
}

fn resolve_train_config(args: &Args) -> ResolvedTrainConfig {
    let default_capacity = if args.extended || args.emd || args.iterations >= 100_000_000 {
        16_777_216
    } else {
        2_097_152
    };
    let capacity = if args.capacity > 0 {
        args.capacity.clamp(65_536, 33_554_432).next_power_of_two()
    } else {
        default_capacity
    };
    let effective_strat_interval = if args.strat_interval > 0 {
        args.strat_interval.clamp(1, 64)
    } else if args.iterations >= 100_000_000 {
        16
    } else if args.iterations >= 10_000_000 {
        8
    } else {
        1
    };
    let effective_log_every = if args.log_every > 0 {
        args.log_every
    } else {
        (args.iterations / 20).clamp(50_000, 500_000_000)
    };
    ResolvedTrainConfig {
        capacity,
        shards: if args.threads >= 8 { 16384 } else { 2048 },
        effective_strat_interval,
        effective_log_every,
        stack_chips: (args.stack_bb.max(2) as i32) * BIG_BLIND,
        effective_multi_stack: args.multi_stack || args.extended || args.emd,
        effective_board_texture: !args.emd && (args.board_texture || args.extended),
    }
}

fn print_training_banner(args: &Args, cfg: &ResolvedTrainConfig) {
    println!("=== lil-poker-mccfr: Parallel Card-Abstracted Hold'em MCCFR ===");
    println!("Game:             52-Card Texas Hold'em");
    println!("Iterations:       {}", args.iterations);
    println!("Threads:          {}", args.threads);
    println!("Rich history:     {}", args.rich_history);
    println!("Pruning:          {}", args.pruning);
    println!("DCFR:             {}", args.dcfr);
    println!("DCFR neg floor:   {:.2}", args.dcfr_neg_floor);
    println!("Strategy delay:   {:.2}", args.strategy_delay_frac);
    println!("Save path:        {}", args.save_path);
    if args.checkpoint_every > 0 {
        println!(
            "Checkpoint every: {} iters (keep_files={})",
            args.checkpoint_every, args.keep_checkpoints
        );
    } else {
        println!("Checkpoint every: disabled");
    }
    println!("Table capacity:   {} slots", cfg.capacity);
    println!(
        "Strategy cadence: every {} deal-pair(s)",
        cfg.effective_strat_interval
    );
    println!("Log every:        {} iters", cfg.effective_log_every);
    if args.emd {
        println!(
            "EMD mode:         true [200 K-Means+EMD buckets/street, 15/25/45/100 BB, {} slots, path={}]",
            cfg.capacity, args.emd_path
        );
    } else if args.extended {
        println!(
            "Extended mode:    true [112 buckets, Flop+Turn texture, 15/25/45/100 BB, {} slots]",
            cfg.capacity
        );
    } else if args.short_stacks_only {
        println!(
            "Stack mode:       Short-Stacks Only [15 BB (S15|) + 30 BB (S30|)] (100 BB frozen)"
        );
    } else if cfg.effective_multi_stack {
        println!(
            "Stack mode:       Unified Multi-Stack [15 BB (S15|), 30 BB (S30|), 100 BB] in 1 model"
        );
    } else {
        println!(
            "Stack depth:      {} BB ({} chips)",
            args.stack_bb, cfg.stack_chips
        );
    }
    println!("Board texture:    {}", cfg.effective_board_texture);
}

fn handle_checkpoint_callback(done: u64, solver: &HoldemMCCFRSolver, args: &Args) {
    let ckpt_start = std::time::Instant::now();
    let ckpt_path = if args.keep_checkpoints {
        get_checkpoint_path(&args.save_path, done)
    } else {
        args.save_path.clone()
    };

    match save_atomic(
        solver,
        &ckpt_path,
        args.prune_river,
        args.max_turn_actions,
        args.compact,
    ) {
        Ok(count) => {
            if args.keep_checkpoints && ckpt_path != args.save_path {
                let _ = std::fs::copy(&ckpt_path, &args.save_path);
            }
            if args.save_raw_ckpt {
                let raw_tmp = format!("{}.ckpt.{}.tmp", args.save_path, std::process::id());
                let raw_dst = format!("{}.ckpt", args.save_path);
                if solver.save_raw_checkpoint(&raw_tmp).is_ok() {
                    let _ = std::fs::rename(&raw_tmp, &raw_dst);
                }
            }
            let ckpt_secs = ckpt_start.elapsed().as_secs_f64();
            let done_label = if done >= 1_000_000 {
                format!("{}M", done / 1_000_000)
            } else {
                format!("{}K", done / 1_000)
            };
            eprintln!(
                "  >>> [Checkpoint {done_label:>5}] Saved to {ckpt_path} ({count} infosets) in {ckpt_secs:.2}s"
            );
        }
        Err(err) => {
            eprintln!("  [WARN] Failed to save checkpoint to {ckpt_path}: {err}");
        }
    }
}

fn main() {
    init_logging(tracing::Level::INFO, LogFormat::Pretty);
    let args = Args::parse();
    let cfg = resolve_train_config(&args);
    print_training_banner(&args, &cfg);

    let mut solver = HoldemMCCFRSolver::with_options(
        args.rich_history,
        args.pruning,
        args.dcfr,
        cfg.capacity,
        cfg.shards,
    )
    .with_stack_size(cfg.stack_chips)
    .with_multi_stack(cfg.effective_multi_stack)
    .with_short_stacks_only(args.short_stacks_only)
    .with_board_texture(cfg.effective_board_texture)
    .with_extended_abstraction(args.extended && !args.emd)
    .with_dcfr_neg_floor(args.dcfr_neg_floor)
    .with_strategy_delay_frac(args.strategy_delay_frac)
    .with_strat_interval(cfg.effective_strat_interval);
    if args.emd {
        match EmdAbstraction::load_from_file(&args.emd_path) {
            Ok(emd) => {
                let ram_mb = emd.ram_bytes() as f64 / (1024.0 * 1024.0);
                println!(
                    "Loaded EMD abstraction from {} ({ram_mb:.2} MiB, {} clusters/street).",
                    args.emd_path,
                    emd.num_buckets()
                );
                solver = solver.with_emd_abstraction(Arc::new(emd));
            }
            Err(e) => {
                eprintln!("Error: Failed to load EMD table '{}': {e}", args.emd_path);
                std::process::exit(1);
            }
        }
    }
    if let Some(ref resume_path) = args.resume {
        match solver.warm_start_from_file(resume_path) {
            Ok(loaded) => println!("Warm-started solver from {resume_path} ({loaded} infosets)."),
            Err(e) => {
                eprintln!("Error: Failed to warm-start from '{resume_path}': {e}");
                std::process::exit(1);
            }
        }
    }
    let start = std::time::Instant::now();
    solver.train_with_checkpoint(
        args.iterations,
        args.threads,
        cfg.effective_log_every,
        args.checkpoint_every,
        |done, s| handle_checkpoint_callback(done, s, &args),
    );

    let elapsed = start.elapsed();
    let node_count = save_atomic(
        &solver,
        &args.save_path,
        args.prune_river,
        args.max_turn_actions,
        args.compact,
    )
    .expect("Failed to save strategy file");

    if args.save_raw_ckpt {
        let raw_ckpt_path = format!("{}.ckpt", args.save_path);
        if let Err(e) = solver.save_raw_checkpoint(&raw_ckpt_path) {
            eprintln!("WARNING: Failed to save raw checkpoint to {raw_ckpt_path}: {e}");
        } else {
            println!("Saved lossless raw checkpoint to {raw_ckpt_path}");
        }
    }

    if args.checkpoint_every > 0 && args.keep_checkpoints {
        let final_ckpt = get_checkpoint_path(&args.save_path, args.iterations);
        if final_ckpt != args.save_path {
            let _ = std::fs::copy(&args.save_path, &final_ckpt);
        }
    }

    println!(
        "Training complete! {} abstracted infosets visited and saved to {} in {:.2?}",
        node_count, args.save_path, elapsed
    );
}
