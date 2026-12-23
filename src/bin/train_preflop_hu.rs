/*! Standalone CLI trainer and chart inspector for the Heads-Up Preflop PCFR+ model. */

use std::time::Instant;

use clap::Parser;
use lil_poker_mccfr::{
    PokerError, PokerResult,
    cfr::{DEFAULT_PREFLOP_HU_PATH, PreflopHuModel, PreflopHuSolver, PreflopHuTrainConfig},
};

#[derive(Parser, Debug)]
#[command(
    name = "train_preflop_hu",
    author,
    version,
    about = "Train standalone Heads-Up preflop exact PCFR+ equilibrium model (LPHU0001)"
)]
struct Args {
    /** Exact PCFR+ iterations per stack depth */
    #[arg(long, default_value_t = 2_000)]
    iterations: usize,

    /** Worker threads (defaults to available parallelism, capped at 16) */
    #[arg(long)]
    threads: Option<usize>,

    /** Comma-separated stack depths in big blinds */
    #[arg(long, default_value = "10,15,22,35,55,100")]
    stacks: String,

    /** Monte-Carlo rollouts per canonical pair for the 169×169 equity matrix */
    #[arg(long, default_value_t = 10_000)]
    eq_rollouts: usize,

    /** Deterministic RNG seed */
    #[arg(long, default_value_t = 42)]
    seed: u64,

    /** Output path for the compact binary `.cbin` model */
    #[arg(long, default_value = DEFAULT_PREFLOP_HU_PATH)]
    save_path: String,

    /** Inspect an existing `.cbin` model without training */
    #[arg(long)]
    inspect: Option<String>,

    /** Print combo-weighted GTO chart summaries after training */
    #[arg(
        long,
        default_value_t = true,
        num_args = 0..=1,
        default_missing_value = "true",
        action = clap::ArgAction::Set
    )]
    print_charts: bool,
}

fn parse_stacks(raw: &str) -> PokerResult<Vec<u16>> {
    let mut stacks = Vec::new();
    for part in raw.split(',') {
        let trimmed = part.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val = trimmed
            .parse::<u16>()
            .map_err(|e| PokerError::InvalidFormat {
                path: "--stacks".to_string(),
                detail: format!("invalid stack '{trimmed}': {e}"),
            })?;
        if val < 2 {
            return Err(PokerError::InvalidFormat {
                path: "--stacks".to_string(),
                detail: format!("stack '{val}' must be >= 2 BB"),
            });
        }
        stacks.push(val);
    }
    if stacks.is_empty() {
        return Err(PokerError::InvalidFormat {
            path: "--stacks".to_string(),
            detail: "at least one stack depth is required".to_string(),
        });
    }
    stacks.sort_unstable();
    stacks.dedup();
    Ok(stacks)
}

fn print_selected_charts(model: &PreflopHuModel) {
    let stacks = model.stacks_bb();
    let preferred: Vec<u16> = [100u16, 22u16, 10u16]
        .into_iter()
        .filter(|s| stacks.contains(s))
        .collect();
    if preferred.is_empty() {
        for &s in stacks {
            println!("\n{}", model.format_chart_summary(s));
        }
    } else {
        for s in preferred {
            println!("\n{}", model.format_chart_summary(s));
        }
    }
}

fn main() -> PokerResult<()> {
    let args = Args::parse();

    if let Some(ref inspect_path) = args.inspect {
        let model = PreflopHuModel::load_from_file(inspect_path)?;
        println!(
            "Loaded {inspect_path}: {} infosets, {:.2} MiB, stacks={:?}",
            model.len(),
            model.ram_mb(),
            model.stacks_bb()
        );
        for &s in model.stacks_bb() {
            println!("\n{}", model.format_chart_summary(s));
        }
        return Ok(());
    }

    let stacks_bb = parse_stacks(&args.stacks)?;
    let threads = args.threads.unwrap_or_else(|| {
        std::thread::available_parallelism()
            .map_or(4, std::num::NonZero::get)
            .min(16)
    });

    println!("=== lil-poker-mccfr: HU Preflop Exact PCFR+ Trainer ===");
    println!("Stacks (BB):  {stacks_bb:?}");
    println!("Iterations:   {} exact sweeps / stack", args.iterations);
    println!("Threads:      {threads}");
    println!("Eq rollouts:  {} / pair", args.eq_rollouts);
    println!("Seed:         {}", args.seed);
    println!("Save path:    {}", args.save_path);

    let start = Instant::now();
    let (model, reports) = PreflopHuSolver::train(&PreflopHuTrainConfig {
        stacks_bb,
        iterations_per_stack: args.iterations,
        threads,
        eq_rollouts: args.eq_rollouts,
        seed: args.seed,
    });
    for rep in &reports {
        println!(
            "  [Stack {:>3} BB] nodes={:>3} leaves={:>3} infosets={:>6}  nash_conv={:>6.3} mbb/h  time={:.2}s",
            rep.stack_bb,
            rep.nodes,
            rep.leaves,
            rep.infosets,
            rep.exploitability_mbb,
            rep.elapsed_secs
        );
    }

    model.save_to_file(&args.save_path)?;
    println!(
        "\nSaved {} infosets ({:.2} MiB) to {} in {:.2}s",
        model.len(),
        model.ram_mb(),
        args.save_path,
        start.elapsed().as_secs_f64()
    );

    if args.print_charts {
        print_selected_charts(&model);
    }
    Ok(())
}
