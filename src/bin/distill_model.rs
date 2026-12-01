use clap::Parser;
use lil_poker_mccfr::{
    cfr::{
        StrategyIndexBuilder,
        abstraction::{hash_from_infoset_key_str, infoset_key_street, strip_stack_prefix},
    },
    game::config::{HOLDEM_NUM_ACTIONS, ROUND_FLOP, ROUND_PREFLOP, ROUND_RIVER, ROUND_TURN},
    sim::{
        CompactStrategy, estimate_strategy_ram_mb, load_holdem_strategy_f32, quantize_probs,
        write_strategy_bin_map,
    },
};
use std::fs::File;
use std::io::{BufWriter, Write};
use std::time::Instant;

#[derive(Parser, Debug)]
#[command(
    name = "distill_model",
    about = "Distill & Compress Texas Hold'em MCCFR strategy under 400MB RAM"
)]
struct Args {
    /** Input strategy path (.bin or .json) */
    #[arg(default_value = "models/holdem_abstract_strategy.bin")]
    input: String,

    /** Output strategy path (.bin) */
    #[arg(default_value = "models/holdem_strategy_distilled.bin")]
    output: String,

    /** Prune river nodes (since Real-time Subgame Search solves River dynamically) */
    #[arg(long, default_value_t = false)]
    prune_river: bool,

    /** Maximum turn actions to retain in blueprint (default: 3) */
    #[arg(long, default_value_t = 3)]
    max_turn_actions: usize,

    /** Maximum preflop action sequence length for postflop nodes (default: 4, allows 4-bet pots) */
    #[arg(long, default_value_t = 4)]
    max_pf_len: usize,

    /** Maximum river actions to retain in blueprint (default: 3) */
    #[arg(long, default_value_t = 3)]
    max_river_actions: usize,

    /** Export as ultra-compact quantized LPCM0001 (.cbin) runtime format */
    #[arg(long, default_value_t = false)]
    compact: bool,
}

#[inline]
fn preflop_seq_len(key: &str) -> Option<usize> {
    let base = strip_stack_prefix(key).1;
    let rest = base.strip_prefix("P:")?;
    let end = rest.find('|')?;
    Some(end)
}

#[inline]
fn street_action_len(key: &str, token: &str) -> Option<usize> {
    let pos = key.find(token)?;
    let after = &key[pos..];
    let slash = after.find('/')?;
    Some(after[slash + 1..].len())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();

    println!("=== lil-poker-mccfr Model Distiller ===");
    println!("Input Model:        {}", args.input);
    println!("Output Target:      {}", args.output);
    println!("Prune River Nodes:  {}", args.prune_river);
    println!("Max Turn Actions:   {}", args.max_turn_actions);

    let start = Instant::now();
    let mut raw = load_holdem_strategy_f32(&args.input)
        .ok_or_else(|| format!("Failed to load input strategy from '{}'", args.input))?;
    let total_in = raw.len();
    println!("Loaded {total_in} infosets in {:.2?}.", start.elapsed());

    let mut pf_count = 0usize;
    let mut flop_count = 0usize;
    let mut turn_count = 0usize;
    let mut river_count = 0usize;

    raw.retain(|k, _| {
        let street = infoset_key_street(k);
        match street {
            ROUND_PREFLOP => {
                /* 1. 100% Preflop (always retained) */
                pf_count += 1;
                true
            }
            ROUND_FLOP => {
                /* 2. Flop: require preflop length <= max_pf_len */
                if preflop_seq_len(k).is_some_and(|len| len > args.max_pf_len) {
                    return false;
                }
                flop_count += 1;
                true
            }
            ROUND_TURN => {
                /* 3. Turn: preflop length <= max_pf_len (accounting for stack prefix), turn actions <= max_turn_actions */
                if preflop_seq_len(k).is_some_and(|len| len > args.max_pf_len)
                    || street_action_len(k, "T:B").is_some_and(|len| len > args.max_turn_actions)
                {
                    return false;
                }
                turn_count += 1;
                true
            }
            ROUND_RIVER => {
                /* 4. River: completely pruned if prune_river is enabled */
                if args.prune_river
                    || preflop_seq_len(k).is_some_and(|len| len > args.max_pf_len)
                    || street_action_len(k, "R:B").is_some_and(|len| len > args.max_river_actions)
                {
                    return false;
                }
                river_count += 1;
                true
            }
            _ => false,
        }
    });

    if let Some(parent) = std::path::Path::new(&args.output).parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent)?;
    }
    let use_compact = args.compact
        || std::path::Path::new(&args.output)
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("cbin"));

    let retained_len = raw.len();
    let est_ram_mb = if use_compact {
        let mut entries = Vec::with_capacity(raw.len());
        let mut idx_builder = StrategyIndexBuilder::new();
        for (k, v) in raw {
            let mut f64_arr = [0.0f64; HOLDEM_NUM_ACTIONS];
            for (dst, &src) in f64_arr.iter_mut().zip(v.iter()) {
                *dst = f64::from(src);
            }
            idx_builder.observe(&k, &f64_arr);
            entries.push((hash_from_infoset_key_str(&k), quantize_probs(&f64_arr)));
        }
        let compact = CompactStrategy::from_entries(entries);
        let idx = idx_builder.build();
        compact.save_cbin_with_index(&args.output, Some(&idx))?;
        compact.ram_mb()
    } else {
        let tmp_path = format!("{}.tmp", args.output);
        {
            let out_file = File::create(&tmp_path)?;
            let mut writer = BufWriter::with_capacity(32 * 1024 * 1024, out_file);
            write_strategy_bin_map(&mut writer, &raw)?;
            writer.flush()?;
        }
        std::fs::rename(&tmp_path, &args.output)?;
        estimate_strategy_ram_mb(retained_len)
    };
    let out_file_size = std::fs::metadata(&args.output)?.len();
    let retained_pct = if total_in > 0 {
        (retained_len as f64 / total_in as f64) * 100.0
    } else {
        0.0
    };

    println!("\n=== Distillation Summary ===");
    println!("Total Input Infosets : {total_in}");
    println!("Retained Infosets    : {retained_len} ({retained_pct:.1}%)");
    println!("  - Preflop          : {pf_count}");
    println!("  - Flop             : {flop_count}");
    println!("  - Turn             : {turn_count}");
    println!(
        "  - River            : {} {}",
        river_count,
        if args.prune_river {
            "(pruned for real-time subgame search)"
        } else {
            ""
        }
    );
    println!(
        "Output File Size     : {:.1} MB",
        out_file_size as f64 / (1024.0 * 1024.0)
    );
    println!("Estimated RAM Footprint: {est_ram_mb:.1} MB (Target: <= 400 MB)");
    println!("Done in {:.2?}.", start.elapsed());

    Ok(())
}
