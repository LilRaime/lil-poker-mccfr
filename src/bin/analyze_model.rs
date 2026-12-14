/*!
 * Model Analyzer for Texas Hold'em MCCFR Strategy.
 * Analyzes strategy files (.cbin, .bin, .json), displaying:
 * - Street distribution (Preflop, Flop, Turn, River)
 * - Average action frequencies per street
 * - Pure vs Mixed strategy breakdown
 * - Memory footprint and infoset lookup
 */

use clap::Parser;
use lil_poker_mccfr::{
    cfr::{
        HoldemMCCFRSolver,
        abstraction::{infoset_key_street, strip_stack_prefix},
    },
    game::config::{
        HOLDEM_NUM_ACTIONS, HoldemAction, NUM_EXTENDED_EQUITY_BUCKETS, NUM_PREFLOP_BUCKETS,
        ROUND_FLOP, ROUND_PREFLOP, ROUND_RIVER, ROUND_TURN, Street,
    },
    sim::{
        COMPACT_MAGIC, COMPACT_MAGIC_V2, COMPACT_MAGIC_V3, CompactStrategy, dequantize_probs,
        estimate_strategy_ram_mb, resolve_holdem_strategy_path,
    },
};
use std::collections::HashSet;
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::time::Instant;

#[derive(Parser, Debug)]
#[command(
    name = "analyze_model",
    about = "Analyze MCCFR Strategy Model: infoset counts per street, action distributions, and stats"
)]
struct Args {
    /** Path to strategy file (.cbin, .bin, or .json; auto-detects default model if omitted) */
    strategy: Option<String>,

    /** Optional filter/search pattern for infoset keys (e.g. "P:AA", "F:B54") */
    #[arg(short, long)]
    pattern: Option<String>,

    /** Maximum number of matching infosets to display when searching */
    #[arg(long, default_value_t = 20)]
    limit: usize,
}

fn street_name(street: u8) -> &'static str {
    Street::from_round(street).map_or("Unknown", Street::label)
}

fn action_name(idx: usize) -> &'static str {
    match HoldemAction::from_code(idx as u8) {
        Some(HoldemAction::Fold) => "Fold",
        Some(HoldemAction::CallCheck) => "Check/Call",
        Some(HoldemAction::RaiseMin) => "Raise Min",
        Some(HoldemAction::RaiseThirdPot) => "Raise 50%",
        Some(HoldemAction::RaiseHalfPot) => "Raise 75%",
        Some(HoldemAction::RaisePot) => "Raise Pot",
        Some(HoldemAction::RaiseOverbet) => "Raise OB",
        Some(HoldemAction::AllIn) => "All-In",
        None => "Other",
    }
}

#[derive(Default)]
struct StreetStats {
    count: usize,
    pure_count: usize,
    action_sums: [f64; HOLDEM_NUM_ACTIONS],
    unique_buckets: HashSet<String>,
}

impl StreetStats {
    fn add(&mut self, probs: &[f64], bucket_id: Option<String>) {
        self.count += 1;
        if let Some(b) = bucket_id {
            self.unique_buckets.insert(b);
        }
        let mut max_p = 0.0f64;
        for (i, &p) in probs.iter().enumerate() {
            if i < HOLDEM_NUM_ACTIONS {
                self.action_sums[i] += p;
                if p > max_p {
                    max_p = p;
                }
            }
        }
        /* A pure strategy has >= 95% on a single action */
        if max_p >= 0.95 {
            self.pure_count += 1;
        }
    }
}

const STACK_DEFS: [(&str, &str); 5] = [
    ("S15|", "15 BB (S15|)"),
    ("S25|", "25 BB (S25|)"),
    ("S30|", "30 BB (S30|)"),
    ("S45|", "45 BB (S45|)"),
    ("", "100 BB (base)"),
];

#[inline(always)]
fn get_stack_idx(key: &str) -> usize {
    let (prefix, _) = strip_stack_prefix(key);
    STACK_DEFS[..4]
        .iter()
        .position(|(p, _)| *p == prefix)
        .unwrap_or(4)
}

fn stack_label(idx: usize) -> &'static str {
    STACK_DEFS.get(idx).map_or("100 BB (base)", |(_, lbl)| *lbl)
}

#[derive(Default)]
struct StackStats {
    total: usize,
    pure_count: usize,
    by_street: [usize; 4],
}

fn extract_bucket_token(key: &str, street: u8) -> Option<String> {
    let (_, base_key) = strip_stack_prefix(key);
    let prefix = match street {
        ROUND_PREFLOP => "P:",
        ROUND_FLOP => "F:B",
        ROUND_TURN => "T:B",
        ROUND_RIVER => "R:B",
        _ => return None,
    };
    if street == ROUND_PREFLOP {
        if let Some(rest) = base_key.strip_prefix("P:") {
            let end = rest.find('/').unwrap_or(rest.len());
            if end > 0 && !rest[..end].contains('|') {
                return Some(rest[..end].to_string());
            }
        }
        None
    } else if let Some(pos) = base_key.find(prefix) {
        let rest = &base_key[pos + prefix.len()..];
        let end = rest.find('/').unwrap_or(rest.len());
        if end > 0 {
            let tok = &rest[..end];
            let trimmed = tok.trim_end_matches(['d', 'w', 'p', 'm', 'c', 'x']);
            if !trimmed.is_empty() {
                Some(trimmed.to_string())
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    }
}

fn extract_flop_texture(key: &str) -> Option<char> {
    let pos = key.find("F:B")?;
    let rest = &key[pos + 3..];
    let end = rest.find('/').unwrap_or(rest.len());
    let tok = &rest[..end];
    let last = tok.chars().last()?;
    if matches!(last, 'd' | 'w' | 'p' | 'm') {
        Some(last)
    } else {
        None
    }
}

fn extract_turn_texture(key: &str) -> Option<char> {
    let pos = key.find("T:B")?;
    let rest = &key[pos + 3..];
    let end = rest.find('/').unwrap_or(rest.len());
    let tok = &rest[..end];
    let last = tok.chars().last()?;
    if matches!(last, 'c' | 'p' | 'x') {
        Some(last)
    } else {
        None
    }
}

fn format_bytes(bytes: u64) -> String {
    if bytes >= 1024 * 1024 * 1024 {
        format!("{:.2} GB", bytes as f64 / (1024.0 * 1024.0 * 1024.0))
    } else if bytes >= 1024 * 1024 {
        format!("{:.2} MB", bytes as f64 / (1024.0 * 1024.0))
    } else if bytes >= 1024 {
        format!("{:.2} KB", bytes as f64 / 1024.0)
    } else {
        format!("{bytes} B")
    }
}

#[derive(Default)]
struct ModelSummary {
    stats: [StreetStats; 4],
    stack_stats: [StackStats; 5],
    flop_tex_counts: [usize; 5],
    turn_tex_counts: [usize; 4],
    postflop_buckets: HashSet<usize>,
}

fn collect_model_stats<'a>(
    strategy: &'a std::collections::HashMap<String, Vec<f64>>,
    pattern: Option<&str>,
) -> (ModelSummary, Vec<(&'a String, &'a Vec<f64>)>) {
    let mut summary = ModelSummary::default();
    let mut matches = Vec::new();

    for (key, probs) in strategy {
        let street = infoset_key_street(key);
        let s_idx = get_stack_idx(key);
        if (ROUND_PREFLOP..=ROUND_RIVER).contains(&street) {
            let bucket_tok = extract_bucket_token(key, street);
            if street >= ROUND_FLOP
                && let Some(ref b) = bucket_tok
                && let Ok(num) = b.parse::<usize>()
            {
                summary.postflop_buckets.insert(num);
            }
            if street == ROUND_FLOP {
                match extract_flop_texture(key) {
                    Some('d') => summary.flop_tex_counts[0] += 1,
                    Some('w') => summary.flop_tex_counts[1] += 1,
                    Some('p') => summary.flop_tex_counts[2] += 1,
                    Some('m') => summary.flop_tex_counts[3] += 1,
                    _ => summary.flop_tex_counts[4] += 1,
                }
            } else if street == ROUND_TURN {
                match extract_turn_texture(key) {
                    Some('c') => summary.turn_tex_counts[0] += 1,
                    Some('p') => summary.turn_tex_counts[1] += 1,
                    Some('x') => summary.turn_tex_counts[2] += 1,
                    _ => summary.turn_tex_counts[3] += 1,
                }
            }
            summary.stats[(street - 1) as usize].add(probs, bucket_tok);
            let ss = &mut summary.stack_stats[s_idx];
            ss.total += 1;
            ss.by_street[(street - 1) as usize] += 1;
            if probs.iter().copied().fold(0.0f64, f64::max) >= 0.95 {
                ss.pure_count += 1;
            }
        }

        if let Some(pat) = pattern
            && key.contains(pat)
        {
            matches.push((key, probs));
        }
    }

    (summary, matches)
}

fn print_street_distribution(summary: &ModelSummary, total_infosets: usize) {
    println!("+---------------+----------+---------------+------------+--------------+");
    println!("| Street        |  Buckets |      Infosets |    Share % | Pure Actions |");
    println!("+---------------+----------+---------------+------------+--------------+");
    for s in 1..=4 {
        let st = &summary.stats[(s - 1) as usize];
        let pct = if total_infosets > 0 {
            (st.count as f64 * 100.0) / total_infosets as f64
        } else {
            0.0
        };
        let pure_pct = if st.count > 0 {
            (st.pure_count as f64 * 100.0) / st.count as f64
        } else {
            0.0
        };
        println!(
            "| {:<13} | {:>8} | {:>13} | {:>9.2}% | {:>10.1}% |",
            street_name(s),
            st.unique_buckets.len(),
            st.count,
            pct,
            pure_pct
        );
    }
    println!("+---------------+----------+---------------+------------+--------------+");
    println!(
        "| TOTAL         | {:>8} | {:>13} |    100.00% |              |",
        summary.postflop_buckets.len(),
        total_infosets
    );
    println!("+---------------+----------+---------------+------------+--------------+\n");
}

fn print_stack_and_texture_distribution(summary: &ModelSummary, total_infosets: usize) {
    println!("Stack Depth Distribution:");
    println!(
        "+---------------+---------+----------+----------+----------+-----------+----------+--------+"
    );
    println!(
        "| Stack Depth   | Preflop |     Flop |     Turn |    River |     Total |  Share % | Pure % |"
    );
    println!(
        "+---------------+---------+----------+----------+----------+-----------+----------+--------+"
    );
    for (idx, ss) in summary.stack_stats.iter().enumerate() {
        if ss.total == 0 {
            continue;
        }
        let share_pct = if total_infosets > 0 {
            (ss.total as f64 * 100.0) / total_infosets as f64
        } else {
            0.0
        };
        let pure_pct = (ss.pure_count as f64 * 100.0) / ss.total as f64;
        println!(
            "| {:<13} | {:>7} | {:>8} | {:>8} | {:>8} | {:>9} | {:>7.2}% | {:>5.1}% |",
            stack_label(idx),
            ss.by_street[0],
            ss.by_street[1],
            ss.by_street[2],
            ss.by_street[3],
            ss.total,
            share_pct,
            pure_pct
        );
    }
    println!(
        "+---------------+---------+----------+----------+----------+-----------+----------+--------+"
    );

    let textured_flop_total: usize = summary.flop_tex_counts[..4].iter().sum();
    if textured_flop_total > 0 {
        println!(
            "Flop Textures:  Dry(d)={} | Wet(w)={} | Paired(p)={} | Monotone(m)={} | Untextured={}",
            summary.flop_tex_counts[0],
            summary.flop_tex_counts[1],
            summary.flop_tex_counts[2],
            summary.flop_tex_counts[3],
            summary.flop_tex_counts[4],
        );
    }
    let textured_turn_total: usize = summary.turn_tex_counts[..3].iter().sum();
    if textured_turn_total > 0 {
        println!(
            "Turn Textures:  Clean(c)={} | Paired(p)={} | Danger(x)={} | Untextured={}\n",
            summary.turn_tex_counts[0],
            summary.turn_tex_counts[1],
            summary.turn_tex_counts[2],
            summary.turn_tex_counts[3],
        );
    } else {
        println!();
    }
}

fn print_action_distributions(stats: &[StreetStats; 4]) {
    println!("Average Action Distributions by Street:");
    println!(
        "+----------+--------+------------+-----------+-----------+-----------+-----------+----------+--------+"
    );
    println!(
        "| Street   |   Fold | Check/Call | Raise Min | Raise 50% | Raise 75% | Raise Pot | Raise OB | All-In |"
    );
    println!(
        "+----------+--------+------------+-----------+-----------+-----------+-----------+----------+--------+"
    );
    for s in 1..=4 {
        let st = &stats[(s - 1) as usize];
        let n = st.count.max(1) as f64;
        let f = (st.action_sums[HoldemAction::Fold.as_usize()] / n) * 100.0;
        let c = (st.action_sums[HoldemAction::CallCheck.as_usize()] / n) * 100.0;
        let r_min = (st.action_sums[HoldemAction::RaiseMin.as_usize()] / n) * 100.0;
        let r_3rd = (st.action_sums[HoldemAction::RaiseThirdPot.as_usize()] / n) * 100.0;
        let r_half = (st.action_sums[HoldemAction::RaiseHalfPot.as_usize()] / n) * 100.0;
        let r_pot = (st.action_sums[HoldemAction::RaisePot.as_usize()] / n) * 100.0;
        let r_ob = (st.action_sums[HoldemAction::RaiseOverbet.as_usize()] / n) * 100.0;
        let r_allin = (st.action_sums[HoldemAction::AllIn.as_usize()] / n) * 100.0;
        println!(
            "| {:<8} | {:>5.1}% | {:>9.1}% | {:>8.1}% | {:>8.1}% | {:>8.1}% | {:>8.1}% | {:>7.1}% | {:>5.1}% |",
            street_name(s),
            f,
            c,
            r_min,
            r_3rd,
            r_half,
            r_pot,
            r_ob,
            r_allin
        );
    }
    println!(
        "+----------+--------+------------+-----------+-----------+-----------+-----------+----------+--------+\n"
    );
}

fn print_pattern_matches(pattern: &str, matches: &mut [(&String, &Vec<f64>)], limit: usize) {
    println!(
        "Matching Infosets for pattern '{}' (found {}):",
        pattern,
        matches.len()
    );
    matches.sort_by(|a, b| a.0.cmp(b.0));
    let shown = matches.len().min(limit);
    for &(k, probs) in matches.iter().take(shown) {
        print!("  • {k:<32} => [");
        for (i, &p) in probs.iter().enumerate() {
            if i > 0 {
                print!(", ");
            }
            print!("{}: {:.1}%", action_name(i), p * 100.0);
        }
        println!("]");
    }
    if matches.len() > shown {
        println!("  ... and {} more matching keys", matches.len() - shown);
    }
    println!();
}

fn has_cbin_header(path: &Path) -> bool {
    let Ok(mut f) = File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic).is_ok()
        && (&magic == COMPACT_MAGIC || &magic == COMPACT_MAGIC_V2 || &magic == COMPACT_MAGIC_V3)
}

fn analyze_compact_model(
    strategy_path: &str,
    pattern: Option<&str>,
    file_size: u64,
) -> Result<(), Box<dyn std::error::Error>> {
    let start = Instant::now();
    let (compact, idx_opt) = CompactStrategy::load_cbin_mmap_with_index(strategy_path)?;
    let load_time = start.elapsed();
    let total_infosets = compact.len();

    println!("Format:       Compact Quantized `.cbin` (hash-indexed)");
    println!("Load Time:    {load_time:.2?}");
    println!("Zero-Copy:    {}", compact.is_mmap());
    println!("Total Nodes:  {total_infosets} infosets");
    println!(
        "RAM Payload:  {} (zero heap strings)",
        format_bytes(compact.ram_bytes() as u64)
    );
    let _ = file_size;

    let mut action_sums = [0.0f64; HOLDEM_NUM_ACTIONS];
    let mut pure_count = 0usize;
    for q in compact.iter_quantized() {
        let p = dequantize_probs(*q);
        let mut max_p = 0.0f64;
        for (sum, val) in action_sums.iter_mut().zip(p) {
            *sum += val;
            if val > max_p {
                max_p = val;
            }
        }
        if max_p >= 0.95 {
            pure_count += 1;
        }
    }
    let n = total_infosets.max(1) as f64;
    let pure_pct = (pure_count as f64 * 100.0) / n;
    println!("Pure (>=95%): {pure_count} ({pure_pct:.1}%)\n");
    println!("Aggregate Action Frequencies (all {total_infosets} hashed infosets):");
    for (a, &sum) in action_sums.iter().enumerate() {
        println!("  • {:<12}: {:>5.1}%", action_name(a), (sum / n) * 100.0);
    }
    println!();

    if let Some(ref idx) = idx_opt {
        let pf_filled = idx.preflop_slots().iter().filter(|s| s.is_some()).count();
        println!("Embedded Fallback Index:");
        println!("  • Preflop     : {pf_filled}/{NUM_PREFLOP_BUCKETS} hands");
        for (street_idx, label) in [(0, "Flop"), (1, "Turn"), (2, "River")] {
            let mut check_cnt = 0usize;
            let mut bet_cnt = 0usize;
            for b in 0..NUM_EXTENDED_EQUITY_BUCKETS {
                if idx.street_slot(street_idx, false, b).is_some() {
                    check_cnt += 1;
                }
                if idx.street_slot(street_idx, true, b).is_some() {
                    bet_cnt += 1;
                }
            }
            println!(
                "  • {label:<11} : check={check_cnt}/{NUM_EXTENDED_EQUITY_BUCKETS}, bet={bet_cnt}/{NUM_EXTENDED_EQUITY_BUCKETS}"
            );
        }
        println!();
    }

    if let Some(pat) = pattern {
        if let Some(p) = compact.get_by_key(pat) {
            print!("Exact key hash lookup '{pat}' => [");
            for (i, val) in p.iter().enumerate() {
                if i > 0 {
                    print!(", ");
                }
                print!("{}: {:.1}%", action_name(i), val * 100.0);
            }
            println!("]\n");
        } else {
            println!(
                "Key hash lookup '{pat}' not found (compact `.cbin` stores 64-bit hashes, not substrings).\n"
            );
        }
    }

    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let strategy_path = resolve_holdem_strategy_path(args.strategy.as_deref());
    let path = Path::new(&strategy_path);

    if !path.exists() {
        eprintln!("Error: Strategy file '{strategy_path}' not found!");
        std::process::exit(1);
    }

    let file_size = File::open(path)?.metadata()?.len();

    println!("============================================================");
    println!("        LIL-POKER MCCFR MODEL ANALYZER & INSPECTOR          ");
    println!("============================================================");
    println!("File:         {strategy_path}");
    println!("File Size:    {}", format_bytes(file_size));

    if has_cbin_header(path) {
        return analyze_compact_model(&strategy_path, args.pattern.as_deref(), file_size);
    }

    let start = Instant::now();
    let strategy = HoldemMCCFRSolver::load_strategy_from_file(&strategy_path)?;
    let load_time = start.elapsed();
    let total_infosets = strategy.len();

    println!("Load Time:    {load_time:.2?}");
    println!("Total Nodes:  {total_infosets} infosets");
    let est_ram = (estimate_strategy_ram_mb(total_infosets) * 1024.0 * 1024.0) as u64;
    println!("RAM Estimate: {}", format_bytes(est_ram));

    let (summary, mut matches) = collect_model_stats(&strategy, args.pattern.as_deref());
    println!(
        "Buckets:      {} postflop | {} preflop hands",
        summary.postflop_buckets.len(),
        summary.stats[0].unique_buckets.len()
    );
    println!("------------------------------------------------------------\n");

    print_street_distribution(&summary, total_infosets);
    print_stack_and_texture_distribution(&summary, total_infosets);
    print_action_distributions(&summary.stats);

    if let Some(ref pat) = args.pattern {
        print_pattern_matches(pat, &mut matches, args.limit);
    }

    Ok(())
}
