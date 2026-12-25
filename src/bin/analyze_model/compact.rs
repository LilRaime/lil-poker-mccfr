/*! Compact Runtime (`.cbin` `LPCM0001..3`) and 6-Max Preflop (`LP6M0001`) Model Analyzers. */

use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::time::Instant;

use super::{action_name, format_bytes};
use lil_poker_mccfr::{
    cfr::{
        EMD_MAGIC, EmdAbstraction, PF6_ALL_IN, PF6_CALL, PF6_FOLD, PF6_NUM_ACTIONS, PF6_RAISE,
        PFHU_ALL_IN, PFHU_CALL, PFHU_FOLD, PFHU_NUM_ACTIONS, PFHU_RAISE_LARGE, PFHU_RAISE_SMALL,
        Preflop6MaxLine, Preflop6MaxModel, PreflopHuLine, PreflopHuModel,
        abstraction::preflop_bucket_from_name,
        preflop_6max::{PF6_SEAT_NAMES, PREFLOP_6MAX_MAGIC},
        preflop_hu::PREFLOP_HU_MAGIC,
    },
    game::config::{HOLDEM_NUM_ACTIONS, NUM_PREFLOP_BUCKETS, ROUND_FLOP, ROUND_RIVER, ROUND_TURN},
    live::parse_card_str,
    sim::{
        COMPACT_MAGIC, COMPACT_MAGIC_V2, COMPACT_MAGIC_V3, COMPACT_MAGIC_V4, COMPACT_MAGIC_V5,
        CompactStrategy, dequantize_probs,
    },
};

pub(crate) fn has_emd_header(path: &Path) -> bool {
    let Ok(mut f) = File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic).is_ok() && &magic == EMD_MAGIC
}

pub(crate) fn has_pf6_header(path: &Path) -> bool {
    let Ok(mut f) = File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic).is_ok() && &magic == PREFLOP_6MAX_MAGIC
}

pub(crate) fn has_pfhu_header(path: &Path) -> bool {
    let Ok(mut f) = File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic).is_ok() && &magic == PREFLOP_HU_MAGIC
}

pub(crate) fn has_cbin_header(path: &Path) -> bool {
    let Ok(mut f) = File::open(path) else {
        return false;
    };
    let mut magic = [0u8; 8];
    f.read_exact(&mut magic).is_ok()
        && (&magic == COMPACT_MAGIC
            || &magic == COMPACT_MAGIC_V2
            || &magic == COMPACT_MAGIC_V3
            || &magic == COMPACT_MAGIC_V4
            || &magic == COMPACT_MAGIC_V5)
}

pub(crate) fn analyze_emd_abstraction_model(
    path: &str,
    pattern: Option<&str>,
) -> Result<(), Box<dyn std::error::Error>> {
    let start = Instant::now();
    let emd = EmdAbstraction::load_from_file(path)?;
    let load_time = start.elapsed();

    println!("Format:       K-Means + EMD Abstraction (LPEM0001)");
    println!("Load Time:    {load_time:.2?}");
    println!("Clusters/St:  {}", emd.num_buckets());
    println!("Flop Orbits:  {}", emd.flop_lut.len());
    println!(
        "Flop LUT RAM: {}",
        format_bytes(emd.flop_lut.ram_bytes() as u64)
    );
    println!("Total RAM:    {}", format_bytes(emd.ram_bytes() as u64));

    for (label, means) in [
        ("Turn EHS", emd.turn_means()),
        ("River OCHS", emd.river_means()),
    ] {
        if !means.is_empty() {
            let n = means.len();
            println!(
                "{label:<13}: min={:.3} | p25={:.3} | p50={:.3} | p75={:.3} | max={:.3}",
                means[0],
                means[n / 4],
                means[n / 2],
                means[(n * 3) / 4],
                means[n - 1]
            );
        }
    }
    println!();

    if let Some(spec) = pattern
        && let Some((h_str, b_str)) = spec.split_once('|')
        && let (Some(h0), Some(h1)) = (
            h_str.get(0..2).and_then(parse_card_str),
            h_str.get(2..4).and_then(parse_card_str),
        )
    {
        let mut board = Vec::with_capacity(5);
        for i in (0..b_str.len()).step_by(2) {
            if let Some(c) = b_str.get(i..i + 2).and_then(parse_card_str) {
                board.push(c);
            }
        }
        let round = match board.len() {
            3 => ROUND_FLOP,
            4 => ROUND_TURN,
            5 => ROUND_RIVER,
            _ => 0,
        };
        if round >= ROUND_FLOP {
            let b = emd.bucket(round, [h0, h1], &board);
            println!("Hand Lookup '{spec}' => E{b:03}\n");
        }
    }

    Ok(())
}

fn pf6_action_name(idx: usize) -> &'static str {
    match idx as u8 {
        PF6_FOLD => "Fold",
        PF6_CALL => "Call/Limp",
        PF6_RAISE => "Raise",
        PF6_ALL_IN => "All-In",
        _ => "Other",
    }
}

fn print_pf6_hand_lookup(model: &Preflop6MaxModel, pat: &str) {
    let trimmed = pat.trim();
    let Some(hand_idx) = preflop_bucket_from_name(trimmed) else {
        println!(
            "Pattern '{trimmed}' is not a canonical preflop hand (e.g. -p AA, -p A5s, -p KQo, -p 72o).\n"
        );
        return;
    };
    let empty = Preflop6MaxLine::new();
    let mut bb_vs_utg = Preflop6MaxLine::new();
    bb_vs_utg.push(0, PF6_RAISE);
    let mut bb_vs_btn = Preflop6MaxLine::new();
    bb_vs_btn.push(3, PF6_RAISE);
    let mut sb_vs_btn = Preflop6MaxLine::new();
    sb_vs_btn.push(3, PF6_RAISE);

    println!("Hand Lookup: {trimmed} (bucket {hand_idx})");
    for &stack_bb in model.stacks_bb() {
        println!("  [{stack_bb:>3} BB]");
        for seat in 0u8..5 {
            if let Some(p) = model.lookup_exact(stack_bb, seat, hand_idx, &empty) {
                println!(
                    "    RFI {:>3}       : Fold {:>5.1}% | Limp {:>5.1}% | Raise {:>5.1}% | Jam {:>5.1}%",
                    PF6_SEAT_NAMES[seat as usize],
                    p[PF6_FOLD as usize] * 100.0,
                    p[PF6_CALL as usize] * 100.0,
                    p[PF6_RAISE as usize] * 100.0,
                    p[PF6_ALL_IN as usize] * 100.0,
                );
            }
        }
        for (label, seat, line) in [
            ("BB vs UTG", 5u8, &bb_vs_utg),
            ("BB vs BTN", 5u8, &bb_vs_btn),
            ("SB vs BTN", 4u8, &sb_vs_btn),
        ] {
            if let Some(p) = model.lookup_exact(stack_bb, seat, hand_idx, line) {
                println!(
                    "    {label:<13}: Fold {:>5.1}% | Call {:>5.1}% | 3Bet  {:>5.1}% | Jam {:>5.1}%",
                    p[PF6_FOLD as usize] * 100.0,
                    p[PF6_CALL as usize] * 100.0,
                    p[PF6_RAISE as usize] * 100.0,
                    p[PF6_ALL_IN as usize] * 100.0,
                );
            }
        }
    }
    println!();
}

pub(crate) fn analyze_preflop_6max_model(
    strategy_path: &str,
    pattern: Option<&str>,
) -> Result<(), Box<dyn std::error::Error>> {
    let start = Instant::now();
    let model = Preflop6MaxModel::load_from_file(strategy_path)?;
    let load_time = start.elapsed();
    let total_infosets = model.len();

    println!("Format:       6-Max Preflop Equilibrium `.cbin` (LP6M0001)");
    println!("Load Time:    {load_time:.2?}");
    println!("Total Nodes:  {total_infosets} infosets");
    println!("RAM Payload:  {}", format_bytes(model.ram_bytes() as u64));
    println!("Stacks (BB):  {:?}", model.stacks_bb());

    let mut action_sums = [0.0f64; PF6_NUM_ACTIONS];
    let mut pure_count = 0usize;
    for p in model.iter_probs() {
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
    println!("Aggregate Action Frequencies (all {total_infosets} infosets):");
    for (a, &sum) in action_sums.iter().enumerate() {
        println!(
            "  • {:<12}: {:>5.1}%",
            pf6_action_name(a),
            (sum / n) * 100.0
        );
    }
    println!();

    for &stack_bb in model.stacks_bb() {
        println!("{}", model.format_chart_summary(stack_bb));
    }

    if let Some(pat) = pattern {
        print_pf6_hand_lookup(&model, pat);
    }

    Ok(())
}

fn pfhu_action_name(idx: usize) -> &'static str {
    match idx as u8 {
        PFHU_FOLD => "Fold",
        PFHU_CALL => "Call/Limp",
        PFHU_RAISE_SMALL => "Raise Sm",
        PFHU_RAISE_LARGE => "Raise Lg",
        PFHU_ALL_IN => "All-In",
        _ => "Other",
    }
}

fn print_pfhu_hand_lookup(model: &PreflopHuModel, pat: &str) {
    let trimmed = pat.trim();
    let Some(hand_idx) = preflop_bucket_from_name(trimmed) else {
        println!(
            "Pattern '{trimmed}' is not a canonical preflop hand (e.g. -p AA, -p A5s, -p KQo, -p 72o).\n"
        );
        return;
    };
    let empty = PreflopHuLine::new();
    let mut bb_vs_limp = PreflopHuLine::new();
    bb_vs_limp.push(PFHU_CALL);
    let mut bb_vs_open = PreflopHuLine::new();
    bb_vs_open.push(PFHU_RAISE_SMALL);
    let mut sb_vs_3bet = PreflopHuLine::new();
    sb_vs_3bet.push(PFHU_RAISE_SMALL);
    sb_vs_3bet.push(PFHU_RAISE_SMALL);

    println!("Hand Lookup: {trimmed} (bucket {hand_idx})");
    for &stack_bb in model.stacks_bb() {
        println!("  [{stack_bb:>3} BB]");
        for (label, player, line) in [
            ("SB RFI", 0u8, &empty),
            ("BB vs limp", 1u8, &bb_vs_limp),
            ("BB vs 2.25x", 1u8, &bb_vs_open),
            ("SB vs 3bet", 0u8, &sb_vs_3bet),
        ] {
            if let Some(p) = model.lookup_exact(stack_bb, player, hand_idx, line) {
                println!(
                    "    {label:<12}: Fold {:>5.1}% | Call {:>5.1}% | R_Sm {:>5.1}% | R_Lg {:>5.1}% | Jam {:>5.1}%",
                    p[PFHU_FOLD as usize] * 100.0,
                    p[PFHU_CALL as usize] * 100.0,
                    p[PFHU_RAISE_SMALL as usize] * 100.0,
                    p[PFHU_RAISE_LARGE as usize] * 100.0,
                    p[PFHU_ALL_IN as usize] * 100.0,
                );
            }
        }
    }
    println!();
}

pub(crate) fn analyze_preflop_hu_model(
    strategy_path: &str,
    pattern: Option<&str>,
) -> Result<(), Box<dyn std::error::Error>> {
    let start = Instant::now();
    let model = PreflopHuModel::load_from_file(strategy_path)?;
    let load_time = start.elapsed();
    let total_infosets = model.len();

    println!("Format:       HU Preflop Equilibrium `.cbin` (LPHU0001)");
    println!("Load Time:    {load_time:.2?}");
    println!("Total Nodes:  {total_infosets} infosets");
    println!("RAM Payload:  {}", format_bytes(model.ram_bytes() as u64));
    println!("Stacks (BB):  {:?}", model.stacks_bb());

    let mut action_sums = [0.0f64; PFHU_NUM_ACTIONS];
    let mut pure_count = 0usize;
    for p in model.iter_probs() {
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
    println!("Aggregate Action Frequencies (all {total_infosets} infosets):");
    for (a, &sum) in action_sums.iter().enumerate() {
        println!(
            "  • {:<12}: {:>5.1}%",
            pfhu_action_name(a),
            (sum / n) * 100.0
        );
    }
    println!();

    for &stack_bb in model.stacks_bb() {
        println!("{}", model.format_chart_summary(stack_bb));
    }

    if let Some(pat) = pattern {
        print_pfhu_hand_lookup(&model, pat);
    }

    Ok(())
}

pub(crate) fn analyze_compact_model(
    strategy_path: &str,
    pattern: Option<&str>,
    file_size: u64,
) -> Result<(), Box<dyn std::error::Error>> {
    let start = Instant::now();
    let (compact, idx_opt) = CompactStrategy::load_cbin_mmap_with_index(strategy_path)?;
    let load_time = start.elapsed();
    let total_infosets = compact.len();

    if let Some(emd) = compact.emd_table() {
        println!(
            "Format:       Compact Quantized `.cbin` EMD (LPCM0005, self-contained, hash-indexed)"
        );
        println!(
            "Embedded EMD: {} clusters/st, {} flop orbits ({})",
            emd.num_buckets(),
            emd.flop_lut.len(),
            format_bytes(emd.ram_bytes() as u64)
        );
    } else if compact.is_emd() {
        println!("Format:       Compact Quantized `.cbin` EMD (LPCM0004, hash-indexed)");
    } else {
        println!("Format:       Compact Quantized `.cbin` (hash-indexed)");
    }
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
        let b_count = idx.bucket_count();
        println!("Embedded Fallback Index:");
        println!("  • Preflop     : {pf_filled}/{NUM_PREFLOP_BUCKETS} hands");
        for (street_idx, label) in [(0, "Flop"), (1, "Turn"), (2, "River")] {
            let mut check_cnt = 0usize;
            let mut bet_cnt = 0usize;
            for b in 0..b_count {
                if idx.street_slot(street_idx, false, b).is_some() {
                    check_cnt += 1;
                }
                if idx.street_slot(street_idx, true, b).is_some() {
                    bet_cnt += 1;
                }
            }
            println!("  • {label:<11} : check={check_cnt}/{b_count}, bet={bet_cnt}/{b_count}");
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
