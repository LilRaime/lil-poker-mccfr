/*! Hold'em Evaluation Benchmark Dispatch Modes */

use lil_poker_mccfr::{
    cfr::{GuardSet, GuardTuning, StrategyLookupIndex, parse_icm_payouts},
    game::config::BIG_BLIND,
    sim::{
        BlindScheduleConfig, CompactStrategy, GauntletConfig, HoldemBenchmarkConfig,
        MultiwayBenchmarkConfig, OpponentArchetype, run_holdem_benchmark_preloaded,
        run_holdem_blind_schedule_benchmark_preloaded, run_holdem_gauntlet_benchmark_preloaded,
        run_holdem_multiway_benchmark,
    },
};

use super::{Args, EvalTarget, eval_stacks};

pub(crate) fn print_holdem_banner(
    args: &Args,
    strategy_path: &str,
    hands: u64,
    disabled_guards: GuardSet,
) {
    println!("============================================================");
    println!("     ♠️  lil-poker-mccfr: Texas Hold'em Evaluation Harness  ♥️   ");
    println!("============================================================");
    println!("Strategy Model        : {strategy_path}");
    println!("Opponent Archetype    : {}", args.opponent.banner_name());
    if let Some(ref opp_strat) = args.opp_strategy {
        println!("Opponent Strategy     : {opp_strat}");
    }
    println!("Total Duplicate Deals : {hands}");
    println!(
        "Duplicate Mode        : {}",
        if args.duplicate {
            "Active (Reverse Seats)"
        } else {
            "Single Dealing"
        }
    );
    println!(
        "Subgame Search        : {}",
        if args.subgame { "Enabled" } else { "Disabled" }
    );
    println!("Exploitation Factor   : {:.2}", args.exploit_factor);
    if args.blind_schedule {
        println!(
            "Blind Schedule        : Active ({} hands per level)",
            args.level_hands.max(2)
        );
    } else if args.stack_sweep {
        println!("Stack Depth           : Sweep [15 BB, 30 BB, 100 BB]");
    } else {
        println!("Stack Depth           : {} BB", args.stack_bb.max(2));
    }
    if let Some(s) = args.seed {
        println!("Deterministic Seed    : {s}");
    }
    if !disabled_guards.is_empty() {
        println!("Disabled Guards       : {disabled_guards:?}");
    }
    println!("============================================================\n");
}

fn load_strategy_checked(
    flag: &str,
    path: &str,
    explicit: bool,
) -> Option<(CompactStrategy, StrategyLookupIndex)> {
    if let Some(pair) = CompactStrategy::load_any_if_exists(path) {
        return Some(pair);
    }
    if explicit {
        eprintln!(
            "[evaluate] Error: Failed to load {flag} model '{path}' (missing or invalid format)."
        );
        std::process::exit(1);
    }
    eprintln!(
        "[evaluate] Warning: Default strategy '{path}' not found — using fallback heuristics."
    );
    None
}

pub(crate) fn run_blind_schedule_mode(
    args: &Args,
    strategy_path: &str,
    hands: u64,
    disabled_guards: GuardSet,
) {
    let loaded = load_strategy_checked("--strategy", strategy_path, args.strategy.is_some());
    let strategy = loaded.as_ref().map(|(s, _)| s);
    let strategy_index = loaded.as_ref().map(|(_, idx)| idx);
    if args.opponent != EvalTarget::Gauntlet {
        let opp_archetype = match args.opponent {
            EvalTarget::Archetype(a) => a,
            _ => OpponentArchetype::Tag,
        };
        let loaded_opp = args
            .opp_strategy
            .as_deref()
            .and_then(|p| load_strategy_checked("--opp-strategy", p, true))
            .map(|(s, _)| s);
        let opp_ref = loaded_opp
            .as_ref()
            .or_else(|| opp_archetype.is_self_play().then_some(strategy).flatten());
        let _ = run_holdem_blind_schedule_benchmark_preloaded(
            &BlindScheduleConfig {
                strategy_path,
                total_deals: hands,
                hands_per_level: args.level_hands,
                enable_subgame_search: args.subgame,
                opp_archetype,
                opp_strategy_path: args.opp_strategy.as_deref(),
                exploit_factor: args.exploit_factor,
                seed: args.seed,
                disabled_guards,
                preflop_hu_path: args.preflop_hu.as_deref(),
                disable_preflop_hu: args.no_preflop_hu,
                quiet: false,
            },
            strategy,
            strategy_index,
            opp_ref,
        );
        return;
    }

    let archetypes = OpponentArchetype::GAUNTLET_ROSTER;
    let mut total_bb100 = 0.0;
    println!(
        "=== Rising-BB Blind Schedule Gauntlet ({} hands/level) ===",
        args.level_hands.max(2)
    );
    for (idx, &arch) in archetypes.iter().enumerate() {
        let s = args
            .seed
            .or(Some(2026))
            .map(|v| v.wrapping_add((idx as u64 + 1) * 10_007));
        let opp_ref = arch.is_self_play().then_some(strategy).flatten();
        let res = run_holdem_blind_schedule_benchmark_preloaded(
            &BlindScheduleConfig {
                strategy_path,
                total_deals: hands,
                hands_per_level: args.level_hands,
                enable_subgame_search: args.subgame,
                opp_archetype: arch,
                exploit_factor: args.exploit_factor,
                seed: s,
                disabled_guards,
                preflop_hu_path: args.preflop_hu.as_deref(),
                disable_preflop_hu: args.no_preflop_hu,
                quiet: true,
                ..Default::default()
            },
            strategy,
            strategy_index,
            opp_ref,
        );
        total_bb100 += res.win_rate_bb100;
        println!(
            "  {:<18} | {:>+8.2} bb/100 | CI [{:>+7.2}, {:>+7.2}] | SB {:>+7.2} | BB {:>+7.2}",
            arch.banner_name(),
            res.win_rate_bb100,
            res.ci_95_bb100.0,
            res.ci_95_bb100.1,
            res.sb_win_rate_bb100,
            res.bb_win_rate_bb100
        );
    }
    println!(
        "  GAUNTLET AVERAGE   : {:>+8.2} bb/100",
        total_bb100 / archetypes.len() as f64
    );
}

pub(crate) fn run_multiway_mode(
    args: &Args,
    strategy_path: &str,
    hands: u64,
    disabled_guards: GuardSet,
) {
    let icm_payouts = match args.icm_payouts.as_deref() {
        Some(spec) => match parse_icm_payouts(spec) {
            Ok(v) => Some(v),
            Err(err) => {
                eprintln!("[evaluate] Invalid --icm-payouts '{spec}': {err}");
                std::process::exit(2);
            }
        },
        None => None,
    };
    let stacks = eval_stacks(args);
    let mut rows = Vec::with_capacity(stacks.len());
    for bb in stacks {
        let chips = (bb as i32) * BIG_BLIND;
        let wr = run_holdem_multiway_benchmark(&MultiwayBenchmarkConfig {
            strategy_path,
            total_deals: hands,
            enable_subgame_search: args.subgame,
            exploit_factor: args.exploit_factor,
            seed: args.seed,
            stack_size: chips,
            icm_payouts: icm_payouts.as_deref(),
            disabled_guards,
            preflop_6max_path: args.preflop_6max.as_deref(),
            disable_preflop_6max: args.no_preflop_6max,
        });
        rows.push((bb, wr));
    }
    if args.stack_sweep {
        println!("=== 6-Max Stack Sweep Summary ===");
        for (bb, wr) in rows {
            println!("  {bb:>3} BB : {wr:+.2} bb/100");
        }
    }
}

pub(crate) fn run_gauntlet_mode(
    args: &Args,
    strategy_path: &str,
    hands: u64,
    disabled_guards: GuardSet,
    guard_tuning: GuardTuning,
) {
    let loaded = load_strategy_checked("--strategy", strategy_path, args.strategy.is_some());
    let strategy = loaded.as_ref().map(|(s, _)| s);
    let strategy_index = loaded.as_ref().map(|(_, idx)| idx);
    let stacks = eval_stacks(args);
    let mut rows = Vec::with_capacity(stacks.len());
    let default_seed = if args.stack_sweep { 1337 } else { 2026 };
    for bb in stacks {
        let chips = (bb as i32) * BIG_BLIND;
        let res = run_holdem_gauntlet_benchmark_preloaded(
            &GauntletConfig {
                strategy_path,
                deals_per_archetype: hands,
                enable_subgame_search: args.subgame,
                exploit_factor: args.exploit_factor,
                base_seed: args.seed.or(Some(default_seed)),
                disabled_guards,
                guard_tuning,
                quiet: false,
                stack_size: chips,
                subgame_iterations: args.subgame_iters,
                subgame_flop_trigger_pot: args.subgame_flop_bb.max(0) * BIG_BLIND,
                preflop_hu_path: args.preflop_hu.as_deref(),
                disable_preflop_hu: args.no_preflop_hu,
            },
            strategy,
            strategy_index,
        );
        let avg = if res.is_empty() {
            0.0
        } else {
            res.iter().map(|(_, r)| r.win_rate_bb100).sum::<f64>() / res.len() as f64
        };
        rows.push((bb, avg));
    }
    if args.stack_sweep {
        println!("=== Gauntlet Stack Sweep Summary ===");
        for (bb, avg) in rows {
            println!("  {bb:>3} BB Average : {avg:+.2} bb/100");
        }
    }
}

pub(crate) fn run_standard_holdem_mode(
    args: &Args,
    strategy_path: &str,
    hands: u64,
    disabled_guards: GuardSet,
    guard_tuning: GuardTuning,
) {
    let opp_archetype = match args.opponent {
        EvalTarget::Archetype(arch) => arch,
        _ => OpponentArchetype::Tag,
    };
    let eff_opponent = if !args.stack_sweep
        && args.opp_strategy.is_some()
        && opp_archetype == OpponentArchetype::Tag
    {
        OpponentArchetype::SelfPlay
    } else {
        opp_archetype
    };
    let loaded = load_strategy_checked("--strategy", strategy_path, args.strategy.is_some());
    let strategy = loaded.as_ref().map(|(s, _)| s);
    let strategy_index = loaded.as_ref().map(|(_, idx)| idx);
    let loaded_opp = args
        .opp_strategy
        .as_deref()
        .and_then(|p| load_strategy_checked("--opp-strategy", p, true))
        .map(|(s, _)| s);
    let opp_ref = loaded_opp
        .as_ref()
        .or_else(|| eff_opponent.is_self_play().then_some(strategy).flatten());
    let stacks = eval_stacks(args);
    let mut rows = Vec::with_capacity(stacks.len());
    for bb in stacks {
        let chips = (bb as i32) * BIG_BLIND;
        if args.stack_sweep {
            println!("--- Stack Sweep: {bb} BB ---");
        }
        let res = run_holdem_benchmark_preloaded(
            &HoldemBenchmarkConfig {
                strategy_path,
                total_episodes: hands,
                enable_subgame_search: args.subgame,
                opp_archetype: eff_opponent,
                opp_strategy_path: args.opp_strategy.as_deref(),
                duplicate_mode: args.duplicate,
                exploit_factor: args.exploit_factor,
                seed: args.seed,
                disabled_guards,
                guard_tuning,
                stack_size: chips,
                quiet: false,
                subgame_iterations: args.subgame_iters,
                subgame_flop_trigger_pot: args.subgame_flop_bb.max(0) * BIG_BLIND,
                preflop_hu_path: args.preflop_hu.as_deref(),
                disable_preflop_hu: args.no_preflop_hu,
                ..Default::default()
            },
            strategy,
            strategy_index,
            opp_ref,
        );
        rows.push((bb, res));
    }
    if args.stack_sweep {
        println!(
            "\n=== Stack Sweep Summary (vs {}) ===",
            opp_archetype.banner_name()
        );
        for (bb, r) in rows {
            println!(
                "  {:>3} BB : {:>+8.2} bb/100 (95% CI [{:>+7.2}, {:>+7.2}]) | SB {:>+7.2} | BB {:>+7.2}",
                bb,
                r.win_rate_bb100,
                r.ci_95_bb100.0,
                r.ci_95_bb100.1,
                r.sb_win_rate_bb100,
                r.bb_win_rate_bb100
            );
        }
    }
}

pub(crate) fn discover_elo_models(elo_dir: &str, elo_models: Option<&str>) -> Vec<String> {
    if let Some(raw) = elo_models {
        return raw
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
    }
    let mut paths = Vec::new();
    if let Ok(entries) = std::fs::read_dir(elo_dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_file()
                && p.extension().is_some_and(|e| {
                    e.eq_ignore_ascii_case("cbin") || e.eq_ignore_ascii_case("bin")
                })
            {
                paths.push(p.to_string_lossy().to_string());
            }
        }
    }
    paths.sort();
    paths
}
