/*! Evaluate a trained CFR/MCCFR strategy profile for Leduc Poker or 52-Card Texas Hold'em.
 * Features:
 *   - Tabular strategy profile inspection (preflop / postflop decisions)
 *   - Simulation against random opponent (win %, profit chips/hand, mbb/hand)
 *   - Full Best Response Exploitability (NashConv) calculation
 */

use std::str::FromStr;

use clap::Parser;
use lil_poker_mccfr::{
    cfr::{GuardSet, GuardTuning, SubgameContext, SubgameRequest, SubgameSolver},
    game::{
        config::{
            BIG_BLIND, CALL_CHECK, DEFAULT_SUBGAME_ITERATIONS, RAISE_HALF_POT, RAISE_MIN,
            ROUND_FLOP, ROUND_RIVER, ROUND_TURN, SUBGAME_FLOP_TRIGGER_POT,
        },
        holdem::{Card, Rank, RoundHistory, Suit},
    },
    sim::{
        BlindScheduleConfig, CompactStrategy, EloTournamentConfig, GauntletConfig,
        GuardTunerConfig, HoldemBenchmarkConfig, MultiwayBenchmarkConfig, OpponentArchetype,
        ReplayConfig, compute_exploitability, display_sample_strategy, load_strategy,
        resolve_holdem_strategy_path, run_guard_tuning_optimizer, run_holdem_ablation_benchmark,
        run_holdem_benchmark_preloaded, run_holdem_blind_schedule_benchmark_preloaded,
        run_holdem_elo_tournament, run_holdem_gauntlet_benchmark_preloaded,
        run_holdem_multiway_benchmark, run_live_log_replay, simulate_vs_random,
    },
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EvalTarget {
    Archetype(OpponentArchetype),
    Gauntlet,
    Multiway,
    Ablate,
    Elo,
}

impl EvalTarget {
    const fn banner_name(self) -> &'static str {
        match self {
            Self::Archetype(arch) => arch.banner_name(),
            Self::Gauntlet => "GAUNTLET",
            Self::Multiway => "MULTIWAY",
            Self::Ablate => "ABLATE",
            Self::Elo => "ELO",
        }
    }
}

impl FromStr for EvalTarget {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let trimmed = s.trim();
        if trimmed.eq_ignore_ascii_case("gauntlet") || trimmed.eq_ignore_ascii_case("all") {
            Ok(Self::Gauntlet)
        } else if trimmed.eq_ignore_ascii_case("multiway") || trimmed.eq_ignore_ascii_case("6max") {
            Ok(Self::Multiway)
        } else if trimmed.eq_ignore_ascii_case("ablate") || trimmed.eq_ignore_ascii_case("ablation")
        {
            Ok(Self::Ablate)
        } else if trimmed.eq_ignore_ascii_case("elo") {
            Ok(Self::Elo)
        } else {
            OpponentArchetype::from_str(trimmed).map(Self::Archetype)
        }
    }
}

fn parse_eval_target(raw: &str) -> Result<EvalTarget, String> {
    EvalTarget::from_str(raw)
}

/* CLI Arguments */
#[derive(Parser, Debug)]
#[command(about = "Evaluate CFR Strategy for Leduc or 52-Card Texas Hold'em Poker")]
struct Args {
    /** Game type: "leduc" or "holdem" (auto-detected if strategy path contains holdem/leduc) */
    #[arg(short, long)]
    game: Option<String>,

    /** Path to strategy JSON file */
    #[arg(short, long)]
    strategy: Option<String>,

    /** Number of hands/deals for simulation benchmark */
    #[arg(short = 'n', long)]
    hands: Option<u64>,

    /** Opponent target: tag, fish, maniac, rock, self, random, gauntlet, 6max, ablate, elo */
    #[arg(short = 'o', long, default_value = "tag", value_parser = parse_eval_target)]
    opponent: EvalTarget,

    /** Optional second strategy file for A/B testing */
    #[arg(long)]
    opp_strategy: Option<String>,

    /** Run in Duplicate Poker mode (each deal played in reverse seats to eliminate card luck) */
    #[arg(short, long, default_value_t = true, action = clap::ArgAction::Set)]
    duplicate: bool,

    /** Enable real-time subgame solving for Turn and River */
    #[arg(long)]
    subgame: bool,

    /** Opponent exploitation factor (0.0 = pure GTO, 1.0 = full exploit) */
    #[arg(long, default_value_t = 0.70)]
    exploit_factor: f64,

    /** Optional deterministic RNG seed for reproducible benchmarks */
    #[arg(long)]
    seed: Option<u64>,

    /** Optional comma-separated list of guard reason codes to disable (for ablation) */
    #[arg(long)]
    disable_guard: Option<String>,

    /** Optional JSON file overriding numerical `GuardTuning` thresholds */
    #[arg(long)]
    guard_config: Option<String>,

    /** Effective starting stack depth in Big Blinds (default: 100 BB) */
    #[arg(long, default_value_t = 100)]
    stack_bb: u32,

    /** Sweep benchmark across 15 BB, 30 BB, and 100 BB stacks */
    #[arg(long)]
    stack_sweep: bool,

    /** Simulate rising-BB tournament structure (BB steps up every --level-hands hands) */
    #[arg(long)]
    blind_schedule: bool,

    /** Hands per blind level when --blind-schedule is active (default: 20) */
    #[arg(long, default_value_t = 20)]
    level_hands: u64,

    /** Show detailed strategy profile table for key infosets */
    #[arg(short, long)]
    verbose: bool,

    /** Directory scanned for `.cbin`/`.bin` models when running `--opponent elo` */
    #[arg(long, default_value = "models")]
    elo_dir: String,

    /** Optional comma-separated strategy paths for round-robin Elo (`--opponent elo`) */
    #[arg(long)]
    elo_models: Option<String>,

    /** Run local Turn/River SubgameSolver convergence & root-regret diagnostics */
    #[arg(long, default_value_t = false)]
    subgame_diag: bool,

    /** Run automated coordinate-ascent optimization over `GuardTuning` thresholds */
    #[arg(long, default_value_t = false)]
    tune_guards: bool,

    /** Number of coordinate-ascent passes when `--tune-guards` is active */
    #[arg(long, default_value_t = 2)]
    tune_rounds: usize,

    /** Optional output JSON path for saving the tuned `GuardTuning` configuration */
    #[arg(long)]
    tune_output: Option<String>,

    /** Subgame solver iteration budget override when `--subgame` is enabled */
    #[arg(long, default_value_t = DEFAULT_SUBGAME_ITERATIONS)]
    subgame_iters: usize,

    /** Minimum pot (in BB) to trigger Flop subgame search when `--subgame` is enabled */
    #[arg(long, default_value_t = SUBGAME_FLOP_TRIGGER_POT / BIG_BLIND)]
    subgame_flop_bb: i32,

    /** Replay live match `.log` file or directory to inspect action agreement & policy diffs */
    #[arg(long)]
    replay: Option<String>,
}

fn eval_stacks(args: &Args) -> Vec<u32> {
    if args.stack_sweep {
        vec![15, 30, 100]
    } else {
        vec![args.stack_bb.max(2)]
    }
}

fn parse_disabled_guards(raw: Option<&str>) -> GuardSet {
    let Some(spec) = raw else {
        return GuardSet::EMPTY;
    };
    match GuardSet::from_disable_spec(spec) {
        Ok(set) => set,
        Err(err) => {
            eprintln!("[evaluate] Invalid --disable-guard value: {err}");
            std::process::exit(2);
        }
    }
}

fn parse_guard_tuning(raw: Option<&str>) -> GuardTuning {
    let Some(path) = raw else {
        return GuardTuning::default();
    };
    match GuardTuning::load_from_json(path) {
        Ok(cfg) => cfg,
        Err(err) => {
            eprintln!("[evaluate] Invalid --guard-config '{path}': {err}");
            std::process::exit(2);
        }
    }
}

fn print_holdem_banner(args: &Args, strategy_path: &str, hands: u64, disabled_guards: GuardSet) {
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

fn run_blind_schedule_mode(
    args: &Args,
    strategy_path: &str,
    hands: u64,
    disabled_guards: GuardSet,
) {
    let loaded = CompactStrategy::load_any_if_exists(strategy_path);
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
            .and_then(CompactStrategy::load_any_if_exists)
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

fn run_multiway_mode(args: &Args, strategy_path: &str, hands: u64) {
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

fn run_gauntlet_mode(
    args: &Args,
    strategy_path: &str,
    hands: u64,
    disabled_guards: GuardSet,
    guard_tuning: GuardTuning,
) {
    let loaded = CompactStrategy::load_any_if_exists(strategy_path);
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

fn run_standard_holdem_mode(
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
    let loaded = CompactStrategy::load_any_if_exists(strategy_path);
    let strategy = loaded.as_ref().map(|(s, _)| s);
    let strategy_index = loaded.as_ref().map(|(_, idx)| idx);
    let loaded_opp = args
        .opp_strategy
        .as_deref()
        .and_then(CompactStrategy::load_any_if_exists)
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

fn discover_elo_models(elo_dir: &str, elo_models: Option<&str>) -> Vec<String> {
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

fn run_subgame_diagnostics(strategy_path: &str) {
    let loaded = CompactStrategy::load_any_if_exists(strategy_path);
    let source = loaded.as_ref().map(|(s, _)| s);

    let flop_srp_board = [
        Card::new(Rank::Ace, Suit::Hearts),
        Card::new(Rank::Ten, Suit::Spades),
        Card::new(Rank::Four, Suit::Clubs),
    ];
    let flop_3bet_board = [
        Card::new(Rank::Ten, Suit::Diamonds),
        Card::new(Rank::Eight, Suit::Spades),
        Card::new(Rank::Two, Suit::Diamonds),
    ];
    let turn_board = [
        Card::new(Rank::Ace, Suit::Hearts),
        Card::new(Rank::Ten, Suit::Spades),
        Card::new(Rank::Four, Suit::Clubs),
        Card::new(Rank::Two, Suit::Spades),
    ];
    let river_board = [
        Card::new(Rank::Ace, Suit::Hearts),
        Card::new(Rank::Ten, Suit::Spades),
        Card::new(Rank::Four, Suit::Clubs),
        Card::new(Rank::Two, Suit::Spades),
        Card::new(Rank::Seven, Suit::Diamonds),
    ];
    let mut flop_srp_hist = [RoundHistory::new(); 4];
    flop_srp_hist[0].push(RAISE_MIN);
    flop_srp_hist[0].push(CALL_CHECK);
    flop_srp_hist[1].push(CALL_CHECK);
    let mut three_bet_hist = [RoundHistory::new(); 4];
    three_bet_hist[0].push(RAISE_MIN);
    three_bet_hist[0].push(RAISE_HALF_POT);
    three_bet_hist[0].push(CALL_CHECK);
    three_bet_hist[1].push(CALL_CHECK);
    let mut turn_hist = [RoundHistory::new(); 4];
    turn_hist[0].push(RAISE_MIN);
    turn_hist[0].push(CALL_CHECK);
    turn_hist[2].push(CALL_CHECK);
    let mut river_hist = [RoundHistory::new(); 4];
    river_hist[0].push(RAISE_MIN);
    river_hist[0].push(CALL_CHECK);
    river_hist[2].push(RAISE_MIN);

    let cases = [
        (
            "Flop SRP (AcKs on AhTs4c)",
            SubgameRequest {
                hole: [
                    Card::new(Rank::Ace, Suit::Clubs),
                    Card::new(Rank::King, Suit::Spades),
                ],
                board: &flop_srp_board,
                round: ROUND_FLOP,
                my_player: 0,
                contributions: [BIG_BLIND * 5 / 2, BIG_BLIND * 5 / 2],
                raises_this_round: 0,
                opp_vpip: Some(0.32),
                opp_pfr: Some(0.22),
                opp_aggression: Some(1.3),
                opp_profile: None,
            },
            flop_srp_hist,
        ),
        (
            "Flop 3-Bet (QdJd on Td8s2d)",
            SubgameRequest {
                hole: [
                    Card::new(Rank::Queen, Suit::Diamonds),
                    Card::new(Rank::Jack, Suit::Diamonds),
                ],
                board: &flop_3bet_board,
                round: ROUND_FLOP,
                my_player: 0,
                contributions: [BIG_BLIND * 9, BIG_BLIND * 9],
                raises_this_round: 0,
                opp_vpip: Some(0.32),
                opp_pfr: Some(0.22),
                opp_aggression: Some(1.3),
                opp_profile: None,
            },
            three_bet_hist,
        ),
        (
            "Turn 2-Street (AcKs on AhTs4c2s)",
            SubgameRequest {
                hole: [
                    Card::new(Rank::Ace, Suit::Clubs),
                    Card::new(Rank::King, Suit::Spades),
                ],
                board: &turn_board,
                round: ROUND_TURN,
                my_player: 0,
                contributions: [BIG_BLIND * 6, BIG_BLIND * 6],
                raises_this_round: 0,
                opp_vpip: Some(0.32),
                opp_pfr: Some(0.22),
                opp_aggression: Some(1.3),
                opp_profile: None,
            },
            turn_hist,
        ),
        (
            "River Defense (QsJs vs bet on AhTs4c2s7d)",
            SubgameRequest {
                hole: [
                    Card::new(Rank::Queen, Suit::Spades),
                    Card::new(Rank::Jack, Suit::Spades),
                ],
                board: &river_board,
                round: ROUND_RIVER,
                my_player: 1,
                contributions: [BIG_BLIND * 10, BIG_BLIND * 5],
                raises_this_round: 1,
                opp_vpip: Some(0.35),
                opp_pfr: Some(0.25),
                opp_aggression: Some(1.5),
                opp_profile: None,
            },
            river_hist,
        ),
        (
            "River Bluff-Catch (AsKh vs bet on AhTs4c2s7d)",
            SubgameRequest {
                hole: [
                    Card::new(Rank::Ace, Suit::Spades),
                    Card::new(Rank::King, Suit::Hearts),
                ],
                board: &river_board,
                round: ROUND_RIVER,
                my_player: 1,
                contributions: [BIG_BLIND * 10, BIG_BLIND * 5],
                raises_this_round: 1,
                opp_vpip: Some(0.35),
                opp_pfr: Some(0.25),
                opp_aggression: Some(1.5),
                opp_profile: None,
            },
            river_hist,
        ),
    ];

    println!("============================================================");
    println!("       🧭  SubgameSolver Local Convergence Diagnostics      ");
    println!("============================================================");
    let mut ctx = SubgameContext::new();
    let warmup_solver = SubgameSolver::new(100).with_adaptive(false);
    let _ = warmup_solver.solve_with_source_arr(&cases[0].1, &cases[0].2, source, Some(&mut ctx));
    for (label, req, hist) in cases {
        println!("Spot: {label}");
        for iters in [1_000usize, 2_500, 5_000] {
            ctx.reset_hand();
            let solver = SubgameSolver::new(iters).with_adaptive(false);
            let report = solver.evaluate_root_convergence(&req, &hist, source, Some(&mut ctx));
            let p = report.root_probs;
            println!(
                "  iters={:<4} | root_ev={:+7.1} | br_ev={:+7.1} | regret={:.3} BB | time={:6.2} ms | probs=[F:{:.2} C:{:.2} r1:{:.2} r2:{:.2} r3:{:.2} A:{:.2}]",
                report.iterations,
                report.root_ev_chips,
                report.best_response_ev_chips,
                report.root_regret_bb,
                report.solve_ms,
                p[0],
                p[1],
                p[2],
                p[3],
                p[4],
                p[5],
            );
        }
    }
    println!("============================================================\n");
}

fn run_holdem_evaluation(args: Args) {
    let strategy_path = resolve_holdem_strategy_path(args.strategy.as_deref());
    let hands = args.hands.unwrap_or(5000);
    let disabled_guards = parse_disabled_guards(args.disable_guard.as_deref());
    let guard_tuning = parse_guard_tuning(args.guard_config.as_deref());

    if args.subgame_diag {
        run_subgame_diagnostics(&strategy_path);
        if !args.tune_guards && args.hands.is_none() {
            return;
        }
    }

    if let Some(ref replay_path) = args.replay {
        let _ = run_live_log_replay(&ReplayConfig {
            path: replay_path,
            strategy_path: &strategy_path,
            enable_subgame: args.subgame,
            exploit_factor: args.exploit_factor,
            seed: args.seed.unwrap_or(2026),
            verbose: args.verbose,
        });
        return;
    }

    if args.tune_guards {
        let chips = (args.stack_bb.max(2) as i32) * BIG_BLIND;
        let res = run_guard_tuning_optimizer(&GuardTunerConfig {
            strategy_path: &strategy_path,
            deals_per_archetype: args.hands.unwrap_or(200),
            rounds: args.tune_rounds.max(1),
            seed: args.seed.unwrap_or(2026),
            stack_size: chips,
            exploit_factor: args.exploit_factor,
            initial_tuning: guard_tuning,
            min_gain_bb100: 0.05,
            quiet: false,
        });
        if let Some(ref out_path) = args.tune_output {
            if let Err(err) = res.best_tuning.save_to_json(out_path) {
                eprintln!("[evaluate] Failed to save tuned GuardTuning to '{out_path}': {err}");
                std::process::exit(2);
            }
            println!("[evaluate] Saved best GuardTuning to '{out_path}'");
        }
        return;
    }

    print_holdem_banner(&args, &strategy_path, hands, disabled_guards);

    if args.blind_schedule {
        run_blind_schedule_mode(&args, &strategy_path, hands, disabled_guards);
    } else {
        match args.opponent {
            EvalTarget::Elo => {
                let model_paths = discover_elo_models(&args.elo_dir, args.elo_models.as_deref());
                let chips = (args.stack_bb.max(2) as i32) * BIG_BLIND;
                let _ = run_holdem_elo_tournament(&EloTournamentConfig {
                    model_paths: &model_paths,
                    deals_per_pair: hands,
                    enable_subgame_search: args.subgame,
                    exploit_factor: args.exploit_factor,
                    base_seed: args.seed,
                    stack_size: chips,
                    quiet: false,
                });
            }
            EvalTarget::Ablate => {
                run_holdem_ablation_benchmark(
                    &strategy_path,
                    hands,
                    args.subgame,
                    args.exploit_factor,
                    args.seed,
                );
            }
            EvalTarget::Multiway => {
                run_multiway_mode(&args, &strategy_path, hands);
            }
            EvalTarget::Gauntlet => {
                run_gauntlet_mode(&args, &strategy_path, hands, disabled_guards, guard_tuning);
            }
            EvalTarget::Archetype(_) => {
                run_standard_holdem_mode(
                    &args,
                    &strategy_path,
                    hands,
                    disabled_guards,
                    guard_tuning,
                );
            }
        }
    }
}

fn run_leduc_evaluation(args: Args) {
    let strategy_path = args
        .strategy
        .unwrap_or_else(|| "models/leduc_strategy.json".to_string());
    let hands = args.hands.unwrap_or(500_000);

    println!("============================================================");
    println!("        lil-poker-mccfr: Strategy & Model Evaluator         ");
    println!("============================================================");
    println!("Strategy File : {strategy_path}");

    let strategy = load_strategy(&strategy_path);
    println!("Loaded Infosets: {}", strategy.len());
    display_sample_strategy(&strategy, args.verbose);

    println!("\n--- Simulation Benchmark vs Random Opponent ({hands} hands) ---");
    let sim0 = simulate_vs_random(&strategy, hands, 0, 42);
    let sim1 = simulate_vs_random(&strategy, hands, 1, 99);

    println!("Player 0 (OOP / Out of Position):");
    println!("  Win Percentage : {:.2}%", sim0.win_pct);
    println!("  Average Profit : {:+.3} chips/hand", sim0.avg_chips);
    println!(
        "  Win Rate       : {:+.1} mbb/hand (±{:.1})",
        sim0.mbb, sim0.mbb_se
    );

    println!("\nPlayer 1 (IP / In Position):");
    println!("  Win Percentage : {:.2}%", sim1.win_pct);
    println!("  Average Profit : {:+.3} chips/hand", sim1.avg_chips);
    println!(
        "  Win Rate       : {:+.1} mbb/hand (±{:.1})",
        sim1.mbb, sim1.mbb_se
    );

    let combined_mbb = (sim0.mbb + sim1.mbb) / 2.0;
    println!("\nCombined Average Win Rate: {combined_mbb:+.1} mbb/hand");

    println!("\n--- Exact Exploitability Analysis (Best Response) ---");
    let nash_conv = compute_exploitability(&strategy);
    let exploitability = nash_conv / 2.0;
    println!("NashConv       : {nash_conv:.6} chips/hand");
    println!("Exploitability : {exploitability:.6} chips/hand");

    println!("\n------------------------------------------------------------");
    if exploitability < 0.05 {
        println!("Status: ✅ EXCELLENT — Near Nash Equilibrium (< 0.05)");
    } else if exploitability < 0.25 {
        println!("Status: ✅ VERY GOOD  — Low Exploitability (< 0.25)");
    } else if exploitability < 1.50 {
        println!("Status: ⚠️ ACCEPTABLE — Solid Play, Converging (< 1.50)");
    } else {
        println!("Status: ❌ WEAK — Requires More Training Iterations");
    }
    println!("============================================================\n");
}

/* Main Entrypoint */
fn main() {
    let args = Args::parse();
    let is_holdem = match args.game.as_deref() {
        Some("holdem") => true,
        Some("leduc") => false,
        _ => args
            .strategy
            .as_deref()
            .is_some_and(|s| s.contains("holdem")),
    };
    if is_holdem {
        run_holdem_evaluation(args);
    } else {
        run_leduc_evaluation(args);
    }
}
