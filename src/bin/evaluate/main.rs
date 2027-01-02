/*! Evaluate a trained CFR/MCCFR strategy profile for Leduc Poker or 52-Card Texas Hold'em.
 * Features:
 *   - Tabular strategy profile inspection (preflop / postflop decisions)
 *   - Simulation against random opponent (win %, profit chips/hand, mbb/hand)
 *   - Full Best Response Exploitability (NashConv) calculation
 */

mod diagnostics;
mod modes;

use std::str::FromStr;

use clap::Parser;
use lil_poker_mccfr::{
    cfr::{GuardSet, GuardTuning},
    game::config::{BIG_BLIND, DEFAULT_SUBGAME_ITERATIONS, SUBGAME_FLOP_TRIGGER_POT},
    sim::{
        EloTournamentConfig, GuardTunerConfig, LbrConfig, OpponentArchetype, ReplayConfig,
        compute_exploitability, display_sample_strategy, load_strategy,
        resolve_holdem_strategy_path, run_guard_tuning_optimizer, run_holdem_ablation_benchmark,
        run_holdem_elo_tournament, run_holdem_lbr_benchmark, run_live_log_replay,
        simulate_vs_random,
    },
};

use diagnostics::run_subgame_diagnostics;
use modes::{
    discover_elo_models, print_holdem_banner, run_blind_schedule_mode, run_gauntlet_mode,
    run_multiway_mode, run_standard_holdem_mode,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EvalTarget {
    Archetype(OpponentArchetype),
    Gauntlet,
    Multiway,
    Ablate,
    Elo,
    Lbr,
}

impl EvalTarget {
    pub(crate) const fn banner_name(self) -> &'static str {
        match self {
            Self::Archetype(arch) => arch.banner_name(),
            Self::Gauntlet => "GAUNTLET",
            Self::Multiway => "MULTIWAY",
            Self::Ablate => "ABLATE",
            Self::Elo => "ELO",
            Self::Lbr => "LBR",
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
        } else if trimmed.eq_ignore_ascii_case("lbr") {
            Ok(Self::Lbr)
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
pub(crate) struct Args {
    /** Game type: "leduc" or "holdem" (auto-detected if strategy path contains holdem/leduc) */
    #[arg(short, long)]
    pub(crate) game: Option<String>,

    /** Path to strategy JSON file */
    #[arg(short, long)]
    pub(crate) strategy: Option<String>,

    /** Number of hands/deals for simulation benchmark */
    #[arg(short = 'n', long)]
    pub(crate) hands: Option<u64>,

    /** Opponent target: tag, fish, maniac, rock, self, random, gauntlet, 6max, ablate, elo, lbr */
    #[arg(short = 'o', long, default_value = "tag", value_parser = parse_eval_target)]
    pub(crate) opponent: EvalTarget,

    /** Optional second strategy file for A/B testing */
    #[arg(long)]
    pub(crate) opp_strategy: Option<String>,

    /** Run in Duplicate Poker mode (each deal played in reverse seats to eliminate card luck) */
    #[arg(short, long, default_value_t = true, action = clap::ArgAction::Set)]
    pub(crate) duplicate: bool,

    /** Enable real-time subgame solving for Turn and River */
    #[arg(long)]
    pub(crate) subgame: bool,

    /** Opponent exploitation factor (0.0 = pure GTO, 1.0 = full exploit) */
    #[arg(long, default_value_t = 0.70)]
    pub(crate) exploit_factor: f64,

    /** Optional deterministic RNG seed for reproducible benchmarks */
    #[arg(long)]
    pub(crate) seed: Option<u64>,

    /** Optional comma-separated list of guard reason codes to disable (for ablation) */
    #[arg(long)]
    pub(crate) disable_guard: Option<String>,

    /** Optional JSON file overriding numerical `GuardTuning` thresholds */
    #[arg(long)]
    pub(crate) guard_config: Option<String>,

    /** Effective starting stack depth in Big Blinds (default: 100 BB) */
    #[arg(long, default_value_t = 100)]
    pub(crate) stack_bb: u32,

    /** Sweep benchmark across 15 BB, 30 BB, and 100 BB stacks */
    #[arg(long)]
    pub(crate) stack_sweep: bool,

    /** Simulate rising-BB tournament structure (BB steps up every --level-hands hands) */
    #[arg(long)]
    pub(crate) blind_schedule: bool,

    /** Hands per blind level when --blind-schedule is active (default: 20) */
    #[arg(long, default_value_t = 20)]
    pub(crate) level_hands: u64,

    /** Show detailed strategy profile table for key infosets */
    #[arg(short, long)]
    pub(crate) verbose: bool,

    /** Directory scanned for `.cbin`/`.bin` models when running `--opponent elo` */
    #[arg(long, default_value = "models")]
    pub(crate) elo_dir: String,

    /** Optional comma-separated strategy paths for round-robin Elo (`--opponent elo`) */
    #[arg(long)]
    pub(crate) elo_models: Option<String>,

    /** Run local Turn/River SubgameSolver convergence & root-regret diagnostics */
    #[arg(long, default_value_t = false)]
    pub(crate) subgame_diag: bool,

    /** Run automated coordinate-ascent optimization over `GuardTuning` thresholds */
    #[arg(long, default_value_t = false)]
    pub(crate) tune_guards: bool,

    /** Number of coordinate-ascent passes when `--tune-guards` is active */
    #[arg(long, default_value_t = 2)]
    pub(crate) tune_rounds: usize,

    /** Optional output JSON path for saving the tuned `GuardTuning` configuration */
    #[arg(long)]
    pub(crate) tune_output: Option<String>,

    /** Subgame solver iteration budget override when `--subgame` is enabled */
    #[arg(long, default_value_t = DEFAULT_SUBGAME_ITERATIONS)]
    pub(crate) subgame_iters: usize,

    /** Minimum pot (in BB) to trigger Flop subgame search when `--subgame` is enabled */
    #[arg(long, default_value_t = SUBGAME_FLOP_TRIGGER_POT / BIG_BLIND)]
    pub(crate) subgame_flop_bb: i32,

    /** Replay live match `.log` file or directory to inspect action agreement & policy diffs */
    #[arg(long)]
    pub(crate) replay: Option<String>,

    /** Audit every logged postflop spot against `SubgameSolver` to rank top EV leaks */
    #[arg(long, default_value_t = false)]
    pub(crate) replay_ev: bool,

    /** Optional tournament ICM payout weights for `--opponent 6max` (e.g. `0.5,0.3,0.2`) */
    #[arg(long)]
    pub(crate) icm_payouts: Option<String>,

    /** Optional path to standalone 6-max preflop model (`.cbin`) for `--opponent 6max` */
    #[arg(long)]
    pub(crate) preflop_6max: Option<String>,

    /** Disable standalone 6-max preflop model (force HU blueprint + multiway guard for A/B) */
    #[arg(long, default_value_t = false)]
    pub(crate) no_preflop_6max: bool,

    /** Optional path to standalone HU preflop equilibrium model (`.cbin`) */
    #[arg(long)]
    pub(crate) preflop_hu: Option<String>,

    /** Disable standalone HU preflop model (force HU blueprint + preflop guards for A/B) */
    #[arg(long, default_value_t = false)]
    pub(crate) no_preflop_hu: bool,

    /** Optional path to `LPEM0001` K-Means + EMD abstraction table */
    #[arg(long)]
    pub(crate) emd_path: Option<String>,
}

pub(crate) fn eval_stacks(args: &Args) -> Vec<u32> {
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

fn maybe_init_emd_for_strategy(strategy_path: &str, emd_path: Option<&str>) {
    use std::io::Read;
    let is_v4 = std::fs::File::open(strategy_path)
        .ok()
        .is_some_and(|mut f| {
            let mut magic = [0u8; 8];
            f.read_exact(&mut magic).is_ok() && &magic == lil_poker_mccfr::sim::COMPACT_MAGIC_V4
        });
    if is_v4 || emd_path.is_some() {
        let target = emd_path.unwrap_or(lil_poker_mccfr::cfr::DEFAULT_EMD_PATH);
        if let Err(e) = lil_poker_mccfr::cfr::EmdAbstraction::init_global_from_path(target) {
            eprintln!("[evaluate] Error: Failed to load EMD abstraction '{target}': {e}");
            std::process::exit(1);
        }
    }
}

fn validate_explicit_strategy_path(flag: &str, path: &str) {
    if !std::path::Path::new(path).is_file() {
        eprintln!("[evaluate] Error: {flag} file '{path}' not found.");
        std::process::exit(1);
    }
}

fn run_holdem_evaluation(args: Args) {
    if let Some(ref p) = args.strategy
        && !p.is_empty()
    {
        validate_explicit_strategy_path("--strategy", p);
    }
    if let Some(ref opp_p) = args.opp_strategy
        && !opp_p.is_empty()
    {
        validate_explicit_strategy_path("--opp-strategy", opp_p);
    }
    let strategy_path = resolve_holdem_strategy_path(args.strategy.as_deref());
    maybe_init_emd_for_strategy(&strategy_path, args.emd_path.as_deref());
    if let Some(ref opp_p) = args.opp_strategy {
        maybe_init_emd_for_strategy(opp_p, args.emd_path.as_deref());
    }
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
            audit_ev_leaks: args.replay_ev || args.subgame,
            exploit_factor: args.exploit_factor,
            seed: args.seed.unwrap_or(2026),
            verbose: args.verbose,
            disabled_guards,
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
            enable_subgame_search: args.subgame,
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
                for p in &model_paths {
                    maybe_init_emd_for_strategy(p, args.emd_path.as_deref());
                }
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
                let chips = (args.stack_bb.max(2) as i32) * BIG_BLIND;
                run_holdem_ablation_benchmark(
                    &strategy_path,
                    hands,
                    args.subgame,
                    args.exploit_factor,
                    args.seed,
                    chips,
                );
            }
            EvalTarget::Lbr => {
                let chips = (args.stack_bb.max(2) as i32) * BIG_BLIND;
                let _ = run_holdem_lbr_benchmark(&LbrConfig {
                    strategy_path: &strategy_path,
                    deals: args.hands.unwrap_or(200),
                    enable_subgame_search: args.subgame,
                    exploit_factor: args.exploit_factor,
                    stack_size: chips,
                    seed: args.seed,
                    disabled_guards,
                    guard_tuning,
                    subgame_iterations: args.subgame_iters,
                    subgame_flop_trigger_pot: args.subgame_flop_bb.max(0) * BIG_BLIND,
                    preflop_hu_path: args.preflop_hu.as_deref(),
                    disable_preflop_hu: args.no_preflop_hu,
                    ..Default::default()
                });
            }
            EvalTarget::Multiway => {
                run_multiway_mode(&args, &strategy_path, hands, disabled_guards);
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
