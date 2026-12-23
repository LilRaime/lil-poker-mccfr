use std::collections::HashMap;

use rayon::prelude::*;

use super::super::compact::CompactStrategy;
use super::HoldemBenchmarkResult;
use super::hu::{HoldemBenchmarkConfig, run_holdem_benchmark_preloaded};
use super::telemetry::print_guard_telemetry;
use crate::{
    cfr::{GuardId, GuardSet, GuardTuning, StrategyLookupIndex, StrategySource},
    game::config::{
        BIG_BLIND, BIG_BLIND_F64, DEFAULT_SUBGAME_ITERATIONS, STACK_SIZE, SUBGAME_FLOP_TRIGGER_POT,
    },
    sim::OpponentArchetype,
};

#[derive(Debug, Clone, Copy)]
pub struct GauntletConfig<'a> {
    pub strategy_path: &'a str,
    pub deals_per_archetype: u64,
    pub enable_subgame_search: bool,
    pub exploit_factor: f64,
    pub base_seed: Option<u64>,
    pub disabled_guards: GuardSet,
    pub guard_tuning: GuardTuning,
    pub quiet: bool,
    pub stack_size: i32,
    pub subgame_iterations: usize,
    pub subgame_flop_trigger_pot: i32,
    pub preflop_hu_path: Option<&'a str>,
    pub disable_preflop_hu: bool,
}

impl Default for GauntletConfig<'_> {
    fn default() -> Self {
        Self {
            strategy_path: "",
            deals_per_archetype: 100,
            enable_subgame_search: false,
            exploit_factor: 0.70,
            base_seed: Some(2026),
            disabled_guards: GuardSet::EMPTY,
            guard_tuning: GuardTuning::default(),
            quiet: false,
            stack_size: STACK_SIZE,
            subgame_iterations: DEFAULT_SUBGAME_ITERATIONS,
            subgame_flop_trigger_pot: SUBGAME_FLOP_TRIGGER_POT,
            preflop_hu_path: None,
            disable_preflop_hu: false,
        }
    }
}

/** Multi-Archetype Gauntlet Benchmark Suite (preloads strategy once across all archetypes) */
pub fn run_holdem_gauntlet_benchmark(
    cfg: &GauntletConfig<'_>,
) -> Vec<(OpponentArchetype, HoldemBenchmarkResult)> {
    let loaded = CompactStrategy::load_any_if_exists(cfg.strategy_path);
    let strategy = loaded.as_ref().map(|(s, _)| s);
    let strategy_index = loaded.as_ref().map(|(_, idx)| idx);
    run_holdem_gauntlet_benchmark_preloaded(cfg, strategy, strategy_index)
}

/** Multi-Archetype Gauntlet Benchmark Suite reusing preloaded `StrategySource` tables. */
pub fn run_holdem_gauntlet_benchmark_preloaded<S: StrategySource>(
    cfg: &GauntletConfig<'_>,
    strategy: Option<&S>,
    strategy_index: Option<&StrategyLookupIndex>,
) -> Vec<(OpponentArchetype, HoldemBenchmarkResult)> {
    let stack_size = cfg.stack_size.max(BIG_BLIND * 2);
    let archetypes = OpponentArchetype::GAUNTLET_ROSTER;
    let mut combined_telemetry: HashMap<GuardId, (u64, f64)> = HashMap::new();

    if !cfg.quiet {
        println!("\n============================================================");
        println!("     ♠️  Texas Hold'em Multi-Archetype Gauntlet Suite  ♥️     ");
        println!("============================================================");
        println!(
            "Deals per Archetype : {} (Duplicate Mode, Stack={} BB, Seed={:?})",
            cfg.deals_per_archetype,
            stack_size / BIG_BLIND,
            cfg.base_seed
        );
        if !cfg.disabled_guards.is_empty() {
            println!("Disabled Guards     : {:?}", cfg.disabled_guards);
        }
        println!(
            "{:<18} | {:>12} | {:>22} | {:>10} | {:>10}",
            "Archetype", "Win Rate", "95% CI (bb/100)", "SB bb/100", "BB bb/100"
        );
        println!(
            "------------------------------------------------------------------------------------"
        );
    }

    let results: Vec<(OpponentArchetype, HoldemBenchmarkResult)> = archetypes
        .par_iter()
        .enumerate()
        .map(|(idx, &arch)| {
            let arch_seed = cfg
                .base_seed
                .map(|s| s.wrapping_add((idx as u64 + 1) * 10_007));
            let opp_strategy = arch.is_self_play().then_some(strategy).flatten();
            let res = run_holdem_benchmark_preloaded(
                &HoldemBenchmarkConfig {
                    strategy_path: cfg.strategy_path,
                    total_episodes: cfg.deals_per_archetype,
                    enable_subgame_search: cfg.enable_subgame_search,
                    opp_archetype: arch,
                    exploit_factor: cfg.exploit_factor,
                    quiet: true,
                    seed: arch_seed,
                    disabled_guards: cfg.disabled_guards,
                    guard_tuning: cfg.guard_tuning,
                    stack_size,
                    subgame_iterations: cfg.subgame_iterations,
                    subgame_flop_trigger_pot: cfg.subgame_flop_trigger_pot,
                    preflop_hu_path: cfg.preflop_hu_path,
                    disable_preflop_hu: cfg.disable_preflop_hu,
                    ..Default::default()
                },
                strategy,
                strategy_index,
                opp_strategy,
            );
            (arch, res)
        })
        .collect();

    let mut total_bb100_sum = 0.0;
    for (arch, res) in &results {
        total_bb100_sum += res.win_rate_bb100;
        for (&k, &(cnt, net)) in &res.guard_telemetry {
            let entry = combined_telemetry.entry(k).or_insert((0, 0.0));
            entry.0 += cnt;
            entry.1 += net;
        }
        if !cfg.quiet {
            println!(
                "{:<18} | {:>+9.2} bb | [{:>+8.2}, {:>+8.2}] | {:>+10.2} | {:>+10.2}",
                arch.banner_name(),
                res.win_rate_bb100,
                res.ci_95_bb100.0,
                res.ci_95_bb100.1,
                res.sb_win_rate_bb100,
                res.bb_win_rate_bb100
            );
        }
    }

    let avg_bb100 = total_bb100_sum / archetypes.len() as f64;
    let total_hands = cfg.deals_per_archetype * 2 * archetypes.len() as u64;
    if !cfg.quiet {
        println!(
            "------------------------------------------------------------------------------------"
        );
        println!(
            "{:<18} | {:>+9.2} bb/100 across {} archetypes ({} total hands)",
            "GAUNTLET AVERAGE",
            avg_bb100,
            archetypes.len(),
            total_hands
        );
        if !combined_telemetry.is_empty() {
            print_guard_telemetry(&combined_telemetry, total_hands);
        }
        println!("============================================================\n");
    }

    results
}

fn paired_gauntlet_delta_se(
    baseline: &[(OpponentArchetype, HoldemBenchmarkResult)],
    ablated: &[(OpponentArchetype, HoldemBenchmarkResult)],
) -> (f64, f64) {
    let k = baseline.len().max(1) as f64;
    let scale = 100.0 / (2.0 * BIG_BLIND_F64);
    let mut sum_mean = 0.0f64;
    let mut sum_var_of_mean = 0.0f64;
    for ((_, b), (_, a)) in baseline.iter().zip(ablated.iter()) {
        let n = b.deal_net_chips.len().min(a.deal_net_chips.len());
        if n == 0 {
            continue;
        }
        let n_f = n as f64;
        let mut sum_d = 0.0f64;
        for i in 0..n {
            sum_d += (b.deal_net_chips[i] - a.deal_net_chips[i]) * scale;
        }
        let mean_k = sum_d / n_f;
        sum_mean += mean_k;
        if n > 1 {
            let mut sum_sq = 0.0f64;
            for i in 0..n {
                let diff = (b.deal_net_chips[i] - a.deal_net_chips[i]) * scale - mean_k;
                sum_sq += diff * diff;
            }
            let var_k = sum_sq / (n - 1) as f64;
            sum_var_of_mean += var_k / n_f;
        }
    }
    (sum_mean / k, sum_var_of_mean.sqrt() / k)
}

/** Automated Guard Ablation Study across the Gauntlet Suite */
pub fn run_holdem_ablation_benchmark(
    strategy_path: &str,
    deals_per_archetype: u64,
    enable_subgame_search: bool,
    exploit_factor: f64,
    base_seed: Option<u64>,
    stack_size: i32,
) {
    let seed = base_seed.or(Some(2026));
    let loaded = CompactStrategy::load_any_if_exists(strategy_path);
    let strategy = loaded.as_ref().map(|(s, _)| s);
    let strategy_index = loaded.as_ref().map(|(_, idx)| idx);
    let base_cfg = GauntletConfig {
        strategy_path,
        deals_per_archetype,
        enable_subgame_search,
        exploit_factor,
        base_seed: seed,
        stack_size,
        ..Default::default()
    };
    let baseline = run_holdem_gauntlet_benchmark_preloaded(&base_cfg, strategy, strategy_index);
    let base_avg: f64 =
        baseline.iter().map(|(_, r)| r.win_rate_bb100).sum::<f64>() / baseline.len().max(1) as f64;

    let extract_arch_bb =
        |res: &[(OpponentArchetype, HoldemBenchmarkResult)], target: OpponentArchetype| -> f64 {
            res.iter()
                .find(|(a, _)| *a == target)
                .map_or(0.0, |(_, r)| r.win_rate_bb100)
        };
    let base_self = extract_arch_bb(&baseline, OpponentArchetype::SelfPlay);
    let base_ob = extract_arch_bb(&baseline, OpponentArchetype::OverbetAggro);

    let mut guard_candidates = vec![
        GuardId::PassiveStationBoost,
        GuardId::PfButtonSteal,
        GuardId::PfSbAggressorTrap,
        GuardId::PfDisciplineGuard,
        GuardId::ShoveDefenseFold,
        GuardId::RangeEquityShoveFold,
        GuardId::PostPotControlCap,
        GuardId::PostAirGutshotGuard,
        GuardId::PostBarrelFold,
        GuardId::PostRiverBluffCap,
        GuardId::OverbetBluffCatch,
        GuardId::PostOverbetAllinCap,
        GuardId::PostAllinBluffCap,
        GuardId::PostNutValueFloor,
        GuardId::PostPolarizedValueSizing,
        GuardId::RiverThinValueBet,
        GuardId::FlopValueCheckRaise,
        GuardId::TurnDrawOddsFold,
        GuardId::FlopDrawOddsFold,
        GuardId::ThreeFlushNoRaise,
        GuardId::FlopOopMicroDonkSuppress,
    ];
    if enable_subgame_search {
        guard_candidates.push(GuardId::PostSubgameReraiseCap);
    } else {
        guard_candidates.extend_from_slice(&[
            GuardId::PostPairedFlushStraightCap,
            GuardId::PostRiverOverbetCap,
            GuardId::RiverCheckToTurnAggressor,
            GuardId::LowSprBluffSuppress,
        ]);
    }

    println!("============================================================");
    println!("     Guard Ablation Study (Identical Seed={seed:?})      ");
    println!("============================================================");
    println!(
        "Baseline Gauntlet Avg: {base_avg:+.2} bb/100 | SELF: {base_self:+.2} | OVERBET_AGGRO: {base_ob:+.2}"
    );
    println!(
        "{:<30} | {:>11} | {:>19} | {:>4} | {:>11} | {:>11}",
        "Disabled Guard Family", "Ablated Avg", "Avg Δ bb (±SE)", "Sig", "SELF Δ bb", "OB_AGGRO Δ"
    );
    println!(
        "----------------------------------------------------------------------------------------------------"
    );

    for g in guard_candidates {
        let ablated = run_holdem_gauntlet_benchmark_preloaded(
            &GauntletConfig {
                disabled_guards: GuardSet::from_id(g),
                quiet: true,
                ..base_cfg
            },
            strategy,
            strategy_index,
        );
        let ablated_avg: f64 = ablated.iter().map(|(_, r)| r.win_rate_bb100).sum::<f64>()
            / ablated.len().max(1) as f64;
        let (guard_value, paired_se) = paired_gauntlet_delta_se(&baseline, &ablated);
        let sig = if paired_se > 0.0 && guard_value > 1.96 * paired_se {
            "+EV*"
        } else if paired_se > 0.0 && guard_value < -1.96 * paired_se {
            "-EV*"
        } else {
            "ns"
        };
        let self_delta = base_self - extract_arch_bb(&ablated, OpponentArchetype::SelfPlay);
        let ob_delta = base_ob - extract_arch_bb(&ablated, OpponentArchetype::OverbetAggro);
        println!(
            "{:<30} | {ablated_avg:>+8.2} bb | {guard_value:>+8.2} (±{paired_se:>5.2}) bb | {sig:<4} | {self_delta:>+8.2} bb | {ob_delta:>+8.2} bb",
            g.as_str()
        );
    }
    println!("============================================================\n");
}
