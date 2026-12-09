/*! Coordinate-Ascent Optimizer for `GuardTuning` Numerical Thresholds */

use super::gauntlet::{GauntletConfig, run_holdem_gauntlet_benchmark_preloaded};
use crate::{
    cfr::{GuardTuning, StrategyLookupIndex},
    game::config::STACK_SIZE,
    sim::CompactStrategy,
};

/** Configuration for automated `GuardTuning` coordinate-ascent optimization. */
#[derive(Debug, Clone, Copy)]
pub struct GuardTunerConfig<'a> {
    pub strategy_path: &'a str,
    pub deals_per_archetype: u64,
    pub rounds: usize,
    pub seed: u64,
    pub stack_size: i32,
    pub enable_subgame_search: bool,
    pub exploit_factor: f64,
    pub initial_tuning: GuardTuning,
    pub min_gain_bb100: f64,
    pub quiet: bool,
}

impl Default for GuardTunerConfig<'_> {
    fn default() -> Self {
        Self {
            strategy_path: "",
            deals_per_archetype: 200,
            rounds: 2,
            seed: 2026,
            stack_size: STACK_SIZE,
            enable_subgame_search: false,
            exploit_factor: 0.70,
            initial_tuning: GuardTuning::default(),
            min_gain_bb100: 0.05,
            quiet: false,
        }
    }
}

/** Result produced by `run_guard_tuning_optimizer`. */
#[derive(Debug, Clone, Copy)]
pub struct GuardTunerResult {
    pub baseline_bb100: f64,
    pub best_bb100: f64,
    pub best_tuning: GuardTuning,
    pub evaluations: usize,
}

#[derive(Clone, Copy)]
enum ParamKind {
    Float {
        get: fn(&GuardTuning) -> f64,
        set: fn(&mut GuardTuning, f64),
        min: f64,
        max: f64,
    },
    Int {
        get: fn(&GuardTuning) -> i32,
        set: fn(&mut GuardTuning, i32),
        min: i32,
        max: i32,
    },
}

struct TunableParam {
    name: &'static str,
    kind: ParamKind,
}

const TUNABLE_PARAMS: [TunableParam; 10] = [
    TunableParam {
        name: "pot_commit_early_odds",
        kind: ParamKind::Float {
            get: |t| t.pot_commit_early_odds,
            set: |t, v| t.pot_commit_early_odds = v,
            min: 0.06,
            max: 0.22,
        },
    },
    TunableParam {
        name: "pot_commit_draw_odds",
        kind: ParamKind::Float {
            get: |t| t.pot_commit_draw_odds,
            set: |t, v| t.pot_commit_draw_odds = v,
            min: 0.08,
            max: 0.26,
        },
    },
    TunableParam {
        name: "shove_allin_bb_mult",
        kind: ParamKind::Int {
            get: |t| t.shove_allin_bb_mult,
            set: |t, v| t.shove_allin_bb_mult = v,
            min: 15,
            max: 50,
        },
    },
    TunableParam {
        name: "short_stack_max_bb",
        kind: ParamKind::Int {
            get: |t| t.short_stack_max_bb,
            set: |t, v| t.short_stack_max_bb = v,
            min: 15,
            max: 40,
        },
    },
    TunableParam {
        name: "passive_postflop_raise_rate_max",
        kind: ParamKind::Float {
            get: |t| t.passive_postflop_raise_rate_max,
            set: |t, v| t.passive_postflop_raise_rate_max = v,
            min: 0.12,
            max: 0.40,
        },
    },
    TunableParam {
        name: "overbet_allin_cap_pot_mult",
        kind: ParamKind::Int {
            get: |t| t.overbet_allin_cap_pot_mult,
            set: |t, v| t.overbet_allin_cap_pot_mult = v,
            min: 2,
            max: 6,
        },
    },
    TunableParam {
        name: "river_dangerous_check_floor",
        kind: ParamKind::Float {
            get: |t| t.river_dangerous_check_floor,
            set: |t, v| t.river_dangerous_check_floor = v,
            min: 0.35,
            max: 0.85,
        },
    },
    TunableParam {
        name: "multiway_open_fold_pot_odds",
        kind: ParamKind::Float {
            get: |t| t.multiway_open_fold_pot_odds,
            set: |t, v| t.multiway_open_fold_pot_odds = v,
            min: 0.10,
            max: 0.35,
        },
    },
    TunableParam {
        name: "turn_draw_fold_pot_odds_min",
        kind: ParamKind::Float {
            get: |t| t.turn_draw_fold_pot_odds_min,
            set: |t, v| t.turn_draw_fold_pot_odds_min = v,
            min: 0.20,
            max: 0.48,
        },
    },
    TunableParam {
        name: "low_spr_bluff_suppress_ratio",
        kind: ParamKind::Float {
            get: |t| t.low_spr_bluff_suppress_ratio,
            set: |t, v| t.low_spr_bluff_suppress_ratio = v,
            min: 0.35,
            max: 0.90,
        },
    },
];

fn eval_tuning(
    cfg: &GuardTunerConfig<'_>,
    tuning: GuardTuning,
    strategy: Option<&CompactStrategy>,
    strategy_index: Option<&StrategyLookupIndex>,
) -> f64 {
    let results = run_holdem_gauntlet_benchmark_preloaded(
        &GauntletConfig {
            strategy_path: cfg.strategy_path,
            deals_per_archetype: cfg.deals_per_archetype.max(1),
            enable_subgame_search: cfg.enable_subgame_search,
            exploit_factor: cfg.exploit_factor,
            base_seed: Some(cfg.seed),
            guard_tuning: tuning,
            quiet: true,
            stack_size: cfg.stack_size,
            ..Default::default()
        },
        strategy,
        strategy_index,
    );
    if results.is_empty() {
        0.0
    } else {
        results.iter().map(|(_, r)| r.win_rate_bb100).sum::<f64>() / results.len() as f64
    }
}

/** Optimizes `GuardTuning` numerical thresholds via deterministic coordinate ascent against the duplicate gauntlet suite. */
pub fn run_guard_tuning_optimizer(cfg: &GuardTunerConfig<'_>) -> GuardTunerResult {
    let loaded = CompactStrategy::load_any_if_exists(cfg.strategy_path);
    let strategy = loaded.as_ref().map(|(s, _)| s);
    let strategy_index = loaded.as_ref().map(|(_, idx)| idx);

    let baseline_bb100 = eval_tuning(cfg, cfg.initial_tuning, strategy, strategy_index);
    let mut best_tuning = cfg.initial_tuning;
    let mut best_bb100 = baseline_bb100;
    let mut evaluations = 1usize;

    if !cfg.quiet {
        println!("\n============================================================");
        println!("        ⚙️  GuardTuning Coordinate-Ascent Optimizer         ");
        println!("============================================================");
        println!(
            "Deals/Arch: {} | Rounds: {} | Seed: {} | Baseline: {:+.2} bb/100",
            cfg.deals_per_archetype,
            cfg.rounds.max(1),
            cfg.seed,
            baseline_bb100
        );
    }

    let num_rounds = cfg.rounds.max(1);
    for round_idx in 0..num_rounds {
        let rel_step = if round_idx == 0 { 0.15 } else { 0.075 };
        let int_step = if round_idx == 0 { 2 } else { 1 };
        let mut improved_in_round = false;

        for param in &TUNABLE_PARAMS {
            let candidates: Vec<GuardTuning> = match param.kind {
                ParamKind::Float { get, set, min, max } => {
                    let cur = get(&best_tuning);
                    let delta = (cur.abs() * rel_step).max(0.01);
                    [-delta, delta]
                        .into_iter()
                        .filter_map(|d| {
                            let next = (cur + d).clamp(min, max);
                            ((next - cur).abs() > 1e-6).then(|| {
                                let mut cand = best_tuning;
                                set(&mut cand, (next * 1_000.0).round() / 1_000.0);
                                cand
                            })
                        })
                        .collect()
                }
                ParamKind::Int { get, set, min, max } => {
                    let cur = get(&best_tuning);
                    [-int_step, int_step]
                        .into_iter()
                        .filter_map(|d| {
                            let next = (cur + d).clamp(min, max);
                            (next != cur).then(|| {
                                let mut cand = best_tuning;
                                set(&mut cand, next);
                                cand
                            })
                        })
                        .collect()
                }
            };

            for cand in candidates {
                let score = eval_tuning(cfg, cand, strategy, strategy_index);
                evaluations += 1;
                if score > best_bb100 + cfg.min_gain_bb100 {
                    let delta = score - best_bb100;
                    best_bb100 = score;
                    best_tuning = cand;
                    improved_in_round = true;
                    if !cfg.quiet {
                        println!(
                            "  [round {}] {:<32} -> {:>+8.2} bb/100 (+{:.2})",
                            round_idx + 1,
                            param.name,
                            best_bb100,
                            delta
                        );
                    }
                }
            }
        }
        if !improved_in_round {
            break;
        }
    }

    if !cfg.quiet {
        println!(
            "Summary: baseline {baseline_bb100:+.2} -> best {best_bb100:+.2} bb/100 ({evaluations} gauntlet runs)"
        );
        println!("============================================================\n");
    }

    GuardTunerResult {
        baseline_bb100,
        best_bb100,
        best_tuning,
        evaluations,
    }
}
