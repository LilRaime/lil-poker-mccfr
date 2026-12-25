/*!
 * Local Best Response (LBR, Lisý & Bowling 2017) Exploitability Benchmark.
 *
 * Measures a lower bound on full-agent exploitability (blueprint + optional real-time
 * SubgameSolver + tactical guard pipeline) in milli-big-blinds per hand (`mbb/hand`)
 * against an adaptive 1-step Bayesian opponent that maintains an exact 1326-combo posterior.
 */

mod agent;
mod equity;

use rand::SeedableRng;
use rand::rngs::SmallRng;
use rayon::prelude::*;

use super::super::compact::CompactStrategy;
use super::deal_cards_prefix;
use crate::{
    cfr::{
        GuardSet, GuardTuning, PreflopHuModel, StrategyLookupIndex, StrategySource, SubgameSolver,
        subgame::{NUM_HOLE_COMBOS, combo_index},
    },
    game::{
        config::{
            BIG_BLIND, BIG_BLIND_F64, DEFAULT_SUBGAME_ITERATIONS, NUM_COMMUNITY_CARDS,
            NUM_HOLE_CARDS, NUM_PLAYERS, STACK_SIZE, SUBGAME_FLOP_TRIGGER_POT,
        },
        holdem::{ALL_52_CARDS, Card, TexasHoldemGame},
    },
    sim::SimStats,
};
use agent::LbrContext;

const CARDS_PER_DEAL: usize = NUM_PLAYERS * NUM_HOLE_CARDS + NUM_COMMUNITY_CARDS;
pub(super) const NUM_POSTFLOP_EXTENDED_BUCKETS: usize = 112;
pub(super) const NUM_PREFLOP_BUCKETS: usize = 169;

/** Configuration for the Local Best Response (`LBR`) exploitability lower-bound evaluator. */
#[derive(Debug, Clone, Copy)]
pub struct LbrConfig<'a> {
    pub strategy_path: &'a str,
    pub deals: u64,
    pub mc_rollouts: usize,
    pub enable_subgame_search: bool,
    pub exploit_factor: f64,
    pub stack_size: i32,
    pub seed: Option<u64>,
    pub disabled_guards: GuardSet,
    pub guard_tuning: GuardTuning,
    pub subgame_iterations: usize,
    pub subgame_flop_trigger_pot: i32,
    pub preflop_hu_path: Option<&'a str>,
    pub disable_preflop_hu: bool,
    pub quiet: bool,
}

impl Default for LbrConfig<'_> {
    fn default() -> Self {
        Self {
            strategy_path: "",
            deals: 200,
            mc_rollouts: 48,
            enable_subgame_search: false,
            exploit_factor: 0.70,
            stack_size: STACK_SIZE,
            seed: Some(2026),
            disabled_guards: GuardSet::EMPTY,
            guard_tuning: GuardTuning::default(),
            subgame_iterations: DEFAULT_SUBGAME_ITERATIONS,
            subgame_flop_trigger_pot: SUBGAME_FLOP_TRIGGER_POT,
            preflop_hu_path: None,
            disable_preflop_hu: false,
            quiet: false,
        }
    }
}

/** Exploitability lower bound and breakdown produced by [`run_holdem_lbr_benchmark`]. */
#[derive(Debug, Clone, Copy, Default)]
pub struct LbrResult {
    pub total_deals: u64,
    pub total_hands: u64,
    pub exploitability_mbb: f64,
    pub se_mbb: f64,
    pub exploitability_bb100: f64,
    pub ci_95_mbb: (f64, f64),
    pub lbr_sb_mbb: f64,
    pub lbr_bb_mbb: f64,
    pub per_street_ev_chips: [f64; 4],
}

#[derive(Clone, Copy)]
pub(super) struct ComboEntry {
    pub(super) c0: Card,
    pub(super) c1: Card,
    pub(super) mask: u64,
    pub(super) idx: usize,
}

#[inline(always)]
pub(super) fn card_bit(c: Card) -> u64 {
    1u64 << ((c.suit as u32) * 13 + (c.rank as u32))
}

fn build_combo_table() -> [ComboEntry; NUM_HOLE_COMBOS] {
    let mut table = [ComboEntry {
        c0: ALL_52_CARDS[0],
        c1: ALL_52_CARDS[1],
        mask: 0,
        idx: 0,
    }; NUM_HOLE_COMBOS];
    let mut k = 0usize;
    for (i, &c0) in ALL_52_CARDS.iter().enumerate() {
        for &c1 in &ALL_52_CARDS[(i + 1)..] {
            let idx = combo_index(c0, c1);
            table[k] = ComboEntry {
                c0,
                c1,
                mask: card_bit(c0) | card_bit(c1),
                idx,
            };
            k += 1;
        }
    }
    table
}

/** Runs parallel deterministic Local Best Response exploitability evaluation from disk strategy path. */
pub fn run_holdem_lbr_benchmark(cfg: &LbrConfig<'_>) -> LbrResult {
    let loaded = CompactStrategy::load_any_if_exists(cfg.strategy_path);
    let strategy = loaded.as_ref().map(|(s, _)| s);
    let strategy_index = loaded.as_ref().map(|(_, idx)| idx);
    run_holdem_lbr_benchmark_preloaded(cfg, strategy, strategy_index)
}

/** Runs parallel deterministic Local Best Response exploitability evaluation with a preloaded model. */
pub fn run_holdem_lbr_benchmark_preloaded<S: StrategySource>(
    cfg: &LbrConfig<'_>,
    strategy: Option<&S>,
    strategy_index: Option<&StrategyLookupIndex>,
) -> LbrResult {
    let deals = cfg.deals.max(1);
    let stack_size = cfg.stack_size.max(BIG_BLIND * 2);
    let base_seed = cfg.seed.unwrap_or(2026);
    let combos = build_combo_table();
    let solver = cfg.enable_subgame_search.then(|| {
        SubgameSolver::new(cfg.subgame_iterations)
            .with_stack_size(stack_size)
            .with_threads(1)
    });
    let preflop_hu = if cfg.disable_preflop_hu {
        None
    } else if let Some(p) = cfg.preflop_hu_path {
        PreflopHuModel::load_if_exists(p)
    } else {
        PreflopHuModel::load_default()
    };

    let ctx = LbrContext {
        combos: &combos,
        cfg,
        strategy,
        strategy_index,
        solver: solver.as_ref(),
        preflop_hu: preflop_hu.as_ref(),
    };

    let deal_outcomes: Vec<(f64, f64, [f64; 4])> = (0..deals)
        .into_par_iter()
        .map(|deal_idx| {
            let mut rng = SmallRng::seed_from_u64(
                base_seed.wrapping_add((deal_idx + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
            );
            let deck = deal_cards_prefix(&mut rng, CARDS_PER_DEAL);
            let hole_a = [deck[0], deck[1]];
            let hole_b = [deck[2], deck[3]];
            let runout = &deck[4..CARDS_PER_DEAL];

            let mut street_ev = [0.0f64; 4];
            let g0 = TexasHoldemGame::new_dealt_with_stack(hole_a, hole_b, runout, stack_size);
            let (lbr_as_bb, st0) = ctx.play_single_lbr_hand(g0, 0, &mut rng);
            street_ev[st0] += lbr_as_bb;

            let g1 = TexasHoldemGame::new_dealt_with_stack(hole_a, hole_b, runout, stack_size);
            let (lbr_as_sb, st1) = ctx.play_single_lbr_hand(g1, 1, &mut rng);
            street_ev[st1] += lbr_as_sb;
            (lbr_as_bb, lbr_as_sb, street_ev)
        })
        .collect();

    let mut dup_stats = SimStats::default();
    let mut sb_stats = SimStats::default();
    let mut bb_stats = SimStats::default();
    let mut street_ev_sum = [0.0f64; 4];
    for (lbr_bb, lbr_sb, st_ev) in deal_outcomes {
        dup_stats.record((lbr_bb + lbr_sb) * 0.5);
        bb_stats.record(lbr_bb);
        sb_stats.record(lbr_sb);
        for (dst, &s) in street_ev_sum.iter_mut().zip(st_ev.iter()) {
            *dst += s;
        }
    }

    let exploitability_bb100 = dup_stats.bb_per_100(BIG_BLIND_F64);
    let se_bb100 = dup_stats.se_bb_per_100(BIG_BLIND_F64);
    let exploitability_mbb = exploitability_bb100 * 10.0;
    let se_mbb = se_bb100 * 10.0;
    let ci_95_mbb = (
        exploitability_mbb - 1.96 * se_mbb,
        exploitability_mbb + 1.96 * se_mbb,
    );
    let lbr_sb_mbb = sb_stats.bb_per_100(BIG_BLIND_F64) * 10.0;
    let lbr_bb_mbb = bb_stats.bb_per_100(BIG_BLIND_F64) * 10.0;
    let total_hands = deals * 2;
    let mut per_street_ev_chips = [0.0f64; 4];
    for (dst, &s) in per_street_ev_chips.iter_mut().zip(street_ev_sum.iter()) {
        *dst = s / total_hands as f64;
    }

    if !cfg.quiet {
        let mode_label = if cfg.enable_subgame_search {
            "Enabled"
        } else {
            "Blueprint+Guards"
        };
        let rollouts = cfg.mc_rollouts;
        let (ci_lo, ci_hi) = ci_95_mbb;
        let (pf_ev, f_ev, t_ev, r_ev) = (
            per_street_ev_chips[0],
            per_street_ev_chips[1],
            per_street_ev_chips[2],
            per_street_ev_chips[3],
        );
        println!("============================================================");
        println!("   🎯  Local Best Response (LBR) Exploitability Bound       ");
        println!("============================================================");
        println!("Deals / Hands       : {deals} duplicate deals ({total_hands} hands)");
        println!("Subgame Search      : {mode_label} | MC Rollouts: {rollouts}");
        if let Some(ref pf_hu) = preflop_hu {
            println!(
                "HU Preflop CFR      : Active ({} infosets, stacks={:?})",
                pf_hu.len(),
                pf_hu.stacks_bb()
            );
        } else {
            println!("HU Preflop CFR      : Disabled (Blueprint + Guards)");
        }
        println!(
            "LBR Exploitability  : {exploitability_mbb:+.1} mbb/hand (±{se_mbb:.1}) [{exploitability_bb100:+.2} bb/100]"
        );
        println!("95% Confidence Int. : [{ci_lo:+.1}, {ci_hi:+.1}] mbb/hand");
        println!("Positional LBR Gain : SB {lbr_sb_mbb:+.1} mbb/h | BB {lbr_bb_mbb:+.1} mbb/h");
        println!(
            "Street Attribution  : PF {pf_ev:+.2} | F {f_ev:+.2} | T {t_ev:+.2} | R {r_ev:+.2} chips/hand"
        );
        println!("============================================================\n");
    }

    LbrResult {
        total_deals: deals,
        total_hands,
        exploitability_mbb,
        se_mbb,
        exploitability_bb100,
        ci_95_mbb,
        lbr_sb_mbb,
        lbr_bb_mbb,
        per_street_ev_chips,
    }
}
