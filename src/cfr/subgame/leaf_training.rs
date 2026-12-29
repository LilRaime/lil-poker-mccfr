/*!
 * Self-Supervised Ground-Truth Dataset Generator for `LeafValueNet`.
 *
 * Solves diverse Turn (2-street exact) and River (exact) subgame spots using
 * our own deterministic CFR+ solvers and emits `(features, exact_delta_norm)`
 * cell samples weighted by equilibrium reach mass.
 */

use rand::rngs::SmallRng;
use rand::{RngExt, SeedableRng};
use rayon::prelude::*;

use super::exact_common::board_leaf_texture;
use super::leaf::heuristic_delta_norm_for_cell;
use super::leaf_net::{
    LeafFeatureInputs, LeafTrainingSample, build_leaf_features, leaf_max_future_swing,
};
use super::reach::{OpponentReachDistribution, ReachRequest};
use super::river::solve_river_leaf_samples;
use super::turn::solve_turn_leaf_samples;
use crate::game::{
    config::{
        BIG_BLIND, CALL_CHECK, NUM_ROUNDS, RAISE_HALF_POT, RAISE_MIN, RAISE_THIRD_POT, ROUND_RIVER,
        ROUND_TURN,
    },
    holdem::{ALL_52_CARDS, Card, RoundHistory},
};

pub(super) struct LeafSampleEmitCfg {
    pub spot_id: usize,
    pub p0_c: f64,
    pub p1_c: f64,
    pub eff_rem: f64,
    pub is_river_leaf: bool,
    pub board_paired: bool,
    pub board_flush_danger: f32,
    pub board_straight_danger: f32,
}

pub(super) struct LeafSpotSolveReq<'a> {
    pub hole: [Card; 2],
    pub board: &'a [Card],
    pub hist_rounds: &'a [RoundHistory; NUM_ROUNDS],
    pub contributions: [i32; 2],
    pub stack_size: i32,
    pub opp_dist: &'a OpponentReachDistribution,
    pub hero_dist: &'a OpponentReachDistribution,
    pub emit_cfg: &'a LeafSampleEmitCfg,
}

#[inline]
pub(super) fn push_leaf_cell_sample(
    out: &mut Vec<LeafTrainingSample>,
    cfg: &LeafSampleEmitCfg,
    win_lose_compat: (f64, f64, f64),
    buckets: (usize, usize),
    exact_ev_p0: f64,
    reach_weight: f64,
) {
    let (win_p0, lose_p0, compat) = win_lose_compat;
    let (b0_base, b1_base) = buckets;
    if compat <= 1e-4 || reach_weight <= 1e-8 || cfg.eff_rem <= 1.0 {
        return;
    }
    let pot = cfg.p0_c + cfg.p1_c;
    let max_swing = leaf_max_future_swing(pot, cfg.eff_rem);
    if max_swing <= 1.0 {
        return;
    }
    let ret0 = win_p0 * cfg.p1_c - lose_p0 * cfg.p0_c;
    let denom = compat * max_swing;
    let target_delta_norm = ((exact_ev_p0 - ret0) / denom).clamp(-0.98, 0.98) as f32;
    let heur_delta_norm = heuristic_delta_norm_for_cell(
        win_lose_compat,
        buckets,
        (cfg.p0_c, cfg.p1_c),
        cfg.eff_rem,
        cfg.is_river_leaf,
    );
    let win_prob = (win_p0 / compat) as f32;
    let lose_prob = (lose_p0 / compat) as f32;
    let spr = (cfg.eff_rem / pot.max(1.0)) as f32;
    let features = build_leaf_features(&LeafFeatureInputs {
        win_prob,
        lose_prob,
        b0_base,
        b1_base,
        spr,
        is_river_leaf: cfg.is_river_leaf,
        board_paired: cfg.board_paired,
        board_flush_danger: cfg.board_flush_danger,
        board_straight_danger: cfg.board_straight_danger,
    });
    out.push(LeafTrainingSample {
        spot_id: cfg.spot_id,
        features,
        target_delta_norm,
        heuristic_delta_norm: heur_delta_norm,
        weight: (reach_weight * compat) as f32,
    });
}

fn sample_spot_history(rng: &mut SmallRng, round: u8) -> ([RoundHistory; NUM_ROUNDS], i32) {
    let mut h = [RoundHistory::new(); NUM_ROUNDS];
    let pot_mode = rng.random_range(0..4u8);
    let base_pot_bb = match pot_mode {
        0 => {
            h[0].push(RAISE_MIN);
            h[0].push(CALL_CHECK);
            h[1].push(CALL_CHECK);
            h[1].push(CALL_CHECK);
            rng.random_range(4..=6)
        }
        1 => {
            h[0].push(RAISE_MIN);
            h[0].push(CALL_CHECK);
            h[1].push(RAISE_THIRD_POT);
            h[1].push(CALL_CHECK);
            rng.random_range(7..=11)
        }
        2 => {
            h[0].push(RAISE_MIN);
            h[0].push(RAISE_HALF_POT);
            h[0].push(CALL_CHECK);
            h[1].push(CALL_CHECK);
            h[1].push(CALL_CHECK);
            rng.random_range(12..=20)
        }
        _ => {
            h[0].push(RAISE_MIN);
            h[0].push(RAISE_THIRD_POT);
            h[0].push(CALL_CHECK);
            h[1].push(RAISE_THIRD_POT);
            h[1].push(CALL_CHECK);
            rng.random_range(18..=32)
        }
    };
    if round == ROUND_RIVER {
        match rng.random_range(0..3u8) {
            0 => {
                h[2].push(CALL_CHECK);
                h[2].push(CALL_CHECK);
            }
            1 => {
                h[2].push(RAISE_THIRD_POT);
                h[2].push(CALL_CHECK);
            }
            _ => {
                h[2].push(RAISE_HALF_POT);
                h[2].push(CALL_CHECK);
            }
        }
    }
    (h, base_pot_bb)
}

fn generate_single_spot_samples(spot_id: usize, seed: u64) -> Vec<LeafTrainingSample> {
    let mut rng = SmallRng::seed_from_u64(seed);
    let mut deck = ALL_52_CARDS;
    for i in 0..7 {
        let j = rng.random_range(i..deck.len());
        deck.swap(i, j);
    }
    let hole = [deck[0], deck[1]];
    let is_river = rng.random_range(0..100u8) >= 65;
    let round = if is_river { ROUND_RIVER } else { ROUND_TURN };
    let board_len = if is_river { 5 } else { 4 };
    let board: Vec<Card> = deck[2..2 + board_len].to_vec();
    let rem_deck: Vec<Card> = ALL_52_CARDS
        .iter()
        .copied()
        .filter(|c| !hole.contains(c) && !board.contains(c))
        .collect();
    let board_only_deck: Vec<Card> = ALL_52_CARDS
        .iter()
        .copied()
        .filter(|c| !board.contains(c))
        .collect();

    let (hist, base_pot_bb) = sample_spot_history(&mut rng, round);
    let pot_chips = base_pot_bb * BIG_BLIND;
    let half_pot = (pot_chips / 2).max(BIG_BLIND);
    let spr_target: f64 = match rng.random_range(0..5u8) {
        0 => rng.random_range(0.35..1.1),
        1 => rng.random_range(1.1..2.4),
        2 => rng.random_range(2.4..4.5),
        3 => rng.random_range(4.5..7.5),
        _ => rng.random_range(7.5..11.0),
    };
    let eff_rem_chips = ((pot_chips as f64) * spr_target).round().max(100.0) as i32;
    let stack_size = half_pot + eff_rem_chips;
    let contribs = [half_pot, half_pot];

    let opp_req = ReachRequest {
        remaining_deck: &rem_deck,
        board: &board,
        round,
        target_player: Some(1),
        active_player: Some(0),
        eff_stack_bb: Some(stack_size / BIG_BLIND.max(1)),
        ..Default::default()
    };
    let hero_req = ReachRequest {
        remaining_deck: &board_only_deck,
        board: &board,
        round,
        target_player: Some(0),
        active_player: Some(0),
        eff_stack_bb: Some(stack_size / BIG_BLIND.max(1)),
        ..Default::default()
    };
    let opp_dist = OpponentReachDistribution::build(&opp_req, &hist);
    let hero_dist = OpponentReachDistribution::build(&hero_req, &hist);
    let tex = board_leaf_texture(&board);
    let emit_cfg = LeafSampleEmitCfg {
        spot_id,
        p0_c: contribs[0] as f64,
        p1_c: contribs[1] as f64,
        eff_rem: eff_rem_chips as f64,
        is_river_leaf: is_river,
        board_paired: tex.paired,
        board_flush_danger: tex.flush_danger,
        board_straight_danger: tex.straight_danger,
    };

    let req = LeafSpotSolveReq {
        hole,
        board: &board,
        hist_rounds: &hist,
        contributions: contribs,
        stack_size,
        opp_dist: &opp_dist,
        hero_dist: &hero_dist,
        emit_cfg: &emit_cfg,
    };
    if is_river {
        solve_river_leaf_samples(&req)
    } else {
        solve_turn_leaf_samples(&req)
    }
}

/** Generates deterministic exact Turn/River continuation-leaf training samples in parallel. */
pub fn generate_leaf_training_dataset(
    num_spots: usize,
    seed: u64,
    threads: usize,
) -> Vec<LeafTrainingSample> {
    let eff_threads = threads.max(1);
    let run_all = || {
        (0..num_spots)
            .into_par_iter()
            .flat_map_iter(|spot_id| {
                let spot_seed = seed
                    .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add((spot_id as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
                generate_single_spot_samples(spot_id, spot_seed)
            })
            .collect()
    };
    if let Ok(pool) = rayon::ThreadPoolBuilder::new()
        .num_threads(eff_threads)
        .build()
    {
        pool.install(run_all)
    } else {
        run_all()
    }
}
