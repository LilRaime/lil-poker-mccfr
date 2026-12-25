/*!
 * Parallel K-Means++ with Exact 1D EMD (Flop/Turn) and Pluribus OCHS (River)
 * Card-Abstraction Trainer for K-Means + EMD postflop bucketing.
 */

use std::time::Instant;

use rand::RngExt;
use rand::SeedableRng;
use rand::rngs::SmallRng;
use rayon::prelude::*;

use super::canon::{FlopEmdLut, decode_flop_code, enumerate_canonical_flops};
use super::features::{EMD_FEAT_DIM, extract_postflop_features};
use super::kmeans::{StreetClusterReport, kmeans_pp_cluster};
use super::mlp::{
    EMD_CDF_BINS, EMD_OCHS_DIM, MlpValMetrics, train_river_ochs_mlp, train_turn_cdf_mlp,
};
use super::{EmdAbstraction, cdf_mean_ehs, emd_l1_cdf, l2_sq_ochs, ochs_mean};
use crate::cfr::abstraction::preflop::{preflop_bucket, preflop_strength_tier};
use crate::cfr::abstraction::texture::compute_board_summary;
use crate::game::config::{NUM_CARDS_DECK, NUM_EMD_BUCKETS};
use crate::game::holdem::{ALL_52_CARDS, Card, evaluate_7cards};

/** Training hyperparameters for generating `models/holdem_emd.bin`. */
#[derive(Debug, Clone)]
pub struct EmdTrainConfig {
    pub max_flops: usize,
    pub flop_rollouts: usize,
    pub flop_opps: usize,
    pub turn_samples: usize,
    pub turn_opps: usize,
    pub river_samples: usize,
    pub kmeans_iters: usize,
    pub mlp_epochs: usize,
    pub threads: usize,
    pub seed: u64,
}

impl Default for EmdTrainConfig {
    fn default() -> Self {
        let threads = std::thread::available_parallelism()
            .map_or(4, std::num::NonZero::get)
            .min(16);
        Self {
            max_flops: 0,
            flop_rollouts: 24,
            flop_opps: 12,
            turn_samples: 220_000,
            turn_opps: 32,
            river_samples: 220_000,
            kmeans_iters: 25,
            mlp_epochs: 50,
            threads,
            seed: 42,
        }
    }
}

/** Full training summary returned by [`train_emd_abstraction`]. */
#[derive(Debug, Clone)]
pub struct EmdTrainReport {
    pub flop: StreetClusterReport,
    pub turn: StreetClusterReport,
    pub river: StreetClusterReport,
    pub turn_mlp: MlpValMetrics,
    pub river_mlp: MlpValMetrics,
    pub total_secs: f64,
}

#[derive(Clone, Copy)]
struct FastRng(u64);

impl FastRng {
    #[inline(always)]
    fn new(seed: u64) -> Self {
        Self(seed.max(0x9E37_79B9_7F4A_7C15))
    }

    #[inline(always)]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    #[inline(always)]
    fn range(&mut self, upper: usize) -> usize {
        ((self.next_u64() as u128 * upper as u128) >> 64) as usize
    }
}

#[inline(always)]
fn card_bit(c: Card) -> u64 {
    1u64 << ((c.suit as usize) * 13 + (c.rank as usize))
}

#[inline]
fn build_rem_deck(used_mask: u64) -> ([Card; NUM_CARDS_DECK], usize) {
    let mut rem = [ALL_52_CARDS[0]; NUM_CARDS_DECK];
    let mut len = 0usize;
    for (id, &c) in ALL_52_CARDS.iter().enumerate() {
        if (used_mask & (1u64 << id)) == 0 {
            rem[len] = c;
            len += 1;
        }
    }
    (rem, len)
}

#[inline]
fn draw_distinct_k<const K: usize>(
    rem: &[Card],
    rem_len: usize,
    extra_mask: u64,
    rng: &mut FastRng,
) -> [Card; K] {
    let mut out = [ALL_52_CARDS[0]; K];
    let mut used = extra_mask;
    let mut got = 0usize;
    while got < K {
        let c = rem[rng.range(rem_len)];
        let bit = card_bit(c);
        if (used & bit) == 0 {
            used |= bit;
            out[got] = c;
            got += 1;
        }
    }
    out
}

fn compute_flop_cdf(
    hole: [Card; 2],
    flop: [Card; 3],
    rollouts: usize,
    opps: usize,
    seed: u64,
) -> [f32; EMD_CDF_BINS] {
    let used = card_bit(hole[0])
        | card_bit(hole[1])
        | card_bit(flop[0])
        | card_bit(flop[1])
        | card_bit(flop[2]);
    let (rem, rem_len) = build_rem_deck(used);
    let mut rng = FastRng::new(seed);
    let mut hist = [0u32; EMD_CDF_BINS];
    let r_n = rollouts.max(1);
    let o_n = opps.max(1);

    for _ in 0..r_n {
        let tr = draw_distinct_k::<2>(&rem, rem_len, 0, &mut rng);
        let board5 = [flop[0], flop[1], flop[2], tr[0], tr[1]];
        let hero_score = evaluate_7cards(&hole, &board5);
        let tr_mask = card_bit(tr[0]) | card_bit(tr[1]);

        let mut win_half = 0u32;
        for _ in 0..o_n {
            let opp = draw_distinct_k::<2>(&rem, rem_len, tr_mask, &mut rng);
            let opp_score = evaluate_7cards(&opp, &board5);
            if hero_score > opp_score {
                win_half += 2;
            } else if hero_score == opp_score {
                win_half += 1;
            }
        }
        let eq = win_half as f32 / (2 * o_n) as f32;
        let bin = ((eq * EMD_CDF_BINS as f32) as usize).min(EMD_CDF_BINS - 1);
        hist[bin] += 1;
    }

    let inv = 1.0 / r_n as f32;
    let mut cdf = [0.0f32; EMD_CDF_BINS];
    let mut run = 0.0f32;
    for b in 0..EMD_CDF_BINS {
        run += hist[b] as f32 * inv;
        cdf[b] = run;
    }
    cdf[EMD_CDF_BINS - 1] = 1.0;
    cdf
}

fn compute_turn_cdf_exact(
    hole: [Card; 2],
    turn_board: [Card; 4],
    opps: usize,
    seed: u64,
) -> [f32; EMD_CDF_BINS] {
    let used = card_bit(hole[0])
        | card_bit(hole[1])
        | card_bit(turn_board[0])
        | card_bit(turn_board[1])
        | card_bit(turn_board[2])
        | card_bit(turn_board[3]);
    let (rem, rem_len) = build_rem_deck(used);
    let mut rng = FastRng::new(seed);
    let mut hist = [0u32; EMD_CDF_BINS];
    let o_n = opps.max(1);

    for &river in &rem[..rem_len] {
        let board5 = [
            turn_board[0],
            turn_board[1],
            turn_board[2],
            turn_board[3],
            river,
        ];
        let hero_score = evaluate_7cards(&hole, &board5);
        let r_mask = card_bit(river);

        let mut win_half = 0u32;
        for _ in 0..o_n {
            let opp = draw_distinct_k::<2>(&rem, rem_len, r_mask, &mut rng);
            let opp_score = evaluate_7cards(&opp, &board5);
            if hero_score > opp_score {
                win_half += 2;
            } else if hero_score == opp_score {
                win_half += 1;
            }
        }
        let eq = win_half as f32 / (2 * o_n) as f32;
        let bin = ((eq * EMD_CDF_BINS as f32) as usize).min(EMD_CDF_BINS - 1);
        hist[bin] += 1;
    }

    let inv = 1.0 / rem_len.max(1) as f32;
    let mut cdf = [0.0f32; EMD_CDF_BINS];
    let mut run = 0.0f32;
    for b in 0..EMD_CDF_BINS {
        run += hist[b] as f32 * inv;
        cdf[b] = run;
    }
    cdf[EMD_CDF_BINS - 1] = 1.0;
    cdf
}

fn build_combo_tier_table() -> [u8; 1326] {
    let mut tbl = [0u8; 1326];
    let mut idx = 0usize;
    for i in 0..NUM_CARDS_DECK {
        let c0 = ALL_52_CARDS[i];
        for &c1 in &ALL_52_CARDS[(i + 1)..NUM_CARDS_DECK] {
            let pf = preflop_bucket(c0, c1).0;
            tbl[idx] = preflop_strength_tier(pf).saturating_sub(1).min(7);
            idx += 1;
        }
    }
    tbl
}

fn compute_river_ochs_exact(
    hole: [Card; 2],
    board5: [Card; 5],
    combo_tiers: &[u8; 1326],
) -> [f32; EMD_OCHS_DIM] {
    let hero_score = evaluate_7cards(&hole, &board5);
    let used = card_bit(hole[0])
        | card_bit(hole[1])
        | card_bit(board5[0])
        | card_bit(board5[1])
        | card_bit(board5[2])
        | card_bit(board5[3])
        | card_bit(board5[4]);

    let mut wins_half = [0u32; EMD_OCHS_DIM];
    let mut totals = [0u32; EMD_OCHS_DIM];
    let mut idx = 0usize;
    for (i, &c0) in ALL_52_CARDS.iter().enumerate() {
        let b0 = 1u64 << i;
        if (used & b0) != 0 {
            idx += NUM_CARDS_DECK - i - 1;
            continue;
        }
        for (j, &c1) in ALL_52_CARDS.iter().enumerate().skip(i + 1) {
            let b1 = 1u64 << j;
            if (used & b1) == 0 {
                let opp_score = evaluate_7cards(&[c0, c1], &board5);
                let tier = combo_tiers[idx] as usize;
                totals[tier] += 2;
                if hero_score > opp_score {
                    wins_half[tier] += 2;
                } else if hero_score == opp_score {
                    wins_half[tier] += 1;
                }
            }
            idx += 1;
        }
    }

    let mut out = [0.5f32; EMD_OCHS_DIM];
    for t in 0..EMD_OCHS_DIM {
        if totals[t] > 0 {
            out[t] = wins_half[t] as f32 / totals[t] as f32;
        }
    }
    out
}

fn deal_stratified_hand(
    board_len: usize,
    force_rare: bool,
    rng: &mut SmallRng,
) -> ([Card; 2], [Card; 5]) {
    for _ in 0..48 {
        let mut used = 0u64;
        let mut picked = [ALL_52_CARDS[0]; 7];
        let need = 2 + board_len;
        let mut got = 0usize;
        while got < need {
            let id = rng.random_range(0..NUM_CARDS_DECK);
            let bit = 1u64 << id;
            if (used & bit) == 0 {
                used |= bit;
                picked[got] = ALL_52_CARDS[id];
                got += 1;
            }
        }
        let hole = [picked[0], picked[1]];
        let mut board = [ALL_52_CARDS[0]; 5];
        board[..board_len].copy_from_slice(&picked[2..need]);
        if !force_rare {
            return (hole, board);
        }
        let summary = compute_board_summary(&board[..board_len]);
        let score = evaluate_7cards(&hole, &board[..board_len]);
        let cat = score >> 32;
        if cat >= 2
            || summary.is_three_fl()
            || summary.is_four_fl()
            || summary.is_four_st()
            || summary.is_paired()
        {
            return (hole, board);
        }
    }
    let mut used = 0u64;
    let mut picked = [ALL_52_CARDS[0]; 7];
    let need = 2 + board_len;
    let mut got = 0usize;
    while got < need {
        let id = rng.random_range(0..NUM_CARDS_DECK);
        let bit = 1u64 << id;
        if (used & bit) == 0 {
            used |= bit;
            picked[got] = ALL_52_CARDS[id];
            got += 1;
        }
    }
    let mut board = [ALL_52_CARDS[0]; 5];
    board[..board_len].copy_from_slice(&picked[2..need]);
    ([picked[0], picked[1]], board)
}

/**
 * Trains the complete K-Means + EMD abstraction (`Flop` exact canonical LUT,
 * `Turn` exact 46-river CDF -> K-Means++ EMD -> MLP, `River` exact 990-combo OCHS -> K-Means++ -> MLP).
 */
pub fn train_emd_abstraction(cfg: &EmdTrainConfig) -> (EmdAbstraction, EmdTrainReport) {
    let _ = rayon::ThreadPoolBuilder::new()
        .num_threads(cfg.threads.max(1))
        .build_global();
    let total_t0 = Instant::now();
    let k = NUM_EMD_BUCKETS;

    /* 1. Flop: exact 1,286,792 canonical hands -> rollout CDFs -> K-Means++ 1D EMD */
    eprintln!("[1/3] Enumerating exact canonical flops...");
    let mut flop_codes = enumerate_canonical_flops();
    if cfg.max_flops > 0 && cfg.max_flops < flop_codes.len() {
        let step = (flop_codes.len() / cfg.max_flops).max(1);
        flop_codes = flop_codes
            .into_iter()
            .step_by(step)
            .take(cfg.max_flops)
            .collect();
    }
    eprintln!(
        "      Computing Flop CDFs ({} canonical flops, {} rollouts x {} opps)...",
        flop_codes.len(),
        cfg.flop_rollouts,
        cfg.flop_opps
    );
    let flop_cdfs: Vec<[f32; EMD_CDF_BINS]> = flop_codes
        .par_iter()
        .enumerate()
        .map(|(idx, &code)| {
            let (hole, board) = decode_flop_code(code);
            let s = cfg
                .seed
                .wrapping_add((idx as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            compute_flop_cdf(hole, board, cfg.flop_rollouts, cfg.flop_opps, s)
        })
        .collect();
    let (_, _, flop_buckets, flop_report) = kmeans_pp_cluster(
        &flop_cdfs,
        k,
        cfg.kmeans_iters,
        cfg.seed.wrapping_add(101),
        emd_l1_cdf,
        cdf_mean_ehs,
    );
    drop(flop_cdfs);
    let flop_lut = FlopEmdLut::from_sorted_codes_and_buckets(&flop_codes, &flop_buckets);
    drop(flop_codes);
    drop(flop_buckets);
    eprintln!(
        "      Flop done in {:.2}s | distortion={:.4} | min/max={}/{} | empty={}",
        flop_report.elapsed_secs,
        flop_report.avg_distortion,
        flop_report.min_cluster_count,
        flop_report.max_cluster_count,
        flop_report.empty_clusters
    );

    /* 2. Turn: stratified samples -> exact 46-river CDF -> K-Means++ 1D EMD -> MLP */
    eprintln!(
        "[2/3] Generating Turn exact-46 CDFs ({} samples x {} opps)...",
        cfg.turn_samples, cfg.turn_opps
    );
    let turn_data: Vec<([f32; EMD_FEAT_DIM], [f32; EMD_CDF_BINS])> = (0..cfg.turn_samples)
        .into_par_iter()
        .map(|idx| {
            let mut rng = SmallRng::seed_from_u64(
                cfg.seed
                    .wrapping_add(mix_seed(idx as u64, 0x517C_C1B7_2722_0A95)),
            );
            let force_rare = idx % 5 == 0;
            let (hole, board5) = deal_stratified_hand(4, force_rare, &mut rng);
            let turn_b = [board5[0], board5[1], board5[2], board5[3]];
            let summary = compute_board_summary(&turn_b);
            let score = evaluate_7cards(&hole, &turn_b);
            let feat = extract_postflop_features(hole, &turn_b, score, summary);
            let cdf = compute_turn_cdf_exact(
                hole,
                turn_b,
                cfg.turn_opps,
                cfg.seed
                    .wrapping_add((idx as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9)),
            );
            (feat, cdf)
        })
        .collect();
    let (turn_feats, turn_cdfs): (Vec<_>, Vec<_>) = turn_data.into_iter().unzip();
    let (turn_centroids, turn_means, _, turn_report) = kmeans_pp_cluster(
        &turn_cdfs,
        k,
        cfg.kmeans_iters,
        cfg.seed.wrapping_add(202),
        emd_l1_cdf,
        cdf_mean_ehs,
    );
    let (turn_mlp, turn_mlp_metrics) = train_turn_cdf_mlp(
        &turn_feats,
        &turn_cdfs,
        cfg.mlp_epochs,
        cfg.seed.wrapping_add(303),
    );
    drop(turn_feats);
    drop(turn_cdfs);
    eprintln!(
        "      Turn done in {:.2}s | distortion={:.4} | val_emd={:.4} mean_rmse={:.4} | min/max={}/{} | empty={}",
        turn_report.elapsed_secs,
        turn_report.avg_distortion,
        turn_mlp_metrics.dist_error,
        turn_mlp_metrics.mean_rmse,
        turn_report.min_cluster_count,
        turn_report.max_cluster_count,
        turn_report.empty_clusters
    );

    /* 3. River: stratified samples -> exact 990-combo 8-tier OCHS -> K-Means++ L2 -> MLP */
    eprintln!(
        "[3/3] Generating River exact 8-tier OCHS ({} samples)...",
        cfg.river_samples
    );
    let combo_tiers = build_combo_tier_table();
    let river_data: Vec<([f32; EMD_FEAT_DIM], [f32; EMD_OCHS_DIM])> = (0..cfg.river_samples)
        .into_par_iter()
        .map(|idx| {
            let mut rng = SmallRng::seed_from_u64(
                cfg.seed
                    .wrapping_add(mix_seed(idx as u64, 0x94D0_49BB_1331_11EB)),
            );
            let force_rare = idx % 5 == 0;
            let (hole, board5) = deal_stratified_hand(5, force_rare, &mut rng);
            let summary = compute_board_summary(&board5);
            let score = evaluate_7cards(&hole, &board5);
            let feat = extract_postflop_features(hole, &board5, score, summary);
            let ochs = compute_river_ochs_exact(hole, board5, &combo_tiers);
            (feat, ochs)
        })
        .collect();
    let (river_feats, river_ochs): (Vec<_>, Vec<_>) = river_data.into_iter().unzip();
    let (river_centroids, river_means, _, river_report) = kmeans_pp_cluster(
        &river_ochs,
        k,
        cfg.kmeans_iters,
        cfg.seed.wrapping_add(404),
        l2_sq_ochs,
        ochs_mean,
    );
    let (river_mlp, river_mlp_metrics) = train_river_ochs_mlp(
        &river_feats,
        &river_ochs,
        cfg.mlp_epochs,
        cfg.seed.wrapping_add(505),
    );
    drop(river_feats);
    drop(river_ochs);
    eprintln!(
        "      River done in {:.2}s | distortion={:.4} | val_ochs_rmse={:.4} mean_rmse={:.4} | min/max={}/{} | empty={}",
        river_report.elapsed_secs,
        river_report.avg_distortion,
        river_mlp_metrics.dist_error,
        river_mlp_metrics.mean_rmse,
        river_report.min_cluster_count,
        river_report.max_cluster_count,
        river_report.empty_clusters
    );

    let abstraction = EmdAbstraction {
        flop_lut,
        turn_centroids: turn_centroids.into_boxed_slice(),
        turn_means: turn_means.into_boxed_slice(),
        turn_mlp,
        river_centroids: river_centroids.into_boxed_slice(),
        river_means: river_means.into_boxed_slice(),
        river_mlp,
    };
    let report = EmdTrainReport {
        flop: flop_report,
        turn: turn_report,
        river: river_report,
        turn_mlp: turn_mlp_metrics,
        river_mlp: river_mlp_metrics,
        total_secs: total_t0.elapsed().as_secs_f64(),
    };
    (abstraction, report)
}

#[inline(always)]
const fn mix_seed(idx: u64, salt: u64) -> u64 {
    idx.wrapping_add(1).wrapping_mul(salt)
}
