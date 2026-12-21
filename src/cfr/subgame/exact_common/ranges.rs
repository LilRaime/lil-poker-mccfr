/*! Shared Range Clustering, Blocker-Aware Showdown Math, and Runout Stratification */

use super::super::reach::{
    CachedStreetCfv, NUM_HOLE_COMBOS, OpponentReachDistribution, SolvedStreetPosterior,
    StreetActionPosterior, combo_index,
};
use crate::{
    cfr::abstraction::{
        BUCKET_FLUSH_MIN, BUCKET_OVERPAIR_MIN, BUCKET_STRAIGHT_MIN, BUCKET_TOP_PAIR_MIN,
        BUCKET_TRIPS_MIN, BUCKET_TWO_PAIR_MIN, BUCKET_WEAK_DRAW_MIN, BUCKET_WEAK_PAIR_MIN,
        PostflopBucket, postflop_equity_bucket_with_score,
    },
    game::{
        config::{
            BIG_BLIND, NUM_CARDS_DECK, NUM_COMMUNITY_CARDS, NUM_RANKS, NUM_SUITS, ROUND_FLOP,
            ROUND_RIVER, ROUND_TURN,
        },
        holdem::{Card, Rank, evaluate_7cards},
    },
};

pub(in crate::cfr::subgame) const NUM_SEMANTIC_BANDS: usize = 5;
pub(in crate::cfr::subgame) const FLOP_TURN_BAND_PRIORITIES: [f64; NUM_SEMANTIC_BANDS] =
    [0.70, 1.35, 1.00, 1.45, 1.55];
pub(in crate::cfr::subgame) const RIVER_BAND_PRIORITIES: [f64; NUM_SEMANTIC_BANDS] =
    [0.75, 1.05, 1.35, 1.35, 1.50];

/** Lightweight Flop/Turn dominant-suit blocker mask for separating nut-blocker air from dead rag. */
struct StreetFeatureMask {
    flush_suit: Option<usize>,
    nut_rank: u8,
    second_nut_rank: u8,
}

impl StreetFeatureMask {
    fn from_board(board: &[Card]) -> Self {
        let mut suit_counts = [0u8; NUM_SUITS];
        let mut suit_masks = [0u16; NUM_SUITS];
        for &c in board {
            let s = c.suit as usize;
            suit_counts[s] += 1;
            suit_masks[s] |= 1u16 << (c.rank as usize);
        }
        let mut best_suit: Option<usize> = None;
        let mut best_cnt = 1u8;
        for (s, &cnt) in suit_counts.iter().enumerate() {
            if cnt > best_cnt {
                best_cnt = cnt;
                best_suit = Some(s);
            }
        }
        if let Some(fs) = best_suit {
            let unseen = 0x1FFFu16 & !suit_masks[fs];
            if unseen != 0 {
                let nut_rank = (15 - unseen.leading_zeros()) as u8;
                let unseen_no_nut = unseen & !(1u16 << nut_rank);
                let second_nut_rank = if unseen_no_nut != 0 {
                    (15 - unseen_no_nut.leading_zeros()) as u8
                } else {
                    nut_rank
                };
                return Self {
                    flush_suit: Some(fs),
                    nut_rank,
                    second_nut_rank,
                };
            }
        }
        Self {
            flush_suit: None,
            nut_rank: 0,
            second_nut_rank: 0,
        }
    }

    #[inline]
    fn sub_tag(&self, band: usize, combo: [Card; 2], base: u8) -> u8 {
        match band {
            0 => {
                if let Some(fs) = self.flush_suit {
                    let mut tag = 0u8;
                    for c in combo {
                        if c.suit as usize == fs {
                            let r = c.rank as u8;
                            if r == self.nut_rank {
                                return 2;
                            }
                            if r == self.second_nut_rank {
                                tag = 1;
                            }
                        }
                    }
                    tag
                } else {
                    0
                }
            }
            1 => {
                if base >= PostflopBucket::COMBO_DRAW_MIN {
                    3
                } else if base >= PostflopBucket::NUT_DRAW_MIN {
                    2
                } else if base >= PostflopBucket::FLUSH_OESD_DRAW_MIN {
                    1
                } else {
                    0
                }
            }
            2 => u8::from(base >= PostflopBucket::MID_UNDERPAIR_MIN),
            3 => {
                if base >= BUCKET_OVERPAIR_MIN as u8 {
                    2
                } else if base >= PostflopBucket::STRONG_DRY_TOP_PAIR_MIN {
                    1
                } else {
                    0
                }
            }
            _ => {
                if base >= BUCKET_FLUSH_MIN as u8 {
                    3
                } else if base >= BUCKET_STRAIGHT_MIN as u8 {
                    2
                } else if base >= BUCKET_TRIPS_MIN as u8 {
                    1
                } else {
                    0
                }
            }
        }
    }
}

#[inline]
pub(in crate::cfr::subgame) const fn street_semantic_band(base: u8) -> usize {
    if base < BUCKET_WEAK_DRAW_MIN as u8 {
        0
    } else if base < BUCKET_WEAK_PAIR_MIN as u8 {
        1
    } else if base < BUCKET_TOP_PAIR_MIN as u8 {
        2
    } else if base < BUCKET_TWO_PAIR_MIN as u8 {
        3
    } else {
        4
    }
}

/** Counts active combos with finite weight above `1e-12` in a reach distribution. */
#[inline]
pub(in crate::cfr::subgame) fn count_active_combos(dist: &OpponentReachDistribution) -> usize {
    dist.weights
        .iter()
        .filter(|&&w| w.is_finite() && w > 1e-12)
        .count()
}

/** Computes an adaptive per-side range bucket cap from street, depth, SPR, and range width. */
pub(in crate::cfr::subgame) fn dynamic_street_bucket_cap(
    round: u8,
    max_depth_streets: u8,
    pot: i32,
    eff_rem: i32,
    active_combos: usize,
) -> usize {
    let pot_safe = pot.max(1);
    let is_shallow = eff_rem <= pot_safe.saturating_mul(2);
    match round {
        ROUND_RIVER => {
            if is_shallow || pot >= BIG_BLIND * 12 || active_combos <= 140 {
                30
            } else {
                26
            }
        }
        ROUND_TURN => {
            if max_depth_streets <= 1 || is_shallow || active_combos <= 120 {
                16
            } else if eff_rem > pot_safe.saturating_mul(6) {
                12
            } else {
                14
            }
        }
        ROUND_FLOP => {
            if max_depth_streets <= 1 || is_shallow {
                16
            } else if eff_rem > pot_safe.saturating_mul(8) {
                12
            } else {
                14
            }
        }
        _ => 14,
    }
}

/**
 * Allocates up to `max_buckets` cluster slots across semantic bands proportional to
 * `mass^0.65 * priority`, capping each band at its distinct equivalence-class count
 * and redistributing surplus slots to unsaturated bands.
 */
pub(in crate::cfr::subgame) fn allocate_band_slots(
    band_masses: &[f64; NUM_SEMANTIC_BANDS],
    band_distinct: &[usize; NUM_SEMANTIC_BANDS],
    band_priorities: &[f64; NUM_SEMANTIC_BANDS],
    max_buckets: usize,
) -> [usize; NUM_SEMANTIC_BANDS] {
    let mut slots = [0usize; NUM_SEMANTIC_BANDS];
    if max_buckets == 0 {
        return slots;
    }

    let mut remaining = max_buckets;
    let mut order = [0usize, 1, 2, 3, 4];
    order.sort_by(|&a, &b| {
        band_priorities[b]
            .total_cmp(&band_priorities[a])
            .then_with(|| band_masses[b].total_cmp(&band_masses[a]))
    });
    for b in order {
        if remaining == 0 {
            break;
        }
        if band_distinct[b] > 0 && band_masses[b] > 0.0 {
            slots[b] = 1;
            remaining -= 1;
        }
    }

    while remaining > 0 {
        let mut best_band: Option<usize> = None;
        let mut best_score = -1.0f64;
        for b in 0..NUM_SEMANTIC_BANDS {
            if slots[b] >= band_distinct[b] || band_masses[b] <= 0.0 {
                continue;
            }
            let desired_weight = band_masses[b].powf(0.65) * band_priorities[b];
            let score = desired_weight / (slots[b] as f64 + 1.0);
            if score > best_score {
                best_score = score;
                best_band = Some(b);
            }
        }
        match best_band {
            Some(b) => {
                slots[b] += 1;
                remaining -= 1;
            }
            None => break,
        }
    }
    slots
}

/** Packed `(score, card0_id, card1_id, norm_weight)` entry for $O(|H|+|O|)$ blocker-aware sweeps. */
pub(in crate::cfr::subgame) type ScoredCardCombo = (u64, u8, u8, f64);

/** Street-level quantile bucket holding normalized member hole combos. */
pub(in crate::cfr::subgame) struct RangeBucket {
    pub base_bucket: u8,
    pub combos: Vec<([Card; 2], f64)>,
}

/** Clustered Turn or Flop ranges with Hero's exact hand isolated in slot 0. */
pub(in crate::cfr::subgame) struct ClusteredStreetRanges {
    pub hero_buckets: Vec<RangeBucket>,
    pub opp_buckets: Vec<RangeBucket>,
    pub hero_bases: Vec<u8>,
    pub opp_bases: Vec<u8>,
    pub hero_reach_init: Vec<f64>,
    pub opp_reach_init: Vec<f64>,
}

/** Computes lightweight board texture flags (`paired`, `flush_danger` in `{0.0, 0.5, 1.0}`). */
#[inline]
pub(in crate::cfr::subgame) fn board_leaf_texture(board: &[Card]) -> (bool, f32) {
    let mut rank_counts = [0u8; NUM_RANKS];
    let mut suit_counts = [0u8; NUM_SUITS];
    for &c in board {
        rank_counts[c.rank as usize] += 1;
        suit_counts[c.suit as usize] += 1;
    }
    let paired = rank_counts.iter().any(|&cnt| cnt >= 2);
    let max_suit = suit_counts.iter().copied().max().unwrap_or(0);
    let flush_danger = if max_suit >= 3 {
        1.0
    } else if max_suit == 2 {
        0.5
    } else {
        0.0
    };
    (paired, flush_danger)
}

/** Projects cached 1326-combo prior-street opponent CFVs onto clustered dynamic buckets. */
pub(in crate::cfr::subgame) fn project_cfv_to_range_buckets(
    cfv: &CachedStreetCfv,
    opp_buckets: &[RangeBucket],
) -> Option<Vec<f64>> {
    let mut out = Vec::with_capacity(opp_buckets.len());
    let mut any_valid = false;
    for rb in opp_buckets {
        let mut w_sum = 0.0f64;
        let mut v_sum = 0.0f64;
        for &(combo, w) in &rb.combos {
            if combo[0] == combo[1] || !w.is_finite() || w <= 0.0 {
                continue;
            }
            let v = cfv.cfvs[combo_index(combo[0], combo[1])];
            if v.is_finite() {
                w_sum += w;
                v_sum += w * v;
            }
        }
        if w_sum > 1e-12 {
            out.push(v_sum / w_sum);
            any_valid = true;
        } else {
            out.push(f64::NAN);
        }
    }
    any_valid.then_some(out)
}

/** Shared runout branch matrix used for stratified Turn branches (Flop) and River branches (Turn). */
pub(in crate::cfr::subgame) struct RunoutBranchMatrix {
    pub card: Card,
    pub prob: f64,
    pub win_mat: Vec<f32>,
    pub lose_mat: Vec<f32>,
    pub compat_mat: Vec<f32>,
    pub hero_base: Vec<u8>,
    pub opp_base: Vec<u8>,
    pub board_paired: bool,
    pub board_flush_danger: f32,
}

/** Borrowed grid of evaluated hero/opponent buckets and precomputed blocker totals. */
pub(in crate::cfr::subgame) struct EvalBucketGrid<'a> {
    pub hero_eval: &'a [Vec<ScoredCardCombo>],
    pub hero_valid: &'a [bool],
    pub opp_eval: &'a [Vec<ScoredCardCombo>],
    pub opp_valid: &'a [bool],
    pub opp_totals: &'a [OppComboTotals],
}

/** Mutable accumulator matrices for probability-weighted win/lose/compatibility sums. */
pub(in crate::cfr::subgame) struct EquitySumMats {
    pub win_sum: Vec<f64>,
    pub lose_sum: Vec<f64>,
    pub compat_sum: Vec<f64>,
    pub w_sum: Vec<f64>,
}

impl EquitySumMats {
    pub(in crate::cfr::subgame) fn zeros(mat_len: usize) -> Self {
        Self {
            win_sum: vec![0.0f64; mat_len],
            lose_sum: vec![0.0f64; mat_len],
            compat_sum: vec![0.0f64; mat_len],
            w_sum: vec![0.0f64; mat_len],
        }
    }

    pub(in crate::cfr::subgame) fn normalize(&self) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        normalize_weighted_equity_mats(&self.win_sum, &self.lose_sum, &self.compat_sum, &self.w_sum)
    }

    pub(in crate::cfr::subgame) fn add_weighted_mats(
        &mut self,
        weight: f64,
        win_mat: &[f32],
        lose_mat: &[f32],
        compat_mat: &[f32],
        child_w_sum: &[f64],
    ) {
        for c in 0..self.w_sum.len() {
            if child_w_sum[c] > 1e-12 {
                self.win_sum[c] += weight * (win_mat[c] as f64);
                self.lose_sum[c] += weight * (lose_mat[c] as f64);
                self.compat_sum[c] += weight * (compat_mat[c] as f64);
                self.w_sum[c] += weight;
            }
        }
    }
}

/** Spec bundling range metadata needed to finalize a `SolvedStreetPosterior`. */
pub(in crate::cfr::subgame) struct StreetPosteriorSpec<'a> {
    pub round: u8,
    pub my_player: usize,
    pub board: &'a [Card],
    pub root_actions_len: usize,
    pub hero_buckets: &'a [RangeBucket],
    pub opp_buckets: &'a [RangeBucket],
    pub hero_dist: &'a OpponentReachDistribution,
    pub opp_dist: &'a OpponentReachDistribution,
}

/** Maps a range's quantile buckets and 1326-combo distribution into fixed cross-street arrays. */
pub(in crate::cfr::subgame) fn build_street_posterior_from_paths(
    spec: &StreetPosteriorSpec<'_>,
    paths: Vec<StreetActionPosterior>,
) -> Option<SolvedStreetPosterior> {
    if paths.is_empty() {
        return None;
    }
    let map_side = |buckets: &[RangeBucket], dist: &OpponentReachDistribution| {
        let mut combo_bucket = Box::new([u8::MAX; NUM_HOLE_COMBOS]);
        for (b_idx, rb) in buckets.iter().enumerate() {
            let b_u8 = b_idx.min(u8::MAX as usize - 1) as u8;
            for &(combo, _) in &rb.combos {
                if combo[0] != combo[1] {
                    combo_bucket[combo_index(combo[0], combo[1])] = b_u8;
                }
            }
        }
        let mut base_weights = Box::new([1e-5f64; NUM_HOLE_COMBOS]);
        let inv = if dist.total_weight > 1e-12 {
            1.0 / dist.total_weight
        } else {
            1.0
        };
        for (&combo, &w) in dist.combos.iter().zip(dist.weights.iter()) {
            if combo[0] != combo[1] {
                base_weights[combo_index(combo[0], combo[1])] = (w * inv).max(1e-6);
            }
        }
        (combo_bucket, base_weights)
    };
    let (hero_combo_bucket, hero_base_weights) = map_side(spec.hero_buckets, spec.hero_dist);
    let (opp_combo_bucket, opp_base_weights) = map_side(spec.opp_buckets, spec.opp_dist);
    let mut board_prefix = [Card::default(); 5];
    let board_len = spec.board.len().min(5);
    board_prefix[..board_len].copy_from_slice(&spec.board[..board_len]);
    Some(SolvedStreetPosterior {
        round: spec.round,
        my_player: spec.my_player,
        board_prefix,
        board_len,
        root_actions_len: spec.root_actions_len,
        hero_combo_bucket,
        opp_combo_bucket,
        hero_base_weights,
        opp_base_weights,
        paths,
    })
}

#[inline(always)]
pub(in crate::cfr::subgame) fn card_id(c: Card) -> u8 {
    (c.rank as u8) * (NUM_SUITS as u8) + (c.suit as u8)
}

#[inline]
pub(in crate::cfr::subgame) fn same_hole_cards(a: [Card; 2], b: [Card; 2]) -> bool {
    (a[0] == b[0] && a[1] == b[1]) || (a[0] == b[1] && a[1] == b[0])
}

/**
 * Evaluates every combo in `bucket` not blocked by `excluded` against `board_5`,
 * sorting `out_combos` by 7-card score and normalizing weights to sum to 1.0.
 * Returns `Some((best_combo, best_score))` when at least one unblocked combo remains.
 */
pub(in crate::cfr::subgame) fn eval_bucket_combos_excluding(
    bucket: &RangeBucket,
    board_5: &[Card; NUM_COMMUNITY_CARDS],
    excluded: &[Card],
    out_combos: &mut Vec<ScoredCardCombo>,
) -> Option<([Card; 2], u64)> {
    out_combos.clear();
    let mut best_w = -1.0f64;
    let mut best_score = 0u64;
    let mut best_combo = bucket.combos[0].0;
    let mut sum_w = 0.0f64;

    for &(combo, w) in &bucket.combos {
        if excluded.contains(&combo[0]) || excluded.contains(&combo[1]) {
            continue;
        }
        let score = evaluate_7cards(&combo, board_5);
        out_combos.push((score, card_id(combo[0]), card_id(combo[1]), w));
        sum_w += w;
        if w > best_w {
            best_w = w;
            best_score = score;
            best_combo = combo;
        }
    }
    if sum_w <= 1e-15 {
        return None;
    }
    out_combos.sort_unstable_by_key(|&(score, _, _, _)| score);
    let inv = 1.0 / sum_w;
    for c in out_combos.iter_mut() {
        c.3 *= inv;
    }
    Some((best_combo, best_score))
}

/** Accumulates probability-weighted pairwise blocker-aware equity across all `(hero, opp)` bucket pairs. */
pub(in crate::cfr::subgame) fn accumulate_pairwise_equity_mat(
    grid: &EvalBucketGrid<'_>,
    weight: f64,
    sums: &mut EquitySumMats,
) {
    let h_len = grid.hero_eval.len();
    let o_len = grid.opp_eval.len();
    for h in 0..h_len {
        if !grid.hero_valid[h] {
            continue;
        }
        for o in 0..o_len {
            if !grid.opp_valid[o] {
                continue;
            }
            let (win_c, lose_c, compat_c) = pairwise_sorted_win_lose_compat_with_totals(
                &grid.hero_eval[h],
                &grid.opp_eval[o],
                &grid.opp_totals[o],
            );
            let cell = h * o_len + o;
            sums.win_sum[cell] += weight * win_c;
            sums.lose_sum[cell] += weight * lose_c;
            sums.compat_sum[cell] += weight * compat_c;
            sums.w_sum[cell] += weight;
        }
    }
}

/** Computes exact single-runout `(win_mat, lose_mat, compat_mat)` and per-cell validity mask. */
pub(in crate::cfr::subgame) fn compute_runout_equity_mats(
    grid: &EvalBucketGrid<'_>,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<u8>) {
    let h_len = grid.hero_eval.len();
    let o_len = grid.opp_eval.len();
    let mat_len = h_len * o_len;
    let mut s_win = vec![0.5f32; mat_len];
    let mut s_lose = vec![0.5f32; mat_len];
    let mut s_compat = vec![1.0f32; mat_len];
    let mut s_valid = vec![0u8; mat_len];

    for h in 0..h_len {
        if !grid.hero_valid[h] {
            continue;
        }
        for o in 0..o_len {
            if !grid.opp_valid[o] {
                continue;
            }
            let (win_c, lose_c, compat_c) = pairwise_sorted_win_lose_compat_with_totals(
                &grid.hero_eval[h],
                &grid.opp_eval[o],
                &grid.opp_totals[o],
            );
            let cell = h * o_len + o;
            s_win[cell] = win_c as f32;
            s_lose[cell] = lose_c as f32;
            s_compat[cell] = compat_c as f32;
            s_valid[cell] = 1;
        }
    }
    (s_win, s_lose, s_compat, s_valid)
}

/** Merges a single runout's `f32` matrices into running `f64` all-in sums. */
pub(in crate::cfr::subgame) fn accum_valid_runout_into_sums(
    weight: f64,
    branch: &RunoutBranchMatrix,
    valid: &[u8],
    allin_sums: &mut EquitySumMats,
) {
    for (cell, &v) in valid.iter().enumerate() {
        if v != 0 {
            allin_sums.win_sum[cell] += weight * (branch.win_mat[cell] as f64);
            allin_sums.lose_sum[cell] += weight * (branch.lose_mat[cell] as f64);
            allin_sums.compat_sum[cell] += weight * (branch.compat_mat[cell] as f64);
            allin_sums.w_sum[cell] += weight;
        }
    }
}

fn finalize_range_bucket(group: &[(u8, u64, [Card; 2], f64)]) -> (RangeBucket, f64) {
    let mut combos = Vec::with_capacity(group.len());
    let mut total_w = 0.0f64;
    for &(_, _, combo, w) in group {
        combos.push((combo, w));
        total_w += w;
    }
    /* Pick the weighted-median base bucket so leaf/blueprint lookups represent the cluster center. */
    let half_w = total_w * 0.5;
    let mut cum_w = 0.0f64;
    let mut median_base = group[group.len() / 2].0;
    for &(base, _, _, w) in group {
        cum_w += w;
        if cum_w >= half_w {
            median_base = base;
            break;
        }
    }
    let inv = if total_w > 1e-15 { 1.0 / total_w } else { 0.0 };
    for (_, w) in &mut combos {
        *w *= inv;
    }
    (
        RangeBucket {
            base_bucket: median_base,
            combos,
        },
        total_w,
    )
}

type StreetClusterEntry = (u8, u8, u64, [Card; 2], f64);

fn count_distinct_street_keys(entries: &[StreetClusterEntry]) -> usize {
    if entries.is_empty() {
        return 0;
    }
    let mut cnt = 1usize;
    for i in 1..entries.len() {
        let prev = (entries[i - 1].0, entries[i - 1].1, entries[i - 1].2);
        let cur = (entries[i].0, entries[i].1, entries[i].2);
        if cur != prev {
            cnt += 1;
        }
    }
    cnt
}

fn cluster_dynamic_street_range(
    entries: Vec<(usize, u8, u8, u64, [Card; 2], f64)>,
    max_buckets: usize,
) -> (Vec<RangeBucket>, Vec<f64>) {
    if entries.is_empty() || max_buckets == 0 {
        return (Vec::new(), Vec::new());
    }

    let mut band_entries: [Vec<StreetClusterEntry>; NUM_SEMANTIC_BANDS] = Default::default();
    let mut band_masses = [0.0f64; NUM_SEMANTIC_BANDS];
    for (band, sub_tag, base, score, combo, w) in entries {
        band_entries[band].push((sub_tag, base, score, combo, w));
        band_masses[band] += w;
    }

    let mut band_distinct = [0usize; NUM_SEMANTIC_BANDS];
    for b in 0..NUM_SEMANTIC_BANDS {
        band_entries[b]
            .sort_unstable_by_key(|&(sub_tag, base, score, _, _)| (sub_tag, base, score));
        band_distinct[b] = count_distinct_street_keys(&band_entries[b]);
    }

    let slots = allocate_band_slots(
        &band_masses,
        &band_distinct,
        &FLOP_TURN_BAND_PRIORITIES,
        max_buckets,
    );

    let mut buckets = Vec::with_capacity(max_buckets);
    let mut weights = Vec::with_capacity(max_buckets);
    let mut scratch: Vec<(u8, u64, [Card; 2], f64)> = Vec::new();
    for b in 0..NUM_SEMANTIC_BANDS {
        let cap = slots[b];
        let list = &band_entries[b];
        if cap == 0 || list.is_empty() {
            continue;
        }
        let mut rem_w = band_masses[b];
        let exact_keys = band_distinct[b] <= cap;
        let mut emitted = 0usize;
        let mut start = 0usize;
        let mut cur_w = 0.0f64;

        for idx in 0..list.len() {
            cur_w += list[idx].4;
            let is_last = idx + 1 == list.len();
            let next_same_key = !is_last
                && (list[idx + 1].0, list[idx + 1].1, list[idx + 1].2)
                    == (list[idx].0, list[idx].1, list[idx].2);
            let sub_boundary = !is_last && list[idx + 1].0 != list[idx].0;
            let can_split = emitted + 1 < cap;
            let rem_slots = (cap - emitted).max(1) as f64;
            let dyn_target = (rem_w / rem_slots).max(1e-15);
            if is_last
                || (!next_same_key
                    && can_split
                    && (exact_keys
                        || cur_w >= dyn_target
                        || (sub_boundary && cur_w >= dyn_target * 0.25)))
            {
                scratch.clear();
                for &(_, base, score, combo, w) in &list[start..=idx] {
                    scratch.push((base, score, combo, w));
                }
                let (rb, bw) = finalize_range_bucket(&scratch);
                buckets.push(rb);
                weights.push(bw);
                emitted += 1;
                rem_w = (rem_w - bw).max(0.0);
                start = idx + 1;
                cur_w = 0.0;
            }
        }
    }
    (buckets, weights)
}

/** Clusters a single `OpponentReachDistribution` into up to `max_buckets` dynamic street buckets. */
pub(in crate::cfr::subgame) fn cluster_single_street_dist(
    board: &[Card],
    dist: &OpponentReachDistribution,
    max_buckets: usize,
    exclude_hole: Option<[Card; 2]>,
) -> (Vec<RangeBucket>, Vec<f64>) {
    let feature_mask = StreetFeatureMask::from_board(board);
    let mut entries = Vec::with_capacity(dist.combos.len());
    for (&combo, &w) in dist.combos.iter().zip(dist.weights.iter()) {
        if !w.is_finite() || w <= 1e-12 {
            continue;
        }
        if let Some(ex) = exclude_hole
            && same_hole_cards(combo, ex)
        {
            continue;
        }
        let score = evaluate_7cards(&combo, board);
        let base = postflop_equity_bucket_with_score(&combo, board, score) as u8;
        let band = street_semantic_band(base);
        let sub_tag = feature_mask.sub_tag(band, combo, base);
        entries.push((band, sub_tag, base, score, combo, w));
    }
    cluster_dynamic_street_range(entries, max_buckets)
}

pub(in crate::cfr::subgame) fn build_clustered_street_ranges(
    hole: [Card; 2],
    board: &[Card],
    opp_dist: &OpponentReachDistribution,
    hero_dist: &OpponentReachDistribution,
    max_buckets: usize,
) -> Option<ClusteredStreetRanges> {
    let feature_mask = StreetFeatureMask::from_board(board);
    let mut opp_entries = Vec::with_capacity(opp_dist.combos.len());
    for (&combo, &w) in opp_dist.combos.iter().zip(opp_dist.weights.iter()) {
        if !w.is_finite() || w <= 1e-12 {
            continue;
        }
        let score = evaluate_7cards(&combo, board);
        let base = postflop_equity_bucket_with_score(&combo, board, score) as u8;
        let band = street_semantic_band(base);
        let sub_tag = feature_mask.sub_tag(band, combo, base);
        opp_entries.push((band, sub_tag, base, score, combo, w));
    }
    let (opp_buckets, mut opp_reach_init) = cluster_dynamic_street_range(opp_entries, max_buckets);
    let opp_total: f64 = opp_reach_init.iter().sum();
    if opp_buckets.is_empty() || opp_total <= 1e-12 {
        return None;
    }
    let inv_opp = 1.0 / opp_total;
    for w in &mut opp_reach_init {
        *w *= inv_opp;
    }

    let hero_score = evaluate_7cards(&hole, board);
    let hero_base = postflop_equity_bucket_with_score(&hole, board, hero_score) as u8;
    let mut exact_hole_w = 0.0f64;
    let mut hero_entries = Vec::with_capacity(hero_dist.combos.len());
    for (&combo, &w) in hero_dist.combos.iter().zip(hero_dist.weights.iter()) {
        if !w.is_finite() || w <= 1e-12 {
            continue;
        }
        if same_hole_cards(combo, hole) {
            exact_hole_w += w;
            continue;
        }
        let score = evaluate_7cards(&combo, board);
        let base = postflop_equity_bucket_with_score(&combo, board, score) as u8;
        let band = street_semantic_band(base);
        let sub_tag = feature_mask.sub_tag(band, combo, base);
        hero_entries.push((band, sub_tag, base, score, combo, w));
    }
    let (mut other_hero_buckets, other_hero_weights) =
        cluster_dynamic_street_range(hero_entries, max_buckets);
    let mut hero_buckets = Vec::with_capacity(other_hero_buckets.len() + 1);
    let mut hero_reach_init = Vec::with_capacity(other_hero_weights.len() + 1);

    hero_buckets.push(RangeBucket {
        base_bucket: hero_base,
        combos: vec![(hole, 1.0)],
    });
    hero_reach_init.push(exact_hole_w.max(1e-4));
    hero_buckets.append(&mut other_hero_buckets);
    hero_reach_init.extend(other_hero_weights);

    let hero_total: f64 = hero_reach_init.iter().sum();
    let inv_hero = 1.0 / hero_total.max(1e-12);
    for w in &mut hero_reach_init {
        *w *= inv_hero;
    }

    let hero_bases: Vec<u8> = hero_buckets.iter().map(|b| b.base_bucket).collect();
    let opp_bases: Vec<u8> = opp_buckets.iter().map(|b| b.base_bucket).collect();
    Some(ClusteredStreetRanges {
        hero_buckets,
        opp_buckets,
        hero_bases,
        opp_bases,
        hero_reach_init,
        opp_reach_init,
    })
}

pub(in crate::cfr::subgame) fn normalize_weighted_equity_mats(
    win_sum: &[f64],
    lose_sum: &[f64],
    compat_sum: &[f64],
    w_sum: &[f64],
) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let mat_len = w_sum.len();
    let mut win_mat = vec![0.5f32; mat_len];
    let mut lose_mat = vec![0.5f32; mat_len];
    let mut compat_mat = vec![1.0f32; mat_len];
    for c in 0..mat_len {
        let w = w_sum[c];
        if w > 1e-12 {
            let inv = 1.0 / w;
            win_mat[c] = (win_sum[c] * inv) as f32;
            lose_mat[c] = (lose_sum[c] * inv) as f32;
            compat_mat[c] = (compat_sum[c] * inv) as f32;
        }
    }
    (win_mat, lose_mat, compat_mat)
}

/** Precomputed opponent bucket total weight and 52-card blocker histogram. */
#[derive(Clone, Copy)]
pub(in crate::cfr::subgame) struct OppComboTotals {
    pub all_total: f64,
    pub all_card: [f64; NUM_CARDS_DECK],
}

impl OppComboTotals {
    #[inline]
    pub(in crate::cfr::subgame) fn from_combos(o_combos: &[ScoredCardCombo]) -> Self {
        let mut all_total = 0.0f64;
        let mut all_card = [0.0f64; NUM_CARDS_DECK];
        for &(_, c0, c1, wo) in o_combos {
            all_total += wo;
            all_card[c0 as usize] += wo;
            all_card[c1 as usize] += wo;
        }
        Self {
            all_total,
            all_card,
        }
    }
}

/**
 * Exact $O(|H| + |O|)$ blocker-aware pairwise win/lose/compatibility expectations
 * between two sorted `ScoredCardCombo` slices via 52-card inclusion-exclusion,
 * reusing precomputed `OppComboTotals`.
 */
#[inline]
pub(in crate::cfr::subgame) fn pairwise_sorted_win_lose_compat_with_totals(
    h_combos: &[ScoredCardCombo],
    o_combos: &[ScoredCardCombo],
    o_totals: &OppComboTotals,
) -> (f64, f64, f64) {
    if h_combos.is_empty() || o_combos.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let all_total = o_totals.all_total;
    let all_card = &o_totals.all_card;

    let mut less = 0usize;
    let mut le = 0usize;
    let mut less_total = 0.0f64;
    let mut le_total = 0.0f64;
    let mut less_card = [0.0f64; NUM_CARDS_DECK];
    let mut le_card = [0.0f64; NUM_CARDS_DECK];

    let mut win_eff = 0.0f64;
    let mut lose_eff = 0.0f64;
    let mut compat = 0.0f64;

    for &(sh, ha, hb, wh) in h_combos {
        let ha_u = ha as usize;
        let hb_u = hb as usize;
        while less < o_combos.len() && o_combos[less].0 < sh {
            let (_, oa, ob, wo) = o_combos[less];
            less_total += wo;
            less_card[oa as usize] += wo;
            less_card[ob as usize] += wo;
            less += 1;
        }
        if le < less {
            le = less;
            le_total = less_total;
            le_card = less_card;
        }
        while le < o_combos.len() && o_combos[le].0 <= sh {
            let (_, oa, ob, wo) = o_combos[le];
            le_total += wo;
            le_card[oa as usize] += wo;
            le_card[ob as usize] += wo;
            le += 1;
        }

        let win_c = (less_total - less_card[ha_u] - less_card[hb_u]).max(0.0);
        let lose_c = ((all_total - le_total)
            - (all_card[ha_u] - le_card[ha_u])
            - (all_card[hb_u] - le_card[hb_u]))
            .max(0.0);

        let mut w_self = 0.0f64;
        for &(_, oa, ob, wo) in &o_combos[less..le] {
            if (oa == ha && ob == hb) || (oa == hb && ob == ha) {
                w_self += wo;
            }
        }
        let tot_c = (all_total - all_card[ha_u] - all_card[hb_u] + w_self).max(0.0);

        win_eff += wh * win_c;
        lose_eff += wh * lose_c;
        compat += wh * tot_c;
    }

    let compat_c = compat.clamp(0.0, 1.0);
    let win_c = win_eff.clamp(0.0, compat_c);
    let lose_c = lose_eff.clamp(0.0, (compat_c - win_c).max(0.0));
    (win_c, lose_c, compat_c)
}

/**
 * Deterministic board-texture stratification selecting up to `max_groups`
 * representative runout cards with exact stratum probability weights summing to 1.0.
 */
pub(in crate::cfr::subgame) fn select_stratified_cards(
    all_cards: &[Card],
    board: &[Card],
    max_groups: usize,
) -> Vec<(Card, f64)> {
    if all_cards.is_empty() || max_groups == 0 {
        return Vec::new();
    }
    let mut suit_counts = [0u8; NUM_SUITS];
    let mut rank_mask = 0u16;
    let mut max_board_rank = 0usize;
    for &c in board {
        suit_counts[c.suit as usize] += 1;
        let r = c.rank as usize;
        rank_mask |= 1u16 << r;
        if r > max_board_rank {
            max_board_rank = r;
        }
    }
    let mut board_ranks = [0usize; 5];
    let mut br_len = 0usize;
    for r in 0..NUM_RANKS {
        if (rank_mask & (1u16 << r)) != 0 {
            board_ranks[br_len] = r;
            br_len += 1;
        }
    }

    let mut strata: [Vec<Card>; 5] = Default::default();
    for &c in all_cards {
        let r = c.rank as usize;
        let s = c.suit as usize;
        if suit_counts[s] >= 2 {
            strata[0].push(c);
        } else if (rank_mask & (1u16 << r)) != 0 {
            strata[1].push(c);
        } else {
            let near_cnt = board_ranks[..br_len]
                .iter()
                .filter(|&&br| br.abs_diff(r) <= 2)
                .count();
            if near_cnt >= 2 {
                strata[2].push(c);
            } else if r > max_board_rank || r >= Rank::Jack as usize {
                strata[3].push(c);
            } else {
                strata[4].push(c);
            }
        }
    }

    let mut groups: Vec<Vec<Card>> = strata.into_iter().filter(|g| !g.is_empty()).collect();
    for g in &mut groups {
        g.sort_unstable_by_key(|c| (c.rank as u8, c.suit as u8));
    }
    while groups.len() < max_groups {
        let Some((best_idx, _)) = groups
            .iter()
            .enumerate()
            .filter(|(_, g)| g.len() >= 8)
            .max_by_key(|(_, g)| g.len())
        else {
            break;
        };
        let mid = groups[best_idx].len() / 2;
        let right = groups[best_idx].split_off(mid);
        groups.push(right);
    }
    if groups.len() > max_groups {
        groups.sort_unstable_by_key(|g| std::cmp::Reverse(g.len()));
        while groups.len() > max_groups {
            let tail = groups.pop().unwrap_or_default();
            if let Some(last) = groups.last_mut() {
                last.extend(tail);
            }
        }
        for g in &mut groups {
            g.sort_unstable_by_key(|c| (c.rank as u8, c.suit as u8));
        }
    }

    let inv_total = 1.0 / all_cards.len() as f64;
    groups
        .into_iter()
        .map(|g| (g[g.len() / 2], g.len() as f64 * inv_total))
        .collect()
}
