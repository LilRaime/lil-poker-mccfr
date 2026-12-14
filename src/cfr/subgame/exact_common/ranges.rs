/*! Shared Range Clustering, Blocker-Aware Showdown Math, and Runout Stratification */

use super::super::reach::{
    NUM_HOLE_COMBOS, OpponentReachDistribution, SolvedStreetPosterior, StreetActionPosterior,
    combo_index,
};
use crate::{
    cfr::abstraction::postflop_equity_bucket_with_score,
    game::{
        config::{NUM_CARDS_DECK, NUM_COMMUNITY_CARDS, NUM_RANKS, NUM_SUITS},
        holdem::{Card, Rank, evaluate_7cards},
    },
};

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

/** Shared runout branch matrix used for stratified Turn branches (Flop) and River branches (Turn). */
pub(in crate::cfr::subgame) struct RunoutBranchMatrix {
    pub card: Card,
    pub prob: f64,
    pub win_mat: Vec<f32>,
    pub lose_mat: Vec<f32>,
    pub compat_mat: Vec<f32>,
    pub hero_base: Vec<u8>,
    pub opp_base: Vec<u8>,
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
    let mut best_base = group[0].0;
    let mut best_w = -1.0f64;
    let mut total_w = 0.0f64;
    for &(base, _, combo, w) in group {
        combos.push((combo, w));
        total_w += w;
        if w > best_w {
            best_w = w;
            best_base = base;
        }
    }
    let inv = if total_w > 1e-15 { 1.0 / total_w } else { 0.0 };
    for (_, w) in &mut combos {
        *w *= inv;
    }
    (
        RangeBucket {
            base_bucket: best_base,
            combos,
        },
        total_w,
    )
}

fn cluster_range_quantiles(
    mut entries: Vec<(u8, u64, [Card; 2], f64)>,
    max_buckets: usize,
) -> (Vec<RangeBucket>, Vec<f64>) {
    if entries.is_empty() || max_buckets == 0 {
        return (Vec::new(), Vec::new());
    }
    entries.sort_unstable_by_key(|&(base, score, _, _)| (base, score));

    let total_w: f64 = entries.iter().map(|e| e.3).sum();
    let target_w = (total_w / max_buckets as f64).max(1e-15);
    let mut buckets = Vec::with_capacity(max_buckets);
    let mut weights = Vec::with_capacity(max_buckets);

    let mut start = 0usize;
    let mut cur_w = 0.0f64;
    for idx in 0..entries.len() {
        cur_w += entries[idx].3;
        let is_last = idx + 1 == entries.len();
        let next_same_group = !is_last
            && (entries[idx + 1].0, entries[idx + 1].1) == (entries[idx].0, entries[idx].1);
        let can_split = buckets.len() + 1 < max_buckets;
        if is_last || (!next_same_group && cur_w >= target_w && can_split) {
            let (b, bw) = finalize_range_bucket(&entries[start..=idx]);
            buckets.push(b);
            weights.push(bw);
            start = idx + 1;
            cur_w = 0.0;
        }
    }
    (buckets, weights)
}

pub(in crate::cfr::subgame) fn build_clustered_street_ranges(
    hole: [Card; 2],
    board: &[Card],
    opp_dist: &OpponentReachDistribution,
    hero_dist: &OpponentReachDistribution,
    max_buckets: usize,
) -> Option<ClusteredStreetRanges> {
    let mut opp_entries = Vec::with_capacity(opp_dist.combos.len());
    for (&combo, &w) in opp_dist.combos.iter().zip(opp_dist.weights.iter()) {
        if !w.is_finite() || w <= 1e-12 {
            continue;
        }
        let score = evaluate_7cards(&combo, board);
        let base = postflop_equity_bucket_with_score(&combo, board, score) as u8;
        opp_entries.push((base, score, combo, w));
    }
    let (opp_buckets, mut opp_reach_init) = cluster_range_quantiles(opp_entries, max_buckets);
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
        hero_entries.push((base, score, combo, w));
    }
    let (mut other_hero_buckets, other_hero_weights) =
        cluster_range_quantiles(hero_entries, max_buckets);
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
