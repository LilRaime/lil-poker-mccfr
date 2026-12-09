/*!
 * Shared Deterministic Range Clustering, Action-Tree Filtering, and Blocker Math
 * for Exact River, Turn, and Flop Solvers.
 */

use super::exact_cfr::ExactTreeArena;
use super::reach::OpponentReachDistribution;
use super::solver::{OppStreetProfile, SubgameIterContext};
use super::traversal::{compute_opponent_node_lock_multipliers, filter_subgame_legal_actions_buf};
use crate::{
    cfr::{
        abstraction::postflop_equity_bucket_with_score, fallback::get_postflop_fallback_by_bucket,
    },
    game::{
        config::{
            CALL_CHECK, FOLD, HOLDEM_NUM_ACTIONS, NUM_CARDS_DECK, NUM_RANKS, NUM_SUITS,
            RAISE_HALF_POT, RAISE_MIN, RAISE_THIRD_POT,
        },
        holdem::{Board, Card, DeckRemaining, Rank, TexasHoldemGame, evaluate_7cards},
    },
};

pub(super) const PRIOR_REGRET_WEIGHT: f64 = 2.0;

/** Solved deterministic root distribution and per-action EVs for Hero's exact hand. */
pub(super) struct ExactSolveResult {
    pub root_strategy: [f64; HOLDEM_NUM_ACTIONS],
    pub root_legal: [u8; HOLDEM_NUM_ACTIONS],
    pub root_legal_len: usize,
    pub root_action_evs: [f64; HOLDEM_NUM_ACTIONS],
}

/** Packed `(score, card0_id, card1_id, norm_weight)` entry for $O(|H|+|O|)$ blocker-aware sweeps. */
pub(super) type ScoredCardCombo = (u64, u8, u8, f64);

/** Street-level quantile bucket holding normalized member hole combos. */
pub(super) struct RangeBucket {
    pub base_bucket: u8,
    pub combos: Vec<([Card; 2], f64)>,
}

/** Clustered Turn or Flop ranges with Hero's exact hand isolated in slot 0. */
pub(super) struct ClusteredStreetRanges {
    pub hero_buckets: Vec<RangeBucket>,
    pub opp_buckets: Vec<RangeBucket>,
    pub hero_bases: Vec<u8>,
    pub opp_bases: Vec<u8>,
    pub hero_reach_init: Vec<f64>,
    pub opp_reach_init: Vec<f64>,
}

#[inline(always)]
pub(super) fn card_id(c: Card) -> u8 {
    (c.rank as u8) * (NUM_SUITS as u8) + (c.suit as u8)
}

#[inline]
pub(super) fn same_hole_cards(a: [Card; 2], b: [Card; 2]) -> bool {
    (a[0] == b[0] && a[1] == b[1]) || (a[0] == b[1] && a[1] == b[0])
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

pub(super) fn build_clustered_street_ranges(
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

pub(super) fn normalize_weighted_equity_mats(
    win_sum: &[f64],
    lose_sum: &[f64],
    compat_sum: &[f64],
    w_sum: &[f64],
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mat_len = w_sum.len();
    let mut win_mat = vec![0.5f64; mat_len];
    let mut lose_mat = vec![0.5f64; mat_len];
    let mut compat_mat = vec![1.0f64; mat_len];
    for c in 0..mat_len {
        let w = w_sum[c];
        if w > 1e-12 {
            let inv = 1.0 / w;
            win_mat[c] = win_sum[c] * inv;
            lose_mat[c] = lose_sum[c] * inv;
            compat_mat[c] = compat_sum[c] * inv;
        }
    }
    (win_mat, lose_mat, compat_mat)
}

pub(super) fn build_exact_root_game(
    iter_ctx: &SubgameIterContext<'_>,
    board_slice: &[Card],
    deck_rem: &[Card],
    round: u8,
) -> TexasHoldemGame {
    let is_wet_flop = board_slice[0].suit == board_slice[1].suit
        || board_slice[1].suit == board_slice[2].suit
        || board_slice[0].suit == board_slice[2].suit;
    TexasHoldemGame {
        hole: [*iter_ctx.hole, *iter_ctx.hole],
        board: Board::from_slice(board_slice),
        deck_remaining: DeckRemaining::from_slice(deck_rem),
        history: *iter_ctx.hist_rounds,
        contributions: iter_ctx.contributions,
        current_player: iter_ctx.my_player,
        round,
        raises_this_round: iter_ctx.raises_this_round,
        stack_size: iter_ctx.stack_size,
        terminal: false,
        returns: [0.0, 0.0],
        showdown_outcome: i8::MIN,
        is_wet_flop,
    }
}

/** Precomputed opponent bucket total weight and 52-card blocker histogram. */
#[derive(Clone, Copy)]
pub(super) struct OppComboTotals {
    pub all_total: f64,
    pub all_card: [f64; NUM_CARDS_DECK],
}

impl OppComboTotals {
    #[inline]
    pub(super) fn from_combos(o_combos: &[ScoredCardCombo]) -> Self {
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
pub(super) fn pairwise_sorted_win_lose_compat_with_totals(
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
pub(super) fn select_stratified_cards(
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

/** Writes dense regret-matched action probabilities into `out[..regrets.len()]`. */
#[inline(always)]
pub(super) fn regret_match_dense(regrets: &[f64], out: &mut [f64; HOLDEM_NUM_ACTIONS]) {
    let n = regrets.len();
    let mut sum = 0.0f64;
    for k in 0..n {
        let pos = regrets[k].max(0.0);
        out[k] = pos;
        sum += pos;
    }
    if sum > 1e-12 {
        let inv = 1.0 / sum;
        for item in out.iter_mut().take(n) {
            *item *= inv;
        }
    } else if n > 0 {
        let u = 1.0 / n as f64;
        for item in out.iter_mut().take(n) {
            *item = u;
        }
    }
}

/** Normalizes dense `strat_sum[..legal.len()]` into a sparse `[f64; HOLDEM_NUM_ACTIONS]` array,
 * falling back to positive regret-matching on `regrets` when `strat_sum` is zero. */
#[inline]
pub(super) fn normalize_avg_dense(
    strat_sum: &[f64],
    regrets: &[f64],
    legal: &[u8],
) -> [f64; HOLDEM_NUM_ACTIONS] {
    let mut out = [0.0f64; HOLDEM_NUM_ACTIONS];
    let mut sum = 0.0f64;
    for (k, &a) in legal.iter().enumerate() {
        let v = strat_sum[k].max(0.0);
        out[a as usize] = v;
        sum += v;
    }
    if sum > 1e-12 {
        let inv = 1.0 / sum;
        for &a in legal {
            out[a as usize] *= inv;
        }
    } else {
        let mut dense = [0.0f64; HOLDEM_NUM_ACTIONS];
        regret_match_dense(regrets, &mut dense);
        for (k, &a) in legal.iter().enumerate() {
            out[a as usize] = dense[k];
        }
    }
    out
}

#[inline]
pub(super) fn push_unique_action(buf: &mut [u8; HOLDEM_NUM_ACTIONS], len: &mut usize, action: u8) {
    if !buf[..*len].contains(&action) && *len < HOLDEM_NUM_ACTIONS {
        buf[*len] = action;
        *len += 1;
    }
}

#[inline]
pub(super) fn filter_exact_tree_actions_buf(
    game: &TexasHoldemGame,
    cur_p: usize,
    is_root: bool,
    max_raises_branch: u8,
    buf: &mut [u8; HOLDEM_NUM_ACTIONS],
) -> usize {
    let len = filter_subgame_legal_actions_buf(game, cur_p, buf);
    if is_root || game.raises_this_round < max_raises_branch || len <= 3 {
        return len;
    }
    let src = *buf;
    let mut out_len = 0usize;
    let mut max_raise: Option<u8> = None;
    for &a in &src[..len] {
        if a == FOLD || a == CALL_CHECK {
            buf[out_len] = a;
            out_len += 1;
        } else if a >= RAISE_MIN {
            max_raise = Some(max_raise.map_or(a, |prev| prev.max(a)));
        }
    }
    if let Some(mr) = max_raise {
        buf[out_len] = mr;
        out_len += 1;
    }
    out_len
}

#[inline]
pub(super) fn filter_street_tree_actions_buf(
    game: &TexasHoldemGame,
    cur_p: usize,
    is_root: bool,
    in_next_street: bool,
    buf: &mut [u8; HOLDEM_NUM_ACTIONS],
) -> usize {
    let raw_len = filter_subgame_legal_actions_buf(game, cur_p, buf);
    if is_root {
        return raw_len;
    }
    let src = *buf;
    let src_slice = &src[..raw_len];
    let mid_raise = if src_slice.contains(&RAISE_THIRD_POT) {
        Some(RAISE_THIRD_POT)
    } else {
        src_slice.iter().copied().find(|&a| a >= RAISE_MIN)
    };
    let half_or_max = if src_slice.contains(&RAISE_HALF_POT) {
        Some(RAISE_HALF_POT)
    } else {
        src_slice.iter().copied().filter(|&a| a >= RAISE_MIN).max()
    };
    let max_raise = src_slice.iter().copied().filter(|&a| a >= RAISE_MIN).max();

    let mut out_len = 0usize;
    if src_slice.contains(&FOLD) {
        push_unique_action(buf, &mut out_len, FOLD);
    }
    if src_slice.contains(&CALL_CHECK) {
        push_unique_action(buf, &mut out_len, CALL_CHECK);
    }

    if in_next_street {
        if game.raises_this_round == 0 {
            if let Some(m) = mid_raise {
                push_unique_action(buf, &mut out_len, m);
            }
            if let Some(h) = half_or_max {
                push_unique_action(buf, &mut out_len, h);
            }
        } else if game.raises_this_round == 1
            && let Some(mx) = max_raise
        {
            push_unique_action(buf, &mut out_len, mx);
        }
    } else if game.raises_this_round == 0 {
        if let Some(m) = mid_raise {
            push_unique_action(buf, &mut out_len, m);
        }
        if let Some(mx) = max_raise {
            push_unique_action(buf, &mut out_len, mx);
        }
    } else if game.raises_this_round == 1
        && let Some(h) = half_or_max
    {
        push_unique_action(buf, &mut out_len, h);
    }
    out_len
}

pub(super) struct DecisionNodeInitCfg<'a> {
    pub cur_p: usize,
    pub my_player: usize,
    pub is_root: bool,
    pub legal: &'a [u8],
    pub hero_bases: &'a [u8],
    pub opp_bases: &'a [u8],
    pub blueprint_root_opt: Option<&'a [f64; HOLDEM_NUM_ACTIONS]>,
    pub opp_prior_bias: Option<(f64, f64)>,
    pub opp_profile: Option<OppStreetProfile>,
}

/** Appends dense per-bucket decision priors, strategy sums, and optional opponent locks
 * into `arena`, returning `(data_offset, lock_offset)`. */
pub(super) fn push_decision_node_tables(
    arena: &mut ExactTreeArena,
    game: &TexasHoldemGame,
    cfg: &DecisionNodeInitCfg<'_>,
) -> (usize, usize) {
    let cur_p = cfg.cur_p;
    let legal = cfg.legal;
    let legal_len = legal.len();
    let opp = 1 - cur_p;
    let to_call = (game.contributions[opp] - game.contributions[cur_p]).max(0);
    let pot = game.contributions[0] + game.contributions[1];
    let facing_bet = to_call > 0;

    let data_offset = arena.regrets.len();
    if cur_p == cfg.my_player {
        let h_len = cfg.hero_bases.len();
        let total = h_len * legal_len;
        arena.regrets.reserve(total);
        arena.strat_sums.resize(arena.strat_sums.len() + total, 0.0);
        for (h, &b) in cfg.hero_bases.iter().enumerate() {
            let base_b = b as usize;
            let prior = if cfg.is_root
                && h == 0
                && let Some(bp) = cfg.blueprint_root_opt
            {
                let mut arr = [0.0f64; HOLDEM_NUM_ACTIONS];
                let mut s = 0.0f64;
                for &a in legal {
                    let v = bp[a as usize].max(0.0);
                    arr[a as usize] = v;
                    s += v;
                }
                if s > 1e-12 {
                    for &a in legal {
                        arr[a as usize] /= s;
                    }
                    arr
                } else {
                    get_postflop_fallback_by_bucket(base_b, game.round, to_call, pot, legal)
                }
            } else {
                get_postflop_fallback_by_bucket(base_b, game.round, to_call, pot, legal)
            };
            for &a in legal {
                arena.regrets.push(prior[a as usize] * PRIOR_REGRET_WEIGHT);
            }
        }
        (data_offset, usize::MAX)
    } else {
        let o_len = cfg.opp_bases.len();
        let total = o_len * legal_len;
        arena.regrets.reserve(total);
        arena.strat_sums.resize(arena.strat_sums.len() + total, 0.0);
        let has_lock = cfg.opp_prior_bias.is_some() || cfg.opp_profile.is_some();
        let lock_offset = if has_lock {
            let off = arena.opp_locks.len();
            arena.opp_locks.reserve(o_len);
            off
        } else {
            usize::MAX
        };
        for &b in cfg.opp_bases {
            let base_b = b as usize;
            let prior = get_postflop_fallback_by_bucket(base_b, game.round, to_call, pot, legal);
            for &a in legal {
                arena.regrets.push(prior[a as usize] * PRIOR_REGRET_WEIGHT);
            }
            if has_lock {
                arena.opp_locks.push(compute_opponent_node_lock_multipliers(
                    game,
                    facing_bet,
                    Some(base_b),
                    cfg.opp_prior_bias,
                    cfg.opp_profile,
                ));
            }
        }
        (data_offset, lock_offset)
    }
}
