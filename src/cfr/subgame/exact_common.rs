/*!
 * Shared Deterministic Vectorized CFR+ Primitives for Exact River, Turn, and Flop Solvers.
 */

use super::traversal::{compute_opponent_node_lock_multipliers, filter_subgame_legal_actions_buf};
use crate::{
    cfr::fallback::get_postflop_fallback_by_bucket,
    game::{
        config::{
            CALL_CHECK, FOLD, HOLDEM_NUM_ACTIONS, NUM_CARDS_DECK, NUM_RANKS, NUM_SUITS, RAISE_MIN,
        },
        holdem::{Card, Rank, TexasHoldemGame},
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

#[inline(always)]
pub(super) fn card_id(c: Card) -> u8 {
    (c.rank as u8) * (NUM_SUITS as u8) + (c.suit as u8)
}

#[inline]
pub(super) fn same_hole_cards(a: [Card; 2], b: [Card; 2]) -> bool {
    (a[0] == b[0] && a[1] == b[1]) || (a[0] == b[1] && a[1] == b[0])
}

pub(super) struct DepthFrame {
    pub(super) cur_hero_reach: Vec<f64>,
    pub(super) cur_opp_reach: Vec<f64>,
    pub(super) ret_ev: Vec<f64>,
    pub(super) child_evs: [Vec<f64>; HOLDEM_NUM_ACTIONS],
    pub(super) node_strats: Vec<[f64; HOLDEM_NUM_ACTIONS]>,
}

impl DepthFrame {
    fn new(h_len: usize, o_len: usize) -> Self {
        let max_len = h_len.max(o_len);
        Self {
            cur_hero_reach: vec![0.0; h_len],
            cur_opp_reach: vec![0.0; o_len],
            ret_ev: vec![0.0; max_len],
            child_evs: std::array::from_fn(|_| vec![0.0; max_len]),
            node_strats: vec![[0.0; HOLDEM_NUM_ACTIONS]; max_len],
        }
    }
}

pub(super) struct SolverWorkspace {
    pub(super) frames: Vec<DepthFrame>,
    h_len: usize,
    o_len: usize,
}

impl SolverWorkspace {
    pub(super) fn new(h_len: usize, o_len: usize) -> Self {
        let frames = (0..12).map(|_| DepthFrame::new(h_len, o_len)).collect();
        Self {
            frames,
            h_len,
            o_len,
        }
    }

    pub(super) fn ensure_depth(&mut self, depth: usize) {
        while self.frames.len() <= depth {
            self.frames.push(DepthFrame::new(self.h_len, self.o_len));
        }
    }
}

/**
 * Exact $O(|H| + |O|)$ blocker-aware pairwise win/lose/compatibility expectations
 * between two sorted `ScoredCardCombo` slices via 52-card inclusion-exclusion.
 */
#[inline]
pub(super) fn pairwise_sorted_win_lose_compat(
    h_combos: &[ScoredCardCombo],
    o_combos: &[ScoredCardCombo],
) -> (f64, f64, f64) {
    if h_combos.is_empty() || o_combos.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let mut all_total = 0.0f64;
    let mut all_card = [0.0f64; NUM_CARDS_DECK];
    for &(_, c0, c1, wo) in o_combos {
        all_total += wo;
        all_card[c0 as usize] += wo;
        all_card[c1 as usize] += wo;
    }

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

#[inline]
pub(super) fn regret_match_legal(
    regrets: &[f64; HOLDEM_NUM_ACTIONS],
    legal: &[u8],
) -> [f64; HOLDEM_NUM_ACTIONS] {
    let mut strat = [0.0f64; HOLDEM_NUM_ACTIONS];
    let mut sum = 0.0f64;
    for &a in legal {
        let pos = regrets[a as usize].max(0.0);
        strat[a as usize] = pos;
        sum += pos;
    }
    if sum > 1e-12 {
        let inv = 1.0 / sum;
        for &a in legal {
            strat[a as usize] *= inv;
        }
    } else if !legal.is_empty() {
        let u = 1.0 / legal.len() as f64;
        for &a in legal {
            strat[a as usize] = u;
        }
    }
    strat
}

#[inline]
pub(super) fn normalize_avg_legal(
    strat_sum: &[f64; HOLDEM_NUM_ACTIONS],
    regrets: &[f64; HOLDEM_NUM_ACTIONS],
    legal: &[u8],
) -> [f64; HOLDEM_NUM_ACTIONS] {
    let mut out = [0.0f64; HOLDEM_NUM_ACTIONS];
    let mut sum = 0.0f64;
    for &a in legal {
        let v = strat_sum[a as usize].max(0.0);
        out[a as usize] = v;
        sum += v;
    }
    if sum > 1e-12 {
        let inv = 1.0 / sum;
        for &a in legal {
            out[a as usize] *= inv;
        }
        out
    } else {
        regret_match_legal(regrets, legal)
    }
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

pub(super) struct DecisionTables {
    pub regrets: Vec<[f64; HOLDEM_NUM_ACTIONS]>,
    pub strat_sums: Vec<[f64; HOLDEM_NUM_ACTIONS]>,
    pub opp_locks: Vec<(f64, f64)>,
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
    pub opp_profile: Option<super::solver::OppStreetProfile>,
}

pub(super) fn init_decision_node_tables(
    game: &TexasHoldemGame,
    cfg: &DecisionNodeInitCfg<'_>,
) -> DecisionTables {
    let cur_p = cfg.cur_p;
    let legal = cfg.legal;
    let opp = 1 - cur_p;
    let to_call = (game.contributions[opp] - game.contributions[cur_p]).max(0);
    let pot = game.contributions[0] + game.contributions[1];
    let facing_bet = to_call > 0;

    if cur_p == cfg.my_player {
        let h_len = cfg.hero_bases.len();
        let mut regs = Vec::with_capacity(h_len);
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
            let mut r = [0.0f64; HOLDEM_NUM_ACTIONS];
            for &a in legal {
                r[a as usize] = prior[a as usize] * PRIOR_REGRET_WEIGHT;
            }
            regs.push(r);
        }
        DecisionTables {
            regrets: regs,
            strat_sums: vec![[0.0f64; HOLDEM_NUM_ACTIONS]; h_len],
            opp_locks: Vec::new(),
        }
    } else {
        let o_len = cfg.opp_bases.len();
        let mut regs = Vec::with_capacity(o_len);
        let mut locks = Vec::with_capacity(o_len);
        for &b in cfg.opp_bases {
            let base_b = b as usize;
            let prior = get_postflop_fallback_by_bucket(base_b, game.round, to_call, pot, legal);
            let mut r = [0.0f64; HOLDEM_NUM_ACTIONS];
            for &a in legal {
                r[a as usize] = prior[a as usize] * PRIOR_REGRET_WEIGHT;
            }
            regs.push(r);
            locks.push(compute_opponent_node_lock_multipliers(
                game,
                facing_bet,
                Some(base_b),
                cfg.opp_prior_bias,
                cfg.opp_profile,
            ));
        }
        DecisionTables {
            regrets: regs,
            strat_sums: vec![[0.0f64; HOLDEM_NUM_ACTIONS]; o_len],
            opp_locks: locks,
        }
    }
}

#[inline]
pub(super) fn cfr_plus_decision_update(
    frame: &mut DepthFrame,
    regrets: &mut [[f64; HOLDEM_NUM_ACTIONS]],
    strat_sums: &mut [[f64; HOLDEM_NUM_ACTIONS]],
    reach_is_hero: bool,
    active_len: usize,
    legal: &[u8],
    strat_w: f64,
) {
    let reach_slice = if reach_is_hero {
        &frame.cur_hero_reach
    } else {
        &frame.cur_opp_reach
    };
    for i in 0..active_len {
        let st = &frame.node_strats[i];
        let mut node_ev = 0.0f64;
        for (k, &a) in legal.iter().enumerate() {
            node_ev += st[a as usize] * frame.child_evs[k][i];
        }
        frame.ret_ev[i] = node_ev;

        let r_row = &mut regrets[i];
        let mut mask_reg = [false; HOLDEM_NUM_ACTIONS];
        for (k, &a) in legal.iter().enumerate() {
            let ai = a as usize;
            mask_reg[ai] = true;
            r_row[ai] = (r_row[ai] + frame.child_evs[k][i] - node_ev).max(0.0);
        }
        for (ai, &flag) in mask_reg.iter().enumerate() {
            if !flag {
                r_row[ai] = 0.0;
            }
        }

        if strat_w > 0.0 {
            let weight = strat_w * reach_slice[i];
            let s_row = &mut strat_sums[i];
            for &a in legal {
                let ai = a as usize;
                s_row[ai] += weight * st[ai];
            }
        }
    }
}

#[inline]
pub(super) fn fill_fold_ev_compat(
    frame: &mut DepthFrame,
    compat_mat: &[f64],
    h_len: usize,
    o_len: usize,
    is_hero_sweep: bool,
    payoff: f64,
) {
    if is_hero_sweep {
        let opp_r = &frame.cur_opp_reach;
        for (h, slot) in frame.ret_ev.iter_mut().enumerate().take(h_len) {
            let row = &compat_mat[h * o_len..(h + 1) * o_len];
            let mut compat_mass = 0.0f64;
            for o in 0..o_len {
                compat_mass += opp_r[o] * row[o];
            }
            *slot = compat_mass * payoff;
        }
    } else {
        let hero_r = &frame.cur_hero_reach;
        for (o, slot) in frame.ret_ev.iter_mut().enumerate().take(o_len) {
            let mut compat_mass = 0.0f64;
            for (h, &hw) in hero_r.iter().enumerate().take(h_len) {
                compat_mass += hw * compat_mat[h * o_len + o];
            }
            *slot = compat_mass * payoff;
        }
    }
}
