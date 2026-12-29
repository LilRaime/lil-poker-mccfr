/*! Read-Only Average-Strategy EV, Opponent CFV, and Pairwise Payoff Evaluation */

use super::super::exact_common::normalize_avg_dense;
use super::super::traversal::apply_opponent_node_lock_weights;
use super::{ExactDecisionData, ExactTreeArena, MAX_EXACT_BUCKETS, apply_icm_payoff};
use crate::game::config::HOLDEM_NUM_ACTIONS;

/** Evaluation parameters shared across exact River/Turn/Flop average-EV walks. */
#[derive(Clone, Copy)]
pub(in crate::cfr::subgame) struct AvgEvalCfg {
    pub my_player: usize,
    pub has_opp_lock: bool,
    pub icm_bf: f64,
}

#[inline]
pub(in crate::cfr::subgame) fn eval_fold_avg(
    opp_reach: &[f64],
    compat_mat: &[f32],
    payoff: f64,
    icm_bf: f64,
) -> f64 {
    let mut compat_mass = 0.0f64;
    for (o, &w) in opp_reach.iter().enumerate() {
        compat_mass += w * (compat_mat[o] as f64);
    }
    compat_mass * apply_icm_payoff(payoff, true, icm_bf)
}

#[inline]
pub(in crate::cfr::subgame) fn eval_showdown_avg(
    opp_reach: &[f64],
    win_mat: &[f32],
    lose_mat: &[f32],
    contribs: (f64, f64),
    my_player: usize,
    icm_bf: f64,
) -> f64 {
    let (p0_contrib, p1_contrib) = contribs;
    let (win_pay, raw_lose_pay) = if my_player == 0 {
        (p1_contrib, -p0_contrib)
    } else {
        (p0_contrib, -p1_contrib)
    };
    let lose_pay = apply_icm_payoff(raw_lose_pay, true, icm_bf);
    let mut ev = 0.0f64;
    for (o, &w) in opp_reach.iter().enumerate() {
        ev += w * ((win_mat[o] as f64) * win_pay + (lose_mat[o] as f64) * lose_pay);
    }
    ev
}

pub(in crate::cfr::subgame) fn eval_exact_decision_avg(
    data: &ExactDecisionData,
    arena: &ExactTreeArena,
    opp_bases: &[u8],
    opp_reach: &[f64],
    my_player: usize,
    has_opp_lock: bool,
    mut eval_child: impl FnMut(usize, &[f64]) -> f64,
) -> f64 {
    let o_len = opp_reach.len();
    let legal_len = data.legal_len;
    let act_slice = &data.legal[..legal_len];
    if data.player == my_player {
        let base = data.data_offset;
        let st = normalize_avg_dense(
            &arena.strat_sums[base..base + legal_len],
            &arena.regrets[base..base + legal_len],
            act_slice,
        );
        let mut ev = 0.0f64;
        for &a in act_slice {
            let ai = a as usize;
            if st[ai] > 1e-12 {
                ev += st[ai] * eval_child(data.children[ai], opp_reach);
            }
        }
        ev
    } else {
        let mut next_opp = [0.0f64; MAX_EXACT_BUCKETS];
        let mut opp_strats = [[0.0f64; HOLDEM_NUM_ACTIONS]; MAX_EXACT_BUCKETS];
        let apply_lock = has_opp_lock && data.lock_offset != usize::MAX;
        for o in 0..o_len {
            let base = data.data_offset + o * legal_len;
            let mut st = normalize_avg_dense(
                &arena.strat_sums[base..base + legal_len],
                &arena.regrets[base..base + legal_len],
                act_slice,
            );
            if apply_lock {
                let (fold_m, raise_m) = arena.opp_locks[data.lock_offset + o];
                apply_opponent_node_lock_weights(
                    &mut st,
                    data.facing_bet,
                    Some(opp_bases[o] as usize),
                    fold_m,
                    raise_m,
                    act_slice,
                );
            }
            opp_strats[o] = st;
        }
        let mut total_ev = 0.0f64;
        for &a in act_slice {
            let ai = a as usize;
            let mut sum_w = 0.0f64;
            for o in 0..o_len {
                let w = opp_reach[o] * opp_strats[o][ai];
                next_opp[o] = w;
                sum_w += w;
            }
            if sum_w > 1e-15 {
                total_ev += eval_child(data.children[ai], &next_opp[..o_len]);
            }
        }
        total_ev
    }
}

#[inline]
pub(in crate::cfr::subgame) fn eval_fold_opp_cfv(
    hero_reach: &[f64],
    compat_mat: &[f32],
    o_len: usize,
    opp_payoff: f64,
    out: &mut [f64; MAX_EXACT_BUCKETS],
) {
    out[..o_len].fill(0.0);
    for (h, &hw) in hero_reach.iter().enumerate() {
        if hw == 0.0 {
            continue;
        }
        let scale = hw * opp_payoff;
        let row = &compat_mat[h * o_len..(h + 1) * o_len];
        for o in 0..o_len {
            out[o] += scale * (row[o] as f64);
        }
    }
}

#[inline]
pub(in crate::cfr::subgame) fn eval_showdown_opp_cfv(
    hero_reach: &[f64],
    win_mat: &[f32],
    lose_mat: &[f32],
    o_len: usize,
    contribs: (f64, f64),
    opp_player: usize,
    out: &mut [f64; MAX_EXACT_BUCKETS],
) {
    let (p0_contrib, p1_contrib) = contribs;
    out[..o_len].fill(0.0);
    for (h, &hw) in hero_reach.iter().enumerate() {
        if hw == 0.0 {
            continue;
        }
        let row = h * o_len;
        if opp_player == 0 {
            for o in 0..o_len {
                out[o] += hw
                    * ((win_mat[row + o] as f64) * p1_contrib
                        - (lose_mat[row + o] as f64) * p0_contrib);
            }
        } else {
            for o in 0..o_len {
                out[o] += hw
                    * ((lose_mat[row + o] as f64) * p0_contrib
                        - (win_mat[row + o] as f64) * p1_contrib);
            }
        }
    }
}

#[inline]
pub(in crate::cfr::subgame) fn eval_turn_leaf_opp_cfv(
    hero_reach: &[f64],
    payoff_p0_mat: &[f32],
    o_len: usize,
    opp_player: usize,
    out: &mut [f64; MAX_EXACT_BUCKETS],
) {
    let sign = if opp_player == 0 { 1.0 } else { -1.0 };
    out[..o_len].fill(0.0);
    for (h, &hw) in hero_reach.iter().enumerate() {
        if hw == 0.0 {
            continue;
        }
        let scale = sign * hw;
        let row = &payoff_p0_mat[h * o_len..(h + 1) * o_len];
        for o in 0..o_len {
            out[o] += scale * (row[o] as f64);
        }
    }
}

/** Read-only context for evaluating opponent counterfactual values under solved average strategies. */
pub(in crate::cfr::subgame) struct OppCfvEvalCtx<'a> {
    pub arena: &'a ExactTreeArena,
    pub opp_bases: &'a [u8],
    pub o_len: usize,
    pub my_player: usize,
    pub has_opp_lock: bool,
}

/** Read-only evaluation of opponent counterfactual values `[0..o_len]` under solved average strategies. */
pub(in crate::cfr::subgame) fn eval_decision_opp_cfv_avg(
    data: &ExactDecisionData,
    ctx: &OppCfvEvalCtx<'_>,
    hero_reach: &[f64],
    out: &mut [f64; MAX_EXACT_BUCKETS],
    mut eval_child: impl FnMut(usize, &[f64], &mut [f64; MAX_EXACT_BUCKETS]),
) {
    let o_len = ctx.o_len;
    out[..o_len].fill(0.0);
    let legal_len = data.legal_len;
    let act_slice = &data.legal[..legal_len];
    let mut child_ev = [0.0f64; MAX_EXACT_BUCKETS];

    if data.player == ctx.my_player {
        let h_len = hero_reach.len();
        let mut hero_strats = [[0.0f64; HOLDEM_NUM_ACTIONS]; MAX_EXACT_BUCKETS];
        for (h, slot) in hero_strats.iter_mut().enumerate().take(h_len) {
            let base = data.data_offset + h * legal_len;
            *slot = normalize_avg_dense(
                &ctx.arena.strat_sums[base..base + legal_len],
                &ctx.arena.regrets[base..base + legal_len],
                act_slice,
            );
        }
        let mut next_hero = [0.0f64; MAX_EXACT_BUCKETS];
        for &a in act_slice {
            let ai = a as usize;
            let mut sum_h = 0.0f64;
            for h in 0..h_len {
                let w = hero_reach[h] * hero_strats[h][ai];
                next_hero[h] = w;
                sum_h += w;
            }
            if sum_h > 1e-15 {
                eval_child(data.children[ai], &next_hero[..h_len], &mut child_ev);
                for o in 0..o_len {
                    out[o] += child_ev[o];
                }
            }
        }
    } else {
        let apply_lock = ctx.has_opp_lock && data.lock_offset != usize::MAX;
        let mut opp_strats = [[0.0f64; HOLDEM_NUM_ACTIONS]; MAX_EXACT_BUCKETS];
        for (o, slot) in opp_strats.iter_mut().enumerate().take(o_len) {
            let base = data.data_offset + o * legal_len;
            let mut st = normalize_avg_dense(
                &ctx.arena.strat_sums[base..base + legal_len],
                &ctx.arena.regrets[base..base + legal_len],
                act_slice,
            );
            if apply_lock {
                let (fold_m, raise_m) = ctx.arena.opp_locks[data.lock_offset + o];
                apply_opponent_node_lock_weights(
                    &mut st,
                    data.facing_bet,
                    Some(ctx.opp_bases[o] as usize),
                    fold_m,
                    raise_m,
                    act_slice,
                );
            }
            *slot = st;
        }
        for &a in act_slice {
            let ai = a as usize;
            eval_child(data.children[ai], hero_reach, &mut child_ev);
            for o in 0..o_len {
                out[o] += opp_strats[o][ai] * child_ev[o];
            }
        }
    }
}

/**
 * Exact pairwise P0 expected payoff matrix `V*(h, o)` under solved average strategies
 * at a decision node (used for self-supervised `LeafValueNet` ground-truth extraction).
 */
pub(in crate::cfr::subgame) fn eval_decision_pairwise_p0_ev_mat(
    data: &ExactDecisionData,
    arena: &ExactTreeArena,
    h_len: usize,
    o_len: usize,
    my_player: usize,
    out: &mut [f64],
    mut eval_child: impl FnMut(usize, &mut [f64]),
) {
    let mat_len = h_len * o_len;
    out[..mat_len].fill(0.0);
    let legal_len = data.legal_len;
    let act_slice = &data.legal[..legal_len];
    let acting_is_hero = data.player == my_player;
    let actor_count = if acting_is_hero { h_len } else { o_len };
    let mut strats = [[0.0f64; HOLDEM_NUM_ACTIONS]; MAX_EXACT_BUCKETS];
    for (idx, slot) in strats.iter_mut().enumerate().take(actor_count) {
        let base = data.data_offset + idx * legal_len;
        *slot = normalize_avg_dense(
            &arena.strat_sums[base..base + legal_len],
            &arena.regrets[base..base + legal_len],
            act_slice,
        );
    }
    let mut child_mat = vec![0.0f64; mat_len];
    for &a in act_slice {
        let ai = a as usize;
        eval_child(data.children[ai], &mut child_mat);
        if acting_is_hero {
            for (h, st_row) in strats.iter().enumerate().take(h_len) {
                let p = st_row[ai];
                if p <= 0.0 {
                    continue;
                }
                let row = h * o_len;
                for o in 0..o_len {
                    out[row + o] += p * child_mat[row + o];
                }
            }
        } else {
            for h in 0..h_len {
                let row = h * o_len;
                for (o, st_row) in strats.iter().enumerate().take(o_len) {
                    out[row + o] += st_row[ai] * child_mat[row + o];
                }
            }
        }
    }
}
