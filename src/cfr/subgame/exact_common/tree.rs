/*! Shared Exact Tree Construction, Action Filtering, and Regret-Matching Helpers */

use super::super::exact_cfr::{ExactDecisionData, ExactTreeArena};
use super::super::solver::{OppStreetProfile, SubgameIterContext};
use super::super::traversal::{
    apply_opponent_node_lock_weights, compute_opponent_node_lock_multipliers,
    filter_subgame_legal_actions_buf,
};
use super::PRIOR_REGRET_WEIGHT;
use crate::{
    cfr::fallback::get_postflop_fallback_by_bucket,
    game::{
        config::{
            CALL_CHECK, FOLD, HOLDEM_NUM_ACTIONS, RAISE_HALF_POT, RAISE_MIN, RAISE_THIRD_POT,
        },
        holdem::{Board, Card, DeckRemaining, TexasHoldemGame},
    },
};

pub(in crate::cfr::subgame) fn build_exact_root_game(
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

/** Writes dense regret-matched action probabilities into `out[..regrets.len()]`. */
#[inline(always)]
pub(in crate::cfr::subgame) fn regret_match_dense(
    regrets: &[f64],
    out: &mut [f64; HOLDEM_NUM_ACTIONS],
) {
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
pub(in crate::cfr::subgame) fn normalize_avg_dense(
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
pub(in crate::cfr::subgame) fn push_unique_action(
    buf: &mut [u8; HOLDEM_NUM_ACTIONS],
    len: &mut usize,
    action: u8,
) {
    if !buf[..*len].contains(&action) && *len < HOLDEM_NUM_ACTIONS {
        buf[*len] = action;
        *len += 1;
    }
}

#[inline]
pub(in crate::cfr::subgame) fn filter_exact_tree_actions_buf(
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
pub(in crate::cfr::subgame) fn filter_street_tree_actions_buf(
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
        let pot = (game.contributions[0] + game.contributions[1]).max(1);
        let eff_rem = (game.stack_size - game.contributions[cur_p]).max(0);
        if let Some(m) = mid_raise {
            push_unique_action(buf, &mut out_len, m);
        }
        let second = if eff_rem <= pot * 2 {
            max_raise
        } else {
            half_or_max
        };
        if let Some(s) = second {
            push_unique_action(buf, &mut out_len, s);
        }
    } else if game.raises_this_round == 1
        && let Some(h) = half_or_max
    {
        push_unique_action(buf, &mut out_len, h);
    }
    out_len
}

pub(in crate::cfr::subgame) struct DecisionNodeInitCfg<'a> {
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

/** Street-agnostic configuration passed to [`prepare_street_decision_node`]. */
pub(in crate::cfr::subgame) struct StreetDecisionPrepCfg<'a> {
    pub my_player: usize,
    pub hero_bases: &'a [u8],
    pub opp_bases: &'a [u8],
    pub blueprint_root_opt: Option<&'a [f64; HOLDEM_NUM_ACTIONS]>,
    pub opp_prior_bias: Option<(f64, f64)>,
    pub opp_profile: Option<OppStreetProfile>,
}

/** Prepared decision node metadata before recursive child node construction. */
pub(in crate::cfr::subgame) struct StreetDecisionPrep {
    pub cur_p: usize,
    pub facing_bet: bool,
    pub legal_buf: [u8; HOLDEM_NUM_ACTIONS],
    pub legal_len: usize,
    pub tables: (usize, usize),
}

/** Filters street legal actions, pushes decision tables into `arena`, and computes `facing_bet`. */
pub(in crate::cfr::subgame) fn prepare_street_decision_node(
    arena: &mut ExactTreeArena,
    game: &TexasHoldemGame,
    is_root: bool,
    in_next_street: bool,
    cfg: &StreetDecisionPrepCfg<'_>,
) -> Option<StreetDecisionPrep> {
    let cur_p = game.current_player();
    let mut legal_buf = [0u8; HOLDEM_NUM_ACTIONS];
    let legal_len =
        filter_street_tree_actions_buf(game, cur_p, is_root, in_next_street, &mut legal_buf);
    if legal_len == 0 {
        return None;
    }
    let legal = &legal_buf[..legal_len];
    let tables = push_decision_node_tables(
        arena,
        game,
        &DecisionNodeInitCfg {
            cur_p,
            my_player: cfg.my_player,
            is_root,
            legal,
            hero_bases: cfg.hero_bases,
            opp_bases: cfg.opp_bases,
            blueprint_root_opt: cfg.blueprint_root_opt,
            opp_prior_bias: cfg.opp_prior_bias,
            opp_profile: cfg.opp_profile,
        },
    );
    let opp = 1 - cur_p;
    let facing_bet = game.contributions[opp] > game.contributions[cur_p];
    Some(StreetDecisionPrep {
        cur_p,
        facing_bet,
        legal_buf,
        legal_len,
        tables,
    })
}

/** Probability-weighted average EV summation across stratified chance branches. */
#[inline]
pub(in crate::cfr::subgame) fn eval_chance_branches_avg(
    arena: &ExactTreeArena,
    branch_offset: usize,
    branch_len: usize,
    mut eval_child: impl FnMut(usize) -> f64,
) -> f64 {
    let mut ev = 0.0f64;
    for &(child_idx, prob) in &arena.chance_branches[branch_offset..branch_offset + branch_len] {
        ev += prob * eval_child(child_idx);
    }
    ev
}

/** Shared context for walking solved current-street decision nodes to build cross-street posteriors. */
pub(in crate::cfr::subgame) struct StreetPosteriorWalkCfg<'a> {
    pub arena: &'a ExactTreeArena,
    pub opp_bases: &'a [u8],
    pub my_player: usize,
    pub has_opp_lock: bool,
}

/** Current traversal cursor state during posterior collection. */
pub(in crate::cfr::subgame) struct StreetPosteriorWalkCursor<'a> {
    pub cur_suffix: [u8; 4],
    pub cur_len: usize,
    pub hero_mults: &'a [f64],
    pub opp_mults: &'a [f64],
}

/** Expands one decision node's average strategies and invokes `recurse` along each active action. */
pub(in crate::cfr::subgame) fn collect_street_decision_transitions(
    cfg: &StreetPosteriorWalkCfg<'_>,
    data: &ExactDecisionData,
    cursor: &StreetPosteriorWalkCursor<'_>,
    mut recurse: impl FnMut(usize, [u8; 4], usize, &[f64], &[f64]),
) {
    if cursor.cur_len >= 4 {
        return;
    }
    let legal_len = data.legal_len;
    let act_slice = &data.legal[..legal_len];
    let is_hero_turn = data.player == cfg.my_player;
    let count = if is_hero_turn {
        cursor.hero_mults.len()
    } else {
        cursor.opp_mults.len()
    };
    let apply_lock = !is_hero_turn && cfg.has_opp_lock && data.lock_offset != usize::MAX;
    let mut strats = Vec::with_capacity(count);
    for idx in 0..count {
        let base = data.data_offset + idx * legal_len;
        let mut st = normalize_avg_dense(
            &cfg.arena.strat_sums[base..base + legal_len],
            &cfg.arena.regrets[base..base + legal_len],
            act_slice,
        );
        if apply_lock {
            let (fold_m, raise_m) = cfg.arena.opp_locks[data.lock_offset + idx];
            apply_opponent_node_lock_weights(
                &mut st,
                data.facing_bet,
                Some(cfg.opp_bases[idx] as usize),
                fold_m,
                raise_m,
                act_slice,
            );
        }
        strats.push(st);
    }
    let mut next_hero = cursor.hero_mults.to_vec();
    let mut next_opp = cursor.opp_mults.to_vec();
    for &a in act_slice {
        let ai = a as usize;
        let mut active_mass = 0.0f64;
        if is_hero_turn {
            for h in 0..count {
                let v = cursor.hero_mults[h] * strats[h][ai];
                next_hero[h] = v;
                active_mass += v;
            }
        } else {
            for o in 0..count {
                let v = cursor.opp_mults[o] * strats[o][ai];
                next_opp[o] = v;
                active_mass += v;
            }
        }
        if active_mass > 1e-12 {
            let mut next_suffix = cursor.cur_suffix;
            next_suffix[cursor.cur_len] = a;
            recurse(
                data.children[ai],
                next_suffix,
                cursor.cur_len + 1,
                &next_hero,
                &next_opp,
            );
        }
    }
}

/** Appends dense per-bucket decision priors, strategy sums, and optional opponent locks
 * into `arena`, returning `(data_offset, lock_offset)`. */
pub(in crate::cfr::subgame) fn push_decision_node_tables(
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
        arena.pred_regrets.reserve(total);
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
                let init_r = prior[a as usize] * PRIOR_REGRET_WEIGHT;
                arena.regrets.push(init_r);
                arena.pred_regrets.push(init_r);
            }
        }
        (data_offset, usize::MAX)
    } else {
        let o_len = cfg.opp_bases.len();
        let total = o_len * legal_len;
        arena.regrets.reserve(total);
        arena.pred_regrets.reserve(total);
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
                let init_r = prior[a as usize] * PRIOR_REGRET_WEIGHT;
                arena.regrets.push(init_r);
                arena.pred_regrets.push(init_r);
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
