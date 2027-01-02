/*! Shared Exact Tree Construction, Action Filtering, and Regret-Matching Helpers */

use super::PRIOR_REGRET_WEIGHT;
use crate::{
    cfr::{
        fallback::get_postflop_fallback_by_bucket,
        subgame::{
            exact_cfr::{ExactDecisionData, ExactTreeArena},
            rnr::{build_rnr_fixed_opp_strategy, compute_rnr_confidence},
            solver::{OppStreetProfile, SubgameIterContext},
            traversal::filter_subgame_legal_actions_buf,
        },
    },
    game::{
        config::{
            ALL_IN, BIG_BLIND, CALL_CHECK, FOLD, HOLDEM_NUM_ACTIONS, RAISE_HALF_POT, RAISE_MIN,
            RAISE_POT, RAISE_THIRD_POT, ROUND_RIVER,
        },
        holdem::{Board, Card, DeckRemaining, TexasHoldemGame, compute_action_contribution},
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
pub(in crate::cfr::subgame) fn compute_geometric_bet_fraction(
    eff_rem: i32,
    pot_after_call: i32,
    streets_left: u32,
) -> f64 {
    if eff_rem <= 0 || pot_after_call <= 0 {
        return 0.0;
    }
    let spr = eff_rem as f64 / pot_after_call as f64;
    match streets_left {
        0 | 1 => spr,
        2 => ((1.0 + 2.0 * spr).sqrt() - 1.0) * 0.5,
        _ => ((1.0 + 2.0 * spr).cbrt() - 1.0) * 0.5,
    }
}

#[inline]
fn action_raise_fraction(
    game: &TexasHoldemGame,
    cur_p: usize,
    act: u8,
    call_contrib: i32,
    pot_after_call: i32,
    stack_cap: i32,
) -> f64 {
    let (contrib, _) = compute_action_contribution(
        act,
        game.contributions,
        cur_p,
        game.round,
        game.raises_this_round,
        stack_cap,
        game.is_wet_flop,
    );
    (contrib - call_contrib).max(0) as f64 / pot_after_call.max(1) as f64
}

fn pick_closest_raise_action(
    game: &TexasHoldemGame,
    cur_p: usize,
    src_slice: &[u8],
    target_frac: f64,
    call_contrib: i32,
    pot_after_call: i32,
    stack_cap: i32,
) -> Option<u8> {
    let target = target_frac.max(0.05);
    let mut best_act = None;
    let mut best_dist = f64::INFINITY;
    for &a in src_slice {
        if a < RAISE_MIN {
            continue;
        }
        let frac = action_raise_fraction(game, cur_p, a, call_contrib, pot_after_call, stack_cap)
            .max(0.05);
        let dist = (frac / target).ln().abs();
        if dist < best_dist {
            best_dist = dist;
            best_act = Some(a);
        }
    }
    best_act
}

fn pick_companion_raise(src_slice: &[u8], primary: u8, spr: f64) -> Option<u8> {
    if primary <= RAISE_THIRD_POT {
        if spr <= 1.75 && src_slice.contains(&ALL_IN) {
            return Some(ALL_IN);
        }
        if primary == RAISE_THIRD_POT && src_slice.contains(&RAISE_POT) {
            return Some(RAISE_POT);
        }
        if src_slice.contains(&RAISE_HALF_POT) && RAISE_HALF_POT > primary {
            return Some(RAISE_HALF_POT);
        }
        return src_slice
            .iter()
            .copied()
            .filter(|&a| a > primary && a >= RAISE_MIN)
            .max();
    }

    if spr <= 1.50 || primary == RAISE_HALF_POT {
        if src_slice.contains(&RAISE_MIN) {
            return Some(RAISE_MIN);
        }
        if src_slice.contains(&RAISE_THIRD_POT) && RAISE_THIRD_POT < primary {
            return Some(RAISE_THIRD_POT);
        }
    } else {
        if src_slice.contains(&RAISE_THIRD_POT) && RAISE_THIRD_POT < primary {
            return Some(RAISE_THIRD_POT);
        }
        if src_slice.contains(&RAISE_MIN) {
            return Some(RAISE_MIN);
        }
    }
    src_slice
        .iter()
        .copied()
        .filter(|&a| a >= RAISE_MIN && a < primary)
        .min()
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

    let mut out_len = 0usize;
    if src_slice.contains(&FOLD) {
        push_unique_action(buf, &mut out_len, FOLD);
    }
    if src_slice.contains(&CALL_CHECK) {
        push_unique_action(buf, &mut out_len, CALL_CHECK);
    }

    let opp = 1 - cur_p;
    let stack_cap = game.stack_size.max(BIG_BLIND * 2);
    let to_call = (game.contributions[opp] - game.contributions[cur_p]).max(0);
    let call_contrib = (game.contributions[cur_p] + to_call).min(stack_cap);
    let pot = (game.contributions[0] + game.contributions[1]).max(1);
    let pot_after_call = (pot + to_call).max(1);
    let eff_rem = (stack_cap - call_contrib).max(0);
    let spr = eff_rem as f64 / pot_after_call as f64;
    let streets_left = (ROUND_RIVER.saturating_sub(game.round) + 1).max(1) as u32;
    let max_geo_cap = if game.round >= ROUND_RIVER {
        1.60
    } else {
        1.50
    };
    let geo_target =
        compute_geometric_bet_fraction(eff_rem, pot_after_call, streets_left).min(max_geo_cap);

    if game.raises_this_round == 0 {
        if let Some(primary) = pick_closest_raise_action(
            game,
            cur_p,
            src_slice,
            geo_target,
            call_contrib,
            pot_after_call,
            stack_cap,
        ) {
            if let Some(secondary) = pick_companion_raise(src_slice, primary, spr) {
                let (lo, hi) = if primary <= secondary {
                    (primary, secondary)
                } else {
                    (secondary, primary)
                };
                push_unique_action(buf, &mut out_len, lo);
                push_unique_action(buf, &mut out_len, hi);
            } else {
                push_unique_action(buf, &mut out_len, primary);
            }
        }
    } else if game.raises_this_round == 1 {
        let jam_spr = if in_next_street { 2.0 } else { 1.75 };
        if spr <= jam_spr && src_slice.contains(&ALL_IN) {
            push_unique_action(buf, &mut out_len, ALL_IN);
        } else if let Some(geo_raise) = pick_closest_raise_action(
            game,
            cur_p,
            src_slice,
            geo_target.max(0.65),
            call_contrib,
            pot_after_call,
            stack_cap,
        ) {
            push_unique_action(buf, &mut out_len, geo_raise);
        }
    } else if game.raises_this_round == 2 {
        if src_slice.contains(&ALL_IN) {
            push_unique_action(buf, &mut out_len, ALL_IN);
        } else if let Some(&max_raise) = src_slice.iter().filter(|&&a| a >= RAISE_MIN).max() {
            push_unique_action(buf, &mut out_len, max_raise);
        }
    } else if src_slice.contains(&ALL_IN) {
        push_unique_action(buf, &mut out_len, ALL_IN);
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
    pub my_player: usize,
    pub rnr_p: f64,
}

/** Current traversal cursor state during posterior collection. */
pub(in crate::cfr::subgame) struct StreetPosteriorWalkCursor<'a> {
    pub cur_suffix: [u8; 4],
    pub cur_len: usize,
    pub hero_mults: &'a [f64],
    pub opp_free_mults: &'a [f64],
    pub opp_fix_mults: &'a [f64],
}

/** Expands one decision node's average strategies and invokes `recurse` along each active action. */
pub(in crate::cfr::subgame) fn collect_street_decision_transitions(
    cfg: &StreetPosteriorWalkCfg<'_>,
    data: &ExactDecisionData,
    cursor: &StreetPosteriorWalkCursor<'_>,
    mut recurse: impl FnMut(usize, [u8; 4], usize, &[f64], &[f64], &[f64]),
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
        cursor.opp_free_mults.len()
    };
    let use_fix = !is_hero_turn && cfg.rnr_p > 1e-6 && data.fix_offset != usize::MAX;
    let mut strats = Vec::with_capacity(count);
    for idx in 0..count {
        let base = data.data_offset + idx * legal_len;
        let st = normalize_avg_dense(
            &cfg.arena.strat_sums[base..base + legal_len],
            &cfg.arena.regrets[base..base + legal_len],
            act_slice,
        );
        strats.push(st);
    }
    let mut next_hero = cursor.hero_mults.to_vec();
    let mut next_opp_free = cursor.opp_free_mults.to_vec();
    let mut next_opp_fix = cursor.opp_fix_mults.to_vec();
    for (k, &a) in act_slice.iter().enumerate() {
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
                let vf = cursor.opp_free_mults[o] * strats[o][ai];
                next_opp_free[o] = vf;
                active_mass += vf;
            }
            if use_fix {
                for o in 0..count {
                    let fp = cfg.arena.opp_fixed_strats[data.fix_offset + o * legal_len + k];
                    let vx = cursor.opp_fix_mults[o] * fp;
                    next_opp_fix[o] = vx;
                    active_mass += vx;
                }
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
                &next_opp_free,
                &next_opp_fix,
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
        let rnr_p = compute_rnr_confidence(cfg.opp_prior_bias, cfg.opp_profile);
        let has_fix = rnr_p > 1e-6;
        let fix_offset = if has_fix {
            let off = arena.opp_fixed_strats.len();
            arena.opp_fixed_strats.reserve(total);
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
            if has_fix {
                let fixed = build_rnr_fixed_opp_strategy(
                    game.round,
                    facing_bet,
                    base_b,
                    &prior,
                    legal,
                    cfg.opp_prior_bias,
                    cfg.opp_profile,
                );
                for &a in legal {
                    arena.opp_fixed_strats.push(fixed[a as usize]);
                }
            }
        }
        (data_offset, fix_offset)
    }
}

#[cfg(test)]
mod tests {
    use super::{compute_geometric_bet_fraction, filter_street_tree_actions_buf};
    use crate::game::{
        config::{
            ALL_IN, CALL_CHECK, FOLD, HOLDEM_NUM_ACTIONS, RAISE_HALF_POT, RAISE_MIN, RAISE_OVERBET,
            RAISE_POT, RAISE_THIRD_POT, ROUND_RIVER, ROUND_TURN,
        },
        holdem::{Board, Card, DeckRemaining, Rank, RoundHistory, Suit, TexasHoldemGame},
    };

    fn test_game(
        round: u8,
        contrib: [i32; 2],
        raises_this_round: u8,
        stack: i32,
    ) -> TexasHoldemGame {
        let b = [
            Card::new(Rank::Ace, Suit::Spades),
            Card::new(Rank::King, Suit::Hearts),
            Card::new(Rank::Seven, Suit::Diamonds),
            Card::new(Rank::Two, Suit::Clubs),
            Card::new(Rank::Four, Suit::Spades),
        ];
        let b_len = if round == ROUND_TURN { 4 } else { 5 };
        TexasHoldemGame {
            hole: [
                [
                    Card::new(Rank::Queen, Suit::Clubs),
                    Card::new(Rank::Jack, Suit::Clubs),
                ],
                [
                    Card::new(Rank::Ten, Suit::Diamonds),
                    Card::new(Rank::Nine, Suit::Diamonds),
                ],
            ],
            board: Board::from_slice(&b[..b_len]),
            deck_remaining: DeckRemaining::from_slice(&[]),
            history: [RoundHistory::new(); 4],
            contributions: contrib,
            current_player: 0,
            round,
            raises_this_round,
            stack_size: stack,
            terminal: false,
            returns: [0.0, 0.0],
            showdown_outcome: i8::MIN,
            is_wet_flop: false,
        }
    }

    #[test]
    fn test_geometric_bet_fraction_accuracy() {
        assert!((compute_geometric_bet_fraction(1000, 1000, 1) - 1.0).abs() < 1e-6);
        assert!((compute_geometric_bet_fraction(3500, 1000, 2) - 0.9142).abs() < 1e-3);
        assert!((compute_geometric_bet_fraction(6000, 1000, 2) - 1.3028).abs() < 1e-3);
        assert!((compute_geometric_bet_fraction(7000, 1000, 3) - 0.7331).abs() < 1e-3);
    }

    #[test]
    fn test_filter_street_tree_actions_spr_adaptive() {
        let mut buf = [0u8; HOLDEM_NUM_ACTIONS];

        /* Turn child (raises=0): low SPR (~1.0) -> [CALL_CHECK, RAISE_MIN, ALL_IN] */
        let g_turn_low = test_game(ROUND_TURN, [5_000, 5_000], 0, 10_000);
        let len = filter_street_tree_actions_buf(&g_turn_low, 0, false, false, &mut buf);
        assert_eq!(&buf[..len], &[CALL_CHECK, RAISE_MIN, ALL_IN]);

        /* Turn child (raises=0): mid SPR (~3.5) -> [CALL_CHECK, RAISE_THIRD_POT, RAISE_POT] */
        let g_turn_mid = test_game(ROUND_TURN, [1_111, 1_111], 0, 10_000);
        let len = filter_street_tree_actions_buf(&g_turn_mid, 0, false, false, &mut buf);
        assert_eq!(&buf[..len], &[CALL_CHECK, RAISE_THIRD_POT, RAISE_POT]);

        /* Turn child (raises=0): deep SPR (~6.0) -> [CALL_CHECK, RAISE_THIRD_POT, RAISE_OVERBET] */
        let g_turn_deep = test_game(ROUND_TURN, [714, 714], 0, 10_000);
        let len = filter_street_tree_actions_buf(&g_turn_deep, 0, false, false, &mut buf);
        assert_eq!(&buf[..len], &[CALL_CHECK, RAISE_THIRD_POT, RAISE_OVERBET]);

        /* River child (in_next_street=true, raises=0): low SPR (~1.1) unlocks ALL_IN */
        let g_river_low = test_game(ROUND_RIVER, [4_760, 4_760], 0, 10_000);
        let len = filter_street_tree_actions_buf(&g_river_low, 0, false, true, &mut buf);
        assert_eq!(&buf[..len], &[CALL_CHECK, RAISE_MIN, ALL_IN]);

        /* River child (in_next_street=true, raises=0): SPR (~3.0) unlocks RAISE_OVERBET */
        let g_river_over = test_game(ROUND_RIVER, [1_250, 1_250], 0, 10_000);
        let len = filter_street_tree_actions_buf(&g_river_over, 0, false, true, &mut buf);
        assert_eq!(&buf[..len], &[CALL_CHECK, RAISE_THIRD_POT, RAISE_OVERBET]);

        /* Facing bet (raises=1): low SPR (~1.3) -> ALL_IN; deep SPR (~4.5) -> geometric pot/half */
        let g_face_low = test_game(ROUND_TURN, [2_500, 4_200], 1, 10_000);
        let len = filter_street_tree_actions_buf(&g_face_low, 0, false, false, &mut buf);
        assert_eq!(&buf[..len], &[FOLD, CALL_CHECK, ALL_IN]);

        let g_face_deep = test_game(ROUND_TURN, [800, 1_600], 1, 10_000);
        let len = filter_street_tree_actions_buf(&g_face_deep, 0, false, false, &mut buf);
        assert_eq!(len, 3);
        assert!(buf[..len].starts_with(&[FOLD, CALL_CHECK]));
        assert!(matches!(buf[2], RAISE_POT | RAISE_HALF_POT));

        /* Facing re-raise (raises=2): low/mid SPR exposes ALL_IN; deep exposes a raise >= RAISE_MIN */
        let g_reraise_low = test_game(ROUND_TURN, [2_500, 4_200], 2, 10_000);
        let len = filter_street_tree_actions_buf(&g_reraise_low, 0, false, false, &mut buf);
        assert!(buf[..len].contains(&ALL_IN));

        let g_reraise_deep = test_game(ROUND_TURN, [800, 1_600], 2, 10_000);
        let len = filter_street_tree_actions_buf(&g_reraise_deep, 0, false, false, &mut buf);
        assert!(buf[..len].starts_with(&[FOLD, CALL_CHECK]));
        assert!(buf[..len].iter().any(|&a| a >= RAISE_MIN));

        /* Facing 3rd raise (raises=3): ALL_IN remains available when call_contrib < stack_cap */
        let g_cap_allin = test_game(ROUND_RIVER, [1_200, 3_600], 3, 10_000);
        let len = filter_street_tree_actions_buf(&g_cap_allin, 0, false, false, &mut buf);
        assert_eq!(&buf[..len], &[FOLD, CALL_CHECK, ALL_IN]);
    }
}
