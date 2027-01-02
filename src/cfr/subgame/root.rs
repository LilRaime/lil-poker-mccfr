/*! Subgame Root Initialization, Blueprint Priors, and Safe Resolving Blending */

use super::{
    reach::{OpponentReachDistribution, ReachRequest},
    solver::{SubgameContext, SubgameIterContext, SubgameRequest},
};
use crate::{
    cfr::{
        InfosetNode, StrategySource,
        abstraction::{
            BUCKET_STRONG_DRAW_MIN, BUCKET_WEAK_PAIR_MIN, HistoryActions, PostflopBucket,
            postflop_equity_bucket,
        },
    },
    game::{
        config::{
            ALL_IN, CALL_CHECK, FOLD, HOLDEM_NUM_ACTIONS, NUM_ROUNDS, RAISE_MIN, ROUND_FLOP,
            ROUND_RIVER,
        },
        holdem::{ALL_52_CARDS, Card, RoundHistory, fill_legal_actions_buf},
    },
};

pub(super) fn compute_opp_prior_bias(
    opp_vpip: Option<f64>,
    opp_pfr: Option<f64>,
) -> Option<(f64, f64)> {
    /* Smooth continuous node-locking bias (fold_mult, raise_mult) anchored near GTO (0.46, 0.28). */
    let mut fold_m = 1.0f64;
    let mut raise_m = 1.0f64;
    if let Some(v) = opp_vpip {
        if v > 0.46 {
            fold_m *= 1.0 - ((v - 0.46) / 0.34).clamp(0.0, 1.0) * 0.35;
        } else if v < 0.40 {
            let nit = ((0.40 - v) / 0.24).clamp(0.0, 1.0);
            fold_m *= 1.0 + 0.42 * nit;
            raise_m *= 1.0 - 0.15 * nit;
        }
    }
    if let Some(p) = opp_pfr
        && p > 0.32
    {
        let agg = ((p - 0.32) / 0.28).clamp(0.0, 1.0);
        raise_m *= 1.0 + 0.48 * agg;
        fold_m *= 1.0 - 0.22 * agg;
    }
    if let (Some(v), Some(p)) = (opp_vpip, opp_pfr)
        && v > 0.56
        && p < 0.26
    {
        let st = ((v - 0.56) / 0.20).clamp(0.0, 1.0) * ((0.26 - p) / 0.14).clamp(0.0, 1.0);
        fold_m *= 1.0 - 0.20 * st;
        raise_m *= 1.0 - 0.30 * st;
    }
    fold_m = fold_m.clamp(0.65, 1.45);
    raise_m = raise_m.clamp(0.70, 1.48);
    if (fold_m - 1.0).abs() < 0.02 && (raise_m - 1.0).abs() < 0.02 {
        None
    } else {
        Some((fold_m, raise_m))
    }
}

pub(super) fn make_warm_root(bp_probs: &[f64]) -> InfosetNode {
    let root_node = InfosetNode::new(HOLDEM_NUM_ACTIONS);
    root_node.accumulate_strategy(bp_probs, 2.0);
    let mut init_regrets = [0.0f64; HOLDEM_NUM_ACTIONS];
    for (dst, &p) in init_regrets.iter_mut().zip(bp_probs.iter()) {
        *dst = p * 25.0;
    }
    root_node.update_regrets_cfr_plus(&init_regrets);
    root_node
}

pub(super) fn build_root_legal_actions(
    contributions: [i32; 2],
    my_player: usize,
    round: u8,
    eff_stack: i32,
    raises_this_round: u8,
) -> (i32, i32, [u8; HOLDEM_NUM_ACTIONS], usize) {
    let opp = 1 - my_player;
    let to_call = (contributions[opp] - contributions[my_player]).max(0);
    let pot = contributions[0] + contributions[1];
    let mut buf = [0u8; HOLDEM_NUM_ACTIONS];
    let len = fill_legal_actions_buf(
        contributions,
        my_player,
        round.max(ROUND_FLOP),
        raises_this_round,
        eff_stack,
        &mut buf,
    );
    (to_call, pot, buf, len)
}

fn apply_safe_resolving(
    mut solved: [f64; HOLDEM_NUM_ACTIONS],
    fallback: &[f64; HOLDEM_NUM_ACTIONS],
    iter_ctx: &SubgameIterContext<'_>,
    to_call: i32,
    legal: &[u8],
    is_exact_solve: bool,
) -> [f64; HOLDEM_NUM_ACTIONS] {
    /* Safe Resolving (Burch et al. 2014): blend solved policy with robust GTO fallback bounds */
    let current_bucket = postflop_equity_bucket(iter_ctx.hole, iter_ctx.board);
    let round = iter_ctx.round;
    let mut fb = *fallback;
    let is_air_or_board_pair = current_bucket < BUCKET_STRONG_DRAW_MIN
        || current_bucket == BUCKET_WEAK_PAIR_MIN
        || current_bucket == PostflopBucket::THREE_FLUSH_BOTTOM_PAIR as usize;
    if is_air_or_board_pair {
        solved[ALL_IN as usize] = 0.0;
        fb[ALL_IN as usize] = 0.0;
        if to_call > 0
            && (current_bucket < BUCKET_STRONG_DRAW_MIN || current_bucket == BUCKET_WEAK_PAIR_MIN)
        {
            for r_act in RAISE_MIN..=ALL_IN {
                solved[r_act as usize] = 0.0;
                fb[r_act as usize] = 0.0;
            }
        }
        let s_sum: f64 = legal.iter().map(|&a| solved[a as usize].max(0.0)).sum();
        if s_sum > 1e-9 {
            let inv = 1.0 / s_sum;
            for &a in legal {
                solved[a as usize] = solved[a as usize].max(0.0) * inv;
            }
        }
        let f_sum: f64 = legal.iter().map(|&a| fb[a as usize].max(0.0)).sum();
        if f_sum > 1e-9 {
            let inv = 1.0 / f_sum;
            for &a in legal {
                fb[a as usize] = fb[a as usize].max(0.0) * inv;
            }
        }
    }
    let (solved_w, fb_w) = if is_exact_solve {
        if round == ROUND_RIVER {
            if is_air_or_board_pair {
                if to_call == 0 {
                    (0.85, 0.15)
                } else if solved[FOLD as usize] >= fb[FOLD as usize] {
                    (0.96, 0.04)
                } else {
                    (0.75, 0.25)
                }
            } else {
                (0.95, 0.05)
            }
        } else if is_air_or_board_pair {
            if to_call == 0 {
                (0.75, 0.25)
            } else if solved[FOLD as usize] >= fb[FOLD as usize] {
                (0.92, 0.08)
            } else {
                (0.70, 0.30)
            }
        } else {
            (0.90, 0.10)
        }
    } else if is_air_or_board_pair {
        if to_call == 0 {
            (0.65, 0.35)
        } else {
            (0.40, 0.60)
        }
    } else if round == ROUND_FLOP {
        (0.72, 0.28)
    } else {
        (0.88, 0.12)
    };
    let mut resolved = [0.0f64; HOLDEM_NUM_ACTIONS];
    let mut sum = 0.0f64;
    for &a in legal {
        let idx = a as usize;
        let val = (solved_w * solved[idx] + fb_w * fb[idx]).max(0.0);
        resolved[idx] = val;
        sum += val;
    }
    if sum > 1e-9 {
        let inv = 1.0 / sum;
        for &a in legal {
            resolved[a as usize] *= inv;
        }
    } else if to_call > 0 && legal.contains(&FOLD) {
        resolved[FOLD as usize] = 1.0;
    } else if legal.contains(&CALL_CHECK) {
        resolved[CALL_CHECK as usize] = 1.0;
    } else if let Some(&first) = legal.first() {
        resolved[first as usize] = 1.0;
    }
    resolved
}

pub(super) fn lookup_blueprint_root<H: HistoryActions + ?Sized, S: StrategySource + ?Sized>(
    strategy_source: Option<&S>,
    hole: [Card; 2],
    board: &[Card],
    round: u8,
    history: &H,
    eff_stack_bb: i32,
) -> Option<[f64; HOLDEM_NUM_ACTIONS]> {
    let src = strategy_source?;
    crate::cfr::fallback::lookup_strategy_source_hierarchical_with_stack(
        src,
        &hole,
        board,
        round,
        history,
        eff_stack_bb,
    )
}

pub(super) fn finalize_root_strategy(
    solved_strategy: Option<[f64; HOLDEM_NUM_ACTIONS]>,
    blueprint_root_opt: Option<&[f64; HOLDEM_NUM_ACTIONS]>,
    iter_ctx: &SubgameIterContext<'_>,
    to_call: i32,
    pot: i32,
    legal: &[u8],
    is_exact_solve: bool,
) -> [f64; HOLDEM_NUM_ACTIONS] {
    let fallback = if let Some(bp) = blueprint_root_opt {
        *bp
    } else {
        crate::cfr::fallback::get_holdem_fallback_strategy(&crate::cfr::fallback::FallbackRequest {
            hole: *iter_ctx.hole,
            board: iter_ctx.board,
            round: iter_ctx.round,
            to_call,
            pot,
            legal,
            ..Default::default()
        })
    };

    if let Some(solved) = solved_strategy {
        apply_safe_resolving(solved, &fallback, iter_ctx, to_call, legal, is_exact_solve)
    } else {
        fallback
    }
}

pub(super) fn build_subgame_decks(hole: [Card; 2], board: &[Card]) -> (Vec<Card>, Vec<Card>) {
    let remaining_deck = ALL_52_CARDS
        .iter()
        .copied()
        .filter(|c| !hole.contains(c) && !board.contains(c))
        .collect();
    let board_only_deck = ALL_52_CARDS
        .iter()
        .copied()
        .filter(|c| !board.contains(c))
        .collect();
    (remaining_deck, board_only_deck)
}

pub(super) fn build_reach_ranges<H, S>(
    req: &SubgameRequest<'_>,
    history: &H,
    strategy_source: Option<&S>,
    board_only_deck: &[Card],
    ctx: &SubgameContext,
    eff_stack_bb: i32,
) -> (OpponentReachDistribution, OpponentReachDistribution)
where
    H: HistoryActions + ?Sized,
    S: StrategySource + ?Sized,
{
    let opp = 1 - req.my_player;
    let to_call = (req.contributions[opp] - req.contributions[req.my_player]).max(0);
    let pot = req.contributions[0] + req.contributions[1];
    let pre_pot = (pot - to_call).max(1);
    let facing_bet_pot_ratio = (to_call > 0).then_some(to_call as f64 / pre_pot as f64);

    let opp_req = ReachRequest {
        remaining_deck: board_only_deck,
        board: req.board,
        round: req.round,
        target_player: Some(opp),
        active_player: Some(req.my_player),
        opp_vpip: req.opp_vpip,
        opp_pfr: req.opp_pfr,
        opp_aggression: req.opp_aggression,
        opp_overbet_value_rate: req.opp_profile.and_then(|p| p.overbet_value_rate),
        opp_small_bet_bluff_rate: req.opp_profile.and_then(|p| p.small_bet_bluff_rate),
        facing_bet_pot_ratio,
        eff_stack_bb: Some(eff_stack_bb),
        preflop_prior_override: req.opp_preflop_priors.as_ref(),
    };
    let opp_prior_storage = ctx
        .last_solved_posterior
        .as_ref()
        .and_then(|p| p.project_for_next_street(&opp_req, history));
    let eff_opp_prior = opp_prior_storage.as_ref().or(ctx.last_opp_reach.as_ref());
    let reach_dist = OpponentReachDistribution::build_with_source_prior(
        &opp_req,
        history,
        strategy_source,
        eff_opp_prior,
    );

    let hero_req = ReachRequest {
        remaining_deck: board_only_deck,
        board: req.board,
        round: req.round,
        target_player: Some(req.my_player),
        active_player: Some(req.my_player),
        eff_stack_bb: Some(eff_stack_bb),
        preflop_prior_override: req.hero_preflop_priors.as_ref(),
        ..Default::default()
    };
    let hero_prior_storage = ctx
        .last_solved_posterior
        .as_ref()
        .and_then(|p| p.project_for_next_street(&hero_req, history));
    let eff_hero_prior = hero_prior_storage.as_ref().or(ctx.last_hero_reach.as_ref());
    let hero_reach = OpponentReachDistribution::build_with_source_prior(
        &hero_req,
        history,
        strategy_source,
        eff_hero_prior,
    );
    (reach_dist, hero_reach)
}

pub(super) fn extract_hist_rounds<H: HistoryActions + ?Sized>(
    history: &H,
) -> [RoundHistory; NUM_ROUNDS] {
    [
        RoundHistory::from_slice(history.actions_in_round(0)),
        RoundHistory::from_slice(history.actions_in_round(1)),
        RoundHistory::from_slice(history.actions_in_round(2)),
        RoundHistory::from_slice(history.actions_in_round(3)),
    ]
}
